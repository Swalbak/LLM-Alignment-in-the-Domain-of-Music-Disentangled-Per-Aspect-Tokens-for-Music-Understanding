"""ParaMETA ablation (차원축소 없음): baseline + case1/2/3a/3b 를 한꺼번에 학습·평가.

cached MERT per-layer 특징(feats_*.npz) 위에서 학습 (MERT freeze, layer가중합 학습).
손실 전부 멀티라벨: META/SCL=Jaccard(태그겹침) contrastive, PAL=양성 태그 prototype 으로
끌어당김, BCE=분류. 차원은 전부 H(=768) 유지(축소 없음).

cases:
  baseline : 가중합 768 -> Linear -> BCE                       (분류: head)
  case1    : META + taskproj -> Linear BCE                     (분류: head)
  case2    : + SCL                                             (분류: head)
  case3a   : + PAL + BCE(학습된 Linear 헤드) -> BCE 헤드로 분류, 추가로 cosine(prototype) 도 평가
  case3b   : + PAL (BCE 없음) -> cosine(prototype) 분류, class별 temperature τ_k 학습
평가: head=Linear logits / proto=cosine(/τ). epoch마다 val·test mean ROC/PR 기록(추이),
     val 주readout PR-AUC 로 best epoch 선택, threshold val 튜닝 -> test 최종 리포트.

산출물(artifacts/):
  ablation_ckpts/<case>.pt   : case별 best 모델
  ablation_results.csv       : best epoch 의 test 지표(per-task+mean)
  ablation_history.csv       : epoch별 추이(case,readout,epoch,val/test ROC/PR)
"""
import argparse
import copy
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

from ablation_model import AblationModel
from evaluate import add_mean, f1_at, tagwise_metrics, tune_threshold
from losses import meta_loss, prototype_alignment_loss, supcon_loss
from utils import load_config, load_meta, set_seed

CASES = [
    dict(name="baseline_BCE",     proj=False, meta=False, scl=False, pal=False,
         head=True,  learn_tau=False, ev=["head"]),
    dict(name="case1_META+BCE",   proj=True,  meta=True,  scl=False, pal=False,
         head=True,  learn_tau=False, ev=["head"]),
    dict(name="case2_META+SCL+BCE", proj=True, meta=True, scl=True,  pal=False,
         head=True,  learn_tau=False, ev=["head"]),
    dict(name="case3a_PAL+BCE",   proj=True,  meta=True,  scl=True,  pal=True,
         head=True,  learn_tau=False, ev=["head", "proto"]),    # BCE 헤드로 학습·분류 + cosine 도 평가
    dict(name="case3b_PAL+cos(tau학습)", proj=True, meta=True, scl=True, pal=True,
         head=False, learn_tau=True,  ev=["proto"]),            # PAL 까지만, cosine 분류(class별 τ 학습)
]
METRIC_KEYS = ("roc_auc", "pr_auc", "acc", "macro_f1", "f1_t", "f1_micro_t")


def load_feats(path, tasks, device):
    z = np.load(path)
    X = torch.from_numpy(z["X"].astype(np.float32)).to(device)
    Y = {t: torch.from_numpy(z[f"y_{t}"].astype(np.float32)).to(device) for t in tasks}
    return X, Y


def batches(n, bs, device, shuffle=True):
    idx = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


@torch.no_grad()
def proba(model, X, tasks, readout, bs=1024):
    model.eval()
    out = {t: [] for t in tasks}
    for i in range(0, X.size(0), bs):
        _, z = model.embed(X[i:i + bs])
        logits = model.head_logits(z) if readout == "head" else model.proto_logits(z)
        for t in tasks:
            out[t].append(torch.sigmoid(logits[t]).cpu().numpy())
    return {t: np.concatenate(out[t]) for t in tasks}


def mean_roc_pr(y_np, p):
    """task별 ROC-AUC/PR-AUC 의 mean (epoch별 추이용 빠른 요약)."""
    rs = [tagwise_metrics(y_np[t], p[t], 0.5) for t in y_np]
    return (float(np.nanmean([m["roc_auc"] for m in rs])),
            float(np.nanmean([m["pr_auc"] for m in rs])))


def print_trend(hist, primary, best_ep, n_pts=8):
    rows = [h for h in hist if h["readout"] == primary]
    by_ep = {h["epoch"]: h for h in rows}
    show = sorted(set(r["epoch"] for r in rows[::max(1, len(rows) // n_pts)])
                  | {best_ep, rows[-1]["epoch"]})
    print(f"  [추이/{primary}]  epoch:  val ROC/PR  |  test ROC/PR")
    for e in show:
        h = by_ep[e]
        mk = "   <- best" if e == best_ep else ""
        print(f"    ep{e:>3}:  {h['val_roc']:.3f}/{h['val_pr']:.3f}  |  "
              f"{h['test_roc']:.3f}/{h['test_pr']:.3f}{mk}")


def train_case(cfg, meta_info, feats, args, device, y_val, y_test):
    Xtr, Ytr, Xva, Yva, Xte, Yte = feats
    tasks, num = meta_info["tasks"], meta_info["num_tags"]
    model = AblationModel(args.n_layers, args.hidden, tasks, num, task_proj=cfg["proj"],
                          use_pal=cfg["pal"], use_head=cfg["head"], learn_tau=cfg["learn_tau"],
                          tau=args.tau, momentum=args.momentum).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd)
    bce = F.binary_cross_entropy_with_logits
    primary = cfg["ev"][0]
    best, hist = None, []
    for ep in range(1, args.epochs + 1):
        model.train()
        for bi in batches(Xtr.size(0), args.batch_size, device):
            tgt = {t: Ytr[t][bi] for t in tasks}
            opt.zero_grad(set_to_none=True)
            m, z = model.embed(Xtr[bi])
            loss = torch.zeros((), device=device)
            if cfg["meta"]:
                loss = loss + meta_loss(m, tgt, args.tau)
            if cfg["scl"]:
                loss = loss + sum(supcon_loss(z[t], tgt[t], args.tau) for t in tasks)
            if cfg["pal"]:
                loss = loss + sum(prototype_alignment_loss(z[t], tgt[t], model.proto(t)) for t in tasks)
            if cfg["head"]:                                       # case1/2/3a/baseline: 학습 BCE 헤드
                hl = model.head_logits(z)
                loss = loss + sum(bce(hl[t], tgt[t]) for t in tasks)
            if cfg["learn_tau"]:                                  # case3b: τ만 학습(임베딩 detach)
                pl = model.proto_logits(z, detach_emb=True)
                loss = loss + sum(bce(pl[t], tgt[t]) for t in tasks)
            loss.backward()
            opt.step()
            model.update_prototypes(z, tgt)
        # ---- epoch별 평가(추이): 모든 readout, val+test mean ROC/PR ----
        ep_proba = {r: {"val": proba(model, Xva, tasks, r), "test": proba(model, Xte, tasks, r)}
                    for r in cfg["ev"]}
        prim_pr = None
        for r in cfg["ev"]:
            vroc, vpr = mean_roc_pr(y_val, ep_proba[r]["val"])
            troc, tpr = mean_roc_pr(y_test, ep_proba[r]["test"])
            hist.append(dict(epoch=ep, readout=r, val_roc=vroc, val_pr=vpr,
                             test_roc=troc, test_pr=tpr))
            if r == primary:
                prim_pr = vpr
        if best is None or prim_pr > best["pr"]:
            best = {"pr": prim_pr, "ep": ep, "cap": ep_proba,
                    "state": copy.deepcopy(model.state_dict())}
    return best, hist


def metrics_pack(y_val, y_test, val_p, test_p, tasks):
    res = {}
    for t in tasks:
        thr = tune_threshold(y_val[t], val_p[t])
        m = tagwise_metrics(y_test[t], test_p[t], 0.5)
        m["f1_t"], m["f1_micro_t"] = f1_at(y_test[t], test_p[t], thr)
        res[t] = m
    add_mean(res, METRIC_KEYS)
    return res


def fmt_block(title, tasks, res):
    print(f"\n  [{title}]  {'ROC':>8}{'PR':>8}{'acc':>8}{'F1@.5':>8}{'F1*':>8}{'micF1*':>8}")
    for t in list(tasks) + ["mean"]:
        r = res.get(t)
        if r:
            print(f"    {t:<11}{r['roc_auc']:>8.4f}{r['pr_auc']:>8.4f}{r['acc']:>8.4f}"
                  f"{r['macro_f1']:>8.4f}{r['f1_t']:>8.4f}{r['f1_micro_t']:>8.4f}")


def loss_str(c):
    return "+".join([n for n, on in [("META", c["meta"]), ("SCL", c["scl"]), ("PAL", c["pal"]),
                                     ("BCE", c["head"]), ("τ학습", c["learn_tau"])] if on])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--feat-dir", default="artifacts")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    args = ap.parse_args()

    cfg = load_config(args.config)
    meta_info = load_meta(cfg["data"]["meta"])
    tasks = meta_info["tasks"]
    set_seed(cfg["train"]["seed"])
    device = cfg["train"]["device"] if torch.cuda.is_available() else "cpu"
    args.tau = cfg["model"]["temperature"]
    args.momentum = cfg["model"]["proto_momentum"]

    Xtr, Ytr = load_feats(os.path.join(args.feat_dir, "feats_train.npz"), tasks, device)
    Xva, Yva = load_feats(os.path.join(args.feat_dir, "feats_val.npz"), tasks, device)
    Xte, Yte = load_feats(os.path.join(args.feat_dir, "feats_test.npz"), tasks, device)
    args.n_layers, args.hidden = Xtr.size(1), Xtr.size(2)
    y_val = {t: Yva[t].cpu().numpy() for t in tasks}
    y_test = {t: Yte[t].cpu().numpy() for t in tasks}
    feats = (Xtr, Ytr, Xva, Yva, Xte, Yte)
    print(f"[feat] train={tuple(Xtr.shape)} val={tuple(Xva.shape)} test={tuple(Xte.shape)} "
          f"| H={args.hidden} (축소 없음) | epochs={args.epochs} lr={args.lr} 대조τ={args.tau}")

    ckpt_dir = os.path.join(args.feat_dir, "ablation_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    results, all_hist = {}, []
    for c in CASES:
        print(f"\n=== {c['name']}  (손실: {loss_str(c)} | proj={c['proj']}) ===")
        best, hist = train_case(c, meta_info, feats, args, device, y_val, y_test)
        for h in hist:
            all_hist.append({"case": c["name"], **h})
        print(f"  best@ep{best['ep']} (val 주readout PR-AUC={best['pr']:.4f})")
        print_trend(hist, c["ev"][0], best["ep"])
        fn = c["name"].replace("+", "_").replace("(", "_").replace(")", "").replace(" ", "_")
        os.makedirs(ckpt_dir, exist_ok=True)                   # 저장 직전 보장(중간 삭제돼도 안전)
        ckpt = os.path.join(ckpt_dir, fn + ".pt")
        torch.save({"state": best["state"], "case": c, "epoch": best["ep"],
                    "n_layers": args.n_layers, "hidden": args.hidden,
                    "tasks": tasks, "num_tags": meta_info["num_tags"],
                    "tau": args.tau, "momentum": args.momentum}, ckpt)
        print(f"  [saved model] {ckpt}")
        for r in c["ev"]:
            res = metrics_pack(y_val, y_test, best["cap"][r]["val"], best["cap"][r]["test"], tasks)
            results[(c["name"], r)] = res
            fmt_block(f"{r} 분류 (test, best epoch)", tasks, res)

    # ---- 요약 (best epoch, test mean) ----
    print("\n" + "#" * 80)
    print("요약 — best epoch 의 TEST mean (readout: head=Linear / proto=cosine)")
    print("#" * 80)
    print(f"{'case':<28}{'readout':<8}{'ROC':>8}{'PR':>8}{'acc':>8}{'F1@.5':>8}{'F1*':>8}{'micF1*':>8}")
    for (name, r), res in results.items():
        m = res["mean"]
        print(f"{name:<28}{r:<8}{m['roc_auc']:>8.4f}{m['pr_auc']:>8.4f}{m['acc']:>8.4f}"
              f"{m['macro_f1']:>8.4f}{m['f1_t']:>8.4f}{m['f1_micro_t']:>8.4f}")
    top_pr = max(results.items(), key=lambda kv: kv[1]["mean"]["pr_auc"])
    top_roc = max(results.items(), key=lambda kv: kv[1]["mean"]["roc_auc"])
    print(f"\n>>> 제일 좋음 (PR-AUC):  {top_pr[0][0]} [{top_pr[0][1]}]  PR={top_pr[1]['mean']['pr_auc']:.4f}")
    print(f">>> 제일 좋음 (ROC-AUC): {top_roc[0][0]} [{top_roc[0][1]}]  ROC={top_roc[1]['mean']['roc_auc']:.4f}")

    # ---- CSV 저장 ----
    rpath = os.path.join(args.feat_dir, "ablation_results.csv")
    with open(rpath, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["case", "readout", "split", "task", "roc_auc", "pr_auc", "acc",
                     "macro_f1_0.5", "f1_macro_tuned", "f1_micro_tuned"])
        for (name, r), res in results.items():
            for t in list(tasks) + ["mean"]:
                x = res.get(t)
                if x:
                    wr.writerow([name, r, "test", t, x["roc_auc"], x["pr_auc"], x["acc"],
                                 x["macro_f1"], x["f1_t"], x["f1_micro_t"]])
    hpath = os.path.join(args.feat_dir, "ablation_history.csv")
    with open(hpath, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["case", "readout", "epoch",
                                           "val_roc", "val_pr", "test_roc", "test_pr"])
        wr.writeheader()
        wr.writerows(all_hist)
    print(f"\n[saved] {rpath}  (best epoch 지표)")
    print(f"[saved] {hpath}  (epoch별 추이)")
    print("[참고] proto readout 의 ROC/PR 은 class별 τ 에 무관(랭킹 불변); τ 효과는 acc·micro-F1 등 "
          "threshold 계열에 나타남.")


if __name__ == "__main__":
    main()
