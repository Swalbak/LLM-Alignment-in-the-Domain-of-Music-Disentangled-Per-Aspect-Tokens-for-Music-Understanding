"""MU-LLaMA MERT(330M) 위에서 no-BCE 인코더 학습·평가.

run_case2.py 와 같은 데이터/평가를 쓰되 **BCE 분류헤드를 빼고**(use_head=False)
prototype(cosine) readout 으로 학습/선택하는 두 인코더를 만든다:
  - case2_noBCE_META_SCL      : META + SCL                  (prototype 는 EMA readout 전용, loss 엔 미포함)
  - case3_noBCE_META_SCL_PAL  : META + SCL + PAL            (prototype 정렬 loss 포함)
prototype 는 두 case 모두 EMA 로 갱신해 readout 에 쓴다(use_pal=True 로 buffer 등록).
PAL 을 loss 에 넣느냐만 차이(case3 만 포함).

(원래 train_repr_nobce.py 가 하던 일을, 기존 ablation_model/losses/evaluate 를 재사용해 정리한 버전.
 mu_llama 는 인코더에서 layer_weights + proj 만 가져가므로(prototype/head 무시), 두 case 모두 호환.)
차원축소 없음: feature shape 에서 hidden=1024 자동.

산출 ckpt (mu_llama/run_exp2_nobce_*.sh 가 참조):
  <feat-dir>/ckpts/case2_noBCE_META_SCL.pt
  <feat-dir>/ckpts/case3_noBCE_META_SCL_PAL.pt

실행 (cwd = parameta_mert):
  python mu_mert/run_nobce.py --config mu_mert/config.yaml --feat-dir mu_mert --epochs 200
"""
import argparse
import copy
import csv
import os
import sys

# parent(parameta_mert) 를 import 경로에 추가 → 기존 모듈 재사용
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ablation_model import AblationModel
from losses import meta_loss, prototype_alignment_loss, supcon_loss
from run_ablation import (METRIC_KEYS, batches, fmt_block, load_feats, mean_roc_pr,
                          metrics_pack, print_trend, proba)
from utils import load_config, load_meta, set_seed

# proj=True, head=False, prototype readout. PAL 을 loss 에 넣는지만 차이.
CASES = [
    dict(name="case2_noBCE_META_SCL",     pal_loss=False),
    dict(name="case3_noBCE_META_SCL_PAL", pal_loss=True),
]
_sel = os.environ.get("CASES", "")
WANT = [c["name"] for c in CASES
        if (not _sel) or any(s.strip() in c["name"] for s in _sel.split(","))]


def train_case_nobce(cfg, meta_info, feats, args, device, y_val, y_test):
    """train_case(run_ablation) 와 동일하되 head 없음 + prototype 는 readout 전용(EMA),
    PAL 은 cfg['pal_loss'] 일 때만 loss 에 포함."""
    Xtr, Ytr, Xva, Yva, Xte, Yte = feats
    tasks = meta_info["tasks"]
    num = meta_info["num_tags"]
    # use_pal=True → prototype buffer 등록 + EMA 갱신(readout 용). use_head=False → BCE 헤드 없음.
    model = AblationModel(args.n_layers, args.hidden, tasks, num, task_proj=True,
                          use_pal=True, use_head=False, learn_tau=False,
                          tau=args.tau, momentum=args.momentum).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd)
    best, hist = None, []
    for ep in range(1, args.epochs + 1):
        model.train()
        for bi in batches(Xtr.size(0), args.batch_size, device):
            tgt = {t: Ytr[t][bi] for t in tasks}
            opt.zero_grad(set_to_none=True)
            m, z = model.embed(Xtr[bi])
            loss = meta_loss(m, tgt, args.tau)
            loss = loss + sum(supcon_loss(z[t], tgt[t], args.tau) for t in tasks)
            if cfg["pal_loss"]:
                loss = loss + sum(prototype_alignment_loss(z[t], tgt[t], model.proto(t)) for t in tasks)
            loss.backward()
            opt.step()
            model.update_prototypes(z, tgt)
        ep_proba = {"proto": {"val": proba(model, Xva, tasks, "proto"),
                              "test": proba(model, Xte, tasks, "proto")}}
        vroc, vpr = mean_roc_pr(y_val, ep_proba["proto"]["val"])
        troc, tpr = mean_roc_pr(y_test, ep_proba["proto"]["test"])
        hist.append(dict(epoch=ep, readout="proto", val_roc=vroc, val_pr=vpr,
                         test_roc=troc, test_pr=tpr))
        if best is None or vpr > best["pr"]:
            best = {"pr": vpr, "ep": ep, "cap": ep_proba,
                    "state": copy.deepcopy(model.state_dict())}
    return best, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="mu_mert/config.yaml")
    ap.add_argument("--feat-dir", default="mu_mert")
    ap.add_argument("--epochs", type=int, default=200)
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
          f"| MERT={cfg['model']['mert_name']} | L={args.n_layers} H={args.hidden} (축소 없음) "
          f"| epochs={args.epochs} lr={args.lr} τ={args.tau}")

    ckpt_dir = os.path.join(args.feat_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    cases = [c for c in CASES if c["name"] in WANT]
    results = {}
    for c in cases:
        loss_str = "META+SCL" + ("+PAL" if c["pal_loss"] else "")
        print(f"\n=== {c['name']}  (손실: {loss_str} | readout: proto) ===")
        best, hist = train_case_nobce(c, meta_info, feats, args, device, y_val, y_test)
        print(f"  best@ep{best['ep']} (val proto PR-AUC={best['pr']:.4f})")
        print_trend(hist, "proto", best["ep"])
        ckpt = os.path.join(ckpt_dir, c["name"] + ".pt")
        torch.save({"state": best["state"], "case": c, "epoch": best["ep"],
                    "n_layers": args.n_layers, "hidden": args.hidden, "tasks": tasks,
                    "num_tags": meta_info["num_tags"], "tau": args.tau,
                    "momentum": args.momentum, "mert_name": cfg["model"]["mert_name"]}, ckpt)
        print(f"  [saved model] {ckpt}")
        res = metrics_pack(y_val, y_test, best["cap"]["proto"]["val"],
                           best["cap"]["proto"]["test"], tasks)
        results[c["name"]] = res
        fmt_block("proto 분류 (test, best epoch)", tasks, res)

    rpath = os.path.join(args.feat_dir, "results_nobce.csv")
    with open(rpath, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["case", "task", "roc_auc", "pr_auc", "acc", "macro_f1"])
        for name, res in results.items():
            for t in list(tasks) + ["mean"]:
                x = res.get(t)
                if x:
                    wr.writerow([name, t, x["roc_auc"], x["pr_auc"], x["acc"], x["macro_f1"]])
    print(f"\n[saved] {rpath}")


if __name__ == "__main__":
    main()
