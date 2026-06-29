"""MU-LLaMA MERT(330M) 위에서 case2(META+SCL+BCE) 학습·평가.

parameta_mert 의 기존 코드(AblationModel/losses/evaluate/run_ablation)를 그대로 재사용한다.
원 ablation 의 우승 case2 만 돌리고, 비교 기준으로 baseline(BCE)도 함께 돌린다.
차원축소 없음: feature shape 에서 hidden=1024 를 자동으로 읽어 task subspace 도 1024.

실행 (cwd = parameta_mert):
  python mu_mert/run_case2.py --config mu_mert/config.yaml --feat-dir mu_mert --epochs 200
"""
import argparse
import csv
import os
import sys

# parent(parameta_mert) 를 import 경로에 추가 → 기존 모듈 재사용
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from run_ablation import (CASES, METRIC_KEYS, fmt_block, load_feats, loss_str,
                          metrics_pack, print_trend, train_case)
from utils import load_config, load_meta, set_seed

# baseline + case2 + PAL 버전 두 개(case3a=PAL+BCE / case3b=PAL+cos,τ학습)
# 기본 4개. env CASES 로 부분집합 지정 가능 (예: CASES=case2 → case2 만)
_ALL = ["baseline_BCE", "case2_META+SCL+BCE", "case3a_PAL+BCE", "case3b_PAL+cos(tau학습)"]
_sel = os.environ.get("CASES", "")
WANT = [c for c in _ALL if any(s.strip() in c for s in _sel.split(","))] if _sel else _ALL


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
    results, all_hist = {}, []
    for c in cases:
        print(f"\n=== {c['name']}  (손실: {loss_str(c)} | proj={c['proj']}) ===")
        best, hist = train_case(c, meta_info, feats, args, device, y_val, y_test)
        for h in hist:
            all_hist.append({"case": c["name"], **h})
        print(f"  best@ep{best['ep']} (val 주readout PR-AUC={best['pr']:.4f})")
        print_trend(hist, c["ev"][0], best["ep"])
        fn = c["name"].replace("+", "_").replace("(", "_").replace(")", "").replace(" ", "_")
        ckpt = os.path.join(ckpt_dir, fn + ".pt")
        torch.save({"state": best["state"], "case": c, "epoch": best["ep"],
                    "n_layers": args.n_layers, "hidden": args.hidden, "tasks": tasks,
                    "num_tags": meta_info["num_tags"], "tau": args.tau,
                    "momentum": args.momentum, "mert_name": cfg["model"]["mert_name"]}, ckpt)
        print(f"  [saved model] {ckpt}")
        for r in c["ev"]:
            res = metrics_pack(y_val, y_test, best["cap"][r]["val"], best["cap"][r]["test"], tasks)
            results[(c["name"], r)] = res
            fmt_block(f"{r} 분류 (test, best epoch)", tasks, res)

    # ---- 요약 ----
    print("\n" + "#" * 80)
    print("요약 — MU-LLaMA MERT-330M | best epoch 의 TEST mean")
    print("#" * 80)
    print(f"{'case':<28}{'readout':<8}{'ROC':>8}{'PR':>8}{'acc':>8}{'F1@.5':>8}{'F1*':>8}{'micF1*':>8}")
    for (name, r), res in results.items():
        m = res["mean"]
        print(f"{name:<28}{r:<8}{m['roc_auc']:>8.4f}{m['pr_auc']:>8.4f}{m['acc']:>8.4f}"
              f"{m['macro_f1']:>8.4f}{m['f1_t']:>8.4f}{m['f1_micro_t']:>8.4f}")
    top = max(results.items(), key=lambda kv: kv[1]["mean"]["roc_auc"])
    print(f"\n>>> 제일 좋음 (ROC-AUC): {top[0][0]} [{top[0][1]}]  ROC={top[1]['mean']['roc_auc']:.4f}")

    # ---- CSV 저장 ----
    rpath = os.path.join(args.feat_dir, "results.csv")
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
    hpath = os.path.join(args.feat_dir, "history.csv")
    with open(hpath, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["case", "readout", "epoch",
                                           "val_roc", "val_pr", "test_roc", "test_pr"])
        wr.writeheader()
        wr.writerows(all_hist)
    print(f"\n[saved] {rpath}\n[saved] {hpath}")


if __name__ == "__main__":
    main()
