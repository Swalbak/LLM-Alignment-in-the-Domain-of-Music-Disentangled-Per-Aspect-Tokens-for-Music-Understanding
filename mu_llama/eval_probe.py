"""학습된 MU-LLaMA-ParaMETA 모델 표현의 probing 벤치마크 평가 (자체 구현).

MARBLE 코드베이스를 쓰지 않고, MTG-Jamendo(genre/instrument/mood) 위에서
학습된 모델의 음악 표현을 frozen feature 로 보고 선형 probe 로 downstream 성능을 측정한다.
(MARBLE 의 MTG probing 프로토콜과 동일한 취지 — frozen feature + linear/MLP probe.)

표현 R = 학습된 bridge 의 3 task 토큰(genre/instrument/mood, 각 4096) flatten = 12288d.
  캐시된 MERT-330M 특징(parameta_mert/mu_mert/feats_*.npz)
    → ParaMETA case2(frozen) → z^(t)
    → 학습된 MultiTaskBridge(base_tokens) → [N,3,4096] → flatten

지표(ROC/PR/F1)는 parameta_mert/evaluate.py 재사용. 전부 .venv_music 에서 self-contained.

실행:
  python eval_probe.py --ckpt ckpt_sft.pth \
      --feat_dir ../parameta_mert/mu_mert \
      --parameta_ckpt ../parameta_mert/mu_mert/ckpts/case2_META_SCL_BCE.pt \
      --out probe_results.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

# mu_llama 디렉토리를 우선 경로로 (model/ 패키지가 parameta_mert/model.py 에 가려지지 않게)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model.parameta_encoder import ParaMETAEncoder            # noqa: E402
from model.mullama_paraadapter import MultiTaskBridge         # noqa: E402

# parameta_mert 평가 지표 재사용 (경로는 뒤에 append → model 패키지 우선순위 유지)
sys.path.append(os.path.join(HERE, "..", "parameta_mert"))
from evaluate import tagwise_metrics, tune_threshold, f1_at  # noqa: E402

TASKS = ["genre", "instrument", "mood"]


def load_feats(path):
    z = np.load(path)
    X = torch.from_numpy(z["X"].astype(np.float32))            # [N,25,1024]
    Y = {t: z[f"y_{t}"].astype(np.float32) for t in TASKS}
    return X, Y


@torch.no_grad()
def build_repr(X, parameta, bridge, device, bs=256):
    """캐시 MERT 특징 [N,25,1024] → 학습 bridge 표현 [N, 3*4096]."""
    reps = []
    for i in range(0, X.size(0), bs):
        feats = X[i:i + bs].to(device)
        z = parameta(feats)                                   # {task:[b,1024]}
        tok = bridge.base_tokens(z)                           # [b,3,4096]
        reps.append(tok.reshape(tok.size(0), -1).cpu())       # [b,12288]
    return torch.cat(reps)


def train_probe(Rtr, Ytr, Rva, Yva, Rte, Yte, device, epochs=100, lr=1e-3):
    """task별 선형 probe(멀티라벨 BCE) 학습 → test 확률 반환."""
    din = Rtr.size(1)
    probes = {t: torch.nn.Linear(din, Ytr[t].shape[1]).to(device) for t in TASKS}
    params = [p for t in TASKS for p in probes[t].parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    Rtr_d = Rtr.to(device)
    Ytr_d = {t: torch.from_numpy(Ytr[t]).to(device) for t in TASKS}
    for ep in range(epochs):
        opt.zero_grad()
        loss = sum(F.binary_cross_entropy_with_logits(probes[t](Rtr_d), Ytr_d[t]) for t in TASKS)
        loss.backward()
        opt.step()
    out = {}
    with torch.no_grad():
        for split, R in [("val", Rva), ("test", Rte)]:
            out[split] = {t: torch.sigmoid(probes[t](R.to(device))).cpu().numpy() for t in TASKS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="학습된 모델 ckpt (빈 값=baseline: 미학습 bridge)")
    ap.add_argument("--mullama_ckpt", default="", help="baseline bridge init용 MU-LLaMA checkpoint")
    ap.add_argument("--label", default="")
    ap.add_argument("--feat_dir", default="../parameta_mert/mu_mert",
                    help="MTG-Jamendo MERT-330M 캐시 feats_*.npz 위치")
    ap.add_argument("--parameta_ckpt",
                    default="../parameta_mert/mu_mert/ckpts/case2_META_SCL_BCE.pt")
    ap.add_argument("--query_layer", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default="probe_results.csv")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device

    # 1) ParaMETA + bridge 준비. 학습 ckpt 있으면 그걸로(parameta+bridge), 없으면 baseline:
    #    ParaMETA=case2 init, bridge=MU-LLaMA 어댑터 init (미학습)
    parameta = ParaMETAEncoder(args.parameta_ckpt, tasks=TASKS, trainable=False).to(device)
    bridge = MultiTaskBridge(TASKS, in_dim=1024, dim=4096,
                             n_adapter_layers=args.query_layer, bias=False, norm="rms").to(device)
    if args.ckpt and args.ckpt.lower() != "none":
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd
        psd = {k[len("parameta."):]: v for k, v in sd.items() if k.startswith("parameta.")}
        bsd = {k[len("bridge."):]: v for k, v in sd.items() if k.startswith("bridge.")}
        if psd:
            parameta.load_state_dict(psd, strict=False)
        bridge.load_state_dict(bsd, strict=False)
        print(f"[eval_probe] 학습 ckpt 로드: parameta {len(psd)}키 | bridge {len(bsd)}키")
    else:
        if args.mullama_ckpt:
            bridge.load_mullama_weights(args.mullama_ckpt)     # baseline: MU-LLaMA 어댑터 init
        print("[eval_probe] baseline (미학습): case2 ParaMETA + MU-LLaMA-init bridge")
    parameta.eval(); bridge.eval()

    # 2) 표현 추출 (train/val/test)
    reps, ys = {}, {}
    for sp in ["train", "val", "test"]:
        X, Y = load_feats(os.path.join(args.feat_dir, f"feats_{sp}.npz"))
        reps[sp] = build_repr(X, parameta, bridge, device)
        ys[sp] = Y
        print(f"[eval_probe] {sp} 표현 {tuple(reps[sp].shape)}")

    # 3) 선형 probe 학습 + 평가
    proba = train_probe(reps["train"], ys["train"], reps["val"], ys["val"],
                        reps["test"], ys["test"], device, epochs=args.epochs)

    # 4) 지표 (parameta evaluate 재사용): test, val로 threshold 튜닝
    print("\n" + "=" * 64)
    print("Probing 벤치마크 (MTG-Jamendo) — 학습된 모델 표현, test")
    print("=" * 64)
    print(f"{'task':<12}{'ROC':>8}{'PR':>8}{'macroF1*':>10}{'microF1*':>10}")
    rows, roc_all, pr_all = [], [], []
    for t in TASKS:
        thr = tune_threshold(ys["val"][t], proba["val"][t])
        m = tagwise_metrics(ys["test"][t], proba["test"][t], 0.5)
        f1m, f1mi = f1_at(ys["test"][t], proba["test"][t], thr)
        print(f"{t:<12}{m['roc_auc']:>8.4f}{m['pr_auc']:>8.4f}{f1m:>10.4f}{f1mi:>10.4f}")
        rows.append([t, m["roc_auc"], m["pr_auc"], m["acc"], f1m, f1mi])
        roc_all.append(m["roc_auc"]); pr_all.append(m["pr_auc"])
    print(f"{'mean':<12}{np.mean(roc_all):>8.4f}{np.mean(pr_all):>8.4f}")

    with open(args.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["task", "roc_auc", "pr_auc", "acc", "f1_macro_tuned", "f1_micro_tuned"])
        wr.writerows(rows)
        wr.writerow(["mean", np.mean(roc_all), np.mean(pr_all), "", "", ""])
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
