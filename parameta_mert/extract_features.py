"""frozen MERT per-layer 시간평균 특징 캐싱 (분류 비교 실험용).

각 곡을 (평가와 동일하게) 중앙 crop_seconds 윈도우로 디코딩 -> MERT(frozen) ->
모든 hidden state(13개) 를 시간축 평균 -> [n_layers, hidden] 으로 저장한다.
레이어 가중합과 시간평균이 둘 다 선형이라, 이렇게 저장해도 model.py 의
MERTBackbone / FeatureBackbone 출력과 수학적으로 동일하다.

ParaMETA(임베딩+prototype) 와 일반 MERT 분류(레이어가중합+MLP) 를 똑같은 특징 위에서
공정 비교하기 위한 1회성 캐시. 본 학습(train.py)과는 무관.

출력: artifacts/feats_<split>.npz
  X        : [N, L, H] float16   (per-layer 시간평균 MERT 특징)
  y_<task> : [N, C_task] float16  (task별 멀티핫 정답)
"""
import argparse
import itertools
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import JamendoMultiTask
from utils import load_config, load_meta, set_seed


@torch.no_grad()
def extract_split(mert, loader, tasks, device):
    Xs, Ys = [], {t: [] for t in tasks}
    for x, targets in loader:
        wav = x.to(device, non_blocking=True)
        # MERTBackbone 과 동일한 per-sample 정규화
        wav = (wav - wav.mean(dim=1, keepdim=True)) / (wav.std(dim=1, keepdim=True) + 1e-7)
        out = mert(wav, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)              # [B, L, T, H]
        feat = hs.mean(dim=2)                                   # [B, L, H] 시간축 평균
        Xs.append(feat.half().cpu().numpy())
        for t in tasks:
            Ys[t].append(targets[t].numpy().astype(np.float16))
    return np.concatenate(Xs), {t: np.concatenate(Ys[t]) for t in tasks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="디버그: split당 배치 수 제한")
    ap.add_argument("--force", action="store_true", help="이미 있어도 재생성")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["model"]["backbone"] = "mert"                # raw waveform 반환 보장
    meta = load_meta(cfg["data"]["meta"])
    tasks = meta["tasks"]
    set_seed(cfg["train"]["seed"])
    device = cfg["train"]["device"] if torch.cuda.is_available() else "cpu"
    d = cfg["data"]
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoModel
    mert = AutoModel.from_pretrained(cfg["model"]["mert_name"], trust_remote_code=True)
    mert.eval().to(device)
    for p in mert.parameters():
        p.requires_grad = False
    n_layers = mert.config.num_hidden_layers + 1
    hidden = mert.config.hidden_size
    print(f"[mert] {cfg['model']['mert_name']} | n_layers(+emb)={n_layers} hidden={hidden} "
          f"| device={device} crop={cfg['audio']['crop_seconds']}s")

    for sp in args.splits:
        out_path = os.path.join(args.out, f"feats_{sp}.npz")
        if os.path.exists(out_path) and not args.force:
            print(f"[skip] {out_path} 이미 있음 (--force 로 재생성)")
            continue
        ds = JamendoMultiTask(d["manifest"], meta, audio_root=d["audio_root"],
                              split=sp, cfg=cfg, train=False)        # 중앙 crop (결정적)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=cfg["train"]["num_workers"], pin_memory=True)
        if args.limit:
            loader = list(itertools.islice(loader, args.limit))
        X, Y = extract_split(mert, loader, tasks, device)
        np.savez_compressed(out_path, X=X, **{f"y_{t}": Y[t] for t in tasks})
        print(f"[saved] {out_path} | X={X.shape} "
              + " ".join(f"{t}={tuple(Y[t].shape)}" for t in tasks))


if __name__ == "__main__":
    main()
