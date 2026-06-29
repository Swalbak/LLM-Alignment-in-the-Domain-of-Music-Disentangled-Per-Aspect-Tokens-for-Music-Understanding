"""MTG-Jamendo MERT-330M 특징 캐싱 (re-bake 용, 멀티GPU 샤딩).

MU-LLaMA 가 실제 받는 입력은 10초 클립(MusicQA)이다. ParaMETA 를 그 사용과 맞추기 위해,
MTG 트랙도 **중앙 crop_seconds(기본 10초)** 만 MERT 에 통과시켜 시간평균 [25,1024] 로
캐싱한다. (기존 case2 는 5초였음 → 10초로 MU-LLaMA 클립 길이에 일치.)
라벨은 manifest 의 multihot 그대로. ffmpeg -ss 로 중앙만 디코딩해 빠르다.

출력: <out_dir>/feats_{split}.npz  (X[N,25,1024], y_genre/instrument/mood)
이후 run_case2.py --feat-dir <out_dir> 로 case2(META+SCL+BCE) 재학습.

실행(샤딩은 run_rebake.sh):
  python extract_feats_full.py --split train --out_dir ../mu_mert_10s --crop_seconds 10
"""
import argparse
import csv
import json
import os
import subprocess

import numpy as np
import torch

SR = 24000
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")                       # parameta_mert
AUDIO_ROOT = os.path.join(ROOT, "..", "datasets", "audio")
MANIFEST = os.path.join(ROOT, "artifacts", "manifest.csv")
META = os.path.join(ROOT, "artifacts", "meta.json")
TASKS = ["genre", "instrument", "mood"]


def decode_full(path):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype=np.float32).copy()


@torch.no_grad()
def mert_feats_full(mert, wav, device):
    chunks = [wav] if len(wav) <= CHUNK else [wav[i:i + CHUNK] for i in range(0, len(wav), CHUNK)]
    embs = []
    for c in chunks:
        if len(c) < SR:                                # 1초 미만 청크 무시
            continue
        x = torch.from_numpy(c).unsqueeze(0).to(device)
        x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-7)
        out = mert(x, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)
        embs.append(hs.mean(dim=2))
    if not embs:
        return None
    return torch.stack(embs, dim=0).mean(dim=0)[0]     # [25,1024]


def multihot(idx_str, n):
    v = np.zeros(n, dtype=np.float16)
    if idx_str:
        for i in idx_str.split(";"):
            v[int(i)] = 1.0
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mert_name", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    final = os.path.join(args.out_dir, f"feats_{args.split}.npz")

    meta = json.load(open(META))
    num = meta["num_tags"]

    if args.merge:
        Xs, Ys = [], {t: [] for t in TASKS}
        for i in range(args.num_shards):
            p = f"{final}.shard{i}.npz"
            if os.path.exists(p):
                z = np.load(p)
                Xs.append(z["X"]); [Ys[t].append(z[f"y_{t}"]) for t in TASKS]
        X = np.concatenate(Xs); Y = {t: np.concatenate(Ys[t]) for t in TASKS}
        np.savez_compressed(final, X=X, **{f"y_{t}": Y[t] for t in TASKS})
        print(f"[merge] {final} X={X.shape}")
        for i in range(args.num_shards):
            try: os.remove(f"{final}.shard{i}.npz")
            except OSError: pass
        return

    rows = [r for r in csv.DictReader(open(MANIFEST))
            if r["split"] == args.split and os.path.exists(os.path.join(AUDIO_ROOT, r["path"]))]
    rows = rows[args.shard::args.num_shards]
    print(f"[extract_full] {args.split} shard {args.shard}/{args.num_shards}: {len(rows)} 트랙")

    from transformers import AutoModel
    mert = AutoModel.from_pretrained(args.mert_name, trust_remote_code=True).eval().to(args.device)
    for p in mert.parameters():
        p.requires_grad = False

    X, Y = [], {t: [] for t in TASKS}
    for i, r in enumerate(rows):
        feat = mert_feats_full(mert, decode_full(os.path.join(AUDIO_ROOT, r["path"])), args.device)
        if feat is None:
            continue
        X.append(feat.half().cpu().numpy())
        for t in TASKS:
            Y[t].append(multihot(r[f"{t}_idx"], num[t]))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(rows)}")
    X = np.stack(X); Y = {t: np.stack(Y[t]) for t in TASKS}
    out = final if args.num_shards == 1 else f"{final}.shard{args.shard}.npz"
    np.savez_compressed(out, X=X, **{f"y_{t}": Y[t] for t in TASKS})
    print(f"[extract_full] saved {out} X={X.shape}")


if __name__ == "__main__":
    main()
