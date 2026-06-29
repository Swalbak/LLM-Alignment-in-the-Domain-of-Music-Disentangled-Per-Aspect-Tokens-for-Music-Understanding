"""MusicQA 오디오 -> MERT 특징 [25,1024] 캐싱 (전체 오디오, 멀티GPU 샤딩 + resume).

MERT 는 frozen 이므로 출력을 1회만 캐싱한다. ParaMETA 는 이제 MU-LLaMA 모델 안에서
함께 학습(unfreeze)되므로 여기서는 z 가 아니라 'MERT 특징'만 뽑는다.

MU-LLaMA 는 곡 전체를 하나로 압축 → 전체 오디오를 MERT 에 통과시켜 시간평균 [25,1024]
(긴 곡은 60초 청크 평균 — 원본 MU-LLaMA 동일).

저장: {audio_name: tensor[25,1024]}.
가속: 멀티GPU 샤딩(--shard/--num_shards) + --merge. resume 지원.

단일 GPU:
  python extract_feats.py --json X.json --audio_dir A --out feats.pt
멀티 GPU 는 run_sft.sh 가 자동 샤딩.
"""
import argparse
import json
import os
import subprocess

import numpy as np
import torch

SR = 24000
CHUNK = SR * 60


def decode_full(path):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


@torch.no_grad()
def mert_feats_full(mert, wav, device):
    """전체 파형 -> [25,1024] (60초 청크별 시간평균 후 청크 평균)."""
    chunks = [wav] if len(wav) <= CHUNK else [wav[i:i + CHUNK] for i in range(0, len(wav), CHUNK)]
    embs = []
    for c in chunks:
        x = torch.from_numpy(c).unsqueeze(0).to(device)
        x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-7)
        out = mert(x, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)        # [1,25,T,1024]
        embs.append(hs.mean(dim=2))                        # [1,25,1024]
    return torch.stack(embs, dim=0).mean(dim=0)[0]         # [25,1024]


def merge_shards(out, num_shards):
    cache = {}
    for i in range(num_shards):
        p = f"{out}.shard{i}"
        if os.path.exists(p):
            cache.update(torch.load(p, map_location="cpu"))
    torch.save(cache, out)
    print(f"[merge] {num_shards}개 shard → {out} | 총 {len(cache)} tracks")
    for i in range(num_shards):
        try:
            os.remove(f"{out}.shard{i}")
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--audio_dir")
    ap.add_argument("--mert_name", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.merge:
        merge_shards(args.out, args.num_shards)
        return

    device = args.device
    from transformers import AutoModel
    mert = AutoModel.from_pretrained(args.mert_name, trust_remote_code=True).eval().to(device)
    for p in mert.parameters():
        p.requires_grad = False

    with open(args.json) as f:
        data = json.load(f)
    names = sorted({d["audio_name"] for d in data})
    names = names[args.shard::args.num_shards]

    out_path = args.out if args.num_shards == 1 else f"{args.out}.shard{args.shard}"
    cache = torch.load(out_path, map_location="cpu") if os.path.exists(out_path) else {}
    todo = [n for n in names if n not in cache]
    print(f"[extract_feats] shard {args.shard}/{args.num_shards}: 담당 {len(names)} | 추출 {len(todo)}")

    for i, name in enumerate(todo):
        path = os.path.join(args.audio_dir, name)
        if not os.path.exists(path):
            continue
        try:
            cache[name] = mert_feats_full(mert, decode_full(path), device).cpu()   # [25,1024]
        except Exception as e:
            print(f"  [skip] {name}: {e}")
        if (i + 1) % 200 == 0:
            torch.save(cache, out_path)
            print(f"  {i+1}/{len(todo)} (cached {len(cache)})")
    torch.save(cache, out_path)
    print(f"[extract_feats] shard {args.shard} 완료 | cached {len(cache)} → {out_path}")


if __name__ == "__main__":
    main()
