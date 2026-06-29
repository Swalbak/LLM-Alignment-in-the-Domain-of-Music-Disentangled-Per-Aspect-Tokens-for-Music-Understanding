"""manifest 의 오디오들 → MERT-330M 특징 [25,1024] 캐싱 (전체 오디오, frozen)."""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from extract_feats import decode_full, mert_feats_full   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mert_name", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    # manifest 의 audio 경로는 repo-relative. 절대경로면 그대로, 아니면 repo 루트 기준 resolve.
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    items = json.load(open(args.manifest))
    # audio_name → path (중복 제거)
    audios = {x["audio_name"]: (x["audio"] if os.path.isabs(x["audio"])
                                else os.path.join(repo_root, x["audio"])) for x in items}
    cache = torch.load(args.out, map_location="cpu") if os.path.exists(args.out) else {}
    todo = {n: p for n, p in audios.items() if n not in cache}
    print(f"[feats] 고유 오디오 {len(audios)} | 추출 {len(todo)}")

    from transformers import AutoModel
    mert = AutoModel.from_pretrained(args.mert_name, trust_remote_code=True).eval().to(args.device)
    for p in mert.parameters():
        p.requires_grad = False

    for i, (name, path) in enumerate(todo.items()):
        try:
            cache[name] = mert_feats_full(mert, decode_full(path), args.device).cpu()
        except Exception as e:
            print(f"  [skip] {name}: {e}")
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(todo)}")
    torch.save(cache, args.out)
    print(f"[feats] cached {len(cache)} → {args.out}")


if __name__ == "__main__":
    main()
