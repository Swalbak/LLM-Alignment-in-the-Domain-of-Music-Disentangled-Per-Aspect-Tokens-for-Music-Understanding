"""labels_3cat.tsv -> 태그 vocab(3 task) + 멀티핫 인덱스 + artist-stratified split.

출력:
  artifacts/meta.json    : task별 태그 리스트, 차원, 통계
  artifacts/manifest.csv : track_id, artist_id, path, duration, split,
                           genre_idx, instrument_idx, mood_idx (";"로 구분된 인덱스)

split은 전체 10,516곡 기준으로 결정적(seed)으로 생성한다.
→ 다운로드가 더 진행돼 mp3가 늘어나도 split은 그대로 유지된다(재실행 불필요).
artist 단위로 train/val/test를 분리해 artist leakage를 방지한다.
"""
import argparse
import csv
import json
import os
import random
from collections import defaultdict

CATS = [("genre", "genre"), ("instrument", "instrument"), ("mood/theme", "mood")]
DEFAULT_TSV = "../datasets/multitask_3cat/labels_3cat.tsv"


def read_rows(tsv):
    rows = []
    with open(tsv) as f:
        r = csv.reader(f, delimiter="\t")
        next(r)  # header
        for c in r:
            tags = c[5:]
            per = {key: sorted({t.split("---", 1)[1] for t in tags if t.startswith(prefix + "---")})
                   for prefix, key in CATS}
            rows.append(dict(track_id=c[0], artist_id=c[1], album_id=c[2],
                             path=c[3], duration=float(c[4]), tags=per))
    return rows


def build_vocab(rows):
    vocab = {key: set() for _, key in CATS}
    for row in rows:
        for _, key in CATS:
            vocab[key].update(row["tags"][key])
    return {key: sorted(v) for key, v in vocab.items()}


def artist_split(rows, seed, ratios=(0.8, 0.1, 0.1)):
    """artist 단위 분리. 트랙 수 비율이 ratios에 근접하도록 결정적으로 배정."""
    by_artist = defaultdict(list)
    for i, row in enumerate(rows):
        by_artist[row["artist_id"]].append(i)
    artists = sorted(by_artist)
    rng = random.Random(seed)
    rng.shuffle(artists)

    total = len(rows)
    t_train, t_val = ratios[0] * total, (ratios[0] + ratios[1]) * total
    split_of = {}
    cum = 0
    for a in artists:
        if cum < t_train:
            s = "train"
        elif cum < t_val:
            s = "val"
        else:
            s = "test"
        for idx in by_artist[a]:
            split_of[idx] = s
        cum += len(by_artist[a])
    return split_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=DEFAULT_TSV)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = read_rows(args.tsv)
    vocab = build_vocab(rows)
    idx_of = {key: {t: i for i, t in enumerate(vocab[key])} for _, key in CATS}
    split_of = artist_split(rows, args.seed)

    # manifest 작성
    man_path = os.path.join(args.out, "manifest.csv")
    counts = {"train": 0, "val": 0, "test": 0}
    with open(man_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "artist_id", "path", "duration", "split",
                    "genre_idx", "instrument_idx", "mood_idx"])
        for i, row in enumerate(rows):
            s = split_of[i]
            counts[s] += 1
            cols = [row["track_id"], row["artist_id"], row["path"], f"{row['duration']:.1f}", s]
            for _, key in CATS:
                cols.append(";".join(str(idx_of[key][t]) for t in row["tags"][key]))
            w.writerow(cols)

    meta = {
        "tasks": [key for _, key in CATS],
        "tags": vocab,
        "num_tags": {key: len(vocab[key]) for _, key in CATS},
        "num_tracks": len(rows),
        "split_counts": counts,
        "seed": args.seed,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"트랙 {len(rows)}개 | split(트랙수): {counts}")
    print("task별 태그 수:", meta["num_tags"])
    print(f"-> {man_path}\n-> {os.path.join(args.out, 'meta.json')}")


if __name__ == "__main__":
    main()
