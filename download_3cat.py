#!/usr/bin/env python3
"""
MTG-Jamendo: genre + instrument + mood/theme 세 카테고리가 모두 라벨된 트랙만
CDN에서 개별 mp3로 병렬 다운로드 (tar 전체 500GB 안 받아도 됨).

- 소스 라벨:  mtg-jamendo-dataset/data/autotagging.tsv (cleaned, 50-artists 기준)
- 체크섬:     mtg-jamendo-dataset/data/download/raw_30s_audio_sha256_tracks.txt
- CDN:        https://cdn.freesound.org/mtg-jamendo/raw_30s/audio/<PATH>
"""
import argparse
import csv
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

REPO = Path(__file__).parent / "mtg-jamendo-dataset"
TSV = REPO / "data" / "autotagging.tsv"
SHA = REPO / "data" / "download" / "raw_30s_audio_sha256_tracks.txt"
CDN = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio"
CATS = ("genre", "instrument", "mood/theme")
CHUNK = 512 * 1024


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def select_tracks():
    """세 카테고리 태그를 모두 가진 트랙만 (path, [tags]) 로 반환."""
    rows = []
    with open(TSV) as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for r in reader:
            tags = r[5:]
            cats = {t.split("---")[0] for t in tags if "---" in t}
            if all(c in cats for c in CATS):
                rows.append(r)
    return rows


def load_sha_map():
    m = {}
    with open(SHA) as f:
        for line in f:
            digest, path = line.rstrip("\n").split(" ", 1)
            m[path] = digest
    return m


def download_one(path, outdir, sha_map, retries=3):
    """returns (path, status): 'ok' | 'skip' | 'fail'"""
    out = outdir / path
    expected = sha_map.get(path)
    if out.exists():
        if expected is None or sha256(out) == expected:
            return path, "skip"
        out.unlink()  # 손상 → 재다운로드
    out.parent.mkdir(parents=True, exist_ok=True)
    url = f"{CDN}/{path}"
    tmp = out.with_suffix(out.suffix + ".part")
    for _ in range(retries):
        try:
            with requests.get(url, stream=True, timeout=60) as res:
                res.raise_for_status()
                with open(tmp, "wb") as fd:
                    for chunk in res.iter_content(CHUNK):
                        fd.write(chunk)
            if expected and sha256(tmp) != expected:
                tmp.unlink(missing_ok=True)
                continue
            tmp.replace(out)
            return path, "ok"
        except Exception:
            tmp.unlink(missing_ok=True)
    return path, "fail"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", help="mp3 저장 폴더 (예: datasets/multitask_3cat)")
    ap.add_argument("--jobs", type=int, default=8, help="동시 다운로드 수")
    ap.add_argument("--limit", type=int, default=0, help="테스트용: N개만 받기 (0=전체)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    audio_dir = outdir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rows = select_tracks()
    if args.limit:
        rows = rows[: args.limit]
    sha_map = load_sha_map()

    # 라벨 tsv 저장 (학습용)
    label_path = outdir / "labels_3cat.tsv"
    with open(label_path, "w") as f:
        f.write("TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    print(f"대상 트랙: {len(rows)}개  |  라벨 저장: {label_path}", file=sys.stderr)

    paths = [r[3] for r in rows]
    stats = {"ok": 0, "skip": 0, "fail": 0}
    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(download_one, p, audio_dir, sha_map): p for p in paths}
        for fut in tqdm(as_completed(futs), total=len(futs), unit="file"):
            p, st = fut.result()
            stats[st] += 1
            if st == "fail":
                failed.append(p)

    print(f"\n완료: ok={stats['ok']} skip={stats['skip']} fail={stats['fail']}", file=sys.stderr)
    if failed:
        fp = outdir / "failed.txt"
        fp.write_text("\n".join(failed))
        print(f"실패 {len(failed)}개 → {fp} (스크립트 재실행하면 이어받기)", file=sys.stderr)


if __name__ == "__main__":
    main()
