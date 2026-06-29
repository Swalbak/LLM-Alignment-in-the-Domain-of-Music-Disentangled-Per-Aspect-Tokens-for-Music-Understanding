#!/usr/bin/env bash
# ============================================================================
# Stage 1 — MTG-Jamendo 3-category 데이터 준비 (다운로드).
#   1) MTG-Jamendo 메타데이터 repo clone (라벨 tsv + sha 체크섬; 오디오는 없음)
#   2) genre+instrument+mood 세 태그가 모두 달린 트랙만 CDN 에서 개별 mp3 다운로드
#      → datasets/audio/ + datasets/labels_3cat.tsv  (약 10,516곡)
#
# 사용법:
#   bash setup_data.sh                 # 전체 다운로드
#   LIMIT=50 bash setup_data.sh        # 테스트용 50곡만
# ============================================================================
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

LIMIT=${LIMIT:-0}
JOBS=${JOBS:-8}

# 1) MTG-Jamendo 메타데이터 (autotagging.tsv, sha256 체크섬) — 오디오 tar 는 받지 않음
if [ ! -f mtg-jamendo-dataset/data/autotagging.tsv ]; then
  echo "[1] MTG-Jamendo 메타데이터 clone (shallow)"
  git clone --depth 1 https://github.com/MTG/mtg-jamendo-dataset.git
fi

# 2) 3-cat 트랙 mp3 개별 다운로드 (이어받기 지원: 재실행하면 받은 건 skip)
echo "[2] 3-cat 오디오 다운로드 → datasets/ (limit=$LIMIT, jobs=$JOBS)"
python3 download_3cat.py datasets --jobs "$JOBS" --limit "$LIMIT"

echo "[done] datasets/audio/ + datasets/labels_3cat.tsv 준비 완료"
echo "       MusicQA(LLM 학습/평가용)는 mu_llama/run_sft.sh 가 HuggingFace 에서 자동 다운로드."
