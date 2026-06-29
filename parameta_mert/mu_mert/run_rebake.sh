#!/usr/bin/env bash
# ParaMETA full-audio 재학습(re-bake): MTG 전체 오디오 MERT-330M 특징 추출 → case2 만 학습.
#   - 기존(5초 crop) 대비 '곡 전체'를 보는 ParaMETA → MU-LLaMA 사용과 일치.
#   - case2(META+SCL+BCE) 만 (PAL 등 X).
#   - 결과 ckpt: ckpts/case2_full_META_SCL_BCE.pt + full-audio MTG 성능 출력.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export PATH=$ROOT/.venv_music/bin:$PATH
PY=$ROOT/.venv_music/bin/python
HERE=$ROOT/parameta_mert/mu_mert
cd "$HERE"

GPUS=${GPUS:-4,5,6,7}
GPU_ARR=(${GPUS//,/ }); NPROC=${#GPU_ARR[@]}
OUT_DIR=$HERE/../mu_mert_full          # parameta_mert/mu_mert_full

# ===== 1) full-audio MTG 특징 추출 (split별, 멀티GPU 샤딩) =====
for sp in train val test; do
  if [ -f "$OUT_DIR/feats_${sp}.npz" ]; then echo "[1] $sp 특징 있음, 스킵"; continue; fi
  echo "[1] full-audio 추출: $sp (${NPROC} GPU)"
  for i in $(seq 0 $((NPROC-1))); do
    CUDA_VISIBLE_DEVICES=${GPU_ARR[$i]} $PY extract_feats_full.py --split $sp --out_dir $OUT_DIR \
        --shard $i --num_shards $NPROC > /tmp/rebake_${sp}_$i.log 2>&1 &
  done
  wait
  $PY extract_feats_full.py --split $sp --out_dir $OUT_DIR --num_shards $NPROC --merge
done

# ===== 2) case2 만 재학습 (full-audio 특징 위) =====
echo "[2] case2 재학습 (full-audio)"
CUDA_VISIBLE_DEVICES=${GPU_ARR[0]} CASES=case2 $PY run_case2.py \
    --config config.yaml --feat-dir "$OUT_DIR" --epochs 200

# ===== 3) ckpt 이름 정리 (case2_full_*) =====
SRC="$OUT_DIR/ckpts/case2_META_SCL_BCE.pt"
DST="$HERE/ckpts/case2_full_META_SCL_BCE.pt"
[ -f "$SRC" ] && cp "$SRC" "$DST" && echo "[done] full-audio ParaMETA → $DST"
echo "[done] full-audio MTG 성능: $OUT_DIR/results.csv"
