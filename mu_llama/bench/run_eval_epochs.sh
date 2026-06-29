#!/usr/bin/env bash
# 여러 epoch 체크포인트를 MCQA 벤치(RUL-MuChoMusic)로 병렬 평가.
# 체크포인트는 checkpoints/<run>/ 디렉토리 구조를 그대로 따른다.
#
# 사용법:
#   bash run_eval_epochs.sh <CKPT_DIR> "<EPOCHS>" "<GPUS>" [LLM_FROM_MULLAMA] [W_LORA]
# 예) 옵션 A (gate 동결, MU-LLaMA LLM):
#   bash run_eval_epochs.sh checkpoints/sft_optA_llmMu_gateFrozen "1 5 10 14" "4 5 6 7" 1 0
#   → 결과: <CKPT_DIR>/mcqa_ep{N}.json,  로그: <CKPT_DIR>/eval_ep{N}.log
#
# 주의: 평가 설정(llm_from_mullama, w_lora)은 그 체크포인트를 '학습할 때'와 반드시 동일해야 함.
#   optA/optD* : LLM_FROM_MULLAMA=1   (LoRA 아키텍처 + MU-LLaMA LLM 로드)
#   optB/optC  : LLM_FROM_MULLAMA=0
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE=$ROOT/mu_llama
PY=$ROOT/.venv_music/bin/python
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
SNAP=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('mu-llama/MU-LLaMA'))" 2>/dev/null)
# PARAMETA_CKPT 는 env 로 override 가능 (TLW 등 다른 인코더 ckpt 평가용). 미지정 시 기본 case2.
PARAMETA_CKPT=${PARAMETA_CKPT:-$ROOT/parameta_mert/mu_mert/ckpts/case2_full_META_SCL_BCE.pt}
[ -f "$PARAMETA_CKPT" ] || PARAMETA_CKPT=$ROOT/parameta_mert/mu_mert/ckpts/case2_META_SCL_BCE.pt

CKPT_DIR=${1:?"체크포인트 디렉토리를 지정하세요 (예: checkpoints/sft_optA_llmMu_gateFrozen)"}
EPOCHS=(${2:-1 5 10 14})
GPUS=(${3:-4 5 6 7})
LLM_FROM_MULLAMA=${4:-1}
W_LORA=${5:-0}

cd "$HERE"
# 상대경로면 HERE 기준으로
case "$CKPT_DIR" in /*) ;; *) CKPT_DIR="$HERE/$CKPT_DIR" ;; esac
echo "[eval] dir=$CKPT_DIR | epochs=${EPOCHS[*]} | gpus=${GPUS[*]} | llm_from_mullama=$LLM_FROM_MULLAMA w_lora=$W_LORA"

i=0
for ep in "${EPOCHS[@]}"; do
  gpu=${GPUS[$((i % ${#GPUS[@]}))]}
  ckpt="$CKPT_DIR/ckpt_sft_ep${ep}.pth"
  if [ ! -f "$ckpt" ]; then echo "[skip] 없음: $ckpt"; i=$((i+1)); continue; fi
  echo "[launch] ep$ep on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u bench/eval_mcqa.py --model ours \
      --manifest bench/manifest_rul.json --feat_cache bench/feats_rul.pt \
      --ckpt "$ckpt" \
      --tokenizer "$SNAP/LLaMA/tokenizer.model" \
      --llama_ckpt "$SNAP/LLaMA/7B/consolidated.00.pth" \
      --mullama_ckpt "$SNAP/checkpoint.pth" \
      --parameta_ckpt "$PARAMETA_CKPT" \
      --llm_from_mullama "$LLM_FROM_MULLAMA" --w_lora "$W_LORA" \
      --query_layer 20 --device cuda \
      --out "$CKPT_DIR/mcqa_ep${ep}.json" > "$CKPT_DIR/eval_ep${ep}.log" 2>&1 &
  i=$((i+1))
done
wait
echo "[done] 모든 epoch 평가 완료 → $CKPT_DIR/mcqa_ep*.json"
