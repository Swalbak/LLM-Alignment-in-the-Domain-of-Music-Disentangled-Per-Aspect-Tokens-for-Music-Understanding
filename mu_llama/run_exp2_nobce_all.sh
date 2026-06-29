#!/usr/bin/env bash
# no-BCE 인코더 4종 Exp2 (DDP): {META+SCL, META+SCL+PAL} × {MU-LLaMA bridge, random bridge}.
# effective batch = BATCH × NPROC × ACCUM (기본 64×3×6=1152, optA≈1024 이상). 각 run: train→eval→attention.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERE=$ROOT/mu_llama
PY=$ROOT/.venv_music/bin/python
TORCHRUN=$ROOT/.venv_music/bin/torchrun
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
SNAP=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('mu-llama/MU-LLaMA'))" 2>/dev/null)
SFT_JSON=$HF_HOME/MusicQA/FinetuneMusicQA.json
PARAMETA_PAL=$ROOT/parameta_mert/mu_mert/ckpts/case3_noBCE_META_SCL_PAL.pt
PARAMETA_SCL=$ROOT/parameta_mert/mu_mert/ckpts/case2_noBCE_META_SCL.pt

GPUS=${GPUS:-3,4,7}
NPROC=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
EVAL_GPU=${GPUS%%,*}                         # eval/attention 은 단일 GPU
BATCH=${BATCH:-64}; ACCUM=${ACCUM:-6}; EP=${EP:-10}
TRAIN_PARAMETA=${TRAIN_PARAMETA:-1}             # 1=ParaMETA+bridge 학습 / 0=ParaMETA 동결, bridge만
TAG=$([ "$TRAIN_PARAMETA" = "0" ] && echo "_frzpar" || echo "")
EVAL_EPS="${EVAL_EPS:-1 3 5 7 9}"
EFF=$((BATCH*NPROC*ACCUM))
cd "$HERE"
echo "[cfg] GPUS=$GPUS NPROC=$NPROC | effective batch=${BATCH}×${NPROC}×${ACCUM}=${EFF} | ${EP}ep"

run_one () {  # $1=parameta_ckpt $2=enc_name $3=bridge(mullama|random)
  local PARA=$1 ENC=$2 BR=$3
  local BFM; BFM=$([ "$BR" = "random" ] && echo 0 || echo 1)
  local D=$HERE/checkpoints/sft_nobce_${ENC}_${BR}_b${EFF}_${EP}ep${TAG}
  mkdir -p "$D"
  echo "===== [$ENC / $BR] DDP train (eff batch ${EFF}, ${EP}ep, train_parameta=$TRAIN_PARAMETA) → $D ====="
  CUDA_VISIBLE_DEVICES=$GPUS $TORCHRUN --nproc_per_node=$NPROC --master_port=${PORT:-29588} \
      train_sft.py --train_json "$SFT_JSON" --feat_cache feat_sft.pt --parameta_ckpt "$PARA" \
      --tokenizer "$SNAP/LLaMA/tokenizer.model" --llama_ckpt "$SNAP/LLaMA/7B/consolidated.00.pth" \
      --mullama_ckpt "$SNAP/checkpoint.pth" \
      --train_parameta $TRAIN_PARAMETA --llm_from_mullama 1 --train_gate -1 --bridge_from_mullama $BFM \
      --save_every_epoch 1 --epochs $EP --batch_size $BATCH --accum_iter $ACCUM --lr 1e-4 \
      --query_layer 20 --w_lora 0 --bridge_bias 0 --bridge_norm rms \
      --out "$D/ckpt_sft.pth" > "$D/train.log" 2>&1 || { echo "  [FAIL train $ENC/$BR]"; return 1; }
  echo "  train done → eval (GPU $EVAL_GPU)"
  for ep in $EVAL_EPS; do
    [ -f "$D/ckpt_sft_ep${ep}.pth" ] || continue
    CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -u bench/eval_mcqa.py --model ours \
        --manifest bench/manifest_rul.json --feat_cache bench/feats_rul.pt \
        --ckpt "$D/ckpt_sft_ep${ep}.pth" --tokenizer "$SNAP/LLaMA/tokenizer.model" \
        --llama_ckpt "$SNAP/LLaMA/7B/consolidated.00.pth" --mullama_ckpt "$SNAP/checkpoint.pth" \
        --parameta_ckpt "$PARA" --llm_from_mullama 1 --w_lora 0 --query_layer 20 --device cuda \
        --out "$D/mcqa_ep${ep}.json" > "$D/eval_ep${ep}.log" 2>&1
  done
  local LAST=$((EP-1))
  CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -u bench/analyze_attn_by_task.py --ckpt "$D/ckpt_sft_ep${LAST}.pth" \
      --label ${ENC}_${BR} --manifest bench/manifest_rul.json --feat_cache bench/feats_rul.pt \
      --tokenizer "$SNAP/LLaMA/tokenizer.model" --llama_ckpt "$SNAP/LLaMA/7B/consolidated.00.pth" \
      --mullama_ckpt "$SNAP/checkpoint.pth" --parameta_ckpt "$PARA" --llm_from_mullama 1 --w_lora 0 \
      --out "$D/attn.csv" > "$D/attn.log" 2>&1
  echo "  [DONE $ENC/$BR]"
}

run_one "$PARAMETA_PAL" metasclpal mullama
run_one "$PARAMETA_PAL" metasclpal random
run_one "$PARAMETA_SCL" metascl    mullama
run_one "$PARAMETA_SCL" metascl    random
echo "[ALL DONE]"
