#!/usr/bin/env bash
# no-BCE(META+SCL+PAL) 인코더로 Exp2 bridge 학습 5epoch (단일 GPU) + MCQA 평가(순차).
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERE=$ROOT/mu_llama
PY=$ROOT/.venv_music/bin/python
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export CUDA_VISIBLE_DEVICES=${GPU:-7}
SNAP=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('mu-llama/MU-LLaMA'))" 2>/dev/null)
EP=${EPOCHS:-5}
BRIDGE=${BRIDGE:-mullama}                       # mullama=MU-LLaMA어댑터 init / random=랜덤 init
BFM=$([ "$BRIDGE" = "random" ] && echo 0 || echo 1)
PARAMETA=$ROOT/parameta_mert/mu_mert/ckpts/case3_noBCE_META_SCL_PAL.pt
CKPT_DIR=${CKPT_DIR:-$HERE/checkpoints/sft_nobce_metasclpal_${BRIDGE}_${EP}ep}
SFT_JSON=$HF_HOME/MusicQA/FinetuneMusicQA.json
mkdir -p "$CKPT_DIR"
cd "$HERE"

echo "[train] no-BCE(META+SCL+PAL) → bridge, $EP epoch, GPU $CUDA_VISIBLE_DEVICES → $CKPT_DIR"
$PY -u train_sft.py --train_json "$SFT_JSON" --feat_cache feat_sft.pt --parameta_ckpt "$PARAMETA" \
    --tokenizer "$SNAP/LLaMA/tokenizer.model" --llama_ckpt "$SNAP/LLaMA/7B/consolidated.00.pth" \
    --mullama_ckpt "$SNAP/checkpoint.pth" \
    --train_parameta 1 --llm_from_mullama 1 --train_gate -1 --bridge_from_mullama $BFM \
    --save_every_epoch 1 --epochs $EP --batch_size 32 --accum_iter 8 --lr 1e-4 \
    --query_layer 20 --w_lora 0 --bridge_bias 0 --bridge_norm rms \
    --out "$CKPT_DIR/ckpt_sft.pth" > "$CKPT_DIR/train.log" 2>&1
echo "[train done]"

echo "[eval] MCQA ep0~$((EP-1)) (순차)"
for ep in $(seq 0 $((EP-1))); do
  CK="$CKPT_DIR/ckpt_sft_ep${ep}.pth"
  [ -f "$CK" ] || { echo "  skip ep$ep (없음)"; continue; }
  $PY -u bench/eval_mcqa.py --model ours --manifest bench/manifest_rul.json \
      --feat_cache bench/feats_rul.pt --ckpt "$CK" \
      --tokenizer "$SNAP/LLaMA/tokenizer.model" --llama_ckpt "$SNAP/LLaMA/7B/consolidated.00.pth" \
      --mullama_ckpt "$SNAP/checkpoint.pth" --parameta_ckpt "$PARAMETA" \
      --llm_from_mullama 1 --w_lora 0 --query_layer 20 --device cuda \
      --out "$CKPT_DIR/mcqa_ep${ep}.json" > "$CKPT_DIR/eval_ep${ep}.log" 2>&1
  echo "  ep$ep done"
done
echo "[ALL DONE] → $CKPT_DIR/mcqa_ep*.json"
