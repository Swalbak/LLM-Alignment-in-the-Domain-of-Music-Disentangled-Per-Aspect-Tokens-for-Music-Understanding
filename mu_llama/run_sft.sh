#!/usr/bin/env bash
# ParaMETA-conditioned MU-LLaMA — 다운로드 → z 추출 → 학습 한 번에.
#
# 실험 세팅:
#   - ParaMETA(case2, frozen, 차원축소X→1024) task별 z^(t) (genre/instrument/mood)
#   - 각 task 에 MU-LLaMA 학습된 proj+dense 가중치 로드 (task 3개 → 3토큰)
#   - 상위 query_layer 개 LLaMA layer 의 gated cross-attention 에 K=3 토큰 주입 (원본은 1개)
#
# STAGE 옵션 (env STAGE 로 지정):
#   sft        (기본) : SFT 만   = FinetuneMusicQA(MTT)              [텍스트 데이터 제외]
#   align_sft         : alignment(PretrainMusicQA) → 이어서 SFT(Finetune)  (2단계)
#   align             : alignment 만
#
# z 추출은 resume 가능 — 이미 뽑힌 곡은 재실행해도 다시 안 뽑음.
set -e

# ===== 경로 / 분산 =====
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_DATASETS_CACHE=$HF_HOME/datasets
# DDP: 사용할 GPU 목록(GPUS)과 개수(NPROC). 기본 4장(4,5,6,7) DDP.
export CUDA_VISIBLE_DEVICES=${GPUS:-4,5,6}
NPROC=${NPROC:-$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | grep -c .)}
STAGE=${STAGE:-sft}                                   # sft | align_sft | align
RUN_EVAL=${RUN_EVAL:-1}                               # 학습 후 probing 벤치마크 평가까지 (0이면 스킵)
W_LORA=${W_LORA:-0}                                   # 1=LoRA 학습 / 0=LoRA 제거
LLM_FROM_MULLAMA=${LLM_FROM_MULLAMA:-0}              # 1=MU-LLaMA 학습 LLM(LoRA·gate) 로드(옵션A/D)
TRAIN_GATE=${TRAIN_GATE:--1}                          # 음악 게이트 학습: -1=auto / 0=동결(A) / 1=학습(D)
BRIDGE_INIT=${BRIDGE_INIT:-mullama}                   # bridge 초기화: mullama=MU-LLaMA어댑터 / random=랜덤(처음부터)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=$ROOT/.venv_music/bin/python
TORCHRUN=$ROOT/.venv_music/bin/torchrun
HERE=$ROOT/mu_llama
cd "$HERE"

# ===== 옵션 → 체크포인트 디렉토리 자동 결정 =====
#   모든 run 은 checkpoints/<STAGE>_<OPT>/ 아래에 저장된다 (옵션별 격리).
#   OPT 규칙:
#     llm_from_mullama=1 : gate 동결→optA / gate 학습→optD1 / +LoRA학습→optD2
#     llm_from_mullama=0 : LoRA 학습→optC / 아니면→optB
if [ "$LLM_FROM_MULLAMA" = "1" ]; then
  if [ "$TRAIN_GATE" = "1" ]; then
    OPT=$([ "$W_LORA" = "1" ] && echo "optD2_llmMu_gate_lora" || echo "optD1_llmMu_gate")
  else
    OPT="optA_llmMu_gateFrozen"
  fi
else
  OPT=$([ "$W_LORA" = "1" ] && echo "optC_baseLlama_gate_lora" || echo "optB_baseLlama_gate")
fi
[ "$BRIDGE_INIT" = "random" ] && OPT="${OPT}_brRand"   # bridge 랜덤초기화면 디렉토리 구분
BRIDGE_FROM_MULLAMA=$([ "$BRIDGE_INIT" = "random" ] && echo 0 || echo 1)
CKPT_DIR=${CKPT_DIR:-$HERE/checkpoints/${STAGE}_${OPT}}
mkdir -p "$CKPT_DIR"
echo "[ckpt-dir] $CKPT_DIR  (OPT=$OPT)"
echo "[설정] STAGE=$STAGE | GPUs=$CUDA_VISIBLE_DEVICES | NPROC(DDP)=$NPROC"

# ParaMETA init: full-audio 재학습본(case2_full) 우선, 없으면 5초 crop case2
PARAMETA_CKPT=${PARAMETA_CKPT:-$ROOT/parameta_mert/mu_mert/ckpts/case2_full_META_SCL_BCE.pt}
[ -f "$PARAMETA_CKPT" ] || PARAMETA_CKPT=$ROOT/parameta_mert/mu_mert/ckpts/case2_META_SCL_BCE.pt
DATA_DIR=$HF_HOME/MusicQA
AUDIO_DIR=${AUDIO_DIR:-$DATA_DIR/audios}
# 모델(LLaMA-2/MU-LLaMA)은 HF 캐시에서 경로 resolve (cache hit → 즉시)
SNAP=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('mu-llama/MU-LLaMA'))" 2>/dev/null)
TOKENIZER=${TOKENIZER:-$SNAP/LLaMA/tokenizer.model}
LLAMA_CKPT=${LLAMA_CKPT:-$SNAP/LLaMA/7B/consolidated.00.pth}
MULLAMA_CKPT=${MULLAMA_CKPT:-$SNAP/checkpoint.pth}

ALIGN_JSON=$DATA_DIR/PretrainMusicQA.json            # alignment (MusicCaps) 42,867 QA
SFT_JSON=$DATA_DIR/FinetuneMusicQA.json              # SFT (MTT) 70,011 QA

# ===== 1) 데이터 다운로드 (HF_HOME 아래) =====
if [ ! -f "$ALIGN_JSON" ] || [ ! -f "$DATA_DIR/audios.zip" ]; then
  echo "[1] MusicQA 다운로드 → $DATA_DIR"
  $PY -c "
import os
from huggingface_hub import snapshot_download
snapshot_download('mu-llama/MusicQA', repo_type='dataset',
                  local_dir=os.environ['HF_HOME']+'/MusicQA')
print('downloaded')"
fi
# 오디오 압축 해제 (한 번만)
if [ ! -d "$AUDIO_DIR" ] && [ -f "$DATA_DIR/audios.zip" ]; then
  echo "[1ب] audios.zip 압축 해제 → $AUDIO_DIR"
  ( cd "$DATA_DIR" && unzip -q audios.zip )
fi

# ===== 2) MERT 특징 캐싱 (전체 오디오, frozen, 멀티GPU 샤딩 + resume) =====
#   ParaMETA 는 모델 안에서 학습되므로 여기선 MERT 특징[25,1024]만 캐싱.
GPU_ARR=(${CUDA_VISIBLE_DEVICES//,/ })          # GPU id 배열
extract_feats () {  # $1=json $2=out
  # 이미 완성된 캐시면 통째로 스킵 (샤딩이 merged 캐시를 못 봐서 재추출하는 문제 방지)
  if [ -f "$2" ] && $PY -c "
import torch,json,os,sys
c=torch.load('$2',map_location='cpu')
need={x['audio_name'] for x in json.load(open('$1'))
      if os.path.exists(os.path.join('$AUDIO_DIR',x['audio_name']))}
sys.exit(0 if need.issubset(set(c)) else 1)
" 2>/dev/null; then
    echo "[2] 특징 캐시 완성됨(스킵): $2"
    return
  fi
  if [ -f "$2" ]; then echo "[2] 특징 캐시 일부 있음(이어받기): $2"; fi
  if [ "$NPROC" -le 1 ]; then
    $PY extract_feats.py --json "$1" --audio_dir "$AUDIO_DIR" \
        --mert_name m-a-p/MERT-v1-330M --out "$2"
  else
    echo "[2] 특징 추출 멀티GPU 샤딩: ${NPROC}개 (GPU ${CUDA_VISIBLE_DEVICES})"
    for i in $(seq 0 $((NPROC-1))); do
      CUDA_VISIBLE_DEVICES=${GPU_ARR[$i]} $PY extract_feats.py --json "$1" --audio_dir "$AUDIO_DIR" \
          --mert_name m-a-p/MERT-v1-330M --out "$2" --shard "$i" --num_shards "$NPROC" &
    done
    wait
    $PY extract_feats.py --out "$2" --num_shards "$NPROC" --merge
  fi
}

# ===== 3) 학습 (MERT·LLM freeze / ParaMETA+어댑터+gate+LoRA 학습. NPROC>1 → DDP) =====
train () {  # $1=json $2=feat_cache $3=epochs $4=out $5=resume(opt)
  local resume_arg=""
  [ -n "$5" ] && resume_arg="--resume $5"
  local common="--train_json $1 --feat_cache $2 --parameta_ckpt $PARAMETA_CKPT \
      --tokenizer $TOKENIZER --llama_ckpt $LLAMA_CKPT --mullama_ckpt $MULLAMA_CKPT \
      --train_parameta 1 --llm_from_mullama $LLM_FROM_MULLAMA --train_gate $TRAIN_GATE \
      --bridge_from_mullama $BRIDGE_FROM_MULLAMA --save_every_epoch 1 \
      --epochs $3 --batch_size 32 --accum_iter 8 --lr 1e-4 \
      --query_layer 20 --w_lora $W_LORA --bridge_bias 0 --bridge_norm rms --out $4 $resume_arg"
  if [ "$NPROC" -gt 1 ]; then
    $TORCHRUN --nproc_per_node="$NPROC" --master_port="${MASTER_PORT:-29577}" \
        train_sft.py $common
  else
    $PY -u train_sft.py $common
  fi
}

Z_ALIGN=$HERE/feat_align.pt
Z_SFT=$HERE/feat_sft.pt

FINAL_CKPT=""
case "$STAGE" in
  sft)
    echo "[STAGE] SFT-only (FinetuneMusicQA / MTT)"
    extract_feats "$SFT_JSON" "$Z_SFT"
    train "$SFT_JSON" "$Z_SFT" 20 "$CKPT_DIR/ckpt_sft.pth"
    FINAL_CKPT="$CKPT_DIR/ckpt_sft.pth"
    ;;
  align)
    echo "[STAGE] alignment-only (PretrainMusicQA / MusicCaps)"
    extract_feats "$ALIGN_JSON" "$Z_ALIGN"
    train "$ALIGN_JSON" "$Z_ALIGN" 150 "$CKPT_DIR/ckpt_align.pth"
    FINAL_CKPT="$CKPT_DIR/ckpt_align.pth"
    ;;
  align_sft)
    echo "[STAGE] alignment → SFT (2단계)"
    extract_feats "$ALIGN_JSON" "$Z_ALIGN"
    extract_feats "$SFT_JSON" "$Z_SFT"
    train "$ALIGN_JSON" "$Z_ALIGN" 150 "$CKPT_DIR/ckpt_align.pth"
    train "$SFT_JSON" "$Z_SFT" 20 "$CKPT_DIR/ckpt_align_sft.pth" "$CKPT_DIR/ckpt_align.pth"
    FINAL_CKPT="$CKPT_DIR/ckpt_align_sft.pth"
    ;;
  *) echo "알 수 없는 STAGE: $STAGE (sft|align|align_sft)"; exit 1 ;;
esac
echo "[done] 학습 완료 → $FINAL_CKPT"

# ===== 4) 학습 후 probing 벤치마크 평가 (학습된 모델 표현, 자체 구현) =====
if [ "$RUN_EVAL" = "1" ]; then
  echo "[4] probing 벤치마크 평가 (MTG-Jamendo, 학습된 모델: $FINAL_CKPT)"
  $PY -u eval_probe.py \
      --ckpt "$FINAL_CKPT" \
      --feat_dir "$ROOT/parameta_mert/mu_mert" \
      --parameta_ckpt "$PARAMETA_CKPT" \
      --query_layer 20 \
      --out "$CKPT_DIR/probe_results_${STAGE}.csv"
fi
