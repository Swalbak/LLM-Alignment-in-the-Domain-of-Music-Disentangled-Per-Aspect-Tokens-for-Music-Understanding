#!/usr/bin/env bash
# ============================================================================
# TLW (Task-wise Layer Weights) 파이프라인 — task별 layer_weights 변형으로
# Exp1(ParaMETA) → best ckpt 선택 → Exp2(MU-LLaMA bridge) → MCQA 평가.
#
# 기존 실험/체크포인트를 건드리지 않는다:
#   - Exp1 출력: parameta_mert/mu_mert_tlw/  (기존 mu_mert/ 와 분리, feats 는 symlink)
#   - Exp2 출력: mu_llama/checkpoints/sft_optA_llmMu_gateFrozen_tlw/  (기존 optA 와 분리)
#   - 코드: ablation_model.py/run_case2.py 무수정(몽키패치), parameta_encoder.py 는 하위호환 추가
#
# 사용법 (STAGE 로 단계 선택; cwd 무관):
#   STAGE=exp1  bash run_tlw_pipeline.sh        # ① ParaMETA(TLW) 학습
#   STAGE=exp2  bash run_tlw_pipeline.sh        # ② best ckpt 로 MU-LLaMA bridge 학습
#   STAGE=eval  bash run_tlw_pipeline.sh        # ③ MCQA 평가
#   STAGE=all   bash run_tlw_pipeline.sh        # ①→②→③ 전부 (매우 오래 걸림)
#
# 주요 env:
#   EXP1_GPU=7            Exp1 학습 GPU (1장)
#   EXP1_EPOCHS=200       Exp1 epoch
#   CASES=case2           Exp1 에서 돌릴 case (콤마구분; baseline 은 proj 없어 Exp2 불가)
#   GPUS=4,5,6,7          Exp2(DDP) GPU
#   EVAL_GPUS="4 5 6 7"   평가 GPU
#   EVAL_EPS="1 5 10"     평가할 epoch
# ============================================================================
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PM=$ROOT/parameta_mert
HERE=$ROOT/mu_llama
PY=$ROOT/.venv_music/bin/python
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

STAGE=${STAGE:-all}
EXP1_GPU=${EXP1_GPU:-7}
EXP1_EPOCHS=${EXP1_EPOCHS:-200}
export CASES=${CASES:-case2}                 # run_case2_tlw 가 읽는 env (case2 만 = 빠르고 proj 보장)
TLW_FEATDIR=$PM/mu_mert_tlw
TLW_CKPT_DIR=$HERE/checkpoints/sft_optA_llmMu_gateFrozen_tlw
GPUS=${GPUS:-4,5,6,7}
EVAL_GPUS=${EVAL_GPUS:-4 5 6 7}
EVAL_EPS=${EVAL_EPS:-1 5 10}

# best ckpt 경로 계산 (results.csv 에서 non-baseline 최고 mean ROC)
best_ckpt () {
  $PY - "$TLW_FEATDIR" <<'PYEOF'
import csv, os, sys
d = sys.argv[1]
best = None
path = os.path.join(d, "results.csv")
for r in csv.DictReader(open(path)):
    if r["task"] != "mean" or r["case"].startswith("baseline"):
        continue
    roc = float(r["roc_auc"])
    if best is None or roc > best[1]:
        best = (r["case"], roc)
fn = best[0].replace("+","_").replace("(","_").replace(")","").replace(" ","_")
print(os.path.join(d, "ckpts", fn + ".pt"))
PYEOF
}

# ---------------- ① Exp1: ParaMETA(TLW) 학습 ----------------
if [ "$STAGE" = "exp1" ] || [ "$STAGE" = "all" ]; then
  echo "===== [STAGE exp1] ParaMETA TLW 학습 (CASES=$CASES, GPU $EXP1_GPU, $EXP1_EPOCHS ep) ====="
  mkdir -p "$TLW_FEATDIR"
  for f in feats_train.npz feats_val.npz feats_test.npz; do
    ln -sf "$PM/mu_mert/$f" "$TLW_FEATDIR/$f"          # feats 는 기존 것 symlink (복사 X)
  done
  ( cd "$PM" && CUDA_VISIBLE_DEVICES=$EXP1_GPU $PY mu_mert/run_case2_tlw.py \
        --feat-dir mu_mert_tlw --config mu_mert/config.yaml --epochs "$EXP1_EPOCHS" )
  echo "[exp1 done] ckpts → $TLW_FEATDIR/ckpts/ | results → $TLW_FEATDIR/results.csv"
  echo "[best ckpt] $(best_ckpt)"
fi

# ---------------- ② Exp2: MU-LLaMA bridge 학습 ----------------
if [ "$STAGE" = "exp2" ] || [ "$STAGE" = "all" ]; then
  CKPT=$(best_ckpt)
  echo "===== [STAGE exp2] MU-LLaMA bridge 학습 | PARAMETA_CKPT=$CKPT ====="
  [ -f "$CKPT" ] || { echo "ERROR: best ckpt 없음 ($CKPT). exp1 먼저 실행."; exit 1; }
  GPUS=$GPUS LLM_FROM_MULLAMA=1 RUN_EVAL=0 \
    PARAMETA_CKPT="$CKPT" CKPT_DIR="$TLW_CKPT_DIR" \
    bash "$HERE/run_sft.sh"
  echo "[exp2 done] → $TLW_CKPT_DIR"
fi

# ---------------- ③ MCQA 평가 ----------------
if [ "$STAGE" = "eval" ] || [ "$STAGE" = "all" ]; then
  CKPT=$(best_ckpt)
  echo "===== [STAGE eval] MCQA (epochs: $EVAL_EPS) | PARAMETA_CKPT=$CKPT ====="
  # 평가도 동일한 TLW 인코더로 빌드해야 [3,25] 학습본을 로드할 수 있음
  PARAMETA_CKPT="$CKPT" bash "$HERE/bench/run_eval_epochs.sh" "$TLW_CKPT_DIR" "$EVAL_EPS" "$EVAL_GPUS" 1 0
  echo "[eval done] → $TLW_CKPT_DIR/mcqa_ep*.json"
fi

echo "[pipeline] STAGE=$STAGE 완료."
