"""case2 등을 'task별 layer_weights(TLW)' 변형으로 학습 — 기존 코드 무수정, 몽키패치 방식.

run_ablation.AblationModel 을 AblationModelTLW 로 바꿔치기한 뒤 run_case2.main() 을 그대로 재사용.
따라서 손실·평가·체크포인트 저장 로직은 원본과 100% 동일하고, 모델만 task별 layer_weights 사용.

실행 (cwd = parameta_mert):
  python mu_mert/run_case2_tlw.py --feat-dir mu_mert_tlw --config mu_mert/config.yaml --epochs 200
  # CASES=case2 python mu_mert/run_case2_tlw.py ...   ← 일부 case 만
"""
import os
import sys

# parent(parameta_mert) 를 path 에 추가 (run_ablation / ablation_model_tlw 용).
# 스크립트 디렉토리(mu_mert)는 파이썬이 자동 추가 → run_case2 import 가능.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_ablation                                  # noqa: E402
from ablation_model_tlw import AblationModelTLW      # noqa: E402

run_ablation.AblationModel = AblationModelTLW        # ← 몽키패치: 이후 train_case 가 TLW 사용

import run_case2                                     # noqa: E402  (patched 이후 import)

if __name__ == "__main__":
    print("[TLW] task별 layer_weights 변형으로 학습 (layer_weights shape [T,L])")
    run_case2.main()
