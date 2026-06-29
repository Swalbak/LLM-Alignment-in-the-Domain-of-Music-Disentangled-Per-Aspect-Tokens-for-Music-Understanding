# Stage 2 — ParaMETA-MERT 인코더

[ParaMETA](https://arxiv.org/abs/2601.12289) 의 "공유 META 임베딩 + task별 분리 subspace" 방법을
사전학습 음악 SSL 인코더 **[MERT](https://huggingface.co/m-a-p/MERT-v1-95M)** 위에 올려,
**MTG-Jamendo 3-task 멀티라벨 태깅**(genre / instrument / mood)으로 학습한다.
산출된 인코더 체크포인트(`mu_mert/ckpts/*.pt`)가 Stage 3(MU-LLaMA)에 주입된다.

전체 파이프라인은 상위 [`../README.md`](../README.md) 참고.

## 파이프라인

```
mp3 → (ffmpeg, 24kHz raw waveform) → MERT(330M, frozen)
    → 레이어 가중합(학습) → 시간축 mean-pool → META 임베딩 Z
Z  → task별 선형 사영 f_t → subspace z^(t) → prototype cos → sigmoid (멀티라벨)
손실: L_META + L_SCL (+ L_PAL) (+ L_BCE)
```

## 파일

| 파일 | 역할 |
|---|---|
| `config.yaml` / `mu_mert/config.yaml` | 하이퍼파라미터 (mu_mert 는 MERT-v1-330M) |
| `prepare_data.py` | `labels_3cat.tsv` → `artifacts/{meta.json, manifest.csv}` (artist-stratified split) |
| `extract_features.py` | frozen MERT per-layer 시간평균 특징 캐싱 (5초 crop) |
| `mu_mert/extract_feats_full.py` | full-audio MERT-330M 특징 캐싱 (멀티-GPU 샤딩) |
| `data.py` | mp3 → 24kHz raw waveform (ffmpeg) |
| `ablation_model.py` / `ablation_model_tlw.py` | ParaMETA 헤드(사영/prototype/logit), TLW 변형 |
| `losses.py` | `meta / supcon / prototype_alignment / bce` |
| `run_ablation.py` | case 학습 엔진 (`train_case` 등 — 아래 run_*.py 가 재사용) |
| `evaluate.py` | task별 ROC-AUC / PR-AUC / macro-F1 |

## 학습 (cwd = `parameta_mert/`)

```bash
# 1) 라벨 → meta/manifest + split
python prepare_data.py --tsv ../datasets/labels_3cat.tsv      # → artifacts/

# 2) 메인 인코더 (case2: META+SCL+BCE, full-audio) — Stage 3 optA 가 사용
bash mu_mert/run_rebake.sh                  # → mu_mert/ckpts/case2_full_META_SCL_BCE.pt
```

| 엔트리포인트 | 산출 인코더 |
|---|---|
| `mu_mert/run_rebake.sh` | `case2_full_META_SCL_BCE.pt` (메인) |
| `mu_mert/run_case2.py` | `baseline_BCE`, `case2_META_SCL_BCE`, `case3a/3b` |
| `mu_mert/run_nobce.py` | `case2_noBCE_META_SCL.pt`, `case3_noBCE_META_SCL_PAL.pt` |
| `mu_mert/run_case2_tlw.py` | TLW(task-wise layer weights) 변형 |

## 메모

- **차원축소 없음**: feature shape 에서 hidden=1024 를 그대로 task subspace 차원으로 사용.
- **MERT 가중치**: 최초 1회 HuggingFace 에서 자동 다운로드. 오프라인 서버면 미리 캐시 필요.
- **지표**: threshold-free 인 PR-AUC / ROC-AUC 주지표, macro-F1 은 참고용.
- 특징(`feats_*.npz`)·체크포인트(`ckpts/*.pt`)는 용량 때문에 git 제외(`.gitignore`) — 위 스크립트로 재생성.
