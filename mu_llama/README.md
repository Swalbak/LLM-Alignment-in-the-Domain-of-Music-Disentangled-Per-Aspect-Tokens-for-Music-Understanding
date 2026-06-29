# Stage 3 — ParaMETA-conditioned MU-LLaMA

MERT/ParaMETA 의 task별 음악 임베딩(genre/instrument/mood)을 **MU-LLaMA(LLaMA-2-7B)** 에 주입해
음악 QA 를 수행한다. 전체 파이프라인·결과는 상위 [`../README.md`](../README.md) 참고.

## 구조

```
ParaMETA z (3 task, 각 1024-d)
   │  Bridge — task별: proj(1024→4096) + SwiGLU dense ×3 + prefix_query[20,3,4096]
   ▼
3개 음악 prefix 토큰 ─► 상위 20/32 LLaMA layer 의 gated cross-attention 에 주입
                         output += tanh(gate)·softmax(q·k_music)·v_music
```

학습 대상은 **ParaMETA + Bridge**. MERT / LLaMA backbone / LoRA / gate 는 동결.
손실은 답변 토큰에 대한 cross-entropy (질문 토큰은 `-1` 마스킹).

## 파일

| 파일 | 역할 |
|---|---|
| `model/parameta_encoder.py` | ParaMETA 인코더(체크포인트 로드) → task별 z |
| `model/mullama_paraadapter.py` | task별 Bridge (proj + dense + prefix) |
| `model/mullama_model.py` | 전체 모델 (인코더 + bridge + LLaMA 주입) |
| `model/llama.py` | LLaMA-2 backbone + adapter 게이팅 + LoRA |
| `model/tokenizer.py` | LLaMA SentencePiece 토크나이저 |
| `data/musicqa.py` | MusicQA 데이터셋 (프롬프트/마스킹) |
| `extract_feats.py` | 오디오 → MERT [25,1024] 특징 캐싱 (frozen, 멀티-GPU 샤딩) |
| `train_sft.py` | 학습 루프 (DDP) |
| `eval_probe.py` | 학습된 표현 probing 평가 (MTG-Jamendo) |
| `bench/eval_mcqa.py` | RUL-MuChoMusic 5지선다 MCQA 평가 |
| `bench/analyze_attn_by_task.py` | task별 cross-attention 분포 분석 |
| `bench/prep_muchomusic.py` | 평가 manifest(`manifest_rul.json`) 생성 |
| `bench/extract_feats_manifest.py` | 평가셋 MERT 특징 캐싱 |

## 실행

```bash
# 메인 실험(optA): MU-LLaMA LLM 로드·동결, ParaMETA+bridge 학습 + 평가
GPUS=4,5,6 LLM_FROM_MULLAMA=1 bash run_sft.sh
```

주요 env: `STAGE`(sft|align|align_sft), `LLM_FROM_MULLAMA`(1=MU-LLaMA LLM 로드), `TRAIN_GATE`(0=동결),
`BRIDGE_INIT`(mullama|random), `W_LORA`.

| run 스크립트 | 설명 |
|---|---|
| `run_sft.sh` | 다운로드 → MERT 특징 캐싱 → 학습 → probing 평가 (메인) |
| `run_exp2_nobce_5ep.sh` / `run_exp2_nobce_all.sh` | no-BCE 인코더 기반 bridge 학습(±random init) + MCQA |
| `run_tlw_pipeline.sh` | TLW 인코더 학습→bridge→MCQA 일괄 |
| `bench/run_eval_epochs.sh` | epoch별 MCQA 일괄 평가 |

> 인코더 체크포인트(`../parameta_mert/mu_mert/ckpts/*.pt`)는 **Stage 2** 에서 먼저 생성해야 한다.
> LLaMA-2-7B / MU-LLaMA 가중치, MusicQA 데이터셋은 HuggingFace 에서 자동 다운로드된다.
