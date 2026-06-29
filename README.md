# ParaMETA-conditioned MU-LLaMA

MERT/ParaMETA 의 **task별(genre · instrument · mood) 음악 임베딩**을 **MU-LLaMA (LLaMA-2-7B)** 에
주입해 음악 질의응답(Music QA) 성능을 끌어올리는 실험.

전체 흐름은 **3단계**다:

```
[Stage 1] 데이터 준비            MTG-Jamendo(3-cat) 오디오  +  MusicQA
   │
[Stage 2] ParaMETA 인코더 학습   MERT-330M 특징 → ParaMETA → task별 z (genre/instrument/mood)
   │                              (parameta_mert/)  → ckpts/*.pt
   ▼
[Stage 3] LLM 학습               z → bridge → 상위 LLaMA layer 에 gated cross-attention 주입
                                 (mu_llama/)  → SFT 학습 + MCQA 평가
```

## 모델 구조 한눈에

```
오디오 ─MERT-v1-330M(frozen)─► [25,1024] 레이어별 시간평균 특징
        │
        ▼ ParaMETA (layer 가중합 + task별 Linear 사영)
   z_genre, z_instrument, z_mood   (각 1024-d, L2 정규화)
        │
        ▼ Bridge (task별: proj 1024→4096 + SwiGLU dense ×3 + prefix_query)
   3개 prefix 토큰  ──► 상위 20/32 LLaMA layer 에 gated cross-attention 주입
                          output += tanh(gate)·softmax(q·k_music)·v_music
        ▼
   텍스트 답변
```

학습 대상은 **ParaMETA + Bridge** 뿐이고 MERT / LLaMA backbone / LoRA / gate 는 동결한다
(parameter-efficient).

---

## 디렉토리 구성

| 경로 | 내용 |
|---|---|
| `download_3cat.py`, `setup_data.sh` | **Stage 1** — MTG-Jamendo 3-cat 오디오 다운로드 |
| `datasets/labels_3cat.tsv` | 다운로드 대상 트랙 라벨 manifest (오디오는 git 제외) |
| `parameta_mert/` | **Stage 2** — ParaMETA-MERT 인코더 학습 |
| `parameta_mert/mu_mert/` | MU-LLaMA 용 인코더 학습 엔트리포인트 (`run_*.py`) |
| `mu_llama/` | **Stage 3** — ParaMETA-conditioned MU-LLaMA 학습/평가 |
| `mu_llama/bench/` | RUL-MuChoMusic MCQA 평가 |

> 데이터셋·feature 캐시·체크포인트는 용량 때문에 git 에 올리지 않는다(`.gitignore`).
> 아래 파이프라인으로 모두 재생성된다.

---

## 환경 설정

GPU + ffmpeg 가 필요하다. 학습은 `.venv_music` 가상환경을 가정한다.

```bash
python3 -m venv .venv_music
bash parameta_mert/setup_env.sh        # torch/torchaudio + transformers + nnAudio + ffmpeg
```

스크립트들은 `ROOT`(repo 루트)를 자기 위치에서 자동으로 잡고, HuggingFace 캐시는
`HF_HOME`(미설정 시 `~/.cache/huggingface`)을 쓴다. 캐시 위치를 바꾸려면 `HF_HOME` 만 export:
```bash
export HF_HOME=/path/to/hf_cache     # MERT / MU-LLaMA / MusicQA 캐시 (선택)
```

HuggingFace 에서 자동으로 받는 가중치/데이터:
`m-a-p/MERT-v1-330M`, `mu-llama/MU-LLaMA`(LLaMA-2-7B + adapter), `mu-llama/MusicQA`(dataset).

---

## Stage 1 — 데이터 준비

```bash
bash setup_data.sh            # MTG-Jamendo 메타 clone + 3-cat mp3 다운로드 → datasets/audio
# 테스트용 일부만:  LIMIT=50 bash setup_data.sh
```

- genre·instrument·mood 세 태그가 모두 달린 트랙(약 10,516곡)만 CDN 에서 개별 mp3 로 받는다.
- MusicQA(LLM 학습/평가용)는 Stage 3 의 `run_sft.sh` 가 HuggingFace 에서 자동 다운로드한다.

---

## Stage 2 — ParaMETA 인코더 학습 (`parameta_mert/`)

cwd 는 `parameta_mert/`. 결과 인코더 체크포인트는 `mu_mert/ckpts/*.pt` 로 저장되고 Stage 3 가 이를 로드한다.

```bash
cd parameta_mert

# 1) 라벨 → meta/manifest + artist-stratified split
python prepare_data.py --tsv ../datasets/labels_3cat.tsv     # → artifacts/{meta.json,manifest.csv}

# 2) MERT-330M 특징 추출 + 메인 인코더(case2: META+SCL+BCE) 학습
bash mu_mert/run_rebake.sh                                   # → mu_mert/ckpts/case2_full_META_SCL_BCE.pt
```

`run_rebake.sh` 는 full-audio MERT 특징을 멀티-GPU 로 캐싱한 뒤 case2 인코더를 학습한다
(이게 Stage 3 메인 실험(optA)이 쓰는 인코더).

**인코더 변형(선택):**
- `python mu_mert/run_nobce.py --feat-dir mu_mert` — BCE 없는 인코더
  (`case2_noBCE_META_SCL.pt`, `case3_noBCE_META_SCL_PAL.pt`; `run_exp2_nobce_*.sh` 가 사용)
- `python mu_mert/run_case2.py --feat-dir mu_mert` — baseline/case2/case3a/case3b 묶음 학습
- TLW(task-wise layer weights) 변형은 Stage 3 의 `run_tlw_pipeline.sh` 가 `run_case2_tlw.py` 로 처리

---

## Stage 3 — LLM 학습 & 평가 (`mu_llama/`)

```bash
cd mu_llama

# 메인 실험(optA): MU-LLaMA LLM 로드·동결, ParaMETA+bridge 만 학습 + MCQA 평가
GPUS=4,5,6 LLM_FROM_MULLAMA=1 bash run_sft.sh
```

`run_sft.sh` 가 ① MusicQA 다운로드 → ② MERT 특징 캐싱 → ③ DDP 학습 → ④ probing 평가까지 수행한다.
주요 env: `STAGE`(sft|align|align_sft), `LLM_FROM_MULLAMA`, `TRAIN_GATE`, `BRIDGE_INIT`(mullama|random).

**평가 (RUL-MuChoMusic, 5지선다 MCQA):**
```bash
python bench/eval_mcqa.py --model ours --manifest bench/manifest_rul.json \
    --feat_cache bench/feats_rul.pt --ckpt checkpoints/<run>/ckpt_sft_ep<N>.pth ...
```
`bench/prep_muchomusic.py`(manifest 생성) + `bench/extract_feats_manifest.py`(평가셋 특징 캐싱)로
평가 데이터를 재생성한다. epoch별 일괄 평가는 `bench/run_eval_epochs.sh`.

**기타 실험 스크립트:**
- `run_exp2_nobce_5ep.sh` / `run_exp2_nobce_all.sh` — no-BCE 인코더 기반 bridge 학습(±random init)
- `run_tlw_pipeline.sh` — TLW 인코더(Stage2)→bridge(Stage3)→MCQA 한 번에

---

## 주요 결과 (요약)

RUL-MuChoMusic 83문항, 5지선다 MCQA (무작위 기대 0.200):

| 모델 | all | genre | instrument | mood | other |
|---|---|---|---|---|---|
| baseline (원본 MU-LLaMA) | 0.193 | 0.150 | 0.300 | 0.125 | 0.118 |
| **optA (ParaMETA-conditioned, best)** | **0.277** | 0.250 | 0.367 | 0.188 | 0.235 |

분석 요약: ParaMETA 단계의 3개 task 벡터는 거의 직교(cosine≈0)지만 bridge 를 지나며 거의 동일한
벡터로 붕괴(cosine≈0.998)해 attention 이 genre 토큰 하나로 쏠린다. bridge 를 랜덤 초기화하면 토큰
붕괴는 회피되나 genre 쏠림은 지속 → 근본 원인은 **학습 데이터의 task 신호 부재**로, task 조건화가 핵심
후속 과제.

---

## 참고

- ParaMETA: https://arxiv.org/abs/2601.12289
- MU-LLaMA: https://github.com/shansongliu/MU-LLaMA  (arXiv:2308.11276)
- MERT: https://huggingface.co/m-a-p/MERT-v1-330M
- MTG-Jamendo: https://github.com/MTG/mtg-jamendo-dataset
