#!/usr/bin/env bash
# .venv_music 에 ParaMETA-MERT 학습 환경 세팅 (idempotent: 여러 번 실행해도 안전).
#   - torch/torchaudio  : 시스템(B200/cu130)과 동일 빌드
#   - transformers/nnAudio : MERT 로드(trust_remote_code)
#   - imageio-ffmpeg    : data.py 가 subprocess 로 호출하는 ffmpeg 바이너리 제공
#                         -> venv/bin/ffmpeg 심링크로 PATH 에 노출
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv_music"
PY="$VENV/bin/python"

echo "[1/3] torch + torchaudio (cu130, B200 호환)"
"$PY" -m pip install --no-input torch==2.9.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu130

echo "[2/3] transformers / nnAudio / ffmpeg / etc"
"$PY" -m pip install --no-input "numpy<2" transformers nnAudio pyyaml \
    huggingface_hub imageio-ffmpeg scikit-learn sentencepiece requests tqdm

echo "[3/3] ffmpeg 심링크 -> $VENV/bin/ffmpeg"
FF="$("$PY" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
ln -sf "$FF" "$VENV/bin/ffmpeg"
PATH="$VENV/bin:$PATH" ffmpeg -version | head -1

echo "[done] 환경 세팅 완료. 다음: python prepare_data.py --tsv ../datasets/labels_3cat.tsv → bash mu_mert/run_rebake.sh"
