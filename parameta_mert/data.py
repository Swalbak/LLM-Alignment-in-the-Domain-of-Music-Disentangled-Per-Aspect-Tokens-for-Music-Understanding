"""MTG-Jamendo 3cat Dataset (MERT 백본판): mp3 -> 입력 텐서 + task별 멀티핫.

- ffmpeg subprocess 로 mp3 디코딩 (새 패키지 설치 불필요, torchaudio TorchCodec 의존 회피)
- backbone="mert" : 24kHz mono **raw waveform** [n_samples] 반환 (MERT 입력)
  backbone="cnn"  : 원본처럼 log-mel [1, n_mels, T] 반환 (백본 비교 실험용)
- 학습: 랜덤 윈도우 크롭 / 평가: 중앙 윈도우
- require_audio=True 면 실제로 받아진 mp3 만 사용 -> 부분 다운로드 중에도 즉시 동작
"""
import csv
import os
import subprocess

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset


def decode_window(path, sr, start, dur):
    """ffmpeg 로 [start, start+dur) 구간을 mono float32 @ sr 로 디코딩."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


class JamendoMultiTask(Dataset):
    def __init__(self, manifest, meta, audio_root, split, cfg, train=True):
        self.audio_root = audio_root
        self.split = split
        self.train = train
        self.sr = cfg["audio"]["sample_rate"]
        self.crop = cfg["audio"]["crop_seconds"]
        self.n_samples = int(self.sr * self.crop)
        self.tasks = meta["tasks"]
        self.num_tags = meta["num_tags"]
        self.require_audio = cfg["data"]["require_audio"]
        self.backbone = cfg["model"].get("backbone", "mert")

        if self.backbone == "cnn":                              # log-mel 입력
            self.mel = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sr, n_fft=cfg["audio"]["n_fft"],
                hop_length=cfg["audio"]["hop_length"], n_mels=cfg["audio"]["n_mels"])
            self.log_eps = cfg["audio"]["log_eps"]

        self.rows = []
        skipped = 0
        with open(manifest) as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    continue
                ap = os.path.join(audio_root, row["path"])
                if self.require_audio and not os.path.exists(ap):
                    skipped += 1
                    continue
                self.rows.append(row)
        print(f"[{split}] 사용 가능 트랙: {len(self.rows)}개"
              + (f" (아직 미다운로드 {skipped}개 제외)" if skipped else ""))

    def __len__(self):
        return len(self.rows)

    def _multihot(self, idx_str, n):
        v = torch.zeros(n)
        if idx_str:
            v[[int(i) for i in idx_str.split(";")]] = 1.0
        return v

    def __getitem__(self, i):
        row = self.rows[i]
        path = os.path.join(self.audio_root, row["path"])
        dur = float(row["duration"])
        max_start = max(0.0, dur - self.crop)
        if self.train:
            start = float(np.random.uniform(0, max_start)) if max_start > 0 else 0.0
        else:
            start = max_start / 2.0  # 중앙

        wav = decode_window(path, self.sr, start, self.crop)
        x = torch.zeros(self.n_samples)
        n = min(len(wav), self.n_samples)
        if n > 0:
            x[:n] = torch.from_numpy(wav[:n])

        targets = {
            "genre": self._multihot(row["genre_idx"], self.num_tags["genre"]),
            "instrument": self._multihot(row["instrument_idx"], self.num_tags["instrument"]),
            "mood": self._multihot(row["mood_idx"], self.num_tags["mood"]),
        }

        if self.backbone == "cnn":
            logmel = (self.mel(x[None]) + self.log_eps).log()   # [1, n_mels, T]
            m, s = logmel.mean(), logmel.std().clamp(min=1e-5)
            return (logmel - m) / s, targets                    # per-instance 표준화
        return x, targets                                       # raw waveform [n_samples]
