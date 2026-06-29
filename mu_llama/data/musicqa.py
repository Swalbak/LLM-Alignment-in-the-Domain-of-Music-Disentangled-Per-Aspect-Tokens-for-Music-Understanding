"""MusicQA 데이터셋 (SFT, MTT 파트). 미리 캐싱한 ParaMETA z^(t) 와 함께 반환.

MusicQA json 항목:
  {"audio_name": "xxx.wav", "conversation": [{"value": "질문"}, {"value": "답변"}]}

질문은 instruction 프롬프트로 포맷, 답변만 loss(라벨 -1 마스킹).
오디오는 학습 중 매번 인코딩하지 않고, extract_z.py 가 미리 뽑아둔
z 캐시(dict: audio_name -> [K,1024]) 를 인덱싱해 사용한다(가볍게).
"""

import json
import os

import torch
from torch.utils.data import Dataset

PROMPT = ("Below is an instruction that describes a task. "
          "Write a response that appropriately completes the request.\n\n"
          "### Instruction:\n{q}\n\n### Response:\n")


def format_prompt(q):
    return PROMPT.format(q=q)


class MusicQADataset(Dataset):
    def __init__(self, json_path, feat_cache_path, tokenizer, tasks, max_words=256):
        with open(json_path) as f:
            data = json.load(f)
        self.feats = torch.load(feat_cache_path, map_location="cpu")   # {name: [25,1024]}
        # 특징 캐시에 있는 항목만 사용 (오디오 일부만 받아진 경우 대비)
        self.data = [d for d in data if d["audio_name"] in self.feats]
        self.tok = tokenizer
        self.tasks = list(tasks)
        self.max_words = max_words
        print(f"[MusicQA] {json_path}: 전체 {len(data)} → 특징 보유 {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        conv = item["conversation"]
        q, a = conv[0]["value"], conv[1]["value"]
        prompt = format_prompt(q)
        p_ids = self.tok.encode(prompt, bos=True, eos=False)
        full = self.tok.encode(prompt + a, bos=True, eos=True)

        full = torch.tensor(full, dtype=torch.long)
        labels = full.clone()
        labels[: len(p_ids)] = -1                      # 질문 구간 마스킹
        full, labels = self._pad(full, labels)

        feat = self.feats[item["audio_name"]]          # [25,1024] (MERT 특징)
        return {"tokens": full, "labels": labels, "feat": feat}

    def _pad(self, full, labels):
        n = self.max_words
        if full.shape[0] >= n:
            return full[:n], labels[:n]
        pad = torch.zeros(n - full.shape[0], dtype=torch.long)
        return torch.cat([full, pad]), torch.cat([labels, torch.full_like(pad, -1)])


def collate(batch, tasks):
    tokens = torch.stack([b["tokens"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    feats = torch.stack([b["feat"] for b in batch])    # [B,25,1024]
    return tokens, labels, feats
