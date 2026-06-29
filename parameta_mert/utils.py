"""공용 유틸: 시드, 설정 로드, Jaccard 가중치."""
import json
import os
import random

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_meta(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def pairwise_jaccard(multihot: torch.Tensor) -> torch.Tensor:
    """multihot [B, C] -> Jaccard 유사도 [B, B].
    한 task 내 태그집합의 |A∩B| / |A∪B|. 두 집합 모두 비면 0.
    """
    inter = multihot @ multihot.t()                    # |A∩B|
    sizes = multihot.sum(dim=1)                         # |A|
    union = sizes[:, None] + sizes[None, :] - inter     # |A∪B|
    jac = inter / union.clamp(min=1e-8)
    return jac


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
