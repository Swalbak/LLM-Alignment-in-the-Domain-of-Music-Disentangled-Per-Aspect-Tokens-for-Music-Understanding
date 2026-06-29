"""ParaMETA(case2) 인코더 — MERT 특징 [25,1024] -> task별 z^(t) [1024].

parameta_mert 의 AblationModel(case2: META+SCL+BCE, 차원축소 없음) 가중치
(layer_weights + task proj)를 가져와 z^(t) 를 재현한다. prototype/head 미사용.

trainable=True (기본): MU-LLaMA 학습 시 ParaMETA 도 함께 학습(unfreeze).
  → layer_weights, proj 에 gradient 가 흐른다. (MERT 는 모델 밖에서 frozen·캐싱)
trainable=False: frozen (검증용 baseline).

AblationModel.embed 과 동일:
  w   = softmax(layer_weights); h = (feats*w).sum(layers)
  meta= normalize(h); z[t]= normalize(proj[t](meta))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ParaMETAEncoder(nn.Module):
    def __init__(self, ckpt_path=None, tasks=("genre", "instrument", "mood"),
                 n_layers=25, hidden=1024, trainable=True):
        super().__init__()
        self.tasks = list(tasks)
        self.hidden = hidden
        state = None
        if ckpt_path is not None:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = ck.get("state", ck)
            n_layers = ck.get("n_layers", n_layers)
            hidden = ck.get("hidden", hidden)
            self.hidden = hidden

        # layer_weights shape 자동 감지:
        #   [L]    → 공유(기존, 모든 task 동일 layer 가중합)
        #   [T, L] → task별(TLW, task 마다 layer 가중합 따로) — run_case2_tlw 로 학습한 ckpt
        self.task_layer_weights = (state is not None and state["layer_weights"].dim() == 2)
        if self.task_layer_weights:
            self.layer_weights = nn.Parameter(torch.ones(len(self.tasks), n_layers))
        else:
            self.layer_weights = nn.Parameter(torch.ones(n_layers))
        self.proj = nn.ModuleDict({t: nn.Linear(hidden, hidden) for t in self.tasks})

        if state is not None:
            with torch.no_grad():
                self.layer_weights.copy_(state["layer_weights"])
                for t in self.tasks:
                    self.proj[t].weight.copy_(state[f"proj.{t}.weight"])
                    self.proj[t].bias.copy_(state[f"proj.{t}.bias"])

        if not trainable:
            for p in self.parameters():
                p.requires_grad = False
            self.eval()

    def forward(self, feats):
        """feats [B,25,1024] -> {task: z [B,1024]}. (MERT 특징은 이미 시간평균된 상태)"""
        if self.task_layer_weights:                       # TLW: task마다 layer 가중합 따로
            out = {}
            for i, t in enumerate(self.tasks):
                w = F.softmax(self.layer_weights[i], dim=0).view(1, -1, 1)
                h = (feats * w).sum(dim=1)                 # [B,1024]
                out[t] = F.normalize(self.proj[t](F.normalize(h, dim=1)), dim=1)
            return out
        w = F.softmax(self.layer_weights, dim=0).view(1, -1, 1)
        h = (feats * w).sum(dim=1)                        # [B,1024]
        meta = F.normalize(h, dim=1)
        return {t: F.normalize(self.proj[t](meta), dim=1) for t in self.tasks}
