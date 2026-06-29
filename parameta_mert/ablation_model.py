"""차원축소 없는 ParaMETA ablation 모델 (cached MERT per-layer 특징 입력).

공통: per-layer 특징 [B,L,H] -> 학습 layer_weights 가중합 -> META 임베딩(H, 정규화).
      (MERT freeze=cached. 가중합 레이어만 학습. 차원 축소 없음 = 전부 H=768.)
task별(task_proj): Linear(H->H, 축소X) -> z^(t)(정규화). baseline은 task_proj=False(raw).

두 가지 분류 경로:
  head  : z -> Linear(H->C_t) logits           (학습된 분류기. PAL 없는 case1/2/baseline)
  proto : prototype(EMA) 와 cosine -> cos/τ      (PAL 있을 때만)
          - τ 고정(case3a): cosine logit 을 BCE 로 학습 -> 임베딩까지 학습됨(원본 ParaMETA식)
          - τ 학습(case3b): class별 학습 temperature τ_k (= class별 threshold). 표현은 PAL/SCL/META
                            로만 학습하고, τ 만 보정(BCE는 임베딩 detach 해서 τ_k 만 업데이트).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AblationModel(nn.Module):
    def __init__(self, n_layers, hidden, tasks, num_tags, *, task_proj, use_pal, use_head,
                 learn_tau=False, tau=0.1, momentum=0.99, dropout=0.2):
        super().__init__()
        self.tasks = tasks
        self.num_tags = num_tags
        self.tau = tau
        self.momentum = momentum
        self.task_proj_on = task_proj
        self.use_pal = use_pal
        self.use_head = use_head
        self.learn_tau = learn_tau

        self.layer_weights = nn.Parameter(torch.ones(n_layers))   # 13 레이어 학습 가중합
        self.drop = nn.Dropout(dropout)
        if task_proj:
            self.proj = nn.ModuleDict({t: nn.Linear(hidden, hidden) for t in tasks})   # 축소 X
        if use_head:
            self.cls = nn.ModuleDict({t: nn.Linear(hidden, num_tags[t]) for t in tasks})
        if use_pal:
            for t in tasks:
                self.register_buffer(f"proto_{t}", F.normalize(torch.randn(num_tags[t], hidden), dim=1))
            if learn_tau:                                          # class별 학습 temperature
                for t in tasks:
                    self.register_parameter(f"logtau_{t}", nn.Parameter(torch.zeros(num_tags[t])))

    def proto(self, t):
        return getattr(self, f"proto_{t}")

    def tau_of(self, t):
        if self.use_pal and self.learn_tau:
            return F.softplus(getattr(self, f"logtau_{t}")) + 1e-3   # [C] 양수 (class별 τ)
        return self.tau                                              # 고정 스칼라

    def embed(self, feats):
        """feats [B,L,H] -> (META 임베딩, {task: z^(t)})."""
        w = F.softmax(self.layer_weights, dim=0).view(1, -1, 1)
        h = self.drop((feats * w).sum(dim=1))                        # [B,H] 가중합 (축소 X)
        if not self.task_proj_on:
            return h, {t: h for t in self.tasks}                     # baseline: raw (정규화 X)
        meta = F.normalize(h, dim=1)                                 # 공유 META (정규화)
        return meta, {t: F.normalize(self.proj[t](meta), dim=1) for t in self.tasks}

    def head_logits(self, z):
        return {t: self.cls[t](z[t]) for t in self.tasks}

    def proto_logits(self, z, detach_emb=False):
        out = {}
        for t in self.tasks:
            e = z[t].detach() if detach_emb else z[t]
            out[t] = (e @ self.proto(t).t()) / self.tau_of(t)        # cos/τ  (τ: 스칼라 or [C])
        return out

    @torch.no_grad()
    def update_prototypes(self, z, targets):
        """멀티라벨 EMA: 태그 k prototype <- m*old + (1-m)*평균(k 가진 샘플 z). PAL 일 때만."""
        if not self.use_pal:
            return
        for t in self.tasks:
            zt, yt = z[t].detach(), targets[t]
            counts = yt.sum(dim=0)
            present = counts > 0
            if not present.any():
                continue
            mean_emb = F.normalize((yt.t() @ zt)[present] / counts[present][:, None], dim=1)
            proto = self.proto(t).clone()
            proto[present] = F.normalize(
                self.momentum * proto[present] + (1 - self.momentum) * mean_emb, dim=1)
            getattr(self, f"proto_{t}").copy_(proto)
