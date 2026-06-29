"""AblationModel 의 'task별 layer_weights' 변형 (TLW = Task-wise Layer Weights).

기존 AblationModel 은 layer_weights 가 [L] 하나로 모든 task 가 공유 → 공유 META → task별 proj.
본 변형은 layer_weights 를 [T, L] 로 두어 **task 마다 layer 가중합(=meta)을 따로** 학습한다.
  z_t = normalize(proj_t( normalize( Σ_l softmax(layer_weights[t])_l · feat_l ) ))
공유 META loss 용 m 은 task별 meta 의 평균(정규화)으로 정의한다(설계 선택).

기존 코드(ablation_model.py / run_ablation.py / run_case2.py)는 전혀 수정하지 않고,
새 runner 에서 run_ablation.AblationModel 을 본 클래스로 몽키패치해 사용한다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ablation_model import AblationModel


class AblationModelTLW(AblationModel):
    def __init__(self, n_layers, hidden, tasks, num_tags, **kw):
        super().__init__(n_layers, hidden, tasks, num_tags, **kw)
        # 공유 [L] → task별 [T, L] 로 교체 (optimizer 는 모델 생성 후 구성되므로 안전)
        self.layer_weights = nn.Parameter(torch.ones(len(tasks), n_layers))
        self.task_lw = True

    def embed(self, feats):
        """feats [B,L,H] -> (공유 META=task별 meta 평균, {task: z^(t)})."""
        metas, zs = [], {}
        for i, t in enumerate(self.tasks):
            w = F.softmax(self.layer_weights[i], dim=0).view(1, -1, 1)   # task i 전용 가중치
            h = self.drop((feats * w).sum(dim=1))                        # [B,H]
            if not self.task_proj_on:                                    # baseline (proj 없음)
                zs[t] = h
                metas.append(h)
            else:
                meta_t = F.normalize(h, dim=1)
                metas.append(meta_t)
                zs[t] = F.normalize(self.proj[t](meta_t), dim=1)
        m = torch.stack(metas, dim=0).mean(dim=0)                        # task별 meta 평균
        if self.task_proj_on:
            m = F.normalize(m, dim=1)
        return m, zs
