"""ParaMETA 손실 (멀티라벨판).

L = w_meta * L_META + Σ_t [ w_scl * L_SCL^t + w_pal * L_PAL^t + w_bce * L_BCE^t ]

- L_META  : 공유 META 공간. 라벨 겹침(여러 task Jaccard 평균)이 큰 쌍을 가깝게.
            ParaMETA의 w_{i,j}=(1/T)Σ_t 1[y_i=y_j] 를 멀티라벨 Jaccard 로 일반화.
- L_SCL^t : task subspace 의 supervised contrastive. 멀티라벨이라 positive 를
            "그 task 에서 태그가 겹치는 샘플"로 보고 Jaccard 로 가중.
- L_PAL^t : 샘플을 자신의 양성 태그 prototype 들로 끌어당김 (멀티라벨 평균).
- L_BCE^t : prototype-cosine logit 에 대한 멀티라벨 BCE (single-label argmax 대체).
"""
import torch
import torch.nn.functional as F

from utils import pairwise_jaccard


def _weighted_contrastive(emb, weight, tau):
    """가중 contrastive 공통 루틴.
    emb [B,K] (정규화), weight [B,B] (positive 가중, 대각 0).
    logp_ij = sim_ij - logsumexp_{k≠i} sim_ik 를 수치안정/대각안전하게 계산.
    """
    emb = emb.float()                                   # AMP fp16 에서 contrastive 는 fp32 로
    B = emb.size(0)
    device = emb.device
    eye = torch.eye(B, dtype=torch.bool, device=device)

    row = weight.sum(dim=1)
    valid = row > 0
    if not valid.any():
        return emb.new_zeros(())
    w_hat = weight / row.clamp(min=1e-8)[:, None]        # 행 정규화 (invalid 행은 0)

    sim = (emb @ emb.t()) / tau
    sim = sim.masked_fill(eye, float("-inf"))            # 분모에서 자기 자신 제외
    logp = F.log_softmax(sim, dim=1)
    logp = logp.masked_fill(eye, 0.0)                    # 대각 -inf 제거 (w_hat 대각=0 → 무해)
    loss = -(w_hat * logp).sum(dim=1)                    # [B]
    return loss[valid].mean()


def meta_loss(Z, targets, tau):
    """공유 META 공간: 여러 task Jaccard 평균을 positive 가중으로."""
    if Z.size(0) < 2:
        return Z.new_zeros(())
    device = Z.device
    eye = torch.eye(Z.size(0), dtype=torch.bool, device=device)
    w = torch.stack([pairwise_jaccard(targets[t].float().to(device)) for t in targets]).mean(0)
    return _weighted_contrastive(Z, w.masked_fill(eye, 0.0), tau)


def supcon_loss(z, target_t, tau):
    """task subspace: 그 task 내 태그 Jaccard 를 positive 가중으로 (멀티라벨 SupCon)."""
    if z.size(0) < 2:
        return z.new_zeros(())
    device = z.device
    eye = torch.eye(z.size(0), dtype=torch.bool, device=device)
    w = pairwise_jaccard(target_t.float().to(device)).masked_fill(eye, 0.0)
    return _weighted_contrastive(z, w, tau)


def prototype_alignment_loss(z, target_t, proto_t):
    """샘플을 자신의 양성 태그 prototype 들로 끌어당김 (멀티라벨 평균).
    L = mean_i [ 1 - mean_{k∈pos(i)} cos(z_i, p_k) ]. z, proto 정규화됨.
    """
    sim = z @ proto_t.t()                       # [B,C] = cos
    pos = target_t.to(z.device)
    n = pos.sum(dim=1)
    valid = n > 0
    if not valid.any():
        return z.new_zeros(())
    mean_cos = (sim * pos).sum(dim=1)[valid] / n[valid]
    return (1.0 - mean_cos).mean()


def total_loss(Z, z, logits, targets, model, w):
    """전체 손실 + 항목별 dict 반환."""
    parts = {"meta": meta_loss(Z, targets, model.tau) * w["w_meta"]}
    scl = pal = bce = 0.0
    for t in model.tasks:
        tgt = targets[t].to(Z.device)
        scl = scl + supcon_loss(z[t], tgt, model.tau)
        pal = pal + prototype_alignment_loss(z[t], tgt, model.proto(t))
        bce = bce + F.binary_cross_entropy_with_logits(logits[t], tgt)
    parts["scl"] = scl * w["w_scl"]
    parts["pal"] = pal * w["w_pal"]
    parts["bce"] = bce * w["w_bce"]
    total = sum(parts.values())
    return total, {k: float(v.detach()) for k, v in parts.items()}
