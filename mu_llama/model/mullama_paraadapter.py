"""ParaMETA z^(t) -> LLaMA prefix 토큰 (MU-LLaMA 어댑터 구조 그대로, 가중치 로드 가능).

MU-LLaMA 어댑터의 conv(25레이어 집계)만 빼고 그 뒤(proj + dense block×3)를
task 마다 한 벌씩 붙인다. ParaMETA z^(t) 가 1024-dim 이라 mu_mert_proj(1024->4096)
입력과 정확히 맞아 MU-LLaMA 학습 가중치를 그대로 로드할 수 있다.

MU-LLaMA 원본 모듈명(체크포인트 키) → 본 모듈 매핑:
  mu_mert_proj            -> proj
  mu_mert_norm_{1,2,3}    -> block{1,2,3}.norm
  mu_mert_f1_{1,2,3}      -> block{1,2,3}.f1
  mu_mert_f2_{1,2,3}      -> block{1,2,3}.f2
  mu_mert_f3_{1,2,3}      -> block{1,2,3}.f3
  prefix_query (20*1,dim) -> prefix_query (20, n_tokens, dim)  [토큰축으로 복제]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .llama import RMSNorm


class MuMertBlock(nn.Module):
    """MU-LLaMA dense 서브블록 (SwiGLU): x + f2( silu(f1(norm(x))) * f3(norm(x)) )."""

    def __init__(self, dim=4096, mult=4, bias=False, norm="rms"):
        super().__init__()
        hidden = dim * mult
        self.norm = RMSNorm(dim) if norm == "rms" else nn.LayerNorm(dim)
        self.f1 = nn.Linear(dim, hidden, bias=bias)
        self.f2 = nn.Linear(hidden, dim, bias=bias)
        self.f3 = nn.Linear(dim, hidden, bias=bias)

    def forward(self, x):
        h = self.norm(x)
        return x + self.f2(F.silu(self.f1(h)) * self.f3(h))


class MuMertTaskAdapter(nn.Module):
    """proj(1024->4096) + dense block×3. MU-LLaMA 어댑터(conv 제외)와 동일 구조."""

    def __init__(self, in_dim=1024, dim=4096, bias=False, norm="rms"):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)              # MU-LLaMA mu_mert_proj: bias=True (기본)
        self.block1 = MuMertBlock(dim, bias=bias, norm=norm)
        self.block2 = MuMertBlock(dim, bias=bias, norm=norm)
        self.block3 = MuMertBlock(dim, bias=bias, norm=norm)

    def forward(self, z):                       # z [B, in_dim]
        x = self.proj(z)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return x                                # [B, dim]


class MultiTaskBridge(nn.Module):
    """task 마다 MuMertTaskAdapter 한 벌 → K 개 prefix 토큰. + 레이어별 prefix_query."""

    def __init__(self, tasks, in_dim=1024, dim=4096, n_adapter_layers=20,
                 bias=False, norm="rms", share_adapter=False):
        super().__init__()
        self.tasks = list(tasks)
        self.n_tokens = len(self.tasks)
        self.n_adapter_layers = n_adapter_layers
        self.share_adapter = share_adapter
        if share_adapter:
            self.adapter = MuMertTaskAdapter(in_dim, dim, bias, norm)
        else:
            self.adapter = nn.ModuleDict(
                {t: MuMertTaskAdapter(in_dim, dim, bias, norm) for t in self.tasks})
        # MU-LLaMA prefix_query (20,1,dim) → 토큰축 복제 (20, K, dim)
        self.prefix_query = nn.Parameter(torch.zeros(n_adapter_layers, self.n_tokens, dim))

    def base_tokens(self, z):
        """z: {task:[B,in_dim]} 또는 [B,K,in_dim] -> [B,K,dim] 기본 토큰."""
        if isinstance(z, dict):
            zs = [z[t] for t in self.tasks]
        else:
            zs = [z[:, i, :] for i in range(self.n_tokens)]
        toks = []
        for i, t in enumerate(self.tasks):
            adp = self.adapter if self.share_adapter else self.adapter[t]
            toks.append(adp(zs[i]))
        return torch.stack(toks, dim=1)         # [B, K, dim]

    def layer_prompt(self, base, layer_idx):
        return base + self.prefix_query[layer_idx].unsqueeze(0)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def load_mullama_weights(self, ckpt_path, verbose=True):
        """MU-LLaMA 체크포인트에서 어댑터(proj+dense) + prefix_query 가중치 로드.
        share_adapter=False 면 동일 가중치를 모든 task 어댑터에 복제."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # MU-LLaMA ckpt 는 argparse 포함
        sd = ck.get("model", ck.get("state_dict", ck))
        # MU-LLaMA 모듈명 → 본 어댑터 모듈명 매핑
        name_map = {"mu_mert_proj": "proj"}
        for b in (1, 2, 3):
            name_map[f"mu_mert_norm_{b}"] = f"block{b}.norm"
            name_map[f"mu_mert_f1_{b}"] = f"block{b}.f1"
            name_map[f"mu_mert_f2_{b}"] = f"block{b}.f2"
            name_map[f"mu_mert_f3_{b}"] = f"block{b}.f3"

        def build_adapter_sd():
            out, matched = {}, []
            for src, dst in name_map.items():
                for suf in ("weight", "bias"):
                    k = f"{src}.{suf}"
                    if k in sd:
                        out[f"{dst}.{suf}"] = sd[k]
                        matched.append(k)
            return out, matched

        adp_sd, matched = build_adapter_sd()
        targets = [self.adapter] if self.share_adapter else list(self.adapter.values())
        miss_report = None
        for adp in targets:
            res = adp.load_state_dict(adp_sd, strict=False)
            miss_report = res
        # prefix_query 로드 (있으면): (20*1,dim) → (20,1,dim) → (20,K,dim) 복제
        pq_key = next((k for k in sd if k.endswith("prefix_query.weight") or k == "prefix_query.weight"), None)
        if pq_key is not None:
            pq = sd[pq_key]                                  # [20*1, dim]
            L, D = self.prefix_query.shape[0], self.prefix_query.shape[2]
            pq = pq.reshape(L, -1, D)                        # [20, 1, dim]
            self.prefix_query.copy_(pq.repeat(1, self.n_tokens, 1))
        if verbose:
            print(f"[load_mullama_weights] 어댑터 매칭 키 {len(matched)}개, "
                  f"prefix_query={'O' if pq_key else 'X'}, "
                  f"missing={len(miss_report.missing_keys) if miss_report else '?'} "
                  f"unexpected={len(miss_report.unexpected_keys) if miss_report else '?'}")
            if miss_report and miss_report.missing_keys:
                print("  [주의] 미매칭(missing):", miss_report.missing_keys[:6],
                      "... bias/norm 플래그 확인 필요할 수 있음")
        return matched
