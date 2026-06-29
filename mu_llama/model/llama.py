"""
LLaMA-2 backbone (LLaMA-Adapter 방식의 변형).

MU-LLaMA 는 사전학습된 LLaMA-2 를 거의 동결시키고,
상위 L 개 layer 의 attention 에 "음악 prefix(adapter prompt)" 를 게이트와 함께
주입하는 방식으로 음악 정보를 언어모델에 흘려보낸다.

이 파일이 담당하는 것:
  - 표준 LLaMA 구성 요소: RMSNorm, RoPE, Attention, FeedForward
  - Attention 에 zero-init 게이트(self.gate)로 제어되는 adapter prompt 주입
  - 파라미터 효율 학습을 위한 선택적 LoRA 분기
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    vocab_size: int = -1          # tokenizer 로드 후 채움
    multiple_of: int = 256
    norm_eps: float = 1e-5
    max_seq_len: int = 512
    # 상위 몇 개 layer 에 음악 prefix 를 넣을지
    adapter_layer: int = 20
    adapter_len: int = 10         # prefix 토큰 길이 (음악 임베딩 길이 25 와 별개)
    w_lora: bool = True
    lora_rank: int = 16


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight


# ---- Rotary Positional Embedding (RoPE) ----
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)  # 복소수 형태


def apply_rotary_emb(xq, xk, freqs_cis):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis[: xq_.shape[1]].unsqueeze(0).unsqueeze(2)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.dim, bias=False)
        self.wk = nn.Linear(args.dim, args.dim, bias=False)
        self.wv = nn.Linear(args.dim, args.dim, bias=False)
        self.wo = nn.Linear(args.dim, args.dim, bias=False)

        # adapter prompt 의 영향력을 조절하는 게이트. 0 으로 초기화 ->
        # 학습 시작 시점에는 사전학습 LLaMA 동작을 그대로 보존한다.
        self.gate = nn.Parameter(torch.zeros(1, self.n_heads, 1, 1))

        # 추론 분석용: adapter(task 토큰) 참조 분포 캡처 플래그/버퍼
        self.capture_adapter = False
        self.adapter_attn = None              # (b, K) head·query 평균 softmax

        # 선택적 LoRA 분기 (q, v 에만). zero-init 으로 시작.
        self.w_lora = args.w_lora
        if self.w_lora:
            r = args.lora_rank
            self.lora_wq_l1 = nn.Linear(args.dim, r, bias=False)
            self.lora_wq_l2 = nn.Linear(r, args.dim, bias=False)
            self.lora_wv_l1 = nn.Linear(args.dim, r, bias=False)
            self.lora_wv_l2 = nn.Linear(r, args.dim, bias=False)
            nn.init.zeros_(self.lora_wq_l2.weight)
            nn.init.zeros_(self.lora_wv_l2.weight)

    def forward(self, x, freqs_cis, mask, adapter: Optional[torch.Tensor] = None):
        bsz, seqlen, _ = x.shape

        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        if self.w_lora:
            xq = xq + self.lora_wq_l2(self.lora_wq_l1(x))
            xv = xv + self.lora_wv_l2(self.lora_wv_l1(x))

        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_heads, self.head_dim)
        xq, xk = apply_rotary_emb(xq, xk, freqs_cis)

        xq = xq.transpose(1, 2)               # (b, h, seq, d)
        keys = xk.transpose(1, 2)
        values = xv.transpose(1, 2)

        # 일반 causal self-attention
        scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        output = torch.matmul(scores, values)

        # ---- 음악 adapter prefix 주입 ----
        if adapter is not None:
            # adapter: (b, adapter_len, dim) -> k, v 로 투영
            adapter_len = adapter.shape[1]
            ak = self.wk(adapter).view(bsz, adapter_len, self.n_heads, self.head_dim)
            av = self.wv(adapter).view(bsz, adapter_len, self.n_heads, self.head_dim)
            ak = ak.transpose(1, 2)
            av = av.transpose(1, 2)

            adapter_scores = torch.matmul(xq, ak.transpose(2, 3)) / math.sqrt(self.head_dim)
            # token(genre/inst/mood) 간 상대 참조 분포 (게이트 무관, softmax over tokens)
            soft = F.softmax(adapter_scores.float(), dim=-1).type_as(xq)   # (b,h,seq,K)
            if self.capture_adapter:
                # head·query 평균 → 샘플별 token 참조 분포 (b, K)
                self.adapter_attn = soft.mean(dim=(1, 2)).detach()
            # 게이트(tanh) 로 가중. 게이트가 0 이면 기여도 0.
            adapter_scores = self.gate.tanh() * soft
            output = output + torch.matmul(adapter_scores, av)

        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(output)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, multiple_of, args: ModelArgs):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

        self.w_lora = args.w_lora
        if self.w_lora:
            r = args.lora_rank
            self.lora_w1_l1 = nn.Linear(dim, r, bias=False)
            self.lora_w1_l2 = nn.Linear(r, hidden_dim, bias=False)
            nn.init.zeros_(self.lora_w1_l2.weight)

    def forward(self, x):
        h = F.silu(self.w1(x))
        if self.w_lora:
            h = h + self.lora_w1_l2(self.lora_w1_l1(x))
        return self.w2(h * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.attention = Attention(args)
        self.feed_forward = FeedForward(args.dim, 4 * args.dim, args.multiple_of, args)
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x, freqs_cis, mask, adapter=None):
        h = x + self.attention(self.attention_norm(x), freqs_cis, mask, adapter)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(i, args) for i in range(args.n_layers)]
        )
        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)
        self.freqs_cis = precompute_freqs_cis(
            args.dim // args.n_heads, args.max_seq_len * 2
        )
