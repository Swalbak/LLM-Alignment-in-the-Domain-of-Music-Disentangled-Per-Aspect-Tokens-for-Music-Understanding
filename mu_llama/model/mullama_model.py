"""ParaMETA-conditioned MU-LLaMA (SFT 실험용).

MU-LLaMA 와 동일하게 진행하되, attention 에 주입되는 음악 prefix 가
원본은 1개(단일 음악 토큰)인 반면 여기선 K개(task별 토큰, 기본 3).

  z^(t)(frozen ParaMETA) ─ MuMertTaskAdapter(가중치=MU-LLaMA) ─► K개 토큰
   ─ 상위 query_layer 개 LLaMA layer 의 gated cross-attention 에 주입 ─► 답변 생성

학습: 브리지(task 어댑터 + prefix_query) + 각 layer gate (+옵션 LoRA) 만.
      LLaMA 본체와 ParaMETA 는 동결. (SFT-only)
"""

import torch
import torch.nn as nn

from .llama import Transformer, ModelArgs
from .mullama_paraadapter import MultiTaskBridge
from .parameta_encoder import ParaMETAEncoder


def _sample_top_p(probs, p):
    s, idx = torch.sort(probs, dim=-1, descending=True)
    cum = torch.cumsum(s, dim=-1)
    s[cum - s > p] = 0.0
    s.div_(s.sum(dim=-1, keepdim=True))
    return torch.gather(idx, -1, torch.multinomial(s, 1))


class MuLLaMAParaMETA(nn.Module):
    def __init__(self, llama_args: ModelArgs, tasks, query_layer=20,
                 bridge_bias=False, bridge_norm="rms", share_adapter=False,
                 parameta_ckpt=None, train_parameta=True):
        super().__init__()
        self.args = llama_args
        self.train_parameta = train_parameta
        self.llama = Transformer(llama_args)
        # ParaMETA 도 모델 안에 (unfreeze 학습 가능). MERT 특징[25,1024] → z^(t)
        self.parameta = ParaMETAEncoder(parameta_ckpt, tasks=tasks, trainable=train_parameta)
        self.bridge = MultiTaskBridge(
            tasks, in_dim=1024, dim=llama_args.dim, n_adapter_layers=query_layer,
            bias=bridge_bias, norm=bridge_norm, share_adapter=share_adapter)
        # 음악 prefix 를 주입할 상위 layer 인덱스 (마지막 query_layer 개)
        self.adapter_layers = list(range(llama_args.n_layers - query_layer, llama_args.n_layers))

    # ------------------------------------------------------------------
    def set_trainable_sft(self, w_lora=True, freeze_llm=False, train_gate=None):
        """학습 대상 설정.

        항상 학습: ParaMETA(train_parameta=True 일 때) + bridge(어댑터+prefix_query).

        freeze_llm : LLaMA 백본을 동결할지. (MU-LLaMA full LLM 로드 시 보통 True)
        train_gate : 음악 주입 게이트(llama.layers[*].attention.gate)를 학습할지.
                     None(기본)이면 `not freeze_llm` 을 따름(하위호환).
        w_lora     : LoRA(+norm/bias)를 학습할지. freeze_llm 과 독립.

        옵션 매핑 (train_sft 플래그 → 동작):
          A  : freeze_llm=True,  train_gate=False, w_lora=False
               → MU-LLaMA LLM 동결, ParaMETA+bridge 만 학습 (gate≈0 고정)
          D1 : freeze_llm=True,  train_gate=True,  w_lora=False
               → MU-LLaMA LLM(LoRA) 보존·동결 + gate 학습 (밸브 열림)
          D2 : freeze_llm=True,  train_gate=True,  w_lora=True
               → 위 + 로드된 MU-LLaMA LoRA 도 미세조정(좋은 init 에서 출발)
          B  : freeze_llm=False, train_gate=True,  w_lora=False  (base LLaMA + gate)
          C  : freeze_llm=False, train_gate=True,  w_lora=True   (base LLaMA + gate+LoRA(0-init))
        """
        if train_gate is None:
            train_gate = not freeze_llm                      # 하위호환 기본값
        for p in self.parameters():
            p.requires_grad = False
        if self.train_parameta:                              # ParaMETA unfreeze
            for p in self.parameta.parameters():
                p.requires_grad = True
        for p in self.bridge.parameters():
            p.requires_grad = True
        # gate 는 음악 prefix 가 주입되는 상위 layer 에만 (그 외 layer gate 는 forward 에서
        # 미사용 → DDP unused-param 방지 + 의미상으로도 동작 안 함).
        # freeze_llm 이어도 train_gate=True 면 gate 만 열어둔다(옵션 D).
        if train_gate:
            for i in self.adapter_layers:
                self.llama.layers[i].attention.gate.requires_grad = True
        # LoRA(+norm/bias): freeze_llm 과 무관하게 w_lora 면 학습.
        # 옵션 D2: MU-LLaMA 에서 로드한 LoRA 를 0-init 이 아닌 좋은 init 에서 미세조정.
        if w_lora:
            for n, p in self.llama.named_parameters():
                if any(k in n for k in ["lora", "norm", "bias"]):
                    p.requires_grad = True

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    # ------------------------------------------------------------------
    def set_capture_adapter(self, on=True):
        """adapter(task 토큰) 참조 분포 캡처 on/off (추론 분석용)."""
        for i in self.adapter_layers:
            self.llama.layers[i].attention.capture_adapter = on

    def collect_adapter_attn(self):
        """직전 forward 의 adapter 참조 분포 수집 → (n_adapter_layer, B, K).
        평균 분포는 .mean(0) 으로 샘플별 task(genre/inst/mood) 참조 비율."""
        out = []
        for i in self.adapter_layers:
            a = self.llama.layers[i].attention.adapter_attn
            if a is not None:
                out.append(a)
        return torch.stack(out, dim=0) if out else None    # (L, B, K)

    # ------------------------------------------------------------------
    def _llama_forward(self, tokens, z):
        _bsz, seqlen = tokens.shape
        h = self.llama.tok_embeddings(tokens)
        freqs_cis = self.llama.freqs_cis.to(h.device)[:seqlen]
        mask = torch.triu(
            torch.full((1, 1, seqlen, seqlen), float("-inf"), device=h.device), 1)

        base = self.bridge.base_tokens(z)              # [B, K, dim]
        if getattr(self, "normalize_prefix", False):
            # 3개 task 토큰의 norm 을 균등화(방향 유지, 크기=토큰평균 norm).
            # → softmax(xq·wk(token)) 에서 'norm 편향' 제거, 방향 효과만 남김 (실험용).
            scale = base.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True)   # [B,1,1]
            base = nn.functional.normalize(base, dim=-1) * scale
        prefix_idx = 0
        for i, layer in enumerate(self.llama.layers):
            if i in self.adapter_layers:
                prompt = self.bridge.layer_prompt(base, prefix_idx)   # [B, K, dim]
                prefix_idx += 1
            else:
                prompt = None
            h = layer(h, freqs_cis, mask, prompt)
        h = self.llama.norm(h)
        return self.llama.output(h)

    def forward(self, tokens, labels, feats):
        """tokens/labels [B,seq] (질문 -1 마스킹), feats [B,25,1024] (MERT 특징)."""
        z = self.parameta(feats)                       # 학습 가능 ParaMETA → z^(t)
        logits = self._llama_forward(tokens, z)
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_labels = labels[:, 1:].reshape(-1)
        return nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-1)

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def generate(self, tokenizer, prompt_tokens, feats, max_gen=256,
                 temperature=0.1, top_p=0.75):
        """feats[1,25,1024] + 프롬프트 토큰 -> 답변 텍스트 (자기회귀, KV캐시 없음)."""
        device = next(self.parameters()).device
        z = self.parameta(feats)
        tokens = torch.tensor(prompt_tokens, device=device).unsqueeze(0)
        for _ in range(max_gen):
            logits = self._llama_forward(tokens, z)[:, -1, :]
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                nxt = _sample_top_p(probs, top_p)
            else:
                nxt = logits.argmax(-1, keepdim=True)
            tokens = torch.cat([tokens, nxt], dim=1)
            if nxt.item() == tokenizer.eos_id:
                break
        return tokenizer.decode(tokens[0, len(prompt_tokens):].tolist())

    # ------------------------------------------------------------------
    def load_llama_backbone(self, path):
        """base LLaMA-2 7B (또는 MU-LLaMA 7B.pth) 백본 로드."""
        sd = torch.load(path, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd.get("state_dict", sd))
        res = self.llama.load_state_dict(sd, strict=False)
        print(f"[load_llama_backbone] missing={len(res.missing_keys)} "
              f"unexpected={len(res.unexpected_keys)}")
        return res

    def load_llama_full(self, ckpt_path):
        """MU-LLaMA 의 '학습된 LLM 전체'(백본 + LoRA + gate)를 checkpoint.pth 의
        llama.* 키에서 로드. base consolidated 대신 이걸 쓰면 LoRA·gate 재사용(옵션 A).
        (gate 가 이미 열려있어 cold-start 없음.)"""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("state_dict", ck))
        lsd = {k[len("llama."):]: v for k, v in sd.items() if k.startswith("llama.")}
        res = self.llama.load_state_dict(lsd, strict=False)
        n_lora = sum(1 for k in lsd if "lora" in k)
        n_gate = sum(1 for k in lsd if k.endswith(".gate"))
        print(f"[load_llama_full] llama.* {len(lsd)}키 (LoRA {n_lora}, gate {n_gate}) "
              f"| missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
        return res

    def load_mullama_adapter(self, ckpt_path):
        """MU-LLaMA 어댑터(proj+dense) + prefix_query 가중치를 task별로 로드."""
        return self.bridge.load_mullama_weights(ckpt_path)

    @torch.no_grad()
    def load_mullama_gates(self, ckpt_path):
        """(선택) MU-LLaMA 의 학습된 layer gate 도 로드."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("state_dict", ck))
        n = 0
        for i, layer in enumerate(self.llama.layers):
            k = next((kk for kk in sd if kk.endswith(f"layers.{i}.attention.gate")), None)
            if k is not None and sd[k].shape == layer.attention.gate.shape:
                layer.attention.gate.copy_(sd[k]); n += 1
        print(f"[load_mullama_gates] gate 로드 {n}개 layer")
