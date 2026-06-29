"""RUL-MuChoMusic 5지선다 평가 — logit(우도) 기반, 길이정규화, task별 정확도.

각 문제: 5개 선택지 각각을 '오디오+질문' 조건의 continuation 으로 보고
토큰당 평균 log-likelihood(=-cross_entropy) 계산 → 최댓값 선택 (cloze 방식).
길이정규화로 선택지 길이 편향 제거.

모델:
  --model ours      : ParaMETA-MU-LLaMA (학습 ckpt)
  --model mullama   : 원본 MU-LLaMA (단일 토큰, checkpoint.pth)  ← baseline

task별(genre/instrument/mood/other) 및 전체 정확도 출력. 무작위 기대치 = 1/5 = 0.2.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.musicqa import format_prompt          # noqa: E402
from model.llama import ModelArgs               # noqa: E402
from model.mullama_model import MuLLaMAParaMETA  # noqa: E402
from model.tokenizer import Tokenizer           # noqa: E402

TASKS = ["genre", "instrument", "mood"]


def build_ours(args, tok, device):
    w_lora = bool(args.w_lora) or bool(args.llm_from_mullama)
    la = ModelArgs(dim=4096, n_layers=32, n_heads=32, vocab_size=tok.n_words,
                   max_seq_len=args.max_seq_len, adapter_layer=args.query_layer, w_lora=w_lora)
    m = MuLLaMAParaMETA(la, TASKS, query_layer=args.query_layer,
                        parameta_ckpt=args.parameta_ckpt, train_parameta=True).to(device)
    if args.llm_from_mullama:
        m.load_llama_full(args.mullama_ckpt)
    else:
        m.load_llama_backbone(args.llama_ckpt)
    m.load_mullama_adapter(args.mullama_ckpt)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


@torch.inference_mode()
def choice_loss_ours(model, tok, feats, prompt_ids, choice_ids, device):
    """prompt+choice 토큰에서 choice 부분 토큰당 평균 NLL (낮을수록 우도 높음)."""
    ids = prompt_ids + choice_ids
    tokens = torch.tensor(ids, device=device).unsqueeze(0)
    labels = torch.full_like(tokens, -1)
    labels[0, len(prompt_ids):] = tokens[0, len(prompt_ids):]   # choice 부분만 채점
    return model(tokens, labels, feats).item()                   # cross_entropy(평균) = -avg logL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ours", "mullama"], default="ours")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--feat_cache", required=True)
    ap.add_argument("--ckpt", default="", help="ours: 학습 ckpt")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--llama_ckpt", required=True)
    ap.add_argument("--mullama_ckpt", required=True)
    ap.add_argument("--parameta_ckpt", required=True)
    ap.add_argument("--llm_from_mullama", type=int, default=0)
    ap.add_argument("--w_lora", type=int, default=0)
    ap.add_argument("--query_layer", type=int, default=20)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--out", default="mcqa_results.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device

    tok = Tokenizer(args.tokenizer)
    items = json.load(open(args.manifest))
    feat_cache = torch.load(args.feat_cache, map_location="cpu")

    if args.model == "ours":
        model = build_ours(args, tok, device)
        scorer = "ours"
    else:
        from bench.mullama_original import build_mullama_original   # noqa: E402
        model = build_mullama_original(args, tok, device)
        scorer = "mullama"

    correct = {t: 0 for t in TASKS + ["other", "all"]}
    total = {t: 0 for t in TASKS + ["other", "all"]}
    preds = []
    for it in items:
        if it["audio_name"] not in feat_cache:
            continue
        feats = feat_cache[it["audio_name"]].unsqueeze(0).to(device)
        p_ids = tok.encode(format_prompt(it["question"]), bos=True, eos=False)
        losses = []
        for ch in it["choices"]:
            c_ids = tok.encode(ch, bos=False, eos=False)
            if scorer == "ours":
                losses.append(choice_loss_ours(model, tok, feats, p_ids, c_ids, device))
            else:
                losses.append(model.choice_loss(tok, feats, p_ids, c_ids))
        pred = int(min(range(len(losses)), key=lambda i: losses[i]))
        ok = (pred == it["correct_idx"])
        t = it["task"]
        for key in ([t, "all"]):
            correct[key] += ok; total[key] += 1
        preds.append({"id": it["id"], "task": t, "pred": pred, "correct": ok})

    print("\n" + "=" * 56)
    print(f"RUL-MuChoMusic (logit MCQA, 5지선다) — model={args.model}")
    print("=" * 56)
    print(f"{'task':<12}{'acc':>8}{'n':>6}")
    for t in TASKS + ["other", "all"]:
        if total[t]:
            print(f"{t:<12}{correct[t]/total[t]:>8.3f}{total[t]:>6}")
    print("(무작위 기대 0.200)")
    json.dump({"acc": {t: (correct[t]/total[t] if total[t] else None) for t in correct},
               "n": total, "preds": preds}, open(args.out, "w"), indent=1)
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
