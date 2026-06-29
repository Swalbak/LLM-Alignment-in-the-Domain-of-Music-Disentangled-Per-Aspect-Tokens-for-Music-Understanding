"""질문 task별 adapter attention 분석 — 3개 task 토큰(genre/instrument/mood)에 대한
참조(soft) 분포를 '질문 task' 기준으로 묶어 3×3 정렬 매트릭스를 만든다.

핵심: adapter 의 token-간 softmax(soft)는 gate 와 무관하게 계산되므로(llama.py:133),
gate 동결(optA)에서도 "어떤 task 토큰을 보는지"는 그대로 측정된다.

매트릭스 해석: row=질문 task, col=그 질문이 각 task 토큰을 본 평균 비율(합≈1).
대각선이 크면(genre 질문→genre 토큰↑) task-token alignment 가 잘 된 것.

실행:
  python bench/analyze_attn_by_task.py --ckpt <학습ckpt 또는 none> \
      --manifest bench/manifest_rul.json --feat_cache bench/feats_rul.pt \
      --tokenizer <tok> --llama_ckpt <consolidated> --mullama_ckpt <checkpoint.pth> \
      --parameta_ckpt <case2.pt> --llm_from_mullama 1 --w_lora 0 \
      --out bench/attn_by_task.csv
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

TASKS = ["genre", "instrument", "mood"]          # 3개 task 토큰 순서(=col 순서)


def build(args, tok, device):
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
    if args.ckpt and args.ckpt.lower() != "none":
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd
        m.load_state_dict(sd, strict=False)
        print(f"[analyze] 학습 ckpt 로드: {args.ckpt}")
    else:
        print("[analyze] baseline (미학습): MU-LLaMA init + ParaMETA")
    m.eval()
    m.set_capture_adapter(True)
    return m


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--feat_cache", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--llama_ckpt", required=True)
    ap.add_argument("--mullama_ckpt", required=True)
    ap.add_argument("--parameta_ckpt", required=True)
    ap.add_argument("--llm_from_mullama", type=int, default=1)
    ap.add_argument("--w_lora", type=int, default=0)
    ap.add_argument("--query_layer", type=int, default=20)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--out", default="bench/attn_by_task.csv")
    ap.add_argument("--task_order", default="genre,instrument,mood",
                    help="3토큰 주입 순서. 순열 바꿔 위치 vs content 효과 검증용")
    ap.add_argument("--normalize_prefix", type=int, default=0,
                    help="1=주입 전 3토큰 norm 균등화(norm 편향 제거 실험)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device

    global TASKS
    TASKS = [t.strip() for t in args.task_order.split(",")]
    print(f"[token order] {TASKS}")

    tok = Tokenizer(args.tokenizer)
    items = json.load(open(args.manifest))
    feat_cache = torch.load(args.feat_cache, map_location="cpu")
    model = build(args, tok, device)
    model.normalize_prefix = bool(args.normalize_prefix)
    if model.normalize_prefix:
        print("[normalize_prefix] 3토큰 norm 균등화 ON")

    # task별 누적: sum_dist[task] = (K,) 합, cnt[task] = 샘플수, argmax 카운트
    qtasks = ["genre", "instrument", "mood", "other"]
    sum_dist = {q: torch.zeros(len(TASKS)) for q in qtasks}
    cnt = {q: 0 for q in qtasks}
    argmax_cnt = {q: {t: 0 for t in TASKS} for q in qtasks}
    per_layer = {q: None for q in qtasks}            # (L,K) 누적 (layer별 추세)
    rows = []

    for it in items:
        if it["audio_name"] not in feat_cache:
            continue
        q = it["task"] if it["task"] in qtasks else "other"
        feats = feat_cache[it["audio_name"]].unsqueeze(0).to(device)
        ids = tok.encode(format_prompt(it["question"]), bos=True, eos=False)
        tokens = torch.tensor(ids, device=device).unsqueeze(0)
        _ = model(tokens, tokens.clone(), feats)     # forward → capture
        attn = model.collect_adapter_attn()          # (L, B=1, K)
        if attn is None:
            continue
        la = attn[:, 0, :].cpu()                      # (L, K)
        d = la.mean(dim=0)                            # (K,) layer 평균
        sum_dist[q] += d
        cnt[q] += 1
        argmax_cnt[q][TASKS[int(d.argmax())]] += 1
        per_layer[q] = la.clone() if per_layer[q] is None else per_layer[q] + la
        rows.append([it["id"], q, *[f"{d[i].item():.4f}" for i in range(len(TASKS))],
                     TASKS[int(d.argmax())]])

    # ---- 출력: 3×3(+other) 매트릭스 ----
    print("\n" + "=" * 64)
    lbl = args.label or (os.path.basename(args.ckpt) if args.ckpt else "baseline")
    print(f"질문 task별 adapter attention — [{lbl}]")
    print("토큰 순서(col): genre / instrument / mood   (값=참조비율, 합≈1)")
    print("=" * 64)
    header = f"{'질문task':<12}" + "".join(f"{'→'+t[:5]:>9}" for t in TASKS) + f"{'n':>5}   argmax분포"
    print(header)
    diag_hits = 0
    diag_total = 0
    for q in qtasks:
        if cnt[q] == 0:
            continue
        mean = sum_dist[q] / cnt[q]
        am = argmax_cnt[q]
        line = f"{q:<12}" + "".join(f"{mean[i].item():>9.3f}" for i in range(len(TASKS)))
        line += f"{cnt[q]:>5}   {dict(am)}"
        # 대각 정합(질문task == 토큰task)
        if q in TASKS:
            diag_total += cnt[q]
            diag_hits += am[q]
            mark = "  ✓정합" if int(mean.argmax()) == TASKS.index(q) else "  ✗"
            line += mark
        print(line)
    if diag_total:
        print(f"\n대각 정합(argmax==질문task): {diag_hits}/{diag_total} = {diag_hits/diag_total:.3f} "
              f"(무작위 기대 0.333)")

    # ---- layer별 추세(대각 토큰 참조가 깊은 layer에서 커지나) ----
    print("\n[layer별] 각 질문task의 '정합 토큰' 참조 비율 (상위 20 layer, idx 0=얕음)")
    for q in TASKS:
        if cnt[q] == 0:
            continue
        pl = per_layer[q] / cnt[q]                    # (L,K)
        col = TASKS.index(q)
        vals = pl[:, col]                             # 정합 토큰 참조 (L,)
        sl = ", ".join(f"{vals[j].item():.2f}" for j in range(0, vals.numel(), max(1, vals.numel()//5)))
        print(f"  {q:<11} L[{sl}]")

    # ---- 저장 ----
    import csv
    with open(args.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "q_task", *[f"attn_{t}" for t in TASKS], "argmax_token"])
        wr.writerows(rows)
    print(f"\n[saved] {args.out} ({len(rows)} 샘플)")


if __name__ == "__main__":
    main()
