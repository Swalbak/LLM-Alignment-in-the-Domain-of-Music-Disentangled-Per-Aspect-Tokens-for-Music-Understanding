"""ParaMETA-conditioned MU-LLaMA — SFT-only 학습.

- frozen: LLaMA-2 7B 백본, ParaMETA(z 는 이미 캐싱됨)
- 학습: task별 MU-LLaMA 어댑터(가중치=MU-LLaMA 로드) + prefix_query + layer gate (+옵션 LoRA)
- attention 주입 토큰: task별 K개 (원본 MU-LLaMA 는 1개)
- 손실: 답변 토큰 cross-entropy (질문 -1 마스킹)

실행: run_sft.sh 참고.
"""
import argparse
import functools
import math
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data.musicqa import MusicQADataset, collate
from model.llama import ModelArgs
from model.mullama_model import MuLLaMAParaMETA
from model.tokenizer import Tokenizer

TASKS = ["genre", "instrument", "mood"]


def setup_ddp():
    """torchrun 으로 실행되면 DDP 초기화. 아니면 단일 GPU.
    반환: (is_ddp, local_rank, rank, world_size)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        lr = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(lr)
        return True, lr, dist.get_rank(), dist.get_world_size()
    return False, 0, 0, 1


def adjust_lr(opt, step, total, base, warmup=0.03):
    wu = int(total * warmup)
    if step < wu:
        lr = base * step / max(1, wu)
    else:
        prog = (step - wu) / max(1, total - wu)
        lr = base * 0.5 * (1 + math.cos(math.pi * prog))
    for g in opt.param_groups:
        g["lr"] = lr
    return lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", required=True)
    ap.add_argument("--feat_cache", required=True, help="MERT 특징 캐시 {name:[25,1024]}")
    ap.add_argument("--parameta_ckpt", required=True, help="ParaMETA(case2) init 가중치")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--llama_ckpt", required=True, help="base LLaMA-2 7B (또는 MU-LLaMA 7B.pth)")
    ap.add_argument("--mullama_ckpt", required=True, help="MU-LLaMA checkpoint.pth (어댑터 가중치)")
    ap.add_argument("--bridge_from_mullama", type=int, default=1,
                    help="1=bridge(어댑터+prefix_query)를 MU-LLaMA 가중치로 init / "
                         "0=랜덤 초기화로 처음부터 학습(토큰 붕괴 회피 실험)")
    ap.add_argument("--train_parameta", type=int, default=1, help="1=ParaMETA unfreeze 학습")
    ap.add_argument("--llm_from_mullama", type=int, default=0,
                    help="1=MU-LLaMA 학습된 LLM(LoRA·gate)을 로드하고 LLM 동결 → ParaMETA+bridge만 학습(옵션 A)")
    ap.add_argument("--load_mullama_gates", action="store_true")
    ap.add_argument("--train_gate", type=int, default=-1,
                    help="음악 게이트 학습: -1=auto(not freeze_llm) / 0=동결(옵션A) / 1=학습(옵션D)")
    ap.add_argument("--share_adapter", action="store_true")
    ap.add_argument("--bridge_bias", type=int, default=0)   # MU-LLaMA 기본: f1/f2/f3 bias 없음
    ap.add_argument("--bridge_norm", default="rms", choices=["rms", "layer"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--accum_iter", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_words", type=int, default=256)
    ap.add_argument("--query_layer", type=int, default=20)
    ap.add_argument("--w_lora", type=int, default=1)
    ap.add_argument("--out", default="mullama_parameta_sft.pth")
    ap.add_argument("--resume", default="", help="이전 단계(예: alignment) 체크포인트 이어학습")
    ap.add_argument("--save_every_epoch", type=int, default=1,
                    help="1=epoch별 보관본(_ep{N}.pth)도 저장 / 0=최신본만")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    is_ddp, local_rank, rank, world = setup_ddp()
    device = f"cuda:{local_rank}" if is_ddp else args.device
    is_main = (rank == 0)

    def log(*a):
        if is_main:
            print(*a, flush=True)

    llm_from_mullama = bool(args.llm_from_mullama)
    # 옵션 A는 LoRA 가중치를 받아야 하므로 LoRA 모듈 필요
    w_lora = bool(args.w_lora) or llm_from_mullama

    tok = Tokenizer(args.tokenizer)
    llama_args = ModelArgs(dim=4096, n_layers=32, n_heads=32, vocab_size=tok.n_words,
                           max_seq_len=args.max_words, adapter_layer=args.query_layer,
                           w_lora=w_lora)
    model = MuLLaMAParaMETA(llama_args, TASKS, query_layer=args.query_layer,
                            bridge_bias=bool(args.bridge_bias), bridge_norm=args.bridge_norm,
                            share_adapter=args.share_adapter,
                            parameta_ckpt=args.parameta_ckpt,
                            train_parameta=bool(args.train_parameta)).to(device)

    # LLM 로드: 옵션 A면 MU-LLaMA 학습된 LLM(LoRA·gate) / 아니면 base 백본
    if llm_from_mullama:
        model.load_llama_full(args.mullama_ckpt)         # 백본+LoRA+gate (학습됨)
    else:
        model.load_llama_backbone(args.llama_ckpt)       # base LLaMA-2
    if args.bridge_from_mullama:
        model.load_mullama_adapter(args.mullama_ckpt)    # bridge를 mu_mert_* 로 init(기본)
    else:
        log("[bridge] 랜덤 초기화 (MU-LLaMA 어댑터 미로드) → 처음부터 학습")
    if args.load_mullama_gates and not llm_from_mullama:
        model.load_mullama_gates(args.mullama_ckpt)
    if args.resume:                                  # 이전 단계(alignment) 가중치 이어받기
        sd = torch.load(args.resume, map_location="cpu", weights_only=False)
        res = model.load_state_dict(sd, strict=False)
        log(f"[resume] {args.resume}: 로드 (missing {len(res.missing_keys)} "
            f"unexpected {len(res.unexpected_keys)})")
    train_gate = None if args.train_gate < 0 else bool(args.train_gate)
    model.set_trainable_sft(w_lora=bool(args.w_lora), freeze_llm=llm_from_mullama,
                            train_gate=train_gate)

    gate_on = train_gate if train_gate is not None else (not llm_from_mullama)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    if llm_from_mullama:
        mode = ("옵션A: MU-LLaMA LLM 동결, ParaMETA+bridge만" if not gate_on
                else "옵션D: MU-LLaMA LLM 보존" + ("+gate+LoRA미세조정(D2)" if args.w_lora
                                                  else "+gate학습(D1)"))
    else:
        mode = "MERT·LLaMA 동결, ParaMETA+bridge" + ("+gate" if gate_on else "") \
            + ("+LoRA" if args.w_lora else "(LoRA 제거)")
    log(f"[trainable] {n_train/1e6:.1f}M | {mode} "
        f"| train_parameta={bool(args.train_parameta)} DDP={is_ddp} world={world}")

    # DDP 래핑 (학습 대상만 grad → unused 없음: gate 는 adapter_layer 에만 켜둠)
    core = model
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    ds = MusicQADataset(args.train_json, args.feat_cache, tok, TASKS, args.max_words)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if is_ddp else None
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=(sampler is None),
                    sampler=sampler, num_workers=4,
                    collate_fn=functools.partial(collate, tasks=TASKS))

    opt = torch.optim.AdamW([p for p in core.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.02)
    scaler = torch.cuda.amp.GradScaler()
    total = args.epochs * len(dl)
    log(f"[학습] {args.epochs} epoch × {len(dl)} step/epoch = 총 {total} step "
        f"(batch {args.batch_size} × {world} GPU)")
    step = 0
    import time
    t0 = time.time()
    model.train()
    for ep in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        for it, (tokens, labels, feats) in enumerate(dl):
            tokens, labels, feats = tokens.to(device), labels.to(device), feats.to(device)
            adjust_lr(opt, step, total, args.lr)
            with torch.cuda.amp.autocast():
                loss = model(tokens, labels, feats)
            scaler.scale(loss / args.accum_iter).backward()
            if (it + 1) % args.accum_iter == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
            if step % 20 == 0:
                gate = core.llama.layers[-1].attention.gate.tanh().abs().mean().item()
                el = time.time() - t0
                done = step + 1
                sps = done / el                                  # step/sec
                eta = (total - done) / sps if sps > 0 else 0
                log(f"ep{ep} step{done}/{total} ({100*done/total:.1f}%) "
                    f"loss {loss.item():.4f} | gate~{gate:.4f} | "
                    f"{sps:.2f} it/s | 경과 {el/60:.1f}분 | ETA {eta/60:.1f}분")
            step += 1
        # rank0 만 저장 (학습 대상: parameta+bridge+gate+lora)
        if is_main:
            ckpt = {n: p.detach().cpu() for n, p in core.state_dict().items()
                    if any(k in n for k in ["parameta", "bridge", "gate", "lora"])}
            torch.save(ckpt, args.out)                       # 최신본 (덮어쓰기)
            if args.save_every_epoch:                        # epoch별 보관본
                ep_path = args.out.replace(".pth", f"_ep{ep}.pth")
                torch.save(ckpt, ep_path)
                log(f"[saved] {args.out} + {ep_path} (epoch {ep}, 경과 {(time.time()-t0)/60:.1f}분)")
            else:
                log(f"[saved] {args.out} (epoch {ep}, 경과 {(time.time()-t0)/60:.1f}분)")
        if is_ddp:
            dist.barrier()
    log(f"[완료] 총 학습 시간 {(time.time()-t0)/60:.1f}분")
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
