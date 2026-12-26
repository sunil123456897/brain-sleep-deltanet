"""Sequential Stage-6 real-prose continual LM tournament runner (FineWeb-Edu + LAMBADA)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from arena_s6_lm import (
    S6_EVAL_SPLITS,
    S6_PAD_ID,
    S6_VOCAB_SIZE,
    S6Batch,
    S6Corpus,
    evaluate_s6_split,
    get_s6_eval_splits,
    load_s6_corpus,
    sample_s6_train_batch,
    verify_s6_integrity,
)
from common import BaseLMBrainModel, count_trainable_params, measure_state_bytes
from models import S6_MODEL_KEYS, load_s6_model
from runner import (
    _atomic_write_json,
    _autocast_ctx,
    _cleanup_cuda,
    _lr_scale,
    _peak_vram_mb,
    resolve_device,
    set_seed,
)

S6_SLEEP_SWEEP = (0, 1, 2, 4, 8)
S6_SLEEP_SPLITS = ("ood_fineweb_2048", "ood_fineweb_4096", "needle_unseen_1536", "needle_unseen_2560")


def _s6_eval_batch_for(split_name: str, seq_len: int, uses_full_context: bool) -> int:
    if seq_len >= 2560 or split_name == "ood_fineweb_4096":
        return 1 if uses_full_context else 4
    if seq_len >= 1536 or split_name == "ood_fineweb_2048":
        return 2 if uses_full_context else 8
    return 8 if uses_full_context else 16


@torch.no_grad()
def _measure_lm_mem_kb(
    model: BaseLMBrainModel,
    seq_len: int,
    device: torch.device,
    *,
    sleep_steps: int,
) -> tuple[int, float]:
    model.eval()
    tok = torch.randint(4, S6_VOCAB_SIZE, (1, seq_len), device=device, dtype=torch.int64)
    with _autocast_ctx(device):
        _, _, st, _ = model.forward_lm(tok, sleep_steps=sleep_steps)
    n_bytes = measure_state_bytes(st)
    return n_bytes, n_bytes / 1024.0


@torch.no_grad()
def _eval_counterfactual_ab_s6(
    model: BaseLMBrainModel,
    needle_batch: S6Batch,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    inp = needle_batch.inputs[:16].to(device)
    with _autocast_ctx(device):
        _, _, st0, _ = model.forward_lm(inp, sleep_steps=0)
        _, _, st2, _ = model.forward_lm(inp, sleep_steps=2)
        _, _, st8, _ = model.forward_lm(inp, sleep_steps=8)

    def _norm(t: torch.Tensor) -> float:
        return float(t.float().flatten(1).norm(dim=1).mean().item())

    return {
        "n_episodes": 16,
        "sleep_0": {"m_hip_norm": _norm(st0.m_hip), "m_neo_norm": _norm(st0.m_neo)},
        "sleep_2": {"m_hip_norm": _norm(st2.m_hip), "m_neo_norm": _norm(st2.m_neo)},
        "sleep_8": {"m_hip_norm": _norm(st8.m_hip), "m_neo_norm": _norm(st8.m_neo)},
        "delta_m_neo_n2_vs_n0": _norm(st2.m_neo.float() - st0.m_neo.float()),
        "delta_m_neo_n8_vs_n2": _norm(st8.m_neo.float() - st2.m_neo.float()),
    }


def _atomic_save_ckpt(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _update_scoreboard(
    out_dir: Path,
    model_key: str,
    entry: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    sb_path = out_dir / "stage6_scoreboard.json"
    if sb_path.exists():
        with sb_path.open("r", encoding="utf-8") as f:
            sb = json.load(f)
    else:
        sb = {"arena": "stage6_fineweb_lambada_lm", "models": {}}

    sb["arena"] = "stage6_fineweb_lambada_lm"
    sb["updated_at"] = datetime.now(timezone.utc).isoformat()
    sb["config"] = {
        "max_steps": args.max_steps,
        "budget_sec": args.budget_sec,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "needle_frac": args.needle_frac,
        "n_facts": args.n_facts,
        "n_upd": args.n_upd,
        "train_sleep_steps": args.train_sleep_steps,
        "eval_sleep_steps": args.eval_sleep_steps,
        "vram_cap_mb": args.vram_cap_mb,
        "seed": args.seed,
        "mem_batch_size": 1,
    }
    sb["models"][model_key] = entry
    _atomic_write_json(sb_path, sb)


def run_single_s6_model(
    model_key: str,
    corpus: S6Corpus,
    splits: Dict[str, S6Batch],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    _cleanup_cuda(device)
    set_seed(args.seed)

    model = load_s6_model(model_key, d_model=args.d_model, vocab_size=S6_VOCAB_SIZE, pad_id=S6_PAD_ID).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = count_trainable_params(model)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01
    )
    train_rng = np.random.default_rng(args.seed + 1000)
    ss_train = args.train_sleep_steps if model.supports_sleep_scaling else 0
    ss_eval = args.eval_sleep_steps if model.supports_sleep_scaling else 0

    model.train()
    t_start = time.perf_counter()
    step = 0
    total_tokens = 0
    last_loss = float("nan")
    final_losses: List[float] = []

    while True:
        elapsed = time.perf_counter() - t_start
        if step > 0 and args.budget_sec > 0 and elapsed >= args.budget_sec:
            break
        if args.max_steps > 0 and step >= args.max_steps:
            break

        if args.max_steps > 0:
            progress = max(elapsed / max(args.budget_sec, 1e-6), step / args.max_steps) if args.budget_sec > 0 else (step / args.max_steps)
        else:
            progress = elapsed / max(args.budget_sec, 1e-6)
        cur_lr = args.lr * _lr_scale(progress)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        batch = sample_s6_train_batch(
            corpus,
            args.batch_size,
            seq_len=args.seq_len,
            rng=train_rng,
            needle_frac=args.needle_frac,
            n_facts=args.n_facts,
            n_upd=args.n_upd,
            pool="train",
        )
        inp = batch.inputs.to(device, non_blocking=True)
        tgt = batch.targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device):
            log_probs, aux_loss, _, _ = model.forward_lm(inp, sleep_steps=ss_train)
            ce_loss = F.nll_loss(
                log_probs.float().reshape(-1, S6_VOCAB_SIZE),
                tgt.reshape(-1),
                ignore_index=S6_PAD_ID,
            )
            loss = ce_loss + aux_loss.float()

        if not torch.isfinite(loss):
            raise RuntimeError(f"NaN/Inf training loss for {model_key} at step {step}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        total_tokens += int(inp.numel())
        last_loss = float(ce_loss.item())
        final_losses.append(last_loss)
        if len(final_losses) > 20:
            final_losses.pop(0)
        step += 1

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_elapsed_sec = time.perf_counter() - t_start
    tok_per_sec = total_tokens / max(train_elapsed_sec, 1e-6)
    train_peak_vram_mb = _peak_vram_mb(device)

    out_dir = Path(args.out_dir)
    ckpt_path: str | None = None
    if model_key == "s6_brain_lm":
        cp = out_dir / "s6_brain_lm_ckpt.pt"
        _atomic_save_ckpt(
            cp,
            {
                "model_key": model_key,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": {"d_model": args.d_model, "vocab_size": S6_VOCAB_SIZE, "pad_id": S6_PAD_ID},
                "seed": int(args.seed),
                "steps": int(step),
            },
        )
        ckpt_path = str(cp)

    # Evaluate all 8 Stage-6 splits.
    splits_out: Dict[str, Any] = {}
    for sn in S6_EVAL_SPLITS:
        sp = splits[sn]
        seq_len = int(sp.inputs.shape[1])
        eb = _s6_eval_batch_for(sn, seq_len, bool(model.uses_full_context))
        late_off = 512 if sn in ("ood_fineweb_2048", "ood_fineweb_4096") else 0
        collect_hnet = (model_key == "s6_brain_lm") and (sn in ("val_fineweb_512", "ood_fineweb_2048"))
        splits_out[sn] = evaluate_s6_split(
            model,
            sp,
            device,
            batch_size=eb,
            sleep_steps=ss_eval,
            late_offset=late_off,
            collect_hnet=collect_hnet,
        )

    mem_b_512, mem_kb_512 = _measure_lm_mem_kb(model, 512, device, sleep_steps=ss_eval)
    mem_b_2048, mem_kb_2048 = _measure_lm_mem_kb(model, 2048, device, sleep_steps=ss_eval)
    mem_b_4096, mem_kb_4096 = _measure_lm_mem_kb(model, 4096, device, sleep_steps=ss_eval)

    sleep_scaling: Dict[str, Any] | None = None
    counterfactual_ab: Dict[str, Any] | None = None
    if model_key == "s6_brain_lm":
        sleep_scaling = {}
        for s_steps in S6_SLEEP_SWEEP:
            rec: Dict[str, Any] = {}
            for sn in S6_SLEEP_SPLITS:
                sp = splits[sn]
                seq_len = int(sp.inputs.shape[1])
                eb = _s6_eval_batch_for(sn, seq_len, False)
                late_off = 512 if sn in ("ood_fineweb_2048", "ood_fineweb_4096") else 0
                rec[sn] = evaluate_s6_split(
                    model, sp, device, batch_size=eb, sleep_steps=s_steps, late_offset=late_off
                )
            sleep_scaling[str(s_steps)] = rec
        counterfactual_ab = _eval_counterfactual_ab_s6(model, splits["needle_unseen_512"], device)

    peak_vram_mb = _peak_vram_mb(device)
    if device.type == "cuda" and peak_vram_mb > args.vram_cap_mb:
        raise AssertionError(
            f"{model_key} exceeded VRAM cap: {peak_vram_mb:.1f} MB > {args.vram_cap_mb:.1f} MB"
        )

    entry: Dict[str, Any] = {
        "model": model_key,
        "name": getattr(model, "name", model_key),
        "seed": int(args.seed),
        "uses_full_context": bool(model.uses_full_context),
        "supports_sleep_scaling": bool(model.supports_sleep_scaling),
        "supports_hnet_probe": bool(model.supports_hnet_probe),
        "device": str(device),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "params": n_params,
        "steps": step,
        "total_tokens": total_tokens,
        "elapsed_sec": round(train_elapsed_sec, 3),
        "tok_per_sec": round(tok_per_sec, 1),
        "final_train_loss": float(sum(final_losses) / max(len(final_losses), 1)),
        "last_train_loss": last_loss,
        "train_peak_vram_mb": round(train_peak_vram_mb, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "mem_bytes_512": mem_b_512,
        "mem_bytes_2048": mem_b_2048,
        "mem_bytes_4096": mem_b_4096,
        "mem_kb_512": round(mem_kb_512, 3),
        "mem_kb_2048": round(mem_kb_2048, 3),
        "mem_kb_4096": round(mem_kb_4096, 3),
        "ckpt_path": ckpt_path,
        "splits": splits_out,
        "sleep_scaling": sleep_scaling,
        "counterfactual_ab": counterfactual_ab,
    }

    _atomic_write_json(out_dir / f"s6_{model_key}_seed{args.seed}.json", entry)
    _update_scoreboard(out_dir, model_key, entry, args)

    del model, optimizer
    _cleanup_cuda(device)
    return entry


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-6 Real-Prose Continual LM Runner")
    p.add_argument("--models", nargs="+", default=list(S6_MODEL_KEYS), choices=S6_MODEL_KEYS)
    p.add_argument("--max-steps", type=int, default=1800)
    p.add_argument("--budget-sec", type=float, default=420.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--lr", type=float, default=2.5e-3)
    p.add_argument("--needle-frac", type=float, default=0.50)
    p.add_argument("--n-facts", type=int, default=6)
    p.add_argument("--n-upd", type=int, default=2)
    p.add_argument("--train-sleep-steps", type=int, default=2)
    p.add_argument("--eval-sleep-steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vram-cap-mb", type=float, default=5500.0)
    p.add_argument("--out-dir", type=str, default="results")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def _fp(v: Any) -> str:
    return "  -  " if v is None else f"{100.0 * float(v):5.1f}%"


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(
        f"[runner_s6] device={device} models={args.models} max_steps={args.max_steps} "
        f"budget_sec={args.budget_sec} bsz={args.batch_size} lr={args.lr}"
    )

    t0 = time.perf_counter()
    corpus = load_s6_corpus()
    splits = get_s6_eval_splits(corpus)
    verify_s6_integrity(corpus, splits)
    print(f"[runner_s6] corpus + {len(splits)} verified splits ready in {time.perf_counter() - t0:.1f}s")

    print(
        f"{'model':22s} {'params':>6s} {'steps':>5s} {'tok/s':>7s} {'vram':>6s} {'m5/20/40':>13s} "
        f"{'fw512':>6s} {'fw2k':>6s} {'fw4k':>6s} {'lam':>6s} {'nU512R':>6s} {'nU512U':>6s} {'n2560R':>6s} {'n2560U':>6s}"
    )
    for model_key in args.models:
        e = run_single_s6_model(model_key, corpus, splits, args, device)
        sp = e["splits"]
        print(
            f"{model_key:22s} {e['params']/1e6:5.2f}M {e['steps']:5d} {e['tok_per_sec']:7.0f} "
            f"{e['peak_vram_mb']:5.0f}M {e['mem_kb_512']:3.0f}/{e['mem_kb_2048']:3.0f}/{e['mem_kb_4096']:3.0f} "
            f"{sp['val_fineweb_512']['ppl']:6.1f} {sp['ood_fineweb_2048']['ppl']:6.1f} "
            f"{sp['ood_fineweb_4096']['ppl']:6.1f} {sp['ood_lambada_512']['ppl']:6.1f} "
            f"{_fp(sp['needle_unseen_512']['Ret_EM'])} {_fp(sp['needle_unseen_512']['Upd_EM'])} "
            f"{_fp(sp['needle_unseen_2560']['Ret_EM'])} {_fp(sp['needle_unseen_2560']['Upd_EM'])}"
        )


if __name__ == "__main__":
    main()
