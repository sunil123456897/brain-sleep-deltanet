"""Sequential wall-clock-fair tournament runner for Stage-2A (standard) and Stage-2B (VarGap)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

from arena import EpisodeBatch, TRAIN_SEED, V_ENT, generate_batch
from arena_s2 import (
    S2_STANDARD_EVAL_SPLITS,
    S2_VARGAP_EVAL_SPLITS,
    get_s2_split,
    sample_vargap_train_pool,
)
from common import count_trainable_params
from models import S2_MODEL_KEYS, load_s2_model
from runner import (
    SLEEP_SWEEP,
    _atomic_write_json,
    _autocast_ctx,
    _cleanup_cuda,
    _fmt_pct,
    _lr_scale,
    _peak_vram_mb,
    evaluate_split,
    measure_day_ms,
    measure_mem_kb,
    resolve_device,
    set_seed,
)

STANDARD_SLEEP_SPLITS = ("val_id", "ood_supercap_24", "ood_multi_upd")
VARGAP_SLEEP_SPLITS = ("vargap_val_id", "vargap_ood_horizon")


def _update_s2_scoreboard(
    out_dir: Path,
    arena_mode: str,
    model_key: str,
    entry: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    sb_name = "stage2_scoreboard.json" if arena_mode == "standard" else "stage2b_vargap_scoreboard.json"
    sb_path = out_dir / sb_name
    if sb_path.exists():
        with sb_path.open("r", encoding="utf-8") as f:
            scoreboard = json.load(f)
    else:
        scoreboard = {"arena": arena_mode, "models": {}}

    scoreboard["arena"] = arena_mode
    scoreboard["updated_at"] = datetime.now(timezone.utc).isoformat()
    scoreboard["config"] = {
        "arena": arena_mode,
        "budget_sec": args.budget_sec,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "lr": args.lr,
        "vram_cap_mb": args.vram_cap_mb,
        "seed": args.seed,
        "train_sleep_steps": args.train_sleep_steps,
        "eval_sleep_steps": args.eval_sleep_steps,
        "max_steps": args.max_steps,
        "mem_batch_size": 1,
    }
    scoreboard["models"][model_key] = entry
    _atomic_write_json(sb_path, scoreboard)


def _eval_batch_for(split: EpisodeBatch, eval_batch_size: int) -> int:
    # Cap D>=24 eval chunk size to keep full-context O(D) activations safely under 5500 MB VRAM.
    if split.day_tokens.shape[1] >= 24:
        return min(eval_batch_size, 16)
    return eval_batch_size


def run_single_s2_model(
    model_key: str,
    train_pool: Dict[int, EpisodeBatch],
    fixed_splits: Dict[str, EpisodeBatch],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    _cleanup_cuda(device)
    set_seed(args.seed)

    model = load_s2_model(model_key).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = count_trainable_params(model)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95)
    )
    idx_rng = np.random.default_rng(args.seed + 1000)
    train_ds = (3, 4, 5)

    model.train()
    t_start = time.perf_counter()
    step = 0
    last_loss = float("nan")
    final_losses: list[float] = []

    while True:
        elapsed = time.perf_counter() - t_start
        if step > 0 and elapsed >= args.budget_sec:
            break
        if args.max_steps > 0 and step >= args.max_steps:
            break

        if args.max_steps > 0:
            progress = max(elapsed / max(args.budget_sec, 1e-6), step / args.max_steps)
        else:
            progress = elapsed / max(args.budget_sec, 1e-6)
        cur_lr = args.lr * _lr_scale(progress)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        d = train_ds[int(idx_rng.integers(0, len(train_ds)))]
        pool = train_pool[d]
        idx = torch.from_numpy(idx_rng.integers(0, pool.day_tokens.shape[0], size=args.batch_size))
        day_t = pool.day_tokens[idx].to(device, non_blocking=True)
        q_t = pool.query_tokens[idx].to(device, non_blocking=True)
        tgt_t = pool.targets[idx].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device):
            logits, aux_loss, _ = model.forward_episode(
                day_t, q_t, sleep_steps=args.train_sleep_steps
            )
            ce_loss = F.cross_entropy(logits.float().reshape(-1, V_ENT), tgt_t.reshape(-1))
            loss = ce_loss + aux_loss.float()

        if not torch.isfinite(loss):
            raise RuntimeError(f"NaN/Inf training loss for {model_key} at step {step}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        last_loss = float(ce_loss.item())
        final_losses.append(last_loss)
        if len(final_losses) > 20:
            final_losses.pop(0)
        step += 1

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_elapsed_sec = time.perf_counter() - t_start
    train_peak_vram_mb = _peak_vram_mb(device)

    eval_split_names = S2_STANDARD_EVAL_SPLITS if args.arena == "standard" else S2_VARGAP_EVAL_SPLITS
    splits_out: Dict[str, Any] = {}
    for split_name in eval_split_names:
        sp = fixed_splits[split_name]
        splits_out[split_name] = evaluate_split(
            model,
            sp,
            device,
            batch_size=_eval_batch_for(sp, args.eval_batch_size),
            sleep_steps=args.eval_sleep_steps,
        )

    primary_val_key = "val_id" if args.arena == "standard" else "vargap_val_id"
    horizon_key = "ood_horizon" if args.arena == "standard" else "vargap_ood_horizon"
    hop3_key = "ood_3hop" if args.arena == "standard" else "vargap_ood_3hop"

    probe_days = fixed_splits[primary_val_key].day_tokens[: args.eval_batch_size].to(device)
    day_ms = measure_day_ms(model, probe_days, device, sleep_steps=args.eval_sleep_steps)
    if model.supports_sleep_scaling:
        wake_ms = measure_day_ms(model, probe_days, device, sleep_steps=0)
        sleep_ms = max(0.0, day_ms - wake_ms)
    else:
        wake_ms = day_ms
        sleep_ms = 0.0

    mem_bytes_d4, mem_kb_d4 = measure_mem_kb(
        model, fixed_splits[primary_val_key].day_tokens, device, sleep_steps=args.eval_sleep_steps
    )
    mem_bytes_d12, mem_kb_d12 = measure_mem_kb(
        model, fixed_splits[horizon_key].day_tokens, device, sleep_steps=args.eval_sleep_steps
    )
    mem_bytes_d24: int | None = None
    mem_kb_d24: float | None = None
    if args.arena == "standard":
        mem_bytes_d24, mem_kb_d24 = measure_mem_kb(
            model,
            fixed_splits["ood_supercap_24"].day_tokens,
            device,
            sleep_steps=args.eval_sleep_steps,
        )
        mem_kb_d24 = round(mem_kb_d24, 3)

    sleep_scaling: Dict[str, Any] | None = None
    if model.supports_sleep_scaling:
        sleep_splits = STANDARD_SLEEP_SPLITS if args.arena == "standard" else VARGAP_SLEEP_SPLITS
        sleep_scaling = {}
        for s_steps in SLEEP_SWEEP:
            rec: Dict[str, Any] = {}
            for sn in sleep_splits:
                sp = fixed_splits[sn]
                rec[sn] = evaluate_split(
                    model,
                    sp,
                    device,
                    batch_size=_eval_batch_for(sp, args.eval_batch_size),
                    sleep_steps=s_steps,
                )
            rec["day_ms"] = measure_day_ms(model, probe_days, device, sleep_steps=s_steps, n_repeats=3)
            sleep_scaling[str(s_steps)] = rec

    peak_vram_mb = _peak_vram_mb(device)
    if device.type == "cuda" and peak_vram_mb > args.vram_cap_mb:
        raise AssertionError(
            f"{model_key} exceeded VRAM cap: {peak_vram_mb:.1f} MB > {args.vram_cap_mb:.1f} MB"
        )

    val_m = splits_out[primary_val_key]
    entry: Dict[str, Any] = {
        "arena": args.arena,
        "model": model_key,
        "name": getattr(model, "name", model_key),
        "uses_full_context": bool(model.uses_full_context),
        "supports_sleep_scaling": bool(model.supports_sleep_scaling),
        "device": str(device),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "params": n_params,
        "steps": step,
        "train_elapsed_sec": round(train_elapsed_sec, 3),
        "final_train_loss": float(sum(final_losses) / max(len(final_losses), 1)),
        "last_train_loss": last_loss,
        "train_peak_vram_mb": round(train_peak_vram_mb, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "wake_ms": round(wake_ms, 4),
        "sleep_ms": round(sleep_ms, 4),
        "day_ms": round(day_ms, 4),
        "mem_bytes_d4": mem_bytes_d4,
        "mem_bytes_d12": mem_bytes_d12,
        "mem_bytes_d24": mem_bytes_d24,
        "mem_kb_d4": round(mem_kb_d4, 3),
        "mem_kb_d12": round(mem_kb_d12, 3),
        "mem_kb_d24": mem_kb_d24,
        "Ret": val_m["Ret"],
        "Upd": val_m["Upd"],
        "stale_rate": val_m["stale_rate"],
        "XHop": val_m["XHop"],
        "XHop_Upd": val_m["XHop_Upd"],
        "OOD_3Hop": splits_out[hop3_key]["OOD_3Hop"],
        "overall": val_m["overall"],
        "splits": splits_out,
        "sleep_scaling": sleep_scaling,
    }

    out_dir = Path(args.out_dir)
    prefix = "stage2" if args.arena == "standard" else "stage2b_vargap"
    _atomic_write_json(out_dir / f"{prefix}_{model_key}.json", entry)
    _update_s2_scoreboard(out_dir, args.arena, model_key, entry, args)

    del model, optimizer
    _cleanup_cuda(device)
    return entry


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-2 Continual Brain Tournament Runner")
    p.add_argument("--arena", choices=("standard", "vargap"), default="standard")
    p.add_argument("--models", nargs="+", default=list(S2_MODEL_KEYS), choices=S2_MODEL_KEYS)
    p.add_argument("--budget-sec", type=float, default=120.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--vram-cap-mb", type=float, default=5500.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="results")
    p.add_argument("--train-sleep-steps", type=int, default=2)
    p.add_argument("--eval-sleep-steps", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"[runner_s2] arena={args.arena} device={device} models={args.models} budget_sec={args.budget_sec}")

    n_per_d = 128 if (args.max_steps > 0 and args.max_steps <= 20) else 12000
    t_pool = time.perf_counter()
    if args.arena == "standard":
        train_rng = np.random.default_rng(TRAIN_SEED)
        train_pool = {d: generate_batch(n_per_d, d, train_rng) for d in (3, 4, 5)}
        eval_split_names = S2_STANDARD_EVAL_SPLITS
    else:
        train_pool = sample_vargap_train_pool(n_per_d, seed=TRAIN_SEED)
        eval_split_names = S2_VARGAP_EVAL_SPLITS

    fixed_splits = {name: get_s2_split(name) for name in eval_split_names}
    print(
        f"[runner_s2] pool ({n_per_d}/D) + {len(fixed_splits)} splits ready in "
        f"{time.perf_counter() - t_pool:.1f}s"
    )

    if args.arena == "standard":
        print(
            f"{'model':22s} {'params':>7s} {'steps':>6s} {'vram':>7s} {'m4/12/24':>14s} "
            f"{'val':>6s} {'oodH':>6s} {'sc24':>6s} {'mUpd':>6s} {'oodE':>6s} {'3h4':>6s} {'3h12':>6s}"
        )
    else:
        print(
            f"{'model':22s} {'params':>7s} {'steps':>6s} {'vram':>7s} {'m4/12':>10s} "
            f"{'val':>6s} {'oodH':>6s} {'oodE':>6s} {'3Hop':>6s}"
        )

    for model_key in args.models:
        e = run_single_s2_model(model_key, train_pool, fixed_splits, args, device)
        sp = e["splits"]
        if args.arena == "standard":
            print(
                f"{model_key:22s} {e['params']/1e6:6.2f}M {e['steps']:6d} {e['peak_vram_mb']:6.0f}M "
                f"{e['mem_kb_d4']:4.0f}/{e['mem_kb_d12']:4.0f}/{e['mem_kb_d24']:4.0f} "
                f"{_fmt_pct(sp['val_id']['overall'])} {_fmt_pct(sp['ood_horizon']['overall'])} "
                f"{_fmt_pct(sp['ood_supercap_24']['overall'])} {_fmt_pct(sp['ood_multi_upd']['Upd'])} "
                f"{_fmt_pct(sp['ood_unseen_ent']['overall'])} {_fmt_pct(sp['ood_3hop']['OOD_3Hop'])} "
                f"{_fmt_pct(sp['ood_3hop_d12']['OOD_3Hop'])}"
            )
        else:
            print(
                f"{model_key:22s} {e['params']/1e6:6.2f}M {e['steps']:6d} {e['peak_vram_mb']:6.0f}M "
                f"{e['mem_kb_d4']:4.0f}/{e['mem_kb_d12']:4.0f} "
                f"{_fmt_pct(sp['vargap_val_id']['overall'])} "
                f"{_fmt_pct(sp['vargap_ood_horizon']['overall'])} "
                f"{_fmt_pct(sp['vargap_ood_unseen_ent']['overall'])} "
                f"{_fmt_pct(sp['vargap_ood_3hop']['OOD_3Hop'])}"
            )


if __name__ == "__main__":
    main()
