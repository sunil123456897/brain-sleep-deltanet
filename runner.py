"""Sequential wall-clock-fair tournament runner for Stage-1 brain architectures."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

from arena import (
    EpisodeBatch,
    Q_TYPE_NAMES,
    Q_TYPE_OOD_3HOP,
    Q_TYPE_RET,
    Q_TYPE_UPD,
    Q_TYPE_XHOP,
    Q_TYPE_XHOP_UPD,
    TRAIN_SEED,
    V_ENT,
    generate_batch,
    get_fixed_split,
)
from common import BaseBrainModel, count_trainable_params, measure_state_bytes
from models import MODEL_KEYS, load_model

EVAL_SPLITS = ("val_id", "ood_horizon", "ood_unseen_ent", "ood_3hop")
SLEEP_SWEEP = (0, 1, 2, 4, 8)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _autocast_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _lr_scale(progress: float, warmup_frac: float = 0.05, min_ratio: float = 0.1) -> float:
    p = min(max(progress, 0.0), 1.0)
    if p < warmup_frac:
        return max(p / max(warmup_frac, 1e-8), 1e-3)
    cosine_p = (p - warmup_frac) / max(1.0 - warmup_frac, 1e-8)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * cosine_p))


@torch.no_grad()
def evaluate_split(
    model: BaseBrainModel,
    split: EpisodeBatch,
    device: torch.device,
    *,
    batch_size: int,
    sleep_steps: int,
) -> Dict[str, Any]:
    model.eval()
    n_total = split.day_tokens.shape[0]
    loss_sum = 0.0
    n_queries_total = 0
    correct_total = 0

    type_correct = {k: 0 for k in Q_TYPE_NAMES}
    type_total = {k: 0 for k in Q_TYPE_NAMES}
    stale_hits = 0
    stale_total = 0
    stale_hits_upd = 0
    stale_total_upd = 0
    stale_hits_xhop_upd = 0
    stale_total_xhop_upd = 0

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        day_t = split.day_tokens[start:end].to(device, non_blocking=True)
        q_t = split.query_tokens[start:end].to(device, non_blocking=True)
        tgt_t = split.targets[start:end].to(device, non_blocking=True)
        stale_t = split.stale_targets[start:end].to(device, non_blocking=True)
        qt_t = split.q_types[start:end].to(device, non_blocking=True)

        with _autocast_ctx(device):
            logits, _, _ = model.forward_episode(day_t, q_t, sleep_steps=sleep_steps)
        logits_f = logits.float()
        if not torch.isfinite(logits_f).all():
            raise RuntimeError(f"Non-finite eval logits detected for model {model.name}")

        bsz_q = tgt_t.numel()
        loss_sum += float(
            F.cross_entropy(logits_f.reshape(-1, V_ENT), tgt_t.reshape(-1), reduction="sum").item()
        )
        preds = logits_f.argmax(dim=-1)
        correct = preds == tgt_t
        correct_total += int(correct.sum().item())
        n_queries_total += bsz_q

        for k in Q_TYPE_NAMES:
            mask = qt_t == k
            cnt = int(mask.sum().item())
            if cnt > 0:
                type_total[k] += cnt
                type_correct[k] += int(correct[mask].sum().item())

        has_stale = stale_t >= 0
        if has_stale.any():
            hits = (preds == stale_t) & has_stale
            stale_hits += int(hits.sum().item())
            stale_total += int(has_stale.sum().item())
            m_upd = has_stale & (qt_t == Q_TYPE_UPD)
            if m_upd.any():
                stale_hits_upd += int((hits & m_upd).sum().item())
                stale_total_upd += int(m_upd.sum().item())
            m_xu = has_stale & (qt_t == Q_TYPE_XHOP_UPD)
            if m_xu.any():
                stale_hits_xhop_upd += int((hits & m_xu).sum().item())
                stale_total_xhop_upd += int(m_xu.sum().item())

    metrics: Dict[str, Any] = {
        "overall": correct_total / max(n_queries_total, 1),
        "loss": loss_sum / max(n_queries_total, 1),
        "stale_rate": (stale_hits / stale_total) if stale_total > 0 else None,
        "stale_rate_upd": (stale_hits_upd / stale_total_upd) if stale_total_upd > 0 else None,
        "stale_rate_xhop_upd": (
            (stale_hits_xhop_upd / stale_total_xhop_upd) if stale_total_xhop_upd > 0 else None
        ),
    }
    for k, label in Q_TYPE_NAMES.items():
        metrics[label] = (type_correct[k] / type_total[k]) if type_total[k] > 0 else None
    return metrics


@torch.no_grad()
def measure_day_ms(
    model: BaseBrainModel,
    probe_days: torch.Tensor,
    device: torch.device,
    *,
    sleep_steps: int,
    n_repeats: int = 5,
) -> float:
    """Measure average wall-clock milliseconds per process_day call."""
    model.eval()
    bsz, n_days, _ = probe_days.shape

    # Warmup pass
    mem = model.init_memory(bsz, device)
    with _autocast_ctx(device):
        for d in range(n_days):
            mem, _ = model.process_day(probe_days[:, d], mem, day_idx=d, sleep_steps=sleep_steps)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        mem = model.init_memory(bsz, device)
        with _autocast_ctx(device):
            for d in range(n_days):
                mem, _ = model.process_day(
                    probe_days[:, d], mem, day_idx=d, sleep_steps=sleep_steps
                )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / (n_repeats * n_days)


@torch.no_grad()
def measure_mem_kb(
    model: BaseBrainModel,
    day_tokens: torch.Tensor,
    device: torch.device,
    *,
    sleep_steps: int,
) -> Tuple[int, float]:
    """Measure per-episode (B=1) state size after processing day_tokens[0:1]."""
    model.eval()
    sample = day_tokens[:1].to(device)
    mem = model.init_memory(1, device)
    with _autocast_ctx(device):
        for d in range(sample.shape[1]):
            mem, _ = model.process_day(sample[:, d], mem, day_idx=d, sleep_steps=sleep_steps)
    n_bytes = measure_state_bytes(mem)
    return n_bytes, n_bytes / 1024.0


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
    os.replace(tmp_path, path)


def _update_scoreboard(out_dir: Path, model_key: str, entry: Dict[str, Any], args: argparse.Namespace) -> None:
    sb_path = out_dir / "stage1_scoreboard.json"
    if sb_path.exists():
        with sb_path.open("r", encoding="utf-8") as f:
            scoreboard = json.load(f)
    else:
        scoreboard = {"models": {}}

    scoreboard["updated_at"] = datetime.now(timezone.utc).isoformat()
    scoreboard["config"] = {
        "budget_sec": args.budget_sec,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "vram_cap_mb": args.vram_cap_mb,
        "seed": args.seed,
        "train_sleep_steps": args.train_sleep_steps,
        "eval_sleep_steps": args.eval_sleep_steps,
        "eval_batch_size": args.eval_batch_size,
        "max_steps": args.max_steps,
        "mem_batch_size": 1,
    }
    scoreboard["models"][model_key] = entry
    _atomic_write_json(sb_path, scoreboard)


def run_single_model(
    model_key: str,
    train_pool: Dict[int, EpisodeBatch],
    fixed_splits: Dict[str, EpisodeBatch],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    _cleanup_cuda(device)
    set_seed(args.seed)

    model = load_model(model_key)
    model = model.to(device)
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

        # Cosine schedule driven by wall-clock budget (or max_steps when capped for smoke tests).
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

    # Evaluation across all fixed splits
    splits_out: Dict[str, Any] = {}
    for split_name in EVAL_SPLITS:
        splits_out[split_name] = evaluate_split(
            model,
            fixed_splits[split_name],
            device,
            batch_size=args.eval_batch_size,
            sleep_steps=args.eval_sleep_steps,
        )

    # Latency & state-size measurements
    probe_days = fixed_splits["val_id"].day_tokens[: args.eval_batch_size].to(device)
    day_ms = measure_day_ms(model, probe_days, device, sleep_steps=args.eval_sleep_steps)
    if model.supports_sleep_scaling:
        wake_ms = measure_day_ms(model, probe_days, device, sleep_steps=0)
        sleep_ms = max(0.0, day_ms - wake_ms)
    else:
        wake_ms = day_ms
        sleep_ms = 0.0

    mem_bytes_d4, mem_kb_d4 = measure_mem_kb(
        model, fixed_splits["val_id"].day_tokens, device, sleep_steps=args.eval_sleep_steps
    )
    mem_bytes_d12, mem_kb_d12 = measure_mem_kb(
        model, fixed_splits["ood_horizon"].day_tokens, device, sleep_steps=args.eval_sleep_steps
    )

    # Sleep-time scaling sweep for sleep-capable models
    sleep_scaling: Dict[str, Any] | None = None
    if model.supports_sleep_scaling:
        sleep_scaling = {}
        for s_steps in SLEEP_SWEEP:
            ss_val = evaluate_split(
                model,
                fixed_splits["val_id"],
                device,
                batch_size=args.eval_batch_size,
                sleep_steps=s_steps,
            )
            ss_ood = evaluate_split(
                model,
                fixed_splits["ood_horizon"],
                device,
                batch_size=args.eval_batch_size,
                sleep_steps=s_steps,
            )
            ss_ms = measure_day_ms(model, probe_days, device, sleep_steps=s_steps, n_repeats=3)
            sleep_scaling[str(s_steps)] = {
                "val_id": ss_val,
                "ood_horizon": ss_ood,
                "day_ms": ss_ms,
            }

    peak_vram_mb = _peak_vram_mb(device)
    if device.type == "cuda" and peak_vram_mb > args.vram_cap_mb:
        raise AssertionError(
            f"{model_key} exceeded VRAM cap: {peak_vram_mb:.1f} MB > {args.vram_cap_mb:.1f} MB"
        )

    val_m = splits_out["val_id"]
    entry: Dict[str, Any] = {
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
        "mem_kb_d4": round(mem_kb_d4, 3),
        "mem_kb_d12": round(mem_kb_d12, 3),
        # Flattened val_id highlights for quick scanning
        "Ret": val_m["Ret"],
        "Upd": val_m["Upd"],
        "stale_rate": val_m["stale_rate"],
        "XHop": val_m["XHop"],
        "XHop_Upd": val_m["XHop_Upd"],
        "OOD_3Hop": splits_out["ood_3hop"]["OOD_3Hop"],
        "overall": val_m["overall"],
        "splits": splits_out,
        "sleep_scaling": sleep_scaling,
    }

    out_dir = Path(args.out_dir)
    _atomic_write_json(out_dir / f"stage1_{model_key}.json", entry)
    _update_scoreboard(out_dir, model_key, entry, args)

    del model, optimizer
    _cleanup_cuda(device)
    return entry


def _fmt_pct(v: Any) -> str:
    if v is None:
        return "  -  "
    return f"{100.0 * float(v):5.1f}%"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-1 Continual Brain Tournament Runner")
    p.add_argument("--models", nargs="+", default=list(MODEL_KEYS), choices=MODEL_KEYS)
    p.add_argument("--budget-sec", type=float, default=120.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--vram-cap-mb", type=float, default=5500.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="results")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--train-sleep-steps", type=int, default=2)
    p.add_argument("--eval-sleep-steps", type=int, default=2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"[runner] device={device} models={args.models} budget_sec={args.budget_sec}")

    # Pre-build deterministic train pool and fixed splits outside per-model wall-clock budgets.
    n_per_d = 256 if (args.max_steps > 0 and args.max_steps <= 20) else 16000
    t_pool = time.perf_counter()
    train_rng = np.random.default_rng(TRAIN_SEED)
    train_pool = {d: generate_batch(n_per_d, d, train_rng) for d in (3, 4, 5)}
    fixed_splits = {name: get_fixed_split(name) for name in EVAL_SPLITS}
    print(
        f"[runner] train_pool ({n_per_d}/D for D=3,4,5) + fixed splits ready in "
        f"{time.perf_counter() - t_pool:.1f}s: "
        + ", ".join(f"{k}={v.day_tokens.shape}" for k, v in fixed_splits.items())
    )

    header = (
        f"{'model':24s} {'params':>8s} {'steps':>6s} {'vram':>7s} {'mem4':>7s} {'mem12':>7s} "
        f"{'Ret':>6s} {'Upd':>6s} {'stale':>6s} {'XHop':>6s} {'XUpd':>6s} {'val':>6s} "
        f"{'oodH':>6s} {'oodE':>6s} {'3Hop':>6s}"
    )
    print(header)
    for model_key in args.models:
        e = run_single_model(model_key, train_pool, fixed_splits, args, device)
        print(
            f"{model_key:24s} {e['params']/1e6:7.2f}M {e['steps']:6d} "
            f"{e['peak_vram_mb']:6.0f}M {e['mem_kb_d4']:6.1f}K {e['mem_kb_d12']:6.1f}K "
            f"{_fmt_pct(e['Ret'])} {_fmt_pct(e['Upd'])} {_fmt_pct(e['stale_rate'])} "
            f"{_fmt_pct(e['XHop'])} {_fmt_pct(e['XHop_Upd'])} {_fmt_pct(e['overall'])} "
            f"{_fmt_pct(e['splits']['ood_horizon']['overall'])} "
            f"{_fmt_pct(e['splits']['ood_unseen_ent']['overall'])} "
            f"{_fmt_pct(e['OOD_3Hop'])}"
        )


if __name__ == "__main__":
    main()
