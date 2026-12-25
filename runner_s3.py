"""Sequential wall-clock-fair tournament runner for Stage-3 ContinualProseWorld."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from arena_s3 import (
    ProseEpisodeBatch,
    Q_TYPE_NAMES,
    Q_TYPE_UPD,
    Q_TYPE_XHOP_UPD,
    S3_EVAL_SPLITS,
    S3_PAD_ID,
    S3_TRAIN_SEED,
    V_ENT,
    get_s3_split,
    sample_s3_train_pool,
)
from common import BaseProseBrainModel, count_trainable_params, measure_state_bytes
from models import S3_MODEL_KEYS, load_s3_model
from runner import (
    SLEEP_SWEEP,
    _atomic_write_json,
    _autocast_ctx,
    _cleanup_cuda,
    _fmt_pct,
    _lr_scale,
    _peak_vram_mb,
    resolve_device,
    set_seed,
)

S3_SLEEP_SPLITS = ("val_id", "ood_long_stream", "ood_supercap_stream")


def _eval_batch_for(split: ProseEpisodeBatch, eval_batch_size: int, uses_full_context: bool) -> int:
    stream_len = split.stream_tokens.shape[1]
    if uses_full_context and stream_len >= 2560:
        return min(eval_batch_size, 4)
    if stream_len >= 1536:
        return min(eval_batch_size, 8)
    return eval_batch_size


@torch.no_grad()
def evaluate_s3_split(
    model: BaseProseBrainModel,
    split: ProseEpisodeBatch,
    device: torch.device,
    *,
    batch_size: int,
    sleep_steps: int,
    max_hops: int = 3,
    collect_hnet: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, float] | None]:
    model.eval()
    n_total = split.stream_tokens.shape[0]
    loss_sum = 0.0
    n_q_total = 0
    correct_total = 0

    type_correct = {k: 0 for k in Q_TYPE_NAMES}
    type_total = {k: 0 for k in Q_TYPE_NAMES}
    stale_hits = 0
    stale_total = 0
    stale_hits_upd = 0
    stale_total_upd = 0
    stale_hits_xupd = 0
    stale_total_xupd = 0

    bound_sum = 0.0
    bound_cnt = 0
    in_sum = 0.0
    in_cnt = 0

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        s_t = split.stream_tokens[start:end].to(device, non_blocking=True)
        q_t = split.query_tokens[start:end].to(device, non_blocking=True)
        tgt_t = split.targets[start:end].to(device, non_blocking=True)
        stale_t = split.stale_targets[start:end].to(device, non_blocking=True)
        qt_t = split.q_types[start:end].to(device, non_blocking=True)

        with _autocast_ctx(device):
            logits, _, _, info = model.forward_stream(
                s_t, q_t, sleep_steps=sleep_steps, max_hops=max_hops
            )
        logits_f = logits.float()
        if not torch.isfinite(logits_f).all():
            raise RuntimeError(f"Non-finite eval logits for model {model.name}")

        loss_sum += float(
            F.cross_entropy(logits_f.reshape(-1, V_ENT), tgt_t.reshape(-1), reduction="sum").item()
        )
        preds = logits_f.argmax(dim=-1)
        correct = preds == tgt_t
        correct_total += int(correct.sum().item())
        n_q_total += tgt_t.numel()

        for k in Q_TYPE_NAMES:
            m = qt_t == k
            cnt = int(m.sum().item())
            if cnt > 0:
                type_total[k] += cnt
                type_correct[k] += int(correct[m].sum().item())

        has_stale = stale_t >= 0
        if has_stale.any():
            hits = (preds == stale_t) & has_stale
            stale_hits += int(hits.sum().item())
            stale_total += int(has_stale.sum().item())
            m_u = has_stale & (qt_t == Q_TYPE_UPD)
            if m_u.any():
                stale_hits_upd += int((hits & m_u).sum().item())
                stale_total_upd += int(m_u.sum().item())
            m_x = has_stale & (qt_t == Q_TYPE_XHOP_UPD)
            if m_x.any():
                stale_hits_xupd += int((hits & m_x).sum().item())
                stale_total_xupd += int(m_x.sum().item())

        if collect_hnet and model.supports_hnet_probe and info.get("hnet_probs") is not None:
            probs = info["hnet_probs"].float()
            bounds = split.sent_bounds[start:end].to(device, non_blocking=True)
            valid_tok = s_t != S3_PAD_ID
            # Exclude index 0 where boundary probability is structurally clamped to 0.
            after_zero = torch.ones_like(valid_tok)
            after_zero[:, 0] = False
            m_bnd = bounds & valid_tok
            m_in = (~bounds) & valid_tok & after_zero
            if m_bnd.any():
                bound_sum += float(probs[m_bnd].sum().item())
                bound_cnt += int(m_bnd.sum().item())
            if m_in.any():
                in_sum += float(probs[m_in].sum().item())
                in_cnt += int(m_in.sum().item())

    metrics: Dict[str, Any] = {
        "overall": correct_total / max(n_q_total, 1),
        "loss": loss_sum / max(n_q_total, 1),
        "stale_rate": (stale_hits / stale_total) if stale_total > 0 else None,
        "stale_rate_upd": (stale_hits_upd / stale_total_upd) if stale_total_upd > 0 else None,
        "stale_rate_xhop_upd": (stale_hits_xupd / stale_total_xupd) if stale_total_xupd > 0 else None,
    }
    for k, label in Q_TYPE_NAMES.items():
        metrics[label] = (type_correct[k] / type_total[k]) if type_total[k] > 0 else None

    hnet_stats: Dict[str, float] | None = None
    if bound_cnt > 0 and in_cnt > 0:
        p_bound = bound_sum / bound_cnt
        p_in = in_sum / in_cnt
        hnet_stats = {
            "hnet_p_bound": p_bound,
            "hnet_p_in": p_in,
            "hnet_sep_ratio": p_bound / max(p_in, 1e-8),
        }
    return metrics, hnet_stats


@torch.no_grad()
def measure_stream_ms(
    model: BaseProseBrainModel,
    probe_streams: torch.Tensor,
    device: torch.device,
    *,
    sleep_steps: int,
    n_repeats: int = 5,
) -> float:
    """Measure average wall-clock milliseconds per full stream segment pass."""
    model.eval()
    bsz, total_len = probe_streams.shape
    stride = int(model.chunk_stride)

    def _run_once() -> None:
        mem = model.init_memory(bsz, device)
        seg_idx = 0
        with _autocast_ctx(device):
            for start in range(0, total_len, stride):
                end = min(start + stride, total_len)
                mem, _ = model.process_segment(
                    probe_streams[:, start:end],
                    mem,
                    seg_idx=seg_idx,
                    is_last=(end >= total_len),
                    sleep_steps=sleep_steps,
                )
                seg_idx += 1

    _run_once()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        _run_once()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0 / n_repeats


@torch.no_grad()
def measure_stream_mem_kb(
    model: BaseProseBrainModel,
    stream_tokens: torch.Tensor,
    device: torch.device,
    *,
    sleep_steps: int,
) -> Tuple[int, float]:
    """Measure per-episode (B=1) memory state bytes after streaming stream_tokens[0:1]."""
    model.eval()
    sample = stream_tokens[:1].to(device)
    total_len = sample.shape[1]
    stride = int(model.chunk_stride)
    mem = model.init_memory(1, device)
    seg_idx = 0
    with _autocast_ctx(device):
        for start in range(0, total_len, stride):
            end = min(start + stride, total_len)
            mem, _ = model.process_segment(
                sample[:, start:end],
                mem,
                seg_idx=seg_idx,
                is_last=(end >= total_len),
                sleep_steps=sleep_steps,
            )
            seg_idx += 1
    n_bytes = measure_state_bytes(mem)
    return n_bytes, n_bytes / 1024.0


def _update_s3_scoreboard(
    out_dir: Path, model_key: str, entry: Dict[str, Any], args: argparse.Namespace
) -> None:
    sb_path = out_dir / "stage3_scoreboard.json"
    if sb_path.exists():
        with sb_path.open("r", encoding="utf-8") as f:
            scoreboard = json.load(f)
    else:
        scoreboard = {"arena": "continual_prose_world", "models": {}}

    scoreboard["arena"] = "continual_prose_world"
    scoreboard["updated_at"] = datetime.now(timezone.utc).isoformat()
    scoreboard["config"] = {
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


def run_single_s3_model(
    model_key: str,
    train_pool: Dict[int, ProseEpisodeBatch],
    fixed_splits: Dict[str, ProseEpisodeBatch],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    _cleanup_cuda(device)
    set_seed(args.seed)

    model = load_s3_model(model_key).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = count_trainable_params(model)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95)
    )
    idx_rng = np.random.default_rng(args.seed + 1000)
    train_lens = tuple(sorted(train_pool.keys()))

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

        l_stream = train_lens[int(idx_rng.integers(0, len(train_lens)))]
        pool = train_pool[l_stream]
        idx = torch.from_numpy(idx_rng.integers(0, pool.stream_tokens.shape[0], size=args.batch_size))
        s_t = pool.stream_tokens[idx].to(device, non_blocking=True)
        q_t = pool.query_tokens[idx].to(device, non_blocking=True)
        tgt_t = pool.targets[idx].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device):
            logits, aux_loss, _, _ = model.forward_stream(
                s_t, q_t, sleep_steps=args.train_sleep_steps, max_hops=3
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

    splits_out: Dict[str, Any] = {}
    hnet_telemetry: Dict[str, Any] = {}
    for split_name in S3_EVAL_SPLITS:
        sp = fixed_splits[split_name]
        collect_hnet = split_name in ("val_id", "ood_unseen_syntax") and model.supports_hnet_probe
        metrics, h_stats = evaluate_s3_split(
            model,
            sp,
            device,
            batch_size=_eval_batch_for(sp, args.eval_batch_size, bool(model.uses_full_context)),
            sleep_steps=args.eval_sleep_steps,
            max_hops=3,
            collect_hnet=collect_hnet,
        )
        splits_out[split_name] = metrics
        if h_stats is not None:
            hnet_telemetry[split_name] = h_stats

    probe_streams = fixed_splits["val_id"].stream_tokens[: args.eval_batch_size].to(device)
    stream_ms = measure_stream_ms(model, probe_streams, device, sleep_steps=args.eval_sleep_steps)
    if model.supports_sleep_scaling:
        wake_ms = measure_stream_ms(model, probe_streams, device, sleep_steps=0)
        sleep_ms = max(0.0, stream_ms - wake_ms)
    else:
        wake_ms = stream_ms
        sleep_ms = 0.0

    mem_b_512, mem_kb_512 = measure_stream_mem_kb(
        model, fixed_splits["val_id"].stream_tokens, device, sleep_steps=args.eval_sleep_steps
    )
    mem_b_1536, mem_kb_1536 = measure_stream_mem_kb(
        model, fixed_splits["ood_long_stream"].stream_tokens, device, sleep_steps=args.eval_sleep_steps
    )
    mem_b_2560, mem_kb_2560 = measure_stream_mem_kb(
        model,
        fixed_splits["ood_supercap_stream"].stream_tokens,
        device,
        sleep_steps=args.eval_sleep_steps,
    )

    sleep_scaling: Dict[str, Any] | None = None
    if model.supports_sleep_scaling:
        sleep_scaling = {}
        for s_steps in SLEEP_SWEEP:
            rec: Dict[str, Any] = {}
            for sn in S3_SLEEP_SPLITS:
                sp = fixed_splits[sn]
                m_s, _ = evaluate_s3_split(
                    model,
                    sp,
                    device,
                    batch_size=_eval_batch_for(sp, args.eval_batch_size, bool(model.uses_full_context)),
                    sleep_steps=s_steps,
                    max_hops=3,
                )
                rec[sn] = m_s
            rec["stream_ms"] = measure_stream_ms(
                model, probe_streams, device, sleep_steps=s_steps, n_repeats=3
            )
            sleep_scaling[str(s_steps)] = rec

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
        "supports_hnet_probe": bool(model.supports_hnet_probe),
        "chunk_stride": int(model.chunk_stride),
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
        "stream_ms": round(stream_ms, 4),
        "mem_bytes_512": mem_b_512,
        "mem_bytes_1536": mem_b_1536,
        "mem_bytes_2560": mem_b_2560,
        "mem_kb_512": round(mem_kb_512, 3),
        "mem_kb_1536": round(mem_kb_1536, 3),
        "mem_kb_2560": round(mem_kb_2560, 3),
        "Ret": val_m["Ret"],
        "Upd": val_m["Upd"],
        "stale_rate": val_m["stale_rate"],
        "XHop": val_m["XHop"],
        "XHop_Upd": val_m["XHop_Upd"],
        "OOD_3Hop": splits_out["ood_3hop"]["OOD_3Hop"],
        "overall": val_m["overall"],
        "splits": splits_out,
        "hnet_telemetry": hnet_telemetry or None,
        "sleep_scaling": sleep_scaling,
    }

    out_dir = Path(args.out_dir)
    _atomic_write_json(out_dir / f"stage3_{model_key}.json", entry)
    _update_s3_scoreboard(out_dir, model_key, entry, args)

    del model, optimizer
    _cleanup_cuda(device)
    return entry


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-3 ContinualProseWorld Tournament Runner")
    p.add_argument("--models", nargs="+", default=list(S3_MODEL_KEYS), choices=S3_MODEL_KEYS)
    p.add_argument("--budget-sec", type=float, default=150.0)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--vram-cap-mb", type=float, default=5500.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-sleep-steps", type=int, default=2)
    p.add_argument("--eval-sleep-steps", type=int, default=2)
    p.add_argument("--out-dir", type=str, default="results")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"[runner_s3] device={device} models={args.models} budget_sec={args.budget_sec}")

    n_per_len = 64 if (args.max_steps > 0 and args.max_steps <= 20) else 6000
    t_pool = time.perf_counter()
    train_pool = sample_s3_train_pool(n_per_len=n_per_len, seed=S3_TRAIN_SEED)
    fixed_splits = {name: get_s3_split(name) for name in S3_EVAL_SPLITS}
    print(
        f"[runner_s3] pool ({n_per_len}/L for L={sorted(train_pool)}) + "
        f"{len(fixed_splits)} splits ready in {time.perf_counter() - t_pool:.1f}s"
    )

    print(
        f"{'model':20s} {'params':>7s} {'steps':>6s} {'vram':>7s} {'m5/15/25':>14s} "
        f"{'val':>6s} {'long':>6s} {'scap':>6s} {'oodE':>6s} {'syn':>6s} {'3Hop':>6s}"
    )
    for model_key in args.models:
        e = run_single_s3_model(model_key, train_pool, fixed_splits, args, device)
        sp = e["splits"]
        print(
            f"{model_key:20s} {e['params']/1e6:6.2f}M {e['steps']:6d} {e['peak_vram_mb']:6.0f}M "
            f"{e['mem_kb_512']:4.0f}/{e['mem_kb_1536']:4.0f}/{e['mem_kb_2560']:4.0f} "
            f"{_fmt_pct(sp['val_id']['overall'])} "
            f"{_fmt_pct(sp['ood_long_stream']['overall'])} "
            f"{_fmt_pct(sp['ood_supercap_stream']['overall'])} "
            f"{_fmt_pct(sp['ood_unseen_ent']['overall'])} "
            f"{_fmt_pct(sp['ood_unseen_syntax']['overall'])} "
            f"{_fmt_pct(sp['ood_3hop']['OOD_3Hop'])}"
        )


if __name__ == "__main__":
    main()
