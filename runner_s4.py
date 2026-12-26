"""Sequential Stage-4 runner: wall-clock tournament (Stage-4A) and step-matched multi-seed (Stage-4B)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from arena_s3 import (
    ProseEpisodeBatch,
    S3_EVAL_SPLITS,
    S3_TRAIN_SEED,
    V_ENT,
    get_s3_split,
    sample_s3_train_pool,
)
from common import BaseProseBrainModel, HopfieldLateralScanReader, count_trainable_params
from models import S4_MODEL_KEYS, load_s4_model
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
from runner_s3 import (
    S3_SLEEP_SPLITS,
    _eval_batch_for,
    evaluate_s3_split,
    measure_stream_mem_kb,
    measure_stream_ms,
)

HOPFIELD_ABLATION_SPLITS = ("val_id", "ood_supercap_stream", "ood_3hop")
HOPFIELD_MODES = ("learned", "off", "beta32")


def _find_hopfield_reader(model: BaseProseBrainModel) -> HopfieldLateralScanReader | None:
    for mod in model.modules():
        if isinstance(mod, HopfieldLateralScanReader):
            return mod
    return None


def _run_hopfield_ablation(
    model: BaseProseBrainModel,
    fixed_splits: Dict[str, ProseEpisodeBatch],
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    prev_mode = getattr(model, "cleanup_mode", "learned")
    ablation: Dict[str, Any] = {}
    try:
        for mode in HOPFIELD_MODES:
            model.cleanup_mode = mode
            rec: Dict[str, Any] = {}
            for sn in HOPFIELD_ABLATION_SPLITS:
                sp = fixed_splits[sn]
                m_s, _ = evaluate_s3_split(
                    model,
                    sp,
                    device,
                    batch_size=_eval_batch_for(sp, args.eval_batch_size, bool(model.uses_full_context)),
                    sleep_steps=args.eval_sleep_steps,
                    max_hops=3,
                )
                rec[sn] = m_s
            ablation[mode] = rec
    finally:
        model.cleanup_mode = prev_mode
    return ablation


def _mean_std_sample(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std_sample": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "values": [float(v) for v in arr],
    }


def _aggregate_multiseed_model(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    metric_keys = (
        "overall",
        "loss",
        "Ret",
        "Upd",
        "XHop",
        "XHop_Upd",
        "OOD_3Hop",
        "stale_rate",
        "stale_rate_upd",
        "stale_rate_xhop_upd",
    )
    splits_agg: Dict[str, Any] = {}
    for sn in S3_EVAL_SPLITS:
        s_rec: Dict[str, Any] = {}
        for mk in metric_keys:
            vals = [r["splits"][sn][mk] for r in runs if r["splits"][sn][mk] is not None]
            if vals:
                s_rec[mk] = _mean_std_sample(vals)
        splits_agg[sn] = s_rec

    hop_agg: Dict[str, Any] = {}
    for mode in HOPFIELD_MODES:
        hop_agg[mode] = {}
        for sn in HOPFIELD_ABLATION_SPLITS:
            hop_agg[mode][sn] = {}
            for mk in metric_keys:
                vals = [
                    r["hopfield_ablation"][mode][sn][mk]
                    for r in runs
                    if r["hopfield_ablation"][mode][sn][mk] is not None
                ]
                if vals:
                    hop_agg[mode][sn][mk] = _mean_std_sample(vals)

    hnet_agg: Dict[str, Any] | None = None
    if all(r.get("hnet_telemetry") is not None for r in runs):
        hnet_agg = {}
        for sn in ("val_id", "ood_unseen_syntax"):
            hnet_agg[sn] = {
                tk: _mean_std_sample([r["hnet_telemetry"][sn][tk] for r in runs])
                for tk in ("hnet_p_bound", "hnet_p_in", "hnet_sep_ratio")
            }

    extra_agg: Dict[str, Any] = {
        k: _mean_std_sample([float(r[k]) for r in runs])
        for k in (
            "steps",
            "train_elapsed_sec",
            "peak_vram_mb",
            "wake_ms",
            "sleep_ms",
            "stream_ms",
            "final_train_loss",
            "mem_kb_512",
            "mem_kb_1536",
            "mem_kb_2560",
        )
    }
    if all(r.get("hopfield_gate_sigmoid") is not None for r in runs):
        extra_agg["hopfield_gate_sigmoid"] = _mean_std_sample(
            [float(r["hopfield_gate_sigmoid"]) for r in runs]
        )
    if all(r.get("hopfield_beta") is not None for r in runs):
        extra_agg["hopfield_beta"] = _mean_std_sample([float(r["hopfield_beta"]) for r in runs])

    return {
        "model": runs[0]["model"],
        "params": runs[0]["params"],
        "n_seeds": len(runs),
        "seeds": [int(r["seed"]) for r in runs],
        "summary": extra_agg,
        "splits": splits_agg,
        "hopfield_ablation": hop_agg,
        "hnet_telemetry": hnet_agg,
    }


def _update_scoreboard(
    out_dir: Path,
    mode: str,
    model_key: str,
    payload: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    sb_name = "stage4_scoreboard.json" if mode == "wallclock" else "stage4b_multiseed_scoreboard.json"
    sb_path = out_dir / sb_name
    if sb_path.exists():
        with sb_path.open("r", encoding="utf-8") as f:
            sb = json.load(f)
    else:
        sb = {"mode": mode, "arena": "continual_prose_world", "models": {}}

    sb["mode"] = mode
    sb["arena"] = "continual_prose_world"
    sb["updated_at"] = datetime.now(timezone.utc).isoformat()
    sb["config"] = {
        "mode": mode,
        "budget_sec": args.budget_sec,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "lr": args.lr,
        "vram_cap_mb": args.vram_cap_mb,
        "seeds": args.seeds,
        "train_sleep_steps": args.train_sleep_steps,
        "eval_sleep_steps": args.eval_sleep_steps,
        "mem_batch_size": 1,
    }
    sb["models"][model_key] = payload
    _atomic_write_json(sb_path, sb)


def run_single_s4_run(
    model_key: str,
    seed: int,
    train_pool: Dict[int, ProseEpisodeBatch],
    fixed_splits: Dict[str, ProseEpisodeBatch],
    args: argparse.Namespace,
    device: torch.device,
    *,
    run_sleep_sweep: bool,
    step_indexed_lr: bool,
) -> Dict[str, Any]:
    _cleanup_cuda(device)
    set_seed(seed)

    model = load_s4_model(model_key).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = count_trainable_params(model)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95)
    )
    idx_rng = np.random.default_rng(seed + 1000)
    train_lens = tuple(sorted(train_pool.keys()))

    model.train()
    t_start = time.perf_counter()
    step = 0
    last_loss = float("nan")
    final_losses: List[float] = []

    while True:
        elapsed = time.perf_counter() - t_start
        if step > 0 and elapsed >= args.budget_sec:
            break
        if args.max_steps > 0 and step >= args.max_steps:
            break

        if step_indexed_lr and args.max_steps > 0:
            progress = step / max(args.max_steps, 1)
        elif args.max_steps > 0:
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
            raise RuntimeError(f"NaN/Inf training loss for {model_key} seed={seed} at step {step}")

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

    hopfield_ablation = _run_hopfield_ablation(model, fixed_splits, device, args)
    reader = _find_hopfield_reader(model)
    hop_gate_sig: float | None = None
    hop_beta: float | None = None
    if reader is not None and reader.use_cleanup:
        hop_gate_sig = float(torch.sigmoid(reader.hopfield_gate.float()).item())
        hop_beta = float(reader.hopfield_beta.float().clamp(2.0, 48.0).item())

    sleep_scaling: Dict[str, Any] | None = None
    if run_sleep_sweep and model.supports_sleep_scaling:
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
            f"{model_key} seed={seed} exceeded VRAM cap: {peak_vram_mb:.1f} MB > {args.vram_cap_mb:.1f} MB"
        )

    val_m = splits_out["val_id"]
    entry: Dict[str, Any] = {
        "mode": args.mode,
        "model": model_key,
        "name": getattr(model, "name", model_key),
        "seed": int(seed),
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
        "hopfield_gate_sigmoid": hop_gate_sig,
        "hopfield_beta": hop_beta,
        "hopfield_ablation": hopfield_ablation,
        "splits": splits_out,
        "hnet_telemetry": hnet_telemetry or None,
        "sleep_scaling": sleep_scaling,
    }

    del model, optimizer
    _cleanup_cuda(device)
    return entry


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-4 Hopfield Multi-Hop & Multi-Seed Runner")
    p.add_argument("--mode", choices=("wallclock", "multiseed"), default="wallclock")
    p.add_argument("--models", nargs="+", default=None, choices=S4_MODEL_KEYS)
    p.add_argument("--budget-sec", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--vram-cap-mb", type=float, default=5500.0)
    p.add_argument("--train-sleep-steps", type=int, default=2)
    p.add_argument("--eval-sleep-steps", type=int, default=2)
    p.add_argument("--out-dir", type=str, default="results")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    if args.mode == "wallclock":
        if args.models is None:
            args.models = list(S4_MODEL_KEYS)
        if args.budget_sec is None:
            args.budget_sec = 210.0
        if args.max_steps is None:
            args.max_steps = 0
        if args.seeds is None:
            args.seeds = [args.seed]
    else:
        if args.models is None:
            args.models = ["s4_hope_dg_hnet", "s4_brain_e16"]
        if args.budget_sec is None:
            args.budget_sec = 600.0
        if args.max_steps is None:
            args.max_steps = 1200
        if args.seeds is None:
            args.seeds = [42, 137, 2026]
    return args


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    print(
        f"[runner_s4] mode={args.mode} device={device} models={args.models} "
        f"seeds={args.seeds} budget_sec={args.budget_sec} max_steps={args.max_steps}"
    )

    n_per_len = 64 if (args.max_steps > 0 and args.max_steps <= 20) else 6000
    t_pool = time.perf_counter()
    train_pool = sample_s3_train_pool(n_per_len=n_per_len, seed=S3_TRAIN_SEED)
    fixed_splits = {name: get_s3_split(name) for name in S3_EVAL_SPLITS}
    print(
        f"[runner_s4] pool ({n_per_len}/L for L={sorted(train_pool)}) + "
        f"{len(fixed_splits)} splits ready in {time.perf_counter() - t_pool:.1f}s"
    )

    print(
        f"{'model':18s} {'seed':>4s} {'steps':>6s} {'vram':>7s} {'m5/15/25':>14s} "
        f"{'val':>6s} {'XHop':>6s} {'XUpd':>6s} {'long':>6s} {'scap':>6s} {'oodE':>6s} {'syn':>6s} {'3Hop':>6s}"
    )
    for model_key in args.models:
        if args.mode == "wallclock":
            e = run_single_s4_run(
                model_key,
                args.seeds[0],
                train_pool,
                fixed_splits,
                args,
                device,
                run_sleep_sweep=True,
                step_indexed_lr=False,
            )
            _atomic_write_json(out_dir / f"stage4_{model_key}.json", e)
            _update_scoreboard(out_dir, "wallclock", model_key, e, args)
            sp = e["splits"]
            print(
                f"{model_key:18s} {e['seed']:4d} {e['steps']:6d} {e['peak_vram_mb']:6.0f}M "
                f"{e['mem_kb_512']:4.0f}/{e['mem_kb_1536']:4.0f}/{e['mem_kb_2560']:4.0f} "
                f"{_fmt_pct(sp['val_id']['overall'])} {_fmt_pct(sp['val_id']['XHop'])} "
                f"{_fmt_pct(sp['val_id']['XHop_Upd'])} {_fmt_pct(sp['ood_long_stream']['overall'])} "
                f"{_fmt_pct(sp['ood_supercap_stream']['overall'])} {_fmt_pct(sp['ood_unseen_ent']['overall'])} "
                f"{_fmt_pct(sp['ood_unseen_syntax']['overall'])} {_fmt_pct(sp['ood_3hop']['OOD_3Hop'])}"
            )
        else:
            runs: List[Dict[str, Any]] = []
            for seed in args.seeds:
                e = run_single_s4_run(
                    model_key,
                    seed,
                    train_pool,
                    fixed_splits,
                    args,
                    device,
                    run_sleep_sweep=False,
                    step_indexed_lr=True,
                )
                _atomic_write_json(out_dir / f"stage4b_{model_key}_seed{seed}.json", e)
                runs.append(e)
                sp = e["splits"]
                print(
                    f"{model_key:18s} {seed:4d} {e['steps']:6d} {e['peak_vram_mb']:6.0f}M "
                    f"{e['mem_kb_512']:4.0f}/{e['mem_kb_1536']:4.0f}/{e['mem_kb_2560']:4.0f} "
                    f"{_fmt_pct(sp['val_id']['overall'])} {_fmt_pct(sp['val_id']['XHop'])} "
                    f"{_fmt_pct(sp['val_id']['XHop_Upd'])} {_fmt_pct(sp['ood_long_stream']['overall'])} "
                    f"{_fmt_pct(sp['ood_supercap_stream']['overall'])} {_fmt_pct(sp['ood_unseen_ent']['overall'])} "
                    f"{_fmt_pct(sp['ood_unseen_syntax']['overall'])} {_fmt_pct(sp['ood_3hop']['OOD_3Hop'])}"
                )
            agg = _aggregate_multiseed_model(runs)
            _update_scoreboard(out_dir, "multiseed", model_key, agg, args)


if __name__ == "__main__":
    main()
