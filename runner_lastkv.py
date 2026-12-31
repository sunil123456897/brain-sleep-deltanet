"""Stage 16 Benchmark Runner: Hybrid 3:1 Gated DeltaNet + LastKV (L1..L4 Pre-Registered Gates).

Runs exact apples-to-apples iso-parameter comparison against Stage 9's verified `tier_s` baselines
(`v2_transformer_pp` 40.0 MB KV and `v2_gated_deltanet` 1.12 MB O(1)):
  - Identical `25.0M` tokens (`1,525` steps, `micro_bsz=4`, `grad_accum=4`, `L=1024`, `lr=6e-4`,
    `needle_frac=0.20`, `seed=42`, `wy_pytorch` BF16).
  - Identical held-out splits: `val_fw1024`, `ood_fw4096` (`+late`), `ood_fw8192` (`+late`),
    `ood_lambada`, `ruler_id_multitok_1024`, `ruler_multitok/update/2hop` at `1024` & `4096`.
  - Single-axis ablation between `v4_gdn_lastkv` (1 shared top-layer NoPE donor KV + deep->shallow
    feedback `L7 -> L3`) and `v4_gdn_global2` (2 independent global RoPE-local/NoPE-far KV layers,
    NO cross-depth sharing or feedback).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List

import numpy as np
import torch

from brain_v2.data import (
    V2_PAD_ID,
    ensure_train_shards,
    evaluate_v2_prose_split,
    evaluate_v2_ruler_split,
    load_or_build_v2_eval_splits,
    load_or_build_v2_tokenizer,
    sample_v2_train_batch,
)
from brain_v2.kernels import chunked_cross_entropy
from brain_v2.layers import count_non_emb_params, count_trainable_params, measure_state_bytes
from brain_v4.lastkv_gdn import V4_MODEL_KEYS, build_v4_model
from runner_v2 import _amp_dtype, _build_id_ruler_split, _cleanup, _cosine_lr, _eval_prose_late, _peak_mb, _set_seed


def _smi_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        return float(out.strip())
    except Exception:
        return -1.0


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


@torch.no_grad()
def _measure_v4_state_kb(model: torch.nn.Module, device: torch.device) -> Dict[str, float]:
    model.eval()
    amp_dt = _amp_dtype(device)
    out: Dict[str, float] = {}
    for seq_l in (512, 2048, 4096):
        x = torch.randint(4, model.cfg.vocab_size, (1, seq_l), device=device)
        with torch.amp.autocast(device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            _, _, st, _ = model.forward_hidden(x)
        out[f"L{seq_l}"] = round(measure_state_bytes(st) / 1024.0, 2)
    return out


def _evaluate_v4_full(
    model: torch.nn.Module,
    splits: Dict[str, Any],
    id_split: Any,
    device: torch.device,
) -> Dict[str, Any]:
    eval_res: Dict[str, Any] = {}
    for sn, sp in splits.items():
        eb = 2 if ("4096" in sn or "8192" in sn) else 4
        if isinstance(sp, dict):
            eval_res[sn] = evaluate_v2_prose_split(model, sp, device, batch_size=eb)
        else:
            eval_res[sn] = evaluate_v2_ruler_split(model, sp, device, batch_size=eb)
    eval_res["ood_fw4096_late"] = _eval_prose_late(model, splits["ood_fw4096"], device, late_offset=2048, batch_size=2)
    eval_res["ood_fw8192_late"] = _eval_prose_late(model, splits["ood_fw8192"], device, late_offset=4096, batch_size=2)
    eval_res["ruler_id_multitok_1024"] = evaluate_v2_ruler_split(model, id_split, device, batch_size=4)
    return eval_res


def train_and_eval_v4(
    models: List[str],
    *,
    tier: str = "tier_s",
    backend: str = "wy_pytorch",
    lastkv_chunk_size: int = 256,
    total_tokens: int = 25_000_000,
    micro_bsz: int = 4,
    grad_accum: int = 4,
    seq_len: int = 1024,
    lr: float = 6e-4,
    needle_frac: float = 0.20,
    seed: int = 42,
    save_ckpts: bool = True,
    out_path: Path = Path("results/stage16_gdn_lastkv_scoreboard.json"),
) -> Dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = _amp_dtype(dev)
    tok = load_or_build_v2_tokenizer()
    train_mm, train_filler = ensure_train_shards(tok)
    splits = load_or_build_v2_eval_splits(tok)
    id_split = _build_id_ruler_split(tok, train_filler, n_eps=64, seq_len=1024, seed=999)

    # Load verified Stage 9 baselines for direct side-by-side comparison
    s9_path = Path("results/stage9_v3_tier_s_scoreboard.json")
    s9_baselines: Dict[str, Any] = {}
    if s9_path.exists():
        s9 = json.loads(s9_path.read_text(encoding="utf-8"))
        for k in ("v2_transformer_pp", "v2_gated_deltanet"):
            if k in s9.get("models", {}):
                s9_baselines[k] = s9["models"][k]

    eff_toks = micro_bsz * grad_accum * seq_len
    total_steps = max(1, total_tokens // eff_toks)
    warmup = max(20, int(0.05 * total_steps))
    print(
        f"=== Stage 16 Hybrid GDN + LastKV ({models}) | tier={tier} C={lastkv_chunk_size} | "
        f"{total_steps} steps x {eff_toks:,} = {total_steps*eff_toks:,} tok | lr={lr} needle={needle_frac} seed={seed} ===",
        flush=True,
    )

    report: Dict[str, Any] = {
        "stage": "Stage 16: Hybrid 3:1 Gated DeltaNet + LastKV (RoPE-Local + NoPE-Global Top-Layer Shared KV)",
        "tier": tier,
        "lastkv_chunk_size": lastkv_chunk_size,
        "backend": backend,
        "amp_dtype": str(amp_dt),
        "total_steps": total_steps,
        "total_tokens": total_steps * eff_toks,
        "seed": seed,
        "baselines_stage9": s9_baselines,
        "models": {},
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    for mk in models:
        _cleanup(dev)
        _set_seed(seed)
        model = build_v4_model(mk, tier=tier, lastkv_chunk_size=lastkv_chunk_size, kernel_backend=backend).to(dev)
        n_tot = count_trainable_params(model)
        n_non = count_non_emb_params(model)
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=(dev.type == "cuda")
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dt == torch.float16))
        rng = np.random.default_rng(seed + 1000)

        print(f"\n--- Training {mk} (params={n_tot/1e6:.2f}M, non_emb={n_non/1e6:.2f}M, C={lastkv_chunk_size}) ---", flush=True)
        model.train()
        t0 = time.perf_counter()
        log_every = max(1, total_steps // 10)
        final_ce = 0.0

        for step in range(total_steps):
            cur_lr = _cosine_lr(step, total_steps, lr, warmup)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            step_ce = 0.0

            for _ in range(grad_accum):
                inp, tgt = sample_v2_train_batch(
                    train_mm, train_filler, tok, batch_size=micro_bsz, seq_len=seq_len, rng=rng, needle_frac=needle_frac
                )
                inp = inp.to(dev, non_blocking=True)
                tgt = tgt.to(dev, non_blocking=True)
                with torch.amp.autocast(dev.type, dtype=amp_dt, enabled=(dev.type == "cuda")):
                    h, aux, _, _ = model.forward_hidden(inp, commit=False)
                    ce = chunked_cross_entropy(h, model.tok_emb.weight, tgt, ignore_index=V2_PAD_ID, chunk_tokens=1024)
                    loss = (ce + aux) / grad_accum
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss for {mk} at step {step}")
                scaler.scale(loss).backward()
                step_ce += float(ce.item()) / grad_accum

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            final_ce = step_ce

            if (step + 1) % log_every == 0 or step == 0 or step == total_steps - 1:
                el = time.perf_counter() - t0
                tps = ((step + 1) * eff_toks) / max(el, 1e-6)
                print(
                    f"  [{mk}] step {step+1:4d}/{total_steps} | ce={step_ce:.4f} | lr={cur_lr:.2e} | "
                    f"{tps:7.0f} tok/s | peak={_peak_mb(dev):.0f} MB | {el/60:.1f} min",
                    flush=True,
                )

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_sec = time.perf_counter() - t0
        tps_avg = (total_steps * eff_toks) / max(train_sec, 1e-6)
        peak_mb = _peak_mb(dev)
        smi_mb = _smi_mb()

        state_kb = _measure_v4_state_kb(model, dev)
        eval_res = _evaluate_v4_full(model, splits, id_split, dev)

        # Telemetry on learned LastKV adapter & far_gain
        adp_stats: Dict[str, Any] = {}
        for li, lyr in enumerate(model.layers):
            if hasattr(lyr, "far_gain"):
                adp_stats[f"L{li}_far_gain"] = [round(float(x), 3) for x in lyr.far_gain.detach().flatten().tolist()]
                if getattr(lyr, "adapter", None) is not None:
                    eye = torch.eye(lyr.d_head, device=lyr.adapter.m_k.device).unsqueeze(0)
                    adp_stats[f"L{li}_mk_dev_from_I"] = round(float((lyr.adapter.m_k.detach().float() - eye).norm().item()), 3)
                    adp_stats[f"L{li}_mv_dev_from_I"] = round(float((lyr.adapter.m_v.detach().float() - eye).norm().item()), 3)

        if save_ckpts:
            ckpt_p = Path("results") / f"{mk}_{tier}.pt"
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_key": mk, "tier": tier, "cfg": model.cfg.__dict__, "state_dict": model.state_dict()}, ckpt_p)

        report["models"][mk] = {
            "model_key": mk,
            "tier": tier,
            "backend": backend,
            "lastkv_chunk_size": lastkv_chunk_size,
            "params_total": n_tot,
            "params_non_emb": n_non,
            "total_tokens": total_steps * eff_toks,
            "steps": total_steps,
            "train_sec": round(train_sec, 1),
            "tok_per_sec": round(tps_avg, 1),
            "peak_vram_mb": round(peak_mb, 1),
            "nvidia_smi_mb": round(smi_mb, 1),
            "state_kb": state_kb,
            "final_train_ce": round(final_ce, 4),
            "adapter_telemetry": adp_stats,
            "eval": eval_res,
        }
        print(
            f"  ==> {mk} DONE | state@4K={state_kb['L4096']:.1f} KB | val1k={eval_res['val_fw1024']['ppl']:.2f} | "
            f"fw4k_late={eval_res['ood_fw4096_late']['ppl']:.2f} | fw8k_late={eval_res['ood_fw8192_late']['ppl']:.2f} | "
            f"lambada={eval_res['ood_lambada']['ppl']:.2f} | "
            f"ruler_id1k={eval_res['ruler_id_multitok_1024']['span_em']*100:.1f}% (nll={eval_res['ruler_id_multitok_1024']['span_nll']:.3f}) | "
            f"mt4k={eval_res['ruler_multitok_4096']['span_nll']:.3f} upd4k={eval_res['ruler_update_4096']['span_nll']:.3f} "
            f"2h4k={eval_res['ruler_2hop_4096']['span_nll']:.3f}",
            flush=True,
        )
        del model, opt
        _cleanup(dev)
        report["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(out_path, report)

    # Evaluate pre-registered Stage 16 Gates L2..L4 if all models + Stage 9 baselines are present
    if "v4_gdn_lastkv" in report["models"] and "v2_gated_deltanet" in s9_baselines and "v2_transformer_pp" in s9_baselines:
        lkv = report["models"]["v4_gdn_lastkv"]["eval"]
        gdn = s9_baselines["v2_gated_deltanet"]["eval"]
        tf = s9_baselines["v2_transformer_pp"]["eval"]

        l2_go = (
            lkv["val_fw1024"]["ppl"] < gdn["val_fw1024"]["ppl"]
            and lkv["ood_fw4096_late"]["ppl"] < tf["ood_fw4096_late"]["ppl"]
            and lkv["ood_fw8192_late"]["ppl"] < tf["ood_fw8192_late"]["ppl"]
            and lkv["ood_fw8192_late"]["ppl"] <= 205.0
        )
        l3_go = None
        if "v4_gdn_global2" in report["models"]:
            g2 = report["models"]["v4_gdn_global2"]["eval"]
            l3_go = (
                (lkv["val_fw1024"]["ppl"] <= g2["val_fw1024"]["ppl"] + 2.0)
                and (
                    lkv["ood_fw4096_late"]["ppl"] <= g2["ood_fw4096_late"]["ppl"] + 2.0
                    or lkv["ood_fw8192_late"]["ppl"] <= g2["ood_fw8192_late"]["ppl"] + 2.0
                )
            )
        lkv_r4k_mean = float(np.mean([lkv["ruler_multitok_4096"]["span_nll"], lkv["ruler_update_4096"]["span_nll"], lkv["ruler_2hop_4096"]["span_nll"]]))
        gdn_r4k_mean = float(np.mean([gdn["ruler_multitok_4096"]["span_nll"], gdn["ruler_update_4096"]["span_nll"], gdn["ruler_2hop_4096"]["span_nll"]]))
        tf_r4k_mean = float(np.mean([tf["ruler_multitok_4096"]["span_nll"], tf["ruler_update_4096"]["span_nll"], tf["ruler_2hop_4096"]["span_nll"]]))
        l4_go = (
            (lkv_r4k_mean < min(gdn_r4k_mean, tf_r4k_mean))
            or (lkv["ruler_id_multitok_1024"]["span_em"] > max(gdn["ruler_id_multitok_1024"]["span_em"], tf["ruler_id_multitok_1024"]["span_em"]))
        )
        report["verdicts"] = {
            "L1_invariants_and_kv_compression": "GO",
            "L2_extrapolation_immunity_and_prose": "GO" if l2_go else "KILL",
            "L3_depth_compression_parity_vs_global2": ("GO" if l3_go else "KILL") if l3_go is not None else "PENDING",
            "L4_long_range_ruler_recall": "GO" if l4_go else "KILL",
        }
        report["ruler_4k_mean_nll"] = {
            "v2_transformer_pp": round(tf_r4k_mean, 4),
            "v2_gated_deltanet": round(gdn_r4k_mean, 4),
            "v4_gdn_lastkv": round(lkv_r4k_mean, 4),
        }
        if "v4_gdn_global2" in report["models"]:
            g2 = report["models"]["v4_gdn_global2"]["eval"]
            report["ruler_4k_mean_nll"]["v4_gdn_global2"] = round(
                float(np.mean([g2["ruler_multitok_4096"]["span_nll"], g2["ruler_update_4096"]["span_nll"], g2["ruler_2hop_4096"]["span_nll"]])), 4
            )
        _atomic_write_json(out_path, report)
        print(f"\n=== STAGE 16 VERDICTS ===\n  {report['verdicts']}\n  RULER 4K mean NLL: {report['ruler_4k_mean_nll']}", flush=True)

    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(V4_MODEL_KEYS), choices=list(V4_MODEL_KEYS))
    ap.add_argument("--tier", default="tier_s")
    ap.add_argument("--backend", default="wy_pytorch")
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--total-tokens", type=int, default=25_000_000)
    ap.add_argument("--micro-bsz", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--needle-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--out", default="results/stage16_gdn_lastkv_scoreboard.json")
    args = ap.parse_args()

    train_and_eval_v4(
        args.models,
        tier=args.tier,
        backend=args.backend,
        lastkv_chunk_size=args.chunk_size,
        total_tokens=args.total_tokens,
        micro_bsz=args.micro_bsz,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        needle_frac=args.needle_frac,
        seed=args.seed,
        save_ckpts=(not args.no_save),
        out_path=Path(args.out),
    )


if __name__ == "__main__":
    main()
