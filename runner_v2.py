"""Stage-7 BrainV2 benchmark, smoke-train, and full tournament runner."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import torch

from brain_v2.config import V2_MODEL_KEYS, get_tier_config
from brain_v2.data import (
    V2_PAD_ID,
    ensure_train_shards,
    evaluate_v2_prose_split,
    evaluate_v2_ruler_split,
    load_or_build_v2_eval_splits,
    load_or_build_v2_tokenizer,
    sample_v2_train_batch,
    _make_multitok_episode,
    V2RulerEpisode,
)
from brain_v2.kernels import chunk_gated_deltanet_wy, chunked_cross_entropy, naive_gated_deltanet
from brain_v2.layers import count_non_emb_params, count_trainable_params, measure_state_bytes
from brain_v2.models import build_v2_model


def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mb(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0


def _amp_dtype(device: torch.device) -> torch.dtype:
    if (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    ):
        return torch.bfloat16
    return torch.float16


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(warmup, 1))
    progress = float(step - warmup) / float(max(total_steps - warmup, 1))
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def bench_kernels(tier: str, device: torch.device) -> Dict[str, Any]:
    amp_dt = _amp_dtype(device)
    print(f"=== BrainV2 Kernel & Throughput Benchmark (tier={tier}, device={device}, amp={amp_dt}) ===", flush=True)
    report: Dict[str, Any] = {"tier": tier, "amp_dtype": str(amp_dt), "kernels": {}, "models": {}}

    # 1. Raw Gated DeltaNet kernel benchmark (B=4, H=5, L=1024, D=64)
    bsz, n_h, seq_l, d_k = 4, 5, 1024, 64
    q = torch.randn(bsz, n_h, seq_l, d_k, device=device, dtype=amp_dt, requires_grad=True)
    k = torch.nn.functional.normalize(torch.randn(bsz, n_h, seq_l, d_k, device=device), dim=-1).to(amp_dt).detach().requires_grad_(True)
    v = torch.randn(bsz, n_h, seq_l, d_k, device=device, dtype=amp_dt, requires_grad=True)
    beta = (torch.sigmoid(torch.randn(bsz, n_h, seq_l, device=device)) * 1.5).detach().requires_grad_(True)
    g = (-torch.nn.functional.softplus(torch.randn(bsz, n_h, seq_l, device=device) - 2.0) * 0.2).detach().requires_grad_(True)

    for backend in ("naive", "wy_pytorch", "wy_triton", "wy_compiled"):
        _cleanup(device)
        try:
            def _run_once():
                for t in (q, k, v, beta, g):
                    if t.grad is not None:
                        t.grad = None
                if backend == "naive":
                    o, _ = naive_gated_deltanet(q[:, :, :256], k[:, :, :256], v[:, :, :256], beta[:, :, :256], g[:, :, :256])
                else:
                    o, _ = chunk_gated_deltanet_wy(q, k, v, beta, g, chunk_size=64, backend=backend)
                o.float().sum().backward()

            # Warmup (2x)
            _run_once()
            _run_once()
            torch.cuda.synchronize(device)

            n_rep = 3 if backend == "naive" else 10
            t0 = time.perf_counter()
            for _ in range(n_rep):
                _run_once()
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) * 1000.0 / n_rep
            scaled_ms = ms * 4.0 if backend == "naive" else ms
            report["kernels"][backend] = {"ms_fwd_bwd_L1024": round(scaled_ms, 3), "peak_mb": round(_peak_mb(device), 1)}
            print(f"  kernel {backend:12s}: {scaled_ms:8.2f} ms (fwd+bwd L=1024{' [est from 256]' if backend=='naive' else ''}), peak={_peak_mb(device):.1f} MB", flush=True)
        except Exception as e:
            report["kernels"][backend] = {"error": f"{type(e).__name__}: {e}"}
            print(f"  kernel {backend:12s}: ERROR {type(e).__name__}: {e}", flush=True)

    # 2. Full model fwd+bwd microbenchmark across L=1024 (bsz=4) and L=4096 (bsz=1)
    best_backend = "wy_pytorch"
    if "ms_fwd_bwd_L1024" in report["kernels"].get("wy_triton", {}):
        if report["kernels"]["wy_triton"]["ms_fwd_bwd_L1024"] < report["kernels"]["wy_pytorch"]["ms_fwd_bwd_L1024"]:
            best_backend = "wy_triton"
    if "ms_fwd_bwd_L1024" in report["kernels"].get("wy_compiled", {}):
        cur_best = report["kernels"][best_backend]["ms_fwd_bwd_L1024"]
        if report["kernels"]["wy_compiled"]["ms_fwd_bwd_L1024"] < cur_best:
            best_backend = "wy_compiled"
    report["best_backend"] = best_backend
    print(f"  selected fastest backend: {best_backend}", flush=True)

    for mk in V2_MODEL_KEYS:
        report["models"][mk] = {}
        for seq_len, bsz in ((1024, 4), (4096, 1)):
            _cleanup(device)
            _set_seed(42)
            model = build_v2_model(mk, tier=tier, kernel_backend=best_backend).to(device)
            model.train()
            n_tot = count_trainable_params(model)
            n_non = count_non_emb_params(model)
            inp = torch.randint(4, model.cfg.vocab_size, (bsz, seq_len), device=device, dtype=torch.int64)
            tgt = torch.randint(4, model.cfg.vocab_size, (bsz, seq_len), device=device, dtype=torch.int64)

            def _step():
                model.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                    h, aux, st, _ = model.forward_hidden(inp, commit_last=False)
                    loss = chunked_cross_entropy(h, model.tok_emb.weight, tgt, ignore_index=V2_PAD_ID, chunk_tokens=1024) + aux
                loss.backward()
                return measure_state_bytes(st) / (1024.0 * bsz)

            state_kb = _step()
            _step()
            torch.cuda.synchronize(device)
            n_rep = 6
            t0 = time.perf_counter()
            for _ in range(n_rep):
                _step()
            torch.cuda.synchronize(device)
            dt = (time.perf_counter() - t0) / n_rep
            tps = (bsz * seq_len) / dt
            peak = _peak_mb(device)
            report["models"][mk][f"L{seq_len}"] = {
                "params_total": n_tot,
                "params_non_emb": n_non,
                "tok_per_sec": round(tps, 1),
                "ms_per_step": round(dt * 1000.0, 2),
                "peak_vram_mb": round(peak, 1),
                "state_kb_per_stream": round(state_kb, 2),
            }
            print(
                f"  {mk:24s} L={seq_len:4d} bsz={bsz} | params={n_tot/1e6:.2f}M (non_emb={n_non/1e6:.2f}M) | "
                f"{tps:8.0f} tok/s | {peak:6.1f} MB | state={state_kb:7.1f} KB/stream",
                flush=True,
            )
            del model
    return report


def smoke_train(
    tier: str,
    device: torch.device,
    *,
    steps: int = 10,
    micro_bsz: int = 4,
    grad_accum: int = 4,
    seq_len: int = 1024,
    tbptt_chunks: int = 1,
    backend: str = "wy_triton",
    models: List[str] | None = None,
) -> Dict[str, Any]:
    tok = load_or_build_v2_tokenizer()
    train_mm, train_filler = ensure_train_shards(tok)
    amp_dt = _amp_dtype(device)
    l_stream = seq_len * tbptt_chunks
    eff_toks = micro_bsz * grad_accum * l_stream
    print(
        f"=== BrainV2 Smoke Train ({steps} steps, tbptt={tbptt_chunks}x{seq_len}={l_stream}, "
        f"eff_bsz={micro_bsz*grad_accum}x{l_stream}={eff_toks:,} tok/step, backend={backend}, amp={amp_dt}) ===",
        flush=True,
    )
    out: Dict[str, Any] = {}
    for mk in (models or list(V2_MODEL_KEYS)):
        _cleanup(device)
        _set_seed(42)
        model = build_v2_model(mk, tier=tier, kernel_backend=backend).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.05, fused=(device.type == "cuda")
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dt == torch.float16))
        rng = np.random.default_rng(1234)
        model.train()
        losses: List[float] = []
        toks_done = 0
        t0 = None
        for s in range(steps + 2):
            if s == 2:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                toks_done = 0
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                inp_s, tgt_s = sample_v2_train_batch(
                    train_mm, train_filler, tok, batch_size=micro_bsz, seq_len=l_stream, rng=rng
                )
                inp_s = inp_s.to(device, non_blocking=True)
                tgt_s = tgt_s.to(device, non_blocking=True)
                state = None
                for ci in range(tbptt_chunks):
                    inp = inp_s[:, ci * seq_len : (ci + 1) * seq_len]
                    tgt = tgt_s[:, ci * seq_len : (ci + 1) * seq_len]
                    is_last = ci == tbptt_chunks - 1
                    with torch.amp.autocast(device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                        h, aux, state, _ = model.forward_hidden(
                            inp, state=state, commit=(tbptt_chunks > 1 or True), commit_last=(not is_last)
                        )
                        ce = chunked_cross_entropy(h, model.tok_emb.weight, tgt, ignore_index=V2_PAD_ID, chunk_tokens=1024)
                        loss = (ce + aux) / (grad_accum * tbptt_chunks)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss for {mk} at step {s} chunk {ci}")
                    scaler.scale(loss).backward()
                    step_loss += float(ce.item()) / (grad_accum * tbptt_chunks)
                    toks_done += int(inp.numel())
                    if not is_last:
                        state = model.detach_state(state)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(step_loss)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - (t0 if t0 is not None else time.perf_counter())
        tps = toks_done / dt
        eta_25m_min = (25_000_000 / max(tps, 1.0)) / 60.0
        peak = _peak_mb(device)
        out[mk] = {
            "params_total": count_trainable_params(model),
            "params_non_emb": count_non_emb_params(model),
            "loss_start": round(losses[0], 4),
            "loss_end": round(losses[-1], 4),
            "losses": [round(x, 4) for x in losses],
            "tok_per_sec": round(tps, 1),
            "peak_vram_mb": round(peak, 1),
            "eta_25m_min": round(eta_25m_min, 2),
        }
        print(
            f"  {mk:24s} | params={out[mk]['params_total']/1e6:.2f}M | loss {losses[0]:.3f} -> {losses[-1]:.3f} | "
            f"{tps:7.0f} tok/s | VRAM={peak:6.1f} MB | ETA(25M)={eta_25m_min:.1f} min",
            flush=True,
        )
        del model, opt
    return out


def _build_id_ruler_split(tok, train_filler: np.ndarray, n_eps: int = 64, seq_len: int = 1024, seed: int = 999) -> V2RulerEpisode:
    rng = np.random.default_rng(seed)
    seqs, starts, lens, gaps = [], [], [], []
    for _ in range(n_eps):
        s, st, ln, _, gap = _make_multitok_episode(tok, train_filler, seq_len, rng, kind="multitok", pool="train")
        seqs.append(s)
        starts.append(st)
        lens.append(ln)
        gaps.append(gap)
    arr = torch.tensor(seqs, dtype=torch.int64)
    return V2RulerEpisode(
        inputs=arr[:, :-1].contiguous(),
        targets=arr[:, 1:].contiguous(),
        span_starts=torch.tensor(starts, dtype=torch.int64),
        span_lens=torch.tensor(lens, dtype=torch.int64),
        stale_tokens=torch.zeros((n_eps, 1), dtype=torch.int64),
        gaps=torch.tensor(gaps, dtype=torch.int64),
        is_update=False,
        split_type="multitok_id",
    )


@torch.no_grad()
def _eval_prose_late(
    model: torch.nn.Module,
    split: Dict[str, Any],
    device: torch.device,
    *,
    late_offset: int,
    batch_size: int = 2,
    sleep_steps: int | None = None,
) -> Dict[str, float]:
    model.eval()
    inp_all = split["inputs"]
    tgt_all = split["targets"]
    n_tot = inp_all.shape[0]
    loss_sum = 0.0
    tok_sum = 0
    for st in range(0, n_tot, batch_size):
        en = min(st + batch_size, n_tot)
        inp = inp_all[st:en].to(device)
        tgt = tgt_all[st:en, late_offset:].to(device)
        with torch.amp.autocast(device.type, dtype=_amp_dtype(device), enabled=(device.type == "cuda")):
            h, _, _, _ = model.forward_hidden(inp, sleep_steps=sleep_steps)
            loss = chunked_cross_entropy(h[:, late_offset:, :], model.tok_emb.weight, tgt, ignore_index=V2_PAD_ID, chunk_tokens=1024)
        cnt = int((tgt != V2_PAD_ID).sum().item())
        loss_sum += float(loss.item()) * cnt
        tok_sum += cnt
    mean_nll = loss_sum / max(tok_sum, 1)
    return {"nll": mean_nll, "ppl": float(np.exp(min(mean_nll, 20.0))), "tokens": tok_sum}


@torch.no_grad()
def _eval_prose_mem(model, split, device, *, batch_size=2, memory_enabled=False, sleep_steps=0):
    model.eval()
    inp_all, tgt_all = split["inputs"], split["targets"]
    loss_sum = 0.0
    tok_sum = 0
    for st in range(0, inp_all.shape[0], batch_size):
        en = min(st + batch_size, inp_all.shape[0])
        inp, tgt = inp_all[st:en].to(device), tgt_all[st:en].to(device)
        with torch.amp.autocast(device.type, dtype=_amp_dtype(device), enabled=(device.type == "cuda")):
            h, _, _, _ = model.forward_hidden(inp, sleep_steps=sleep_steps, memory_enabled=memory_enabled)
            loss = chunked_cross_entropy(h, model.tok_emb.weight, tgt, ignore_index=V2_PAD_ID, chunk_tokens=1024)
        cnt = int((tgt != V2_PAD_ID).sum().item())
        loss_sum += float(loss.item()) * cnt
        tok_sum += cnt
    nll = loss_sum / max(tok_sum, 1)
    return {"nll": nll, "ppl": float(np.exp(min(nll, 20.0))), "tokens": tok_sum}


@torch.no_grad()
def _eval_ruler_mem(model, ep: V2RulerEpisode, device, *, batch_size=2, memory_enabled=False, sleep_steps=0):
    model.eval()
    n_tot = ep.inputs.shape[0]
    exact_hits = 0
    span_nll_sum = 0.0
    span_tok_sum = 0
    stale_hits = 0
    beats_stale = 0
    for st in range(0, n_tot, batch_size):
        en = min(st + batch_size, n_tot)
        inp, tgt = ep.inputs[st:en].to(device), ep.targets[st:en].to(device)
        with torch.amp.autocast(device.type, dtype=_amp_dtype(device), enabled=(device.type == "cuda")):
            h, _, _, _ = model.forward_hidden(inp, sleep_steps=sleep_steps, memory_enabled=memory_enabled)
            for bi in range(en - st):
                gi = st + bi
                sp0 = int(ep.span_starts[gi].item())
                slen = int(ep.span_lens[gi].item())
                logits = torch.nn.functional.linear(
                    h[bi, sp0 : sp0 + slen].to(model.tok_emb.weight.dtype), model.tok_emb.weight
                ).float()
                lp = torch.nn.functional.log_softmax(logits, dim=-1)
                preds = lp.argmax(dim=-1)
                t_sp = tgt[bi, sp0 : sp0 + slen]
                if bool((preds == t_sp).all().item()):
                    exact_hits += 1
                span_nll_sum += float((-lp.gather(-1, t_sp.unsqueeze(-1)).squeeze(-1)).sum().item())
                span_tok_sum += slen
                if ep.is_update:
                    stale_seq = ep.stale_tokens[gi]
                    stale_seq = stale_seq[stale_seq != 0].to(device)
                    if len(stale_seq) > 0:
                        if int(preds[0].item()) == int(stale_seq[0].item()) and int(preds[0].item()) != int(t_sp[0].item()):
                            stale_hits += 1
                        if float(lp[0, int(t_sp[0].item())].item()) > float(lp[0, int(stale_seq[0].item())].item()):
                            beats_stale += 1
    res = {
        "span_em": exact_hits / max(n_tot, 1),
        "span_nll": span_nll_sum / max(span_tok_sum, 1),
        "mean_span_len": span_tok_sum / max(n_tot, 1),
        "min_gap": float(ep.gaps.min().item()),
    }
    if ep.is_update:
        res["stale_rate"] = stale_hits / max(n_tot, 1)
        res["beats_stale"] = beats_stale / max(n_tot, 1)
    return res


def _evaluate_model_full(
    model: torch.nn.Module,
    mk: str,
    splits: Dict[str, Any],
    id_split: V2RulerEpisode,
    device: torch.device,
    *,
    id_split_4k: V2RulerEpisode | None = None,
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, float]]:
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
    if id_split_4k is not None:
        eval_res["ruler_id_multitok_4096"] = evaluate_v2_ruler_split(model, id_split_4k, device, batch_size=2)

    sleep_sweep: Dict[str, Any] = {}
    counterfactual_ab: Dict[str, Any] = {}
    if getattr(model, "supports_sleep", False):
        sweep_splits = ("ood_fw4096", "ood_fw8192", "ruler_multitok_4096", "ruler_update_4096", "ruler_2hop_4096")
        mem_off_row: Dict[str, Any] = {}
        for sn in sweep_splits:
            sp = splits[sn]
            if isinstance(sp, dict):
                mem_off_row[sn] = _eval_prose_mem(model, sp, device, batch_size=2, memory_enabled=False, sleep_steps=0)
            else:
                mem_off_row[sn] = _eval_ruler_mem(model, sp, device, batch_size=2, memory_enabled=False, sleep_steps=0)
        sleep_sweep["mem_off"] = mem_off_row
        print(
            f"[{mk} mem_off] fw4096={mem_off_row['ood_fw4096']['ppl']:.2f} "
            f"fw8192={mem_off_row['ood_fw8192']['ppl']:.2f} "
            f"mt4k_nll={mem_off_row['ruler_multitok_4096']['span_nll']:.3f} "
            f"upd4k_beats={mem_off_row['ruler_update_4096']['beats_stale']:.3f}",
            flush=True,
        )

        for ns in (0, 1, 2, 4, 8):
            s_row: Dict[str, Any] = {}
            for sn in sweep_splits:
                sp = splits[sn]
                if isinstance(sp, dict):
                    s_row[sn] = evaluate_v2_prose_split(model, sp, device, batch_size=2, sleep_steps=ns)
                else:
                    s_row[sn] = evaluate_v2_ruler_split(model, sp, device, batch_size=2, sleep_steps=ns)
            sleep_sweep[f"N{ns}"] = s_row
            print(
                f"[{mk} sleep N={ns}] fw4096={s_row['ood_fw4096']['ppl']:.2f} "
                f"fw8192={s_row['ood_fw8192']['ppl']:.2f} "
                f"mt4k_nll={s_row['ruler_multitok_4096']['span_nll']:.3f} "
                f"upd4k_beats={s_row['ruler_update_4096']['beats_stale']:.3f}",
                flush=True,
            )

        model.eval()
        with torch.no_grad():
            for tag, src in (
                ("ruler_multitok_4096", splits["ruler_multitok_4096"].inputs[:8].to(device)),
                ("ood_fw4096", splits["ood_fw4096"]["inputs"][:8].to(device)),
            ):
                with torch.amp.autocast(device.type, dtype=_amp_dtype(device), enabled=(device.type == "cuda")):
                    _, _, st0, _ = model.forward_hidden(src, sleep_steps=0)
                    _, _, st2, _ = model.forward_hidden(src, sleep_steps=2)
                    _, _, st8, _ = model.forward_hidden(src, sleep_steps=8)
                    st_ad, info_ad = model.sleep_consolidate(st0, max_sleep_steps=8, adaptive=True)

                def _extract_slow_tensors(st_obj: Any) -> List[torch.Tensor]:
                    if hasattr(st_obj, "sleep_mem"):
                        return [st_obj.sleep_mem.m_neo]
                    return [ls.s_slow for ls in st_obj.layers if hasattr(ls, "s_slow")]

                def _mnorm_list(ts: List[torch.Tensor]) -> float:
                    return float(sum(t.float().flatten(1).norm(dim=1).mean().item() for t in ts))

                def _diff_norm_list(ts_a: List[torch.Tensor], ts_b: List[torch.Tensor]) -> float:
                    return float(sum((a.float() - b.float()).flatten(1).norm(dim=1).mean().item() for a, b in zip(ts_a, ts_b)))

                def _max_hnorm_list(ts: List[torch.Tensor]) -> float:
                    return float(max(t.float().flatten(-2).norm(dim=-1).max().item() for t in ts))

                t0_l = _extract_slow_tensors(st0)
                t2_l = _extract_slow_tensors(st2)
                t8_l = _extract_slow_tensors(st8)
                tad_l = _extract_slow_tensors(st_ad)

                entry_ab: Dict[str, Any] = {
                    "s_slow_norm_N0": round(_mnorm_list(t0_l), 4),
                    "s_slow_norm_N2": round(_mnorm_list(t2_l), 4),
                    "s_slow_norm_N8": round(_mnorm_list(t8_l), 4),
                    "s_slow_norm_adaptive": round(_mnorm_list(tad_l), 4),
                    "delta_N2_vs_N0": round(_diff_norm_list(t2_l, t0_l), 4),
                    "delta_N8_vs_N2": round(_diff_norm_list(t8_l, t2_l), 4),
                    "delta_adaptive_vs_N0": round(_diff_norm_list(tad_l, t0_l), 4),
                    "max_head_norm_N8": round(_max_hnorm_list(t8_l), 4),
                    "max_head_norm_adaptive": round(_max_hnorm_list(tad_l), 4),
                    "adaptive_steps_run": info_ad["steps_run"],
                    "adaptive_err_trace": [round(x, 5) for x in info_ad["err_trace"]],
                    "norm_cap_head": getattr(model.cfg, "v3_norm_cap_head", model.cfg.norm_cap_head),
                }
                if hasattr(model, "get_last_mix_means"):
                    entry_ab["in_layer_mix_means"] = model.get_last_mix_means()
                counterfactual_ab[tag] = entry_ab

    mem_kb: Dict[str, float] = {}
    model.eval()
    with torch.no_grad():
        for ml in (512, 2048, 4096):
            x_m = torch.randint(4, model.cfg.vocab_size, (1, ml), device=device, dtype=torch.int64)
            with torch.amp.autocast(device.type, dtype=_amp_dtype(device), enabled=(device.type == "cuda")):
                _, _, st_m, _ = model.forward_hidden(x_m)
            mem_kb[f"L{ml}"] = round(measure_state_bytes(st_m) / 1024.0, 2)
    return eval_res, sleep_sweep, counterfactual_ab, mem_kb


def eval_only_baselines(args: argparse.Namespace, device: torch.device) -> None:
    tok = load_or_build_v2_tokenizer()
    _, train_filler = ensure_train_shards(tok)
    splits = load_or_build_v2_eval_splits(tok)
    id_split = _build_id_ruler_split(tok, train_filler)
    out_dir = Path(args.out_dir)
    sb_name = args.scoreboard_name or f"stage7b_{args.tier}_scoreboard.json"
    sb_path = out_dir / sb_name
    sb = json.loads(sb_path.read_text(encoding="utf-8")) if sb_path.exists() else {"tier": args.tier, "models": {}}

    ref_sb_path = out_dir / f"stage7b_{args.tier}_scoreboard.json"
    ref_sb = json.loads(ref_sb_path.read_text(encoding="utf-8")) if ref_sb_path.exists() else {"models": {}}

    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    for mk in keys:
        _cleanup(device)
        ck_path = out_dir / f"{mk}_{args.tier}.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = build_v2_model(mk, tier=args.tier, kernel_backend=args.backend).to(device)
        model.load_state_dict(ck["state_dict"])
        eval_res, sleep_sweep, counterfactual_ab, mem_kb = _evaluate_model_full(model, mk, splits, id_split, device)
        base_entry = dict(ref_sb.get("models", {}).get(mk, {}))
        base_entry.update({
            "model_key": mk,
            "tier": args.tier,
            "params_total": count_trainable_params(model),
            "params_non_emb": count_non_emb_params(model),
            "state_kb": mem_kb,
            "eval": eval_res,
            "sleep_sweep": sleep_sweep,
            "counterfactual_ab": counterfactual_ab,
        })
        sb["updated_at"] = datetime.now(timezone.utc).isoformat()
        sb["models"][mk] = base_entry
        _atomic_write_json(sb_path, sb)
        print(
            f"[eval_only {mk}] fw4k_late={eval_res['ood_fw4096_late']['ppl']:.2f} "
            f"fw8k_late={eval_res['ood_fw8192_late']['ppl']:.2f} "
            f"id_mt1k_em={eval_res['ruler_id_multitok_1024']['span_em']:.3f} "
            f"id_mt1k_nll={eval_res['ruler_id_multitok_1024']['span_nll']:.3f}",
            flush=True,
        )
        del model


def train_and_eval(args: argparse.Namespace, device: torch.device) -> None:
    tok = load_or_build_v2_tokenizer()
    train_mm, train_filler = ensure_train_shards(tok)
    splits = load_or_build_v2_eval_splits(tok)
    id_split = _build_id_ruler_split(tok, train_filler, n_eps=64, seq_len=1024, seed=999)
    id_split_4k = _build_id_ruler_split(tok, train_filler, n_eps=32, seq_len=4096, seed=1099)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    sb_name = args.scoreboard_name or f"stage7b_{args.tier}_scoreboard.json"
    sb_path = out_dir / sb_name
    sb = json.loads(sb_path.read_text(encoding="utf-8")) if sb_path.exists() else {"tier": args.tier, "models": {}}

    amp_dt = _amp_dtype(device)
    tbptt_chunks = max(1, int(args.tbptt_chunks))
    l_stream = args.seq_len * tbptt_chunks

    for mk in keys:
        _cleanup(device)
        _set_seed(args.seed)
        model = build_v2_model(mk, tier=args.tier, kernel_backend=args.backend).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=(device.type == "cuda")
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dt == torch.float16))
        rng = np.random.default_rng(args.seed + 777)
        toks_per_step = args.micro_bsz * args.grad_accum * l_stream
        total_steps = max(1, args.total_tokens // toks_per_step)
        warmup = max(20, int(0.05 * total_steps))

        model.train()
        t0 = time.perf_counter()
        last_losses: List[float] = []
        for step in range(total_steps):
            lr_now = _cosine_lr(step, total_steps, args.lr, warmup)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            step_ce = 0.0
            for _ in range(args.grad_accum):
                inp_s, tgt_s = sample_v2_train_batch(
                    train_mm, train_filler, tok, batch_size=args.micro_bsz, seq_len=l_stream, rng=rng, needle_frac=args.needle_frac
                )
                inp_s = inp_s.to(device, non_blocking=True)
                tgt_s = tgt_s.to(device, non_blocking=True)
                state = None
                for ci in range(tbptt_chunks):
                    inp = inp_s[:, ci * args.seq_len : (ci + 1) * args.seq_len]
                    tgt = tgt_s[:, ci * args.seq_len : (ci + 1) * args.seq_len]
                    is_last = ci == tbptt_chunks - 1
                    with torch.amp.autocast(device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                        h, aux, state, _ = model.forward_hidden(
                            inp, state=state, commit=True, commit_last=(not is_last)
                        )
                        ce = chunked_cross_entropy(h, model.tok_emb.weight, tgt, ignore_index=V2_PAD_ID, chunk_tokens=1024)
                        loss = (ce + aux) / (args.grad_accum * tbptt_chunks)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss for {mk} at step {step} chunk {ci}")
                    scaler.scale(loss).backward()
                    step_ce += float(ce.item()) / (args.grad_accum * tbptt_chunks)
                    if not is_last:
                        state = model.detach_state(state)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            last_losses.append(step_ce)
            if len(last_losses) > 50:
                last_losses.pop(0)
            if (step + 1) % 100 == 0 or step == 0 or (step + 1) == total_steps:
                dt = time.perf_counter() - t0
                tps = ((step + 1) * toks_per_step) / max(dt, 1e-6)
                print(f"[{mk}] step {step+1}/{total_steps} | ce={np.mean(last_losses):.3f} | lr={lr_now:.2e} | {tps:.0f} tok/s", flush=True)

        torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t0
        peak_mb = _peak_mb(device)

        eval_res, sleep_sweep, counterfactual_ab, mem_kb = _evaluate_model_full(
            model, mk, splits, id_split, device, id_split_4k=id_split_4k
        )

        entry = {
            "model_key": mk,
            "tier": args.tier,
            "backend": args.backend,
            "tbptt_chunks": tbptt_chunks,
            "seq_len": args.seq_len,
            "l_stream": l_stream,
            "params_total": count_trainable_params(model),
            "params_non_emb": count_non_emb_params(model),
            "total_tokens": total_steps * toks_per_step,
            "steps": total_steps,
            "train_sec": round(train_sec, 1),
            "tok_per_sec": round((total_steps * toks_per_step) / max(train_sec, 1e-6), 1),
            "peak_vram_mb": round(peak_mb, 1),
            "state_kb": mem_kb,
            "final_train_ce": round(float(np.mean(last_losses)), 4),
            "eval": eval_res,
            "sleep_sweep": sleep_sweep,
            "counterfactual_ab": counterfactual_ab,
        }
        sb["updated_at"] = datetime.now(timezone.utc).isoformat()
        sb["models"][mk] = entry
        _atomic_write_json(sb_path, sb)

        suffix = f"_tbptt{tbptt_chunks}" if tbptt_chunks > 1 else ""
        ckpt_path = out_dir / f"{mk}_{args.tier}{suffix}.pt"
        torch.save({"cfg": model.cfg, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, ckpt_path)
        del model, opt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tier", default="tier_s")
    p.add_argument("--backend", default="wy_triton")
    p.add_argument("--models", default=",".join(V2_MODEL_KEYS))
    p.add_argument("--bench-kernels", action="store_true")
    p.add_argument("--smoke-train", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval-only-baselines", action="store_true")
    p.add_argument("--scoreboard-name", default="")
    p.add_argument("--micro-bsz", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--tbptt-chunks", type=int, default=1)
    p.add_argument("--total-tokens", type=int, default=25_000_000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--needle-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        props = torch.cuda.get_device_properties(device)
        print(
            f"[runner_v2] GPU: {props.name} ({props.total_memory / (1024**3):.1f} GB VRAM) | amp={_amp_dtype(device)}",
            flush=True,
        )
    if args.bench_kernels:
        res = bench_kernels(args.tier, device)
        _atomic_write_json(Path(args.out_dir) / f"v2_bench_{args.tier}.json", res)
    if args.smoke_train:
        keys = [k.strip() for k in args.models.split(",") if k.strip()]
        res = smoke_train(
            args.tier, device, micro_bsz=args.micro_bsz, grad_accum=args.grad_accum,
            seq_len=args.seq_len, tbptt_chunks=args.tbptt_chunks, backend=args.backend, models=keys,
        )
        _atomic_write_json(Path(args.out_dir) / f"v2_smoke_{args.tier}.json", res)
    if args.eval_only_baselines:
        eval_only_baselines(args, device)
    if args.train:
        train_and_eval(args, device)


if __name__ == "__main__":
    main()
