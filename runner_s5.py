"""Sequential Stage-5 runner: syntax-invariant prose models, L=5120 extreme, and multi-seed showdown."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from arena_s3 import (
    ProseEpisodeBatch,
    Q_TYPE_OOD_3HOP,
    Q_TYPE_RET,
    Q_TYPE_UPD,
    Q_TYPE_XHOP,
    Q_TYPE_XHOP_UPD,
    S3_EVAL_SPLITS,
    S3_N_REL,
    S3_PAD_ID,
    S3_TRAIN_SEED,
    S3_W2I,
    UNSEEN_FACT_TEMPLATES,
    UNSEEN_UPDATE_FRAMES,
    V_ENT,
    _compile_pattern,
    _match_pattern,
    _parse_question,
    generate_s3_batch,
    get_s3_split,
    sample_s3_train_pool,
)
from common import BaseProseBrainModel, HopfieldLateralScanReaderV2, count_trainable_params
from models import S5_MODEL_KEYS, load_s5_model
from runner import (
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
    _eval_batch_for,
    evaluate_s3_split,
    measure_stream_mem_kb,
    measure_stream_ms,
)

S5_SLEEP_SWEEP = (0, 1, 2, 4, 8)
S5_EVAL_SPLITS = tuple(S3_EVAL_SPLITS) + ("ood_extreme_5120",)
S5_HOPFIELD_SPLITS = ("val_id", "ood_supercap_stream", "ood_3hop", "ood_extreme_5120")
S5_SLEEP_SPLITS = ("val_id", "ood_long_stream", "ood_supercap_stream", "ood_extreme_5120")
S5_HOPFIELD_MODES = ("learned", "off", "beta32")
S5_QREL_SPLITS = ("val_id", "ood_unseen_syntax", "ood_3hop")

_UNSEEN_FACT_TPL_PATS = [
    (r, ti, _compile_pattern(tpl))
    for r in range(S3_N_REL)
    for ti, tpl in enumerate(UNSEEN_FACT_TEMPLATES[r])
]
_UNSEEN_UPD_FRAME_PATS = [
    (fi, _compile_pattern(tpl.replace("{fact}", "").strip()))
    for fi, tpl in enumerate(UNSEEN_UPDATE_FRAMES)
]


def _s5_eval_batch_for(split: ProseEpisodeBatch, eval_batch_size: int, uses_full_context: bool) -> int:
    stream_len = split.stream_tokens.shape[1]
    if stream_len >= 5120:
        return min(eval_batch_size, 16)
    if stream_len >= 2560 and not uses_full_context:
        return min(eval_batch_size, 32)
    return _eval_batch_for(split, eval_batch_size, uses_full_context)


def _find_qreader_v2(model: BaseProseBrainModel) -> HopfieldLateralScanReaderV2 | None:
    for mod in model.modules():
        if isinstance(mod, HopfieldLateralScanReaderV2):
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
        for mode in S5_HOPFIELD_MODES:
            model.cleanup_mode = mode
            rec: Dict[str, Any] = {}
            for sn in S5_HOPFIELD_SPLITS:
                sp = fixed_splits[sn]
                m_s, _ = evaluate_s3_split(
                    model,
                    sp,
                    device,
                    batch_size=_s5_eval_batch_for(sp, args.eval_batch_size, bool(model.uses_full_context)),
                    sleep_steps=args.eval_sleep_steps,
                    max_hops=3,
                )
                rec[sn] = m_s
            ablation[mode] = rec
    finally:
        model.cleanup_mode = prev_mode
    return ablation


def _parse_unseen_fact_with_tpl(toks: List[int]) -> Tuple[int, int, int, int] | None:
    for r, ti, pat in _UNSEEN_FACT_TPL_PATS:
        m = _match_pattern(toks, pat)
        if m is not None:
            return m["s"], r, m["o"], ti
    return None


def _parse_unseen_upd_with_tpl(toks: List[int]) -> Tuple[int, int, int, int, int] | None:
    for fi, fpat in _UNSEEN_UPD_FRAME_PATS:
        if len(toks) > len(fpat):
            m = _match_pattern(toks[: len(fpat)], fpat)
            if m is not None:
                parsed = _parse_unseen_fact_with_tpl(toks[len(fpat) :])
                if parsed is not None:
                    fs, fr, fo, ti = parsed
                    if "s" in m and m["s"] != fs:
                        return None
                    return fs, fr, fo, ti, fi
    return None


@torch.no_grad()
def _eval_unseen_syntax_templates(
    model: BaseProseBrainModel,
    split: ProseEpisodeBatch,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    model.eval()
    n_total = split.stream_tokens.shape[0]
    bs = _s5_eval_batch_for(split, args.eval_batch_size, bool(model.uses_full_context))
    preds_all: List[np.ndarray] = []
    for start in range(0, n_total, bs):
        end = min(start + bs, n_total)
        with _autocast_ctx(device):
            logits, _, _, _ = model.forward_stream(
                split.stream_tokens[start:end].to(device, non_blocking=True),
                split.query_tokens[start:end].to(device, non_blocking=True),
                sleep_steps=args.eval_sleep_steps,
                max_hops=3,
            )
        preds_all.append(logits.float().argmax(dim=-1).cpu().numpy())
    preds_np = np.concatenate(preds_all, axis=0)

    stream_np = split.stream_tokens.numpy()
    q_np = split.query_tokens.numpy()
    tgt_np = split.targets.numpy()
    stale_np = split.stale_targets.numpy()
    qt_np = split.q_types.numpy()
    dot_id = S3_W2I["."]

    ret_ok = [0, 0, 0, 0]
    ret_tot = [0, 0, 0, 0]
    upd_ok = [0, 0, 0, 0]
    upd_st = [0, 0, 0, 0]
    upd_tot = [0, 0, 0, 0]
    frame_ok = [0, 0]
    frame_st = [0, 0]
    frame_tot = [0, 0]

    for b in range(n_total):
        row = stream_np[b]
        end_np = len(row)
        while end_np > 0 and int(row[end_np - 1]) == S3_PAD_ID:
            end_np -= 1
        fact_tpl: Dict[Tuple[int, int], int] = {}
        upd_info: Dict[Tuple[int, int], Tuple[int, int]] = {}
        pos = 0
        while pos < end_np:
            end = pos
            while end < end_np and int(row[end]) != dot_id:
                end += 1
            sent = [int(x) for x in row[pos : end + 1]]
            pf = _parse_unseen_fact_with_tpl(sent)
            if pf is not None:
                fact_tpl[(pf[0], pf[1])] = pf[3]
            else:
                pu = _parse_unseen_upd_with_tpl(sent)
                if pu is not None:
                    upd_info[(pu[0], pu[1])] = (pu[3], pu[4])
            pos = end + 1

        for qi in range(q_np.shape[1]):
            qt = int(qt_np[b, qi])
            if qt not in (Q_TYPE_RET, Q_TYPE_UPD):
                continue
            subj, rels = _parse_question(q_np[b, qi], unseen_syntax=True)
            key = (subj, rels[0])
            hit = int(preds_np[b, qi] == tgt_np[b, qi])
            if qt == Q_TYPE_RET and key in fact_tpl:
                ti = fact_tpl[key]
                ret_ok[ti] += hit
                ret_tot[ti] += 1
            elif qt == Q_TYPE_UPD and key in upd_info:
                ti, fi = upd_info[key]
                st_hit = int(stale_np[b, qi] >= 0 and preds_np[b, qi] == stale_np[b, qi])
                upd_ok[ti] += hit
                upd_st[ti] += st_hit
                upd_tot[ti] += 1
                frame_ok[fi] += hit
                frame_st[fi] += st_hit
                frame_tot[fi] += 1

    out: Dict[str, Any] = {}
    for ti in range(4):
        out[f"tpl{ti}_ret_acc"] = ret_ok[ti] / max(ret_tot[ti], 1)
        out[f"tpl{ti}_ret_count"] = int(ret_tot[ti])
        out[f"tpl{ti}_upd_acc"] = upd_ok[ti] / max(upd_tot[ti], 1)
        out[f"tpl{ti}_upd_stale"] = upd_st[ti] / max(upd_tot[ti], 1)
        out[f"tpl{ti}_upd_count"] = int(upd_tot[ti])
    for fi in range(2):
        out[f"upd_frame{fi}_acc"] = frame_ok[fi] / max(frame_tot[fi], 1)
        out[f"upd_frame{fi}_stale"] = frame_st[fi] / max(frame_tot[fi], 1)
        out[f"upd_frame{fi}_count"] = int(frame_tot[fi])
    return out


@torch.no_grad()
def _eval_q_reader_total_rel(
    model: BaseProseBrainModel,
    fixed_splits: Dict[str, ProseEpisodeBatch],
    device: torch.device,
) -> Dict[str, Any] | None:
    reader = _find_qreader_v2(model)
    if reader is None:
        return None
    model.eval()
    reader.eval()

    def _zero_read(u: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(u)

    out: Dict[str, Any] = {}
    for sn in S5_QREL_SPLITS:
        sp = fixed_splits[sn]
        q_t = sp.query_tokens.to(device, non_blocking=True)
        qt_np = sp.q_types.numpy()
        trels: List[np.ndarray] = []
        for start in range(0, q_t.shape[0], 64):
            end = min(start + 64, q_t.shape[0])
            with _autocast_ctx(device):
                _, tr = reader(
                    q_t[start:end],
                    model.embedder,  # type: ignore[attr-defined]
                    _zero_read,
                    max_hops=1,
                    cleanup_mode="learned",
                    return_stats=True,
                )
            trels.append(tr.float().cpu().numpy())
        tr_np = np.concatenate(trels, axis=0)
        m_1h = (qt_np == Q_TYPE_RET) | (qt_np == Q_TYPE_UPD)
        m_2h = (qt_np == Q_TYPE_XHOP) | (qt_np == Q_TYPE_XHOP_UPD)
        m_3h = qt_np == Q_TYPE_OOD_3HOP
        rec: Dict[str, float | None] = {
            "1hop": float(tr_np[m_1h].mean()) if m_1h.any() else None,
            "2hop": float(tr_np[m_2h].mean()) if m_2h.any() else None,
            "3hop": float(tr_np[m_3h].mean()) if m_3h.any() else None,
        }
        out[sn] = rec
    return out


def _get_state_tensor(mem_state: Any, field: str) -> torch.Tensor | None:
    if isinstance(mem_state, dict):
        val = mem_state.get(field)
        return val if isinstance(val, torch.Tensor) else None
    val = getattr(mem_state, field, None)
    return val if isinstance(val, torch.Tensor) else None


@torch.no_grad()
def _eval_counterfactual_ab(
    model: BaseProseBrainModel,
    fixed_splits: Dict[str, ProseEpisodeBatch],
    device: torch.device,
) -> Dict[str, Any] | None:
    if not model.supports_sleep_scaling:
        return None
    model.eval()
    out: Dict[str, Any] = {}
    for sn, n_ep in (("val_id", 32), ("ood_supercap_stream", 16)):
        sp = fixed_splits[sn]
        s_t = sp.stream_tokens[:n_ep].to(device)
        q_t = sp.query_tokens[:n_ep].to(device)
        with _autocast_ctx(device):
            _, _, mem0, _ = model.forward_stream(s_t, q_t, sleep_steps=0, max_hops=3)
            _, _, mem2, _ = model.forward_stream(s_t, q_t, sleep_steps=2, max_hops=3)
        hip0 = _get_state_tensor(mem0, "m_hip")
        hip2 = _get_state_tensor(mem2, "m_hip")
        neo2 = _get_state_tensor(mem2, "m_neo")
        rec: Dict[str, float | None] = {
            "m_hip_norm_n0": float(hip0.float().flatten(1).norm(dim=1).mean().item()) if hip0 is not None else None,
            "m_hip_norm_n2": float(hip2.float().flatten(1).norm(dim=1).mean().item()) if hip2 is not None else None,
            "delta_m_hip_l2": (
                float((hip2.float() - hip0.float()).flatten(1).norm(dim=1).mean().item())
                if (hip0 is not None and hip2 is not None)
                else None
            ),
            "m_neo_norm_n2": float(neo2.float().flatten(1).norm(dim=1).mean().item()) if neo2 is not None else None,
        }
        out[sn] = rec
    return out


def _mean_std_sample(vals: List[float]) -> Dict[str, Any]:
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
    for sn in S5_EVAL_SPLITS:
        s_rec: Dict[str, Any] = {}
        for mk in metric_keys:
            vals = [r["splits"][sn][mk] for r in runs if r["splits"][sn][mk] is not None]
            if vals:
                s_rec[mk] = _mean_std_sample(vals)
        splits_agg[sn] = s_rec

    hop_agg: Dict[str, Any] = {}
    for mode in S5_HOPFIELD_MODES:
        hop_agg[mode] = {}
        for sn in S5_HOPFIELD_SPLITS:
            hop_agg[mode][sn] = {}
            for mk in metric_keys:
                vals = [
                    r["hopfield_ablation"][mode][sn][mk]
                    for r in runs
                    if r["hopfield_ablation"][mode][sn][mk] is not None
                ]
                if vals:
                    hop_agg[mode][sn][mk] = _mean_std_sample(vals)

    sleep_agg: Dict[str, Any] | None = None
    if all(r.get("sleep_sweep") is not None for r in runs):
        sleep_agg = {}
        for s_steps in S5_SLEEP_SWEEP:
            sk = str(s_steps)
            s_entry: Dict[str, Any] = {}
            for sn in S5_SLEEP_SPLITS:
                sn_entry: Dict[str, Any] = {}
                for mk in metric_keys:
                    vals = [
                        r["sleep_sweep"][sk][sn][mk]
                        for r in runs
                        if r["sleep_sweep"][sk][sn][mk] is not None
                    ]
                    if vals:
                        sn_entry[mk] = _mean_std_sample(vals)
                s_entry[sn] = sn_entry
            s_entry["stream_ms"] = _mean_std_sample([float(r["sleep_sweep"][sk]["stream_ms"]) for r in runs])
            sleep_agg[sk] = s_entry

    tpl_keys = tuple(runs[0]["unseen_syntax_templates"].keys())
    tpl_agg: Dict[str, Any] = {
        tk: _mean_std_sample([float(r["unseen_syntax_templates"][tk]) for r in runs])
        for tk in tpl_keys
    }

    qrel_agg: Dict[str, Any] | None = None
    if all(r.get("q_reader_total_rel") is not None for r in runs):
        qrel_agg = {}
        for sn in S5_QREL_SPLITS:
            rec: Dict[str, Any] = {}
            for hk in ("1hop", "2hop", "3hop"):
                vals = [
                    r["q_reader_total_rel"][sn][hk]
                    for r in runs
                    if r["q_reader_total_rel"][sn][hk] is not None
                ]
                if vals:
                    rec[hk] = _mean_std_sample(vals)
            qrel_agg[sn] = rec

    cf_agg: Dict[str, Any] | None = None
    if all(r.get("counterfactual_ab") is not None for r in runs):
        cf_agg = {}
        for sn in ("val_id", "ood_supercap_stream"):
            rec = {}
            for ck in ("m_hip_norm_n0", "m_hip_norm_n2", "delta_m_hip_l2", "m_neo_norm_n2"):
                vals = [
                    r["counterfactual_ab"][sn][ck]
                    for r in runs
                    if r["counterfactual_ab"][sn][ck] is not None
                ]
                if vals:
                    rec[ck] = _mean_std_sample(vals)
            cf_agg[sn] = rec

    hnet_agg: Dict[str, Any] | None = None
    if all(r.get("hnet_telemetry") is not None for r in runs):
        hnet_agg = {}
        for sn in ("val_id", "ood_unseen_syntax"):
            hnet_agg[sn] = {
                tk: _mean_std_sample([r["hnet_telemetry"][sn][tk] for r in runs])
                for tk in ("hnet_p_bound", "hnet_p_in", "hnet_sep_ratio")
            }

    summary_keys = (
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
        "mem_kb_5120",
    )
    summary_agg: Dict[str, Any] = {k: _mean_std_sample([float(r[k]) for r in runs]) for k in summary_keys}
    for opt_k in ("hopfield_gate_sigmoid", "hopfield_beta", "lr_stc"):
        if all(r.get(opt_k) is not None for r in runs):
            summary_agg[opt_k] = _mean_std_sample([float(r[opt_k]) for r in runs])

    return {
        "model": runs[0]["model"],
        "params": runs[0]["params"],
        "n_seeds": len(runs),
        "seeds": [int(r["seed"]) for r in runs],
        "summary": summary_agg,
        "splits": splits_agg,
        "hopfield_ablation": hop_agg,
        "sleep_sweep": sleep_agg,
        "unseen_syntax_templates": tpl_agg,
        "q_reader_total_rel": qrel_agg,
        "counterfactual_ab": cf_agg,
        "hnet_telemetry": hnet_agg,
    }


def _update_scoreboard(
    out_dir: Path,
    mode: str,
    model_key: str,
    payload: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    sb_name = "stage5_scoreboard.json" if mode == "wallclock" else "stage5b_multiseed_scoreboard.json"
    sb_path = out_dir / sb_name
    if sb_path.exists():
        with sb_path.open("r", encoding="utf-8") as f:
            sb = json.load(f)
    else:
        sb = {"mode": mode, "arena": "continual_prose_world_stage5", "models": {}}

    sb["mode"] = mode
    sb["arena"] = "continual_prose_world_stage5"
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


def run_single_s5_run(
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

    model = load_s5_model(model_key).to(device)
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
    for split_name in S5_EVAL_SPLITS:
        sp = fixed_splits[split_name]
        collect_hnet = split_name in ("val_id", "ood_unseen_syntax") and model.supports_hnet_probe
        metrics, h_stats = evaluate_s3_split(
            model,
            sp,
            device,
            batch_size=_s5_eval_batch_for(sp, args.eval_batch_size, bool(model.uses_full_context)),
            sleep_steps=args.eval_sleep_steps,
            max_hops=3,
            collect_hnet=collect_hnet,
        )
        splits_out[split_name] = metrics
        if h_stats is not None:
            hnet_telemetry[split_name] = h_stats

    probe_streams = fixed_splits["val_id"].stream_tokens[: min(args.eval_batch_size, 32)].to(device)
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
        model, fixed_splits["ood_supercap_stream"].stream_tokens, device, sleep_steps=args.eval_sleep_steps
    )
    mem_b_5120, mem_kb_5120 = measure_stream_mem_kb(
        model, fixed_splits["ood_extreme_5120"].stream_tokens, device, sleep_steps=args.eval_sleep_steps
    )

    hopfield_ablation = _run_hopfield_ablation(model, fixed_splits, device, args)
    unseen_syntax_templates = _eval_unseen_syntax_templates(
        model, fixed_splits["ood_unseen_syntax"], device, args
    )
    q_reader_total_rel = _eval_q_reader_total_rel(model, fixed_splits, device)
    counterfactual_ab = _eval_counterfactual_ab(model, fixed_splits, device)

    reader = _find_qreader_v2(model)
    hop_gate_sig: float | None = None
    hop_beta: float | None = None
    if reader is not None and reader.use_cleanup:
        hop_gate_sig = float(torch.sigmoid(reader.hopfield_gate.float()).item())
        hop_beta = float(reader.hopfield_beta.float().clamp(2.0, 48.0).item())
    lr_stc: float | None = None
    if hasattr(model, "lr_stc_raw"):
        lr_stc = float(torch.sigmoid(getattr(model, "lr_stc_raw").float()).item() * 0.6)

    sleep_sweep: Dict[str, Any] | None = None
    if run_sleep_sweep and model.supports_sleep_scaling:
        sleep_sweep = {}
        for s_steps in S5_SLEEP_SWEEP:
            rec: Dict[str, Any] = {}
            for sn in S5_SLEEP_SPLITS:
                sp = fixed_splits[sn]
                m_s, _ = evaluate_s3_split(
                    model,
                    sp,
                    device,
                    batch_size=_s5_eval_batch_for(sp, args.eval_batch_size, bool(model.uses_full_context)),
                    sleep_steps=s_steps,
                    max_hops=3,
                )
                rec[sn] = m_s
            rec["stream_ms"] = measure_stream_ms(
                model, probe_streams, device, sleep_steps=s_steps, n_repeats=3
            )
            sleep_sweep[str(s_steps)] = rec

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
        "mem_bytes_5120": mem_b_5120,
        "mem_kb_512": round(mem_kb_512, 3),
        "mem_kb_1536": round(mem_kb_1536, 3),
        "mem_kb_2560": round(mem_kb_2560, 3),
        "mem_kb_5120": round(mem_kb_5120, 3),
        "Ret": val_m["Ret"],
        "Upd": val_m["Upd"],
        "stale_rate": val_m["stale_rate"],
        "XHop": val_m["XHop"],
        "XHop_Upd": val_m["XHop_Upd"],
        "OOD_3Hop": splits_out["ood_3hop"]["OOD_3Hop"],
        "overall": val_m["overall"],
        "hopfield_gate_sigmoid": hop_gate_sig,
        "hopfield_beta": hop_beta,
        "lr_stc": lr_stc,
        "hopfield_ablation": hopfield_ablation,
        "unseen_syntax_templates": unseen_syntax_templates,
        "q_reader_total_rel": q_reader_total_rel,
        "counterfactual_ab": counterfactual_ab,
        "splits": splits_out,
        "hnet_telemetry": hnet_telemetry or None,
        "sleep_sweep": sleep_sweep,
    }

    del model, optimizer
    _cleanup_cuda(device)
    return entry


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-5 Syntax-Invariant & Extreme-5120 Runner")
    p.add_argument("--mode", choices=("wallclock", "multiseed"), default="wallclock")
    p.add_argument("--models", nargs="+", default=None, choices=S5_MODEL_KEYS)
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
            args.models = list(S5_MODEL_KEYS)
        if args.budget_sec is None:
            args.budget_sec = 210.0
        if args.max_steps is None:
            args.max_steps = 0
        if args.seeds is None:
            args.seeds = [args.seed]
    else:
        if args.models is None:
            args.models = ["s5_hope_dg_hnet", "s5_hope_dg_hnet_stc", "s5_brain_e16"]
        if args.budget_sec is None:
            args.budget_sec = 600.0
        if args.max_steps is None:
            args.max_steps = 1200
        if args.seeds is None:
            args.seeds = [42, 137, 2026]
    return args


def _print_row(e: Dict[str, Any]) -> None:
    sp = e["splits"]
    print(
        f"{e['model']:20s} {e['seed']:4d} {e['steps']:6d} {e['peak_vram_mb']:6.0f}M "
        f"{e['mem_kb_512']:4.0f}/{e['mem_kb_5120']:4.0f} "
        f"{_fmt_pct(sp['val_id']['overall'])} {_fmt_pct(sp['ood_long_stream']['overall'])} "
        f"{_fmt_pct(sp['ood_supercap_stream']['overall'])} {_fmt_pct(sp['ood_extreme_5120']['overall'])} "
        f"{_fmt_pct(sp['ood_unseen_ent']['overall'])} {_fmt_pct(sp['ood_unseen_syntax']['overall'])} "
        f"{_fmt_pct(sp['ood_3hop']['OOD_3Hop'])}"
    )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    print(
        f"[runner_s5] mode={args.mode} device={device} models={args.models} "
        f"seeds={args.seeds} budget_sec={args.budget_sec} max_steps={args.max_steps}"
    )

    n_per_len = 64 if (args.max_steps > 0 and args.max_steps <= 20) else 6000
    t_pool = time.perf_counter()
    train_pool = sample_s3_train_pool(n_per_len=n_per_len, seed=S3_TRAIN_SEED)
    fixed_splits = {name: get_s3_split(name) for name in S3_EVAL_SPLITS}
    fixed_splits["ood_extreme_5120"] = generate_s3_batch(
        100,
        5120,
        np.random.default_rng(17001),
        n_ent=112,
        n_facts=500,
        n_upd=24,
        unseen=False,
        unseen_syntax=False,
        include_3hop=False,
    )
    print(
        f"[runner_s5] pool ({n_per_len}/L for L={sorted(train_pool)}) + "
        f"{len(fixed_splits)} splits (incl. ood_extreme_5120) ready in {time.perf_counter() - t_pool:.1f}s"
    )

    print(
        f"{'model':20s} {'seed':>4s} {'steps':>6s} {'vram':>7s} {'m5/51':>9s} "
        f"{'val':>6s} {'long':>6s} {'scap':>6s} {'x5120':>6s} {'oodE':>6s} {'syn':>6s} {'3Hop':>6s}"
    )
    for model_key in args.models:
        if args.mode == "wallclock":
            e = run_single_s5_run(
                model_key,
                args.seeds[0],
                train_pool,
                fixed_splits,
                args,
                device,
                run_sleep_sweep=True,
                step_indexed_lr=False,
            )
            _atomic_write_json(out_dir / f"s5_{model_key}_seed{e['seed']}.json", e)
            _update_scoreboard(out_dir, "wallclock", model_key, e, args)
            _print_row(e)
        else:
            runs: List[Dict[str, Any]] = []
            for seed in args.seeds:
                e = run_single_s5_run(
                    model_key,
                    seed,
                    train_pool,
                    fixed_splits,
                    args,
                    device,
                    run_sleep_sweep=False,
                    step_indexed_lr=True,
                )
                _atomic_write_json(out_dir / f"s5_{model_key}_seed{seed}.json", e)
                runs.append(e)
                _print_row(e)
            agg = _aggregate_multiseed_model(runs)
            _update_scoreboard(out_dir, "multiseed", model_key, agg, args)


if __name__ == "__main__":
    main()
