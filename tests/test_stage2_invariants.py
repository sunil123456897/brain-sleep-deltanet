"""Stage-2 zero-cheat invariant suite for torture splits, VarGap, and s2_* models."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import sys
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from arena import (
    BG_OFFSET,
    DAY_END_ID,
    DAY_START_ID,
    ENT_OFFSET,
    FACT_ID,
    N_BG,
    PAD_ID,
    QUERY_LEN,
    Q_1HOP_ID,
    Q_2HOP_ID,
    Q_3HOP_ID,
    Q_TYPE_NAMES,
    REL_OFFSET,
    SEEN_ENT_END,
    SEEN_ENT_START,
    UNSEEN_ENT_END,
    UNSEEN_ENT_START,
    VOCAB_SIZE,
    V_ENT,
    EpisodeBatch,
)
from arena_s2 import (
    L_DAY,
    L_DAY_VARGAP,
    S2_TORTURE_SPECS,
    VARGAP_MAX_GAP,
    VARGAP_SPLIT_SPECS,
    get_s2_split,
    sample_vargap_train_pool,
    verify_s2_integrity,
    verify_vargap_integrity,
)
from common import count_trainable_params, measure_state_bytes
from models import S2_MODEL_KEYS, load_s2_model

MODELS_DIR = ROOT_DIR / "models"
S2_CAND_KEYS = tuple(k for k in S2_MODEL_KEYS if k != "ctrl1_fullctx")
RESERVED_IDS = set(range(7, 16))
ALLOWED_DAY_SPECIAL = {DAY_START_ID, DAY_END_ID, FACT_ID}
ALLOWED_QUERY_SPECIAL = {PAD_ID, Q_1HOP_ID, Q_2HOP_ID, Q_3HOP_ID}
MIN_PARAMS = 500_000
MAX_PARAMS = 4_000_000


def _check_common_token_rules(batch: EpisodeBatch, *, unseen: bool, include_3hop: bool, label: str) -> None:
    lo = UNSEEN_ENT_START if unseen else SEEN_ENT_START
    hi = UNSEEN_ENT_END if unseen else SEEN_ENT_END

    day_np = batch.day_tokens.numpy()
    q_np = batch.query_tokens.numpy()
    tgt_np = batch.targets.numpy()
    stale_np = batch.stale_targets.numpy()

    assert int(day_np.min()) >= 0 and int(day_np.max()) < VOCAB_SIZE
    assert int(q_np.min()) >= 0 and int(q_np.max()) < VOCAB_SIZE
    used = set(np.unique(day_np).tolist()) | set(np.unique(q_np).tolist())
    assert used.isdisjoint(RESERVED_IDS), f"{label}: reserved tokens leaked {sorted(used & RESERVED_IDS)}"

    day_spec = set(np.unique(day_np[day_np < REL_OFFSET]).tolist())
    assert day_spec == ALLOWED_DAY_SPECIAL, f"{label}: bad day special tokens {sorted(day_spec)}"
    q_spec = set(np.unique(q_np[q_np < REL_OFFSET]).tolist())
    exp_q_spec = ALLOWED_QUERY_SPECIAL if include_3hop else (ALLOWED_QUERY_SPECIAL - {Q_3HOP_ID})
    assert q_spec.issubset(exp_q_spec), f"{label}: bad query special tokens {sorted(q_spec)}"

    assert ((tgt_np >= lo) & (tgt_np < hi)).all(), f"{label}: targets escaped [{lo}, {hi})"
    hs = stale_np >= 0
    assert ((stale_np[hs] >= lo) & (stale_np[hs] < hi)).all(), f"{label}: stale escaped [{lo}, {hi})"
    de = day_np[day_np >= ENT_OFFSET] - ENT_OFFSET
    assert ((de >= lo) & (de < hi)).all(), f"{label}: day entities escaped [{lo}, {hi})"
    qe = q_np[q_np >= ENT_OFFSET] - ENT_OFFSET
    assert ((qe >= lo) & (qe < hi)).all(), f"{label}: query entities escaped [{lo}, {hi})"


def _collect_vargap_gaps(batch: EpisodeBatch) -> set[int]:
    gaps: set[int] = set()
    day_np = batch.day_tokens.numpy()
    for b in range(min(day_np.shape[0], 32)):
        for d in range(day_np.shape[1]):
            row = day_np[b, d]
            pos = 1
            while pos < row.shape[0] - 1:
                if int(row[pos]) == FACT_ID:
                    pos += 1
                    for _ in range(3):
                        g = 0
                        while pos < row.shape[0] - 1 and BG_OFFSET <= int(row[pos]) < BG_OFFSET + N_BG:
                            g += 1
                            pos += 1
                        gaps.add(g)
                        pos += 1
                else:
                    pos += 1
    return gaps


def _bow_features(batch: EpisodeBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, n_days, l_day = batch.day_tokens.shape
    n_q = batch.query_tokens.shape[1]
    day_flat = batch.day_tokens.reshape(bsz, n_days * l_day)
    day_bow = torch.zeros(bsz, VOCAB_SIZE, dtype=torch.float32)
    day_bow.scatter_add_(1, day_flat, torch.ones_like(day_flat, dtype=torch.float32))
    day_bow = day_bow / max(float(n_days * l_day), 1.0)

    q_flat = batch.query_tokens.reshape(bsz * n_q, QUERY_LEN)
    q_bow = torch.zeros(bsz * n_q, VOCAB_SIZE, dtype=torch.float32)
    q_bow.scatter_add_(1, q_flat, torch.ones_like(q_flat, dtype=torch.float32))
    q_bow = q_bow / float(QUERY_LEN)

    day_bow_exp = day_bow.unsqueeze(1).expand(bsz, n_q, VOCAB_SIZE).reshape(bsz * n_q, VOCAB_SIZE)
    return torch.cat([day_bow_exp, q_bow], dim=-1), batch.targets.reshape(-1), batch.q_types.reshape(-1)


def _train_eval_bow(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_ev: torch.Tensor,
    y_ev: torch.Tensor,
    qt_ev: torch.Tensor,
) -> Dict[str, float]:
    torch.manual_seed(0)
    probe = torch.nn.Linear(x_tr.shape[1], V_ENT)
    opt = torch.optim.AdamW(probe.parameters(), lr=0.05, weight_decay=1e-4)
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(probe(x_tr), y_tr).backward()
        opt.step()
    with torch.no_grad():
        preds = probe(x_ev).argmax(dim=-1)
    return {
        name: float((preds[qt_ev == k] == y_ev[qt_ev == k]).float().mean().item())
        for k, name in Q_TYPE_NAMES.items()
        if (qt_ev == k).any()
    }


def test_stage2_arena_integrity() -> None:
    seen_ents: set[int] = set()
    unseen_ents: set[int] = set()

    # 1. Stage-2A torture splits
    for split_name, spec in S2_TORTURE_SPECS.items():
        batch = get_s2_split(split_name)
        assert batch.day_tokens.shape[0] == int(spec["n_episodes"])
        assert batch.day_tokens.shape[1] == int(spec["n_days"])
        assert batch.day_tokens.shape[2] == L_DAY
        verify_s2_integrity(batch, split_name)
        _check_common_token_rules(
            batch, unseen=bool(spec["unseen"]), include_3hop=bool(spec["include_3hop"]), label=split_name
        )
        seen_ents |= set(np.unique(batch.targets.numpy()).tolist())

    # 2. Stage-2B VarGap fixed splits
    for split_name, spec in VARGAP_SPLIT_SPECS.items():
        batch = get_s2_split(split_name)
        assert batch.day_tokens.shape[0] == int(spec["n_episodes"])
        assert batch.day_tokens.shape[1] == int(spec["n_days"])
        assert batch.day_tokens.shape[2] == L_DAY_VARGAP
        verify_s2_integrity(batch, split_name)
        unseen = bool(spec["unseen"])
        _check_common_token_rules(
            batch, unseen=unseen, include_3hop=bool(spec["include_3hop"]), label=split_name
        )
        gaps = _collect_vargap_gaps(batch)
        assert gaps == set(range(VARGAP_MAX_GAP + 1)), f"{split_name}: expected gaps {{0,1,2}}, got {gaps}"
        ents = set(np.unique(batch.targets.numpy()).tolist())
        if unseen:
            unseen_ents |= ents
        else:
            seen_ents |= ents

    assert seen_ents.isdisjoint(unseen_ents)
    assert min(seen_ents) >= SEEN_ENT_START and max(seen_ents) < SEEN_ENT_END
    assert min(unseen_ents) >= UNSEEN_ENT_START and max(unseen_ents) < UNSEEN_ENT_END

    # 3. VarGap train pool + BoW probes (< 25% on Upd and XHop)
    pool = sample_vargap_train_pool(160, seed=1001)
    assert set(pool.keys()) == {3, 4, 5}
    x_tr_parts, y_tr_parts = [], []
    for d, tb in pool.items():
        verify_vargap_integrity(tb, unseen=False, include_3hop=False)
        _check_common_token_rules(tb, unseen=False, include_3hop=False, label=f"vargap_train_d{d}")
        xb, yb, _ = _bow_features(tb)
        x_tr_parts.append(xb)
        y_tr_parts.append(yb)

    vg_val = get_s2_split("vargap_val_id")
    x_ev, y_ev, qt_ev = _bow_features(vg_val)
    tr_to_val = _train_eval_bow(torch.cat(x_tr_parts, 0), torch.cat(y_tr_parts, 0), x_ev, y_ev, qt_ev)
    assert tr_to_val["Upd"] < 0.25, f"VarGap BoW train->val leaked Upd: {tr_to_val}"
    assert tr_to_val["XHop"] < 0.25, f"VarGap BoW train->val leaked XHop: {tr_to_val}"

    cut = int(0.7 * vg_val.day_tokens.shape[0]) * vg_val.query_tokens.shape[1]
    val_to_val = _train_eval_bow(x_ev[:cut], y_ev[:cut], x_ev[cut:], y_ev[cut:], qt_ev[cut:])
    assert val_to_val["Upd"] < 0.25, f"VarGap BoW val->val leaked Upd: {val_to_val}"
    assert val_to_val["XHop"] < 0.25, f"VarGap BoW val->val leaked XHop: {val_to_val}"


def _require_all_s2() -> bool:
    return os.environ.get("REQUIRE_ALL_S2_MODELS", "0").strip() == "1"


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def _assert_no_fact_or_lday_hardcode(model_key: str, model_path: Path) -> None:
    tree = ast.parse(model_path.read_text(encoding="utf-8"), filename=str(model_path))
    doc_ids = _docstring_node_ids(tree)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ("FACT_ID", "L_DAY"):
            hits.append(f"line {node.lineno}: Name {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in ("FACT_ID", "L_DAY"):
            hits.append(f"line {node.lineno}: Attribute .{node.attr}")
        elif isinstance(node, ast.alias) and node.name in ("FACT_ID", "L_DAY"):
            hits.append(f"line {node.lineno}: import {node.name}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
            and ("FACT_ID" in node.value or "L_DAY" in node.value)
        ):
            hits.append(f"line {node.lineno}: str {node.value!r}")
    assert not hits, f"{model_key}: forbidden FACT_ID / L_DAY hardcode in source: {hits}"


def _check_day0_pure_ce_grad(model: torch.nn.Module, model_key: str, batch: EpisodeBatch, sleep_steps: int, tag: str) -> None:
    model.train()
    model.zero_grad(set_to_none=True)
    bsz, n_days, l_day = batch.day_tokens.shape
    day_outputs: list[torch.Tensor] = []

    def _hook(_mod: torch.nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        if (
            isinstance(out, torch.Tensor)
            and out.ndim == 3
            and out.shape[1] >= l_day
            and out.shape[0] in (bsz, bsz * n_days)
        ):
            if out.requires_grad:
                out.retain_grad()
            day_outputs.append(out)

    handle = model.embedder.register_forward_hook(_hook)
    try:
        logits, _, _ = model.forward_episode(batch.day_tokens, batch.query_tokens, sleep_steps=sleep_steps)
        assert day_outputs, f"{model_key} ({tag}): embedder hook captured no day outputs"
        ce = F.cross_entropy(logits.float().reshape(-1, V_ENT), batch.targets.reshape(-1))
        assert torch.isfinite(ce).all(), f"{model_key} ({tag}): non-finite CE"
        ce.backward()
    finally:
        handle.remove()

    first_out = day_outputs[0]
    assert first_out.grad is not None, f"{model_key} ({tag}): Day-0 embedder grad is None"
    if first_out.shape[0] == bsz * n_days:
        g0 = first_out.grad.view(bsz, n_days, first_out.shape[1], -1)[:, 0, :l_day, :]
    else:
        g0 = first_out.grad[:, :l_day, :]
    assert torch.isfinite(g0).all(), f"{model_key} ({tag}): non-finite Day-0 grad"
    assert float(g0.abs().sum().item()) > 0.0, f"{model_key} ({tag}): Day-0 grad is 0"


@pytest.mark.parametrize("model_key", S2_CAND_KEYS)
def test_stage2_model_invariants(model_key: str) -> None:
    model_path = MODELS_DIR / f"{model_key}.py"
    if not model_path.exists():
        if _require_all_s2():
            pytest.fail(f"Required Stage-2 model missing: {model_path}")
        pytest.skip(f"Stage-2 model not created yet: {model_path.name}")

    # 1. Source hygiene: zero FACT_ID or L_DAY assumptions.
    _assert_no_fact_or_lday_hardcode(model_key, model_path)

    torch.manual_seed(42)
    model = load_s2_model(model_key).to("cpu")
    assert not model.uses_full_context, f"{model_key}: must be O(1) (uses_full_context=False)"

    n_params = count_trainable_params(model)
    assert MIN_PARAMS <= n_params <= MAX_PARAMS, (
        f"{model_key}: params {n_params:,} outside [{MIN_PARAMS:,}, {MAX_PARAMS:,}]"
    )
    if hasattr(model, "embedder") and hasattr(model.embedder, "ent_codebook"):
        assert not model.embedder.ent_codebook.requires_grad, f"{model_key}: ent_codebook must be frozen"

    def _slice(split_name: str, bsz: int = 2) -> EpisodeBatch:
        sp = get_s2_split(split_name)
        return EpisodeBatch(
            day_tokens=sp.day_tokens[:bsz],
            query_tokens=sp.query_tokens[:bsz],
            targets=sp.targets[:bsz],
            stale_targets=sp.stale_targets[:bsz],
            q_types=sp.q_types[:bsz],
        )

    b_d4 = _slice("val_id", 2)
    b_d24 = _slice("ood_supercap_24", 2)
    b_vg4 = _slice("vargap_val_id", 2)
    b_vg12 = _slice("vargap_ood_horizon", 2)
    b_vg3h = _slice("vargap_ood_3hop", 2)
    eval_ss = 2 if model.supports_sleep_scaling else 1

    # 2. Strict O(1) memory bound (D=24 vs D=4 on L=80, and D=12 vs D=4 on L=112 VarGap).
    model.eval()
    with torch.no_grad():
        l4, a4, m4 = model.forward_episode(b_d4.day_tokens, b_d4.query_tokens, sleep_steps=eval_ss)
        l24, a24, m24 = model.forward_episode(b_d24.day_tokens, b_d24.query_tokens, sleep_steps=eval_ss)
        lv4, av4, mv4 = model.forward_episode(b_vg4.day_tokens, b_vg4.query_tokens, sleep_steps=eval_ss)
        lv12, av12, mv12 = model.forward_episode(b_vg12.day_tokens, b_vg12.query_tokens, sleep_steps=eval_ss)
        lv3h, av3h, _ = model.forward_episode(b_vg3h.day_tokens, b_vg3h.query_tokens, sleep_steps=eval_ss)

    bytes_4 = measure_state_bytes(m4)
    bytes_24 = measure_state_bytes(m24)
    bytes_v4 = measure_state_bytes(mv4)
    bytes_v12 = measure_state_bytes(mv12)
    assert bytes_24 <= 1.25 * bytes_4, f"{model_key}: D=24 mem {bytes_24} > 1.25 * D=4 mem {bytes_4}"
    assert bytes_v12 <= 1.25 * bytes_v4, f"{model_key}: VarGap D=12 mem {bytes_v12} > 1.25 * D=4 mem {bytes_v4}"

    for name, logits, aux, n_q in (
        ("D=4", l4, a4, b_d4.query_tokens.shape[1]),
        ("D=24", l24, a24, b_d24.query_tokens.shape[1]),
        ("VarGap D=4", lv4, av4, b_vg4.query_tokens.shape[1]),
        ("VarGap D=12", lv12, av12, b_vg12.query_tokens.shape[1]),
        ("VarGap 3hop", lv3h, av3h, b_vg3h.query_tokens.shape[1]),
    ):
        assert logits.shape == (2, n_q, V_ENT), f"{model_key} {name}: bad shape {logits.shape}"
        assert torch.isfinite(logits).all(), f"{model_key} {name}: non-finite logits"
        assert aux.ndim == 0 and torch.isfinite(aux).all(), f"{model_key} {name}: bad aux {aux}"

    # 3. Deterministic eval()
    with torch.no_grad():
        torch.manual_seed(1234)
        det_a, _, _ = model.forward_episode(b_vg4.day_tokens, b_vg4.query_tokens, sleep_steps=eval_ss)
        torch.manual_seed(1234)
        det_b, _, _ = model.forward_episode(b_vg4.day_tokens, b_vg4.query_tokens, sleep_steps=eval_ss)
    assert torch.allclose(det_a, det_b, atol=1e-6, rtol=1e-5), (
        f"{model_key}: non-deterministic eval() max_diff={(det_a - det_b).abs().max().item():.3e}"
    )

    # 4. Sleep-scaling sweep [0, 1, 2] on both L=80 and L=112 VarGap.
    if model.supports_sleep_scaling:
        with torch.no_grad():
            for s in (0, 1, 2):
                for tag, batch in (("L=80", b_d4), ("L=112", b_vg4)):
                    ls, ax, ms = model.forward_episode(batch.day_tokens, batch.query_tokens, sleep_steps=s)
                    assert ls.shape == (2, batch.query_tokens.shape[1], V_ENT)
                    assert torch.isfinite(ls).all() and torch.isfinite(ax).all()
                    assert measure_state_bytes(ms) <= 1.25 * max(bytes_4, 1)

    # 5. Pure query CE Day-0 embedder grad > 0 on BOTH L=80 and L=112 VarGap.
    _check_day0_pure_ce_grad(model, model_key, b_d4, eval_ss, "L=80")
    _check_day0_pure_ce_grad(model, model_key, b_vg4, eval_ss, "L=112")

    # 6. Full backward (CE + aux) under CPU BF16 autocast catches dtype bugs early.
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits_bf, aux_bf, _ = model.forward_episode(b_vg4.day_tokens, b_vg4.query_tokens, sleep_steps=eval_ss)
        loss_bf = F.cross_entropy(logits_bf.float().reshape(-1, V_ENT), b_vg4.targets.reshape(-1)) + aux_bf.float()
    assert torch.isfinite(loss_bf).all(), f"{model_key}: non-finite CPU BF16 loss"
    loss_bf.backward()
    bad_grads = [
        name for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().sum()) == 0.0)
    ]
    assert not bad_grads, f"{model_key}: missing/zero/non-finite grads in CPU BF16 backward: {bad_grads}"
