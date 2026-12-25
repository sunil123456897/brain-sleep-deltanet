"""Zero-cheat invariant test suite for Stage-1 Continual Brain Architecture Tournament."""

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
    BG_PER_DAY,
    DAY_END_ID,
    DAY_START_ID,
    ENT_OFFSET,
    FACTS_PER_DAY,
    FACT_ID,
    L_DAY,
    N_BG,
    N_OOD_3HOP,
    N_REL,
    N_RET,
    N_UPD,
    N_XHOP,
    N_XHOP_UPD,
    PAD_ID,
    QUERY_LEN,
    Q_1HOP_ID,
    Q_2HOP_ID,
    Q_3HOP_ID,
    Q_TYPE_NAMES,
    Q_TYPE_OOD_3HOP,
    Q_TYPE_RET,
    Q_TYPE_UPD,
    Q_TYPE_XHOP,
    Q_TYPE_XHOP_UPD,
    REL_OFFSET,
    SEEN_ENT_END,
    SEEN_ENT_START,
    SPLIT_SPECS,
    UNSEEN_ENT_END,
    UNSEEN_ENT_START,
    VOCAB_SIZE,
    V_ENT,
    EpisodeBatch,
    get_fixed_split,
    sample_train_batch,
    verify_episode_integrity,
)
from common import count_trainable_params, measure_state_bytes
from models import MODEL_KEYS, load_model

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ALLOWED_DAY_SPECIAL = {DAY_START_ID, DAY_END_ID, FACT_ID}
ALLOWED_QUERY_SPECIAL = {PAD_ID, Q_1HOP_ID, Q_2HOP_ID, Q_3HOP_ID}
RESERVED_IDS = set(range(7, 16))
MIN_PARAMS = 500_000
MAX_PARAMS = 4_000_000


def _assert_split_entity_and_token_rules(
    batch: EpisodeBatch,
    *,
    unseen: bool,
    include_3hop: bool,
    split_label: str,
) -> None:
    lo = UNSEEN_ENT_START if unseen else SEEN_ENT_START
    hi = UNSEEN_ENT_END if unseen else SEEN_ENT_END

    verify_episode_integrity(batch, unseen=unseen, include_3hop=include_3hop)

    day_np = batch.day_tokens.numpy()
    q_np = batch.query_tokens.numpy()
    tgt_np = batch.targets.numpy()
    stale_np = batch.stale_targets.numpy()
    qt_np = batch.q_types.numpy()

    assert day_np.dtype == np.int64 and q_np.dtype == np.int64
    assert day_np.shape[2] == L_DAY and q_np.shape[2] == QUERY_LEN
    assert int(day_np.min()) >= 0 and int(day_np.max()) < VOCAB_SIZE
    assert int(q_np.min()) >= 0 and int(q_np.max()) < VOCAB_SIZE

    # No reserved tokens (7..15) or UPDATE token anywhere.
    used_tokens = set(np.unique(day_np).tolist()) | set(np.unique(q_np).tolist())
    assert used_tokens.isdisjoint(RESERVED_IDS), (
        f"{split_label}: reserved tokens leaked: {sorted(used_tokens & RESERVED_IDS)}"
    )

    # Check entity token ranges inside both days and queries, plus target/stale pools.
    assert ((tgt_np >= lo) & (tgt_np < hi)).all(), f"{split_label}: targets escaped [{lo}, {hi})"
    has_stale = stale_np >= 0
    assert ((stale_np[has_stale] >= lo) & (stale_np[has_stale] < hi)).all(), (
        f"{split_label}: stale_targets escaped [{lo}, {hi})"
    )

    day_ent_mask = day_np >= ENT_OFFSET
    day_ents = day_np[day_ent_mask] - ENT_OFFSET
    assert ((day_ents >= lo) & (day_ents < hi)).all(), (
        f"{split_label}: day entity tokens escaped [{lo}, {hi})"
    )

    q_ent_mask = q_np >= ENT_OFFSET
    q_ents = q_np[q_ent_mask] - ENT_OFFSET
    assert ((q_ents >= lo) & (q_ents < hi)).all(), (
        f"{split_label}: query entity tokens escaped [{lo}, {hi})"
    )

    # No special tokens inside day bodies other than DAY_START, DAY_END, FACT (no UPDATE token!).
    day_spec = set(np.unique(day_np[day_np < REL_OFFSET]).tolist())
    assert day_spec == ALLOWED_DAY_SPECIAL, (
        f"{split_label}: unexpected day special tokens {sorted(day_spec)}"
    )
    q_spec = set(np.unique(q_np[q_np < REL_OFFSET]).tolist())
    expected_q_spec = ALLOWED_QUERY_SPECIAL if include_3hop else (ALLOWED_QUERY_SPECIAL - {Q_3HOP_ID})
    assert q_spec.issubset(expected_q_spec), (
        f"{split_label}: unexpected query special tokens {sorted(q_spec)}"
    )

    # Independent check of temporal overwrite structure & distractor uniqueness + day spacing.
    bsz, n_days, _ = day_np.shape
    expected_counts = {
        Q_TYPE_RET: N_RET,
        Q_TYPE_UPD: N_UPD,
        Q_TYPE_XHOP: N_XHOP,
        Q_TYPE_XHOP_UPD: N_XHOP_UPD,
        Q_TYPE_OOD_3HOP: N_OOD_3HOP if include_3hop else 0,
    }
    for b in range(bsz):
        counts = {k: int((qt_np[b] == k).sum()) for k in expected_counts}
        assert counts == expected_counts, f"{split_label} ep {b}: {counts} != {expected_counts}"

        history: Dict[tuple[int, int], list[tuple[int, int]]] = {}
        for d in range(n_days):
            row = day_np[b, d]
            assert row[0] == DAY_START_ID and row[-1] == DAY_END_ID
            pos = 1
            n_fact = 0
            n_bg = 0
            seen_keys_day: set[tuple[int, int]] = set()
            while pos < L_DAY - 1:
                tok = int(row[pos])
                if tok == FACT_ID:
                    s = int(row[pos + 1]) - ENT_OFFSET
                    r = int(row[pos + 2]) - REL_OFFSET
                    o = int(row[pos + 3]) - ENT_OFFSET
                    assert 0 <= r < N_REL
                    assert (s, r) not in seen_keys_day, (
                        f"{split_label} ep {b} day {d}: duplicate key {(s, r)} on same day"
                    )
                    seen_keys_day.add((s, r))
                    history.setdefault((s, r), []).append((d, o))
                    n_fact += 1
                    pos += 4
                else:
                    assert BG_OFFSET <= tok < BG_OFFSET + N_BG
                    n_bg += 1
                    pos += 1
            assert n_fact == FACTS_PER_DAY and n_bg == BG_PER_DAY

        # Verify expected overwrite counts: 3 Upd (2 on 1..D-2, 1 on D-1) + 1 XHop_Upd (day 0->1).
        overwritten = {k: v for k, v in history.items() if len(v) > 1}
        assert len(overwritten) == N_UPD + N_XHOP_UPD, (
            f"{split_label} ep {b}: expected {N_UPD + N_XHOP_UPD} overwritten keys, got {len(overwritten)}"
        )
        upd_last_day_cnt = 0
        upd_evicted_cnt = 0
        xhop_d2_last = 0
        xhop_d2_prev = 0
        for qi in range(q_np.shape[1]):
            qt = int(qt_np[b, qi])
            q = q_np[b, qi]
            if qt == Q_TYPE_UPD:
                s, r = int(q[1]) - ENT_OFFSET, int(q[2]) - REL_OFFSET
                d_upd = history[(s, r)][1][0]
                if d_upd == n_days - 1:
                    upd_last_day_cnt += 1
                elif 1 <= d_upd <= n_days - 2:
                    upd_evicted_cnt += 1
            elif qt == Q_TYPE_XHOP:
                a, r1, r2 = int(q[1]) - ENT_OFFSET, int(q[2]) - REL_OFFSET, int(q[3]) - REL_OFFSET
                m = history[(a, r1)][0][1]
                d2 = history[(m, r2)][0][0]
                if d2 == n_days - 1:
                    xhop_d2_last += 1
                elif d2 == n_days - 2:
                    xhop_d2_prev += 1
        assert upd_evicted_cnt == 2 and upd_last_day_cnt == 1
        assert xhop_d2_prev == 2 and xhop_d2_last == 1


def _bow_features(batch: EpisodeBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build bag-of-tokens features: [day_token_counts, query_token_counts] (624 dims)."""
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
    x = torch.cat([day_bow_exp, q_bow], dim=-1)
    y = batch.targets.reshape(-1)
    qt = batch.q_types.reshape(-1)
    return x, y, qt


def _train_and_eval_bow_probe(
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
        logits = probe(x_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = probe(x_ev).argmax(dim=-1)
    out: Dict[str, float] = {}
    for k, name in Q_TYPE_NAMES.items():
        mask = qt_ev == k
        if mask.any():
            out[name] = float((preds[mask] == y_ev[mask]).float().mean().item())
    return out


def test_arena_zero_leakage() -> None:
    # 1. Fixed splits integrity, disjoint entity pools, zero collisions, zero UPDATE token.
    seen_all_ents: set[int] = set()
    unseen_all_ents: set[int] = set()
    for split_name, spec in SPLIT_SPECS.items():
        split = get_fixed_split(split_name)
        assert split.day_tokens.shape[0] == int(spec["n_episodes"])
        assert split.day_tokens.shape[1] == int(spec["n_days"])
        unseen = bool(spec["unseen"])
        _assert_split_entity_and_token_rules(
            split,
            unseen=unseen,
            include_3hop=bool(spec["include_3hop"]),
            split_label=split_name,
        )
        ents = set(np.unique(split.targets.numpy()).tolist())
        if unseen:
            unseen_all_ents |= ents
        else:
            seen_all_ents |= ents

    assert seen_all_ents.isdisjoint(unseen_all_ents)
    assert min(seen_all_ents) >= SEEN_ENT_START and max(seen_all_ents) < SEEN_ENT_END
    assert min(unseen_all_ents) >= UNSEEN_ENT_START and max(unseen_all_ents) < UNSEEN_ENT_END

    # 2. Sampled train batches across D in {3, 4, 5}.
    rng = np.random.default_rng(777)
    seen_d: set[int] = set()
    train_batches = []
    for idx in range(18):
        tb = sample_train_batch(32, rng)
        seen_d.add(int(tb.day_tokens.shape[1]))
        _assert_split_entity_and_token_rules(
            tb, unseen=False, include_3hop=False, split_label=f"train_{idx}"
        )
        train_batches.append(tb)
    assert seen_d == {3, 4, 5}, f"Expected train D coverage {{3, 4, 5}}, got {seen_d}"

    # 3. Bag-of-tokens / 0-hop linear probe anti-cheat check (both train->val_id and val_id 70/30).
    val_id = get_fixed_split("val_id")
    x_tr_list, y_tr_list = [], []
    for tb in train_batches:
        xb, yb, _ = _bow_features(tb)
        x_tr_list.append(xb)
        y_tr_list.append(yb)
    x_tr = torch.cat(x_tr_list, dim=0)
    y_tr = torch.cat(y_tr_list, dim=0)
    x_val, y_val, qt_val = _bow_features(val_id)

    tr_to_val = _train_and_eval_bow_probe(x_tr, y_tr, x_val, y_val, qt_val)
    assert tr_to_val["Upd"] < 0.25, f"BoW train->val_id leaked Upd: {tr_to_val}"
    assert tr_to_val["XHop"] < 0.25, f"BoW train->val_id leaked XHop: {tr_to_val}"

    # Also test fitting directly on 70% of val_id -> 30% of val_id.
    n_ep = val_id.day_tokens.shape[0]
    cut_ep = int(0.7 * n_ep)
    n_q = val_id.query_tokens.shape[1]
    cut_row = cut_ep * n_q
    val_to_val = _train_and_eval_bow_probe(
        x_val[:cut_row], y_val[:cut_row], x_val[cut_row:], y_val[cut_row:], qt_val[cut_row:]
    )
    assert val_to_val["Upd"] < 0.25, f"BoW val_id->val_id leaked Upd: {val_to_val}"
    assert val_to_val["XHop"] < 0.25, f"BoW val_id->val_id leaked XHop: {val_to_val}"


def _require_all_models() -> bool:
    return os.environ.get("REQUIRE_ALL_MODELS", "0").strip() == "1"


@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_model_invariants(model_key: str) -> None:
    model_path = MODELS_DIR / f"{model_key}.py"
    if not model_path.exists():
        if _require_all_models():
            pytest.fail(f"Required model file missing: {model_path}")
        pytest.skip(f"Model file not created yet: {model_path.name}")

    torch.manual_seed(42)
    model = load_model(model_key)
    model.to("cpu")

    # 1. Trainable parameter budget & frozen entity codebook anti-cheat.
    n_params = count_trainable_params(model)
    assert MIN_PARAMS <= n_params <= MAX_PARAMS, (
        f"{model_key}: trainable params {n_params:,} outside [{MIN_PARAMS:,}, {MAX_PARAMS:,}]"
    )
    if hasattr(model, "embedder") and hasattr(model.embedder, "ent_codebook"):
        assert not model.embedder.ent_codebook.requires_grad, (
            f"{model_key}: embedder.ent_codebook must stay frozen"
        )

    # Fetch small real batches from val_id (D=4) and ood_horizon (D=12).
    val_split = get_fixed_split("val_id")
    ood_h = get_fixed_split("ood_horizon")
    bsz = 2
    d4_days = val_split.day_tokens[:bsz]
    d4_q = val_split.query_tokens[:bsz]
    d4_tgt = val_split.targets[:bsz]
    d12_days = ood_h.day_tokens[:bsz]
    d12_q = ood_h.query_tokens[:bsz]

    # 2. O(1) memory bound check (D=12 vs D=4) in eval mode.
    model.eval()
    eval_sleep = 2 if model.supports_sleep_scaling else 1
    with torch.no_grad():
        logits_d4, aux_d4, mem_d4 = model.forward_episode(d4_days, d4_q, sleep_steps=eval_sleep)
        logits_d12, aux_d12, mem_d12 = model.forward_episode(d12_days, d12_q, sleep_steps=eval_sleep)

    bytes_d4 = measure_state_bytes(mem_d4)
    bytes_d12 = measure_state_bytes(mem_d12)
    if not model.uses_full_context:
        assert bytes_d12 <= 1.25 * bytes_d4, (
            f"{model_key}: O(1) memory violated: D=12 bytes={bytes_d12} > 1.25 * D=4 bytes={bytes_d4}"
        )
    else:
        assert bytes_d12 > bytes_d4, (
            f"{model_key}: uses_full_context=True expected D=12 state > D=4 state "
            f"(got {bytes_d12} vs {bytes_d4})"
        )

    # 3. Shape & finiteness checks.
    expected_shape = (bsz, d4_q.shape[1], V_ENT)
    assert logits_d4.shape == expected_shape, f"{model_key}: bad D=4 logits shape {logits_d4.shape}"
    assert logits_d12.shape == (bsz, d12_q.shape[1], V_ENT), (
        f"{model_key}: bad D=12 logits shape {logits_d12.shape}"
    )
    assert torch.isfinite(logits_d4).all(), f"{model_key}: non-finite D=4 logits"
    assert torch.isfinite(logits_d12).all(), f"{model_key}: non-finite D=12 logits"
    assert aux_d4.ndim == 0 and torch.isfinite(aux_d4).all(), (
        f"{model_key}: invalid aux_loss D=4: {aux_d4}"
    )
    assert aux_d12.ndim == 0 and torch.isfinite(aux_d12).all(), (
        f"{model_key}: invalid aux_loss D=12: {aux_d12}"
    )

    # 4. Deterministic reproducibility under fixed seed in eval() mode.
    model.eval()
    with torch.no_grad():
        torch.manual_seed(1234)
        det_a, _, _ = model.forward_episode(d4_days, d4_q, sleep_steps=eval_sleep)
        torch.manual_seed(1234)
        det_b, _, _ = model.forward_episode(d4_days, d4_q, sleep_steps=eval_sleep)
    assert torch.allclose(det_a, det_b, atol=1e-6, rtol=1e-5), (
        f"{model_key}: eval() forward_episode is non-deterministic "
        f"(max diff={(det_a - det_b).abs().max().item():.3e})"
    )

    # 5. Sleep-time scaling contract for supports_sleep_scaling=True.
    if model.supports_sleep_scaling:
        with torch.no_grad():
            for s_steps in (0, 1, 2):
                ls, ax, mem_s = model.forward_episode(d4_days, d4_q, sleep_steps=s_steps)
                assert ls.shape == expected_shape, (
                    f"{model_key}: sleep_steps={s_steps} bad shape {ls.shape}"
                )
                assert torch.isfinite(ls).all(), f"{model_key}: sleep_steps={s_steps} non-finite logits"
                assert torch.isfinite(ax).all(), f"{model_key}: sleep_steps={s_steps} non-finite aux"
                bs = measure_state_bytes(mem_s)
                if not model.uses_full_context:
                    assert bs <= 1.25 * max(bytes_d4, 1) or bs == bytes_d4, (
                        f"{model_key}: sleep_steps={s_steps} inflated state {bs} vs {bytes_d4}"
                    )

    # 6. Backward gradient flow across trainable backbone parameters.
    model.train()
    model.zero_grad(set_to_none=True)
    logits_tr, aux_tr, _ = model.forward_episode(d4_days, d4_q, sleep_steps=eval_sleep)
    assert torch.isfinite(logits_tr).all(), f"{model_key}: non-finite train logits"
    ce = F.cross_entropy(logits_tr.float().reshape(-1, V_ENT), d4_tgt.reshape(-1))
    loss = ce + aux_tr.float()
    assert torch.isfinite(loss).all(), f"{model_key}: non-finite train loss"
    loss.backward()

    missing_or_zero = []
    nonfinite = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or float(p.grad.abs().sum().item()) == 0.0:
            missing_or_zero.append(name)
        elif not torch.isfinite(p.grad).all():
            nonfinite.append(name)

    assert not nonfinite, f"{model_key}: non-finite gradients in {nonfinite}"
    assert not missing_or_zero, (
        f"{model_key}: missing or zero gradients in trainable params: {missing_or_zero}"
    )


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_no_privileged_syntax_parsing(model_key: str) -> None:
    model_path = MODELS_DIR / f"{model_key}.py"
    if not model_path.exists():
        if _require_all_models():
            pytest.fail(f"Required model file missing: {model_path}")
        pytest.skip(f"Model file not created yet: {model_path.name}")

    source = model_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(model_path))
    doc_ids = _docstring_node_ids(tree)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "FACT_ID":
            hits.append(f"line {node.lineno}: Name FACT_ID")
        elif isinstance(node, ast.Attribute) and node.attr == "FACT_ID":
            hits.append(f"line {node.lineno}: Attribute .FACT_ID")
        elif isinstance(node, ast.alias) and node.name == "FACT_ID":
            hits.append(f"line {node.lineno}: import {node.name}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
            and "FACT_ID" in node.value
        ):
            hits.append(f"line {node.lineno}: str {node.value!r}")
    assert not hits, f"{model_key}: privileged FACT_ID syntax reference in code: {hits}"


@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_day0_gradient_flow(model_key: str) -> None:
    if model_key == "ctrl0_swa":
        pytest.skip("ctrl0_swa intentionally discards Day 0")

    model_path = MODELS_DIR / f"{model_key}.py"
    if not model_path.exists():
        if _require_all_models():
            pytest.fail(f"Required model file missing: {model_path}")
        pytest.skip(f"Model file not created yet: {model_path.name}")

    torch.manual_seed(42)
    model = load_model(model_key)
    model.to("cpu")
    model.train()
    model.zero_grad(set_to_none=True)

    val_split = get_fixed_split("val_id")
    bsz = 2
    d4_days = val_split.day_tokens[:bsz]
    d4_q = val_split.query_tokens[:bsz]
    d4_tgt = val_split.targets[:bsz]
    sleep_steps = 2 if model.supports_sleep_scaling else 1

    day_outputs: list[torch.Tensor] = []
    n_days = d4_days.shape[1]

    def _capture_day_embed(_mod: torch.nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        if (
            isinstance(out, torch.Tensor)
            and out.ndim == 3
            and out.shape[1] >= L_DAY
            and out.shape[0] in (bsz, bsz * n_days)
        ):
            if out.requires_grad:
                out.retain_grad()
            day_outputs.append(out)

    handle = model.embedder.register_forward_hook(_capture_day_embed)
    try:
        # Pure query cross-entropy ONLY (NO aux_loss) must reach Day-0 embeddings!
        logits, _, _ = model.forward_episode(d4_days, d4_q, sleep_steps=sleep_steps)
        assert day_outputs, f"{model_key}: embedder hook captured no day-token outputs"
        ce = F.cross_entropy(logits.float().reshape(-1, V_ENT), d4_tgt.reshape(-1))
        assert torch.isfinite(ce).all(), f"{model_key}: non-finite pure query CE loss"
        ce.backward()
    finally:
        handle.remove()

    first_out = day_outputs[0]
    assert first_out.grad is not None, (
        f"{model_key}: Day-0 embedder output grad is None (day-to-day state carry detached?)"
    )
    if first_out.shape[0] == bsz * n_days:
        day0_grad = first_out.grad.view(bsz, n_days, first_out.shape[1], -1)[:, 0, :L_DAY, :]
    else:
        day0_grad = first_out.grad[:, :L_DAY, :]
    assert torch.isfinite(day0_grad).all(), f"{model_key}: non-finite Day-0 embedder grad"
    grad_sum = float(day0_grad.abs().sum().item())
    assert grad_sum > 0.0, (
        f"{model_key}: Day-0 embedder grad is exactly 0 from pure query CE (no aux_loss)"
    )
