"""Stage-3 zero-cheat invariant suite for ContinualProseWorld and s3_* models."""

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
    Q_TYPE_NAMES,
    SEEN_ENT_END,
    SEEN_ENT_START,
    UNSEEN_ENT_END,
    UNSEEN_ENT_START,
    V_ENT,
)
from arena_s3 import (
    ProseEpisodeBatch,
    S3_ENT_OFFSET,
    S3_EVAL_SPLITS,
    S3_PAD_ID,
    S3_QUERY_LEN,
    S3_SPLIT_SPECS,
    S3_TRAIN_SPECS,
    S3_VOCAB_SIZE,
    S3_W2I,
    _parse_fact_sentence,
    _parse_update_sentence,
    get_s3_split,
    get_s3_vocab_stats,
    sample_s3_train_pool,
    verify_s3_integrity,
)
from common import count_trainable_params, measure_state_bytes
from models import S3_MODEL_KEYS, load_s3_model

MODELS_DIR = ROOT_DIR / "models"
MIN_PARAMS = 500_000
MAX_PARAMS = 4_000_000
FORBIDDEN_CODE_NAMES = frozenset(
    {
        "FACT_ID",
        "DAY_START_ID",
        "DAY_END_ID",
        "Q_1HOP_ID",
        "Q_2HOP_ID",
        "Q_3HOP_ID",
        "PERIOD_ID",
        "S3_W2I",
        "L_DAY",
    }
)


def _bow_features(batch: ProseEpisodeBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, l_stream = batch.stream_tokens.shape
    n_q = batch.query_tokens.shape[1]

    s_bow = torch.zeros(bsz, S3_VOCAB_SIZE, dtype=torch.float32)
    s_bow.scatter_add_(1, batch.stream_tokens, torch.ones_like(batch.stream_tokens, dtype=torch.float32))
    s_bow[:, S3_PAD_ID] = 0.0
    s_bow = s_bow / max(float(l_stream), 1.0)

    q_flat = batch.query_tokens.reshape(bsz * n_q, S3_QUERY_LEN)
    q_bow = torch.zeros(bsz * n_q, S3_VOCAB_SIZE, dtype=torch.float32)
    q_bow.scatter_add_(1, q_flat, torch.ones_like(q_flat, dtype=torch.float32))
    q_bow[:, S3_PAD_ID] = 0.0
    q_bow = q_bow / float(S3_QUERY_LEN)

    s_exp = s_bow.unsqueeze(1).expand(bsz, n_q, S3_VOCAB_SIZE).reshape(bsz * n_q, S3_VOCAB_SIZE)
    return torch.cat([s_exp, q_bow], dim=-1), batch.targets.reshape(-1), batch.q_types.reshape(-1)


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


def _count_distinct_facts(batch: ProseEpisodeBatch, idx: int = 0) -> int:
    dot_id = S3_W2I["."]
    row = batch.stream_tokens[idx].numpy()
    non_pad_end = len(row)
    while non_pad_end > 0 and int(row[non_pad_end - 1]) == S3_PAD_ID:
        non_pad_end -= 1
    keys: set[tuple[int, int]] = set()
    pos = 0
    while pos < non_pad_end:
        end = pos
        while end < non_pad_end and int(row[end]) != dot_id:
            end += 1
        sent = [int(x) for x in row[pos : end + 1]]
        pf = _parse_fact_sentence(sent, False)
        if pf is not None:
            keys.add((pf[0], pf[1]))
        else:
            pu = _parse_update_sentence(sent, False)
            if pu is not None:
                keys.add((pu[0], pu[1]))
        pos = end + 1
    return len(keys)


def test_stage3_arena_integrity() -> None:
    # 1. Zero OOV words in unseen syntax templates.
    vstats = get_s3_vocab_stats()
    assert vstats["oov_words"] == [], f"OOV words leaked in unseen syntax: {vstats['oov_words']}"

    seen_ents: set[int] = set()
    unseen_ents: set[int] = set()

    # 2. All 6 fixed evaluation splits.
    for split_name in S3_EVAL_SPLITS:
        spec = S3_SPLIT_SPECS[split_name]
        batch = get_s3_split(split_name)
        assert batch.stream_tokens.shape[0] == int(spec["n_episodes"])
        assert batch.stream_tokens.shape[1] == int(spec["l_stream"])
        assert batch.sent_bounds.dtype == torch.bool
        assert batch.sent_bounds.shape == batch.stream_tokens.shape
        assert not batch.sent_bounds[:, 0].any()

        # Verify sentence counts are non-trivial and match period counts.
        dot_id = S3_W2I["."]
        sent_cnts = (batch.stream_tokens == dot_id).sum(dim=1)
        bnd_cnts = batch.sent_bounds.sum(dim=1) + 1
        assert torch.equal(sent_cnts, bnd_cnts), f"{split_name}: sent_bounds != period counts"
        assert int(sent_cnts.min().item()) >= 10

        verify_s3_integrity(batch, split_name)

        unseen = bool(spec["unseen"])
        lo = UNSEEN_ENT_START if unseen else SEEN_ENT_START
        hi = UNSEEN_ENT_END if unseen else SEEN_ENT_END
        assert ((batch.targets >= lo) & (batch.targets < hi)).all()
        ents = set(np.unique(batch.targets.numpy()).tolist())
        if unseen:
            unseen_ents |= ents
        else:
            seen_ents |= ents

    assert seen_ents.isdisjoint(unseen_ents)
    assert min(seen_ents) >= SEEN_ENT_START and max(seen_ents) < SEEN_ENT_END
    assert min(unseen_ents) >= UNSEEN_ENT_START and max(unseen_ents) < UNSEEN_ENT_END

    # 3. Verify ood_supercap_stream length and fact capacity pressure (>= 250 distinct facts).
    scap = get_s3_split("ood_supercap_stream")
    assert scap.stream_tokens.shape[1] == 2560
    for ep_i in range(5):
        n_facts = _count_distinct_facts(scap, ep_i)
        assert n_facts >= 250, f"ood_supercap_stream ep {ep_i}: only {n_facts} distinct facts (<250)"

    # 4. Sampled train pool integrity across L in (384, 512, 640).
    pool = sample_s3_train_pool(n_per_len=160, seed=10001)
    assert set(pool.keys()) == set(S3_TRAIN_SPECS.keys()) == {384, 512, 640}
    x_tr_parts, y_tr_parts = [], []
    for l_stream, tb in pool.items():
        assert tb.stream_tokens.shape == (160, l_stream)
        verify_s3_integrity(tb, None)
        assert ((tb.targets >= SEEN_ENT_START) & (tb.targets < SEEN_ENT_END)).all()
        xb, yb, _ = _bow_features(tb)
        x_tr_parts.append(xb)
        y_tr_parts.append(yb)

    # 5. BoW linear-probe anti-leakage (<25% on Upd and XHop).
    val = get_s3_split("val_id")
    x_ev, y_ev, qt_ev = _bow_features(val)
    tr_to_val = _train_eval_bow(torch.cat(x_tr_parts, 0), torch.cat(y_tr_parts, 0), x_ev, y_ev, qt_ev)
    assert tr_to_val["Upd"] < 0.25, f"Stage-3 BoW train->val leaked Upd: {tr_to_val}"
    assert tr_to_val["XHop"] < 0.25, f"Stage-3 BoW train->val leaked XHop: {tr_to_val}"

    cut = int(0.7 * val.stream_tokens.shape[0]) * val.query_tokens.shape[1]
    val_to_val = _train_eval_bow(x_ev[:cut], y_ev[:cut], x_ev[cut:], y_ev[cut:], qt_ev[cut:])
    assert val_to_val["Upd"] < 0.25, f"Stage-3 BoW val->val leaked Upd: {val_to_val}"
    assert val_to_val["XHop"] < 0.25, f"Stage-3 BoW val->val leaked XHop: {val_to_val}"


def _require_all_s3() -> bool:
    return os.environ.get("REQUIRE_ALL_S3_MODELS", "0").strip() == "1"


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def _assert_source_hygiene(model_key: str, model_path: Path) -> None:
    tree = ast.parse(model_path.read_text(encoding="utf-8"), filename=str(model_path))
    doc_ids = _docstring_node_ids(tree)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_CODE_NAMES:
            hits.append(f"line {node.lineno}: Name {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_CODE_NAMES:
            hits.append(f"line {node.lineno}: Attribute .{node.attr}")
        elif isinstance(node, ast.alias) and node.name in FORBIDDEN_CODE_NAMES:
            hits.append(f"line {node.lineno}: import {node.name}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            for bad in FORBIDDEN_CODE_NAMES:
                if bad in node.value:
                    hits.append(f"line {node.lineno}: str {node.value!r}")
                    break
    assert not hits, f"{model_key}: forbidden symbol reference in source: {hits}"


def _slice(split_name: str, bsz: int = 2) -> ProseEpisodeBatch:
    sp = get_s3_split(split_name)
    return ProseEpisodeBatch(
        stream_tokens=sp.stream_tokens[:bsz],
        query_tokens=sp.query_tokens[:bsz],
        targets=sp.targets[:bsz],
        stale_targets=sp.stale_targets[:bsz],
        q_types=sp.q_types[:bsz],
        sent_bounds=sp.sent_bounds[:bsz],
    )


@pytest.mark.parametrize("model_key", S3_MODEL_KEYS)
def test_stage3_model_invariants(model_key: str) -> None:
    model_path = MODELS_DIR / f"{model_key}.py"
    if not model_path.exists():
        if _require_all_s3():
            pytest.fail(f"Required Stage-3 model missing: {model_path}")
        pytest.skip(f"Stage-3 model not created yet: {model_path.name}")

    # 1. AST source hygiene
    _assert_source_hygiene(model_key, model_path)

    torch.manual_seed(42)
    model = load_s3_model(model_key).to("cpu")

    n_params = count_trainable_params(model)
    assert MIN_PARAMS <= n_params <= MAX_PARAMS, (
        f"{model_key}: params {n_params:,} outside [{MIN_PARAMS:,}, {MAX_PARAMS:,}]"
    )
    assert hasattr(model, "embedder") and hasattr(model.embedder, "ent_codebook")
    assert not model.embedder.ent_codebook.requires_grad, f"{model_key}: ent_codebook must stay frozen"

    b_val = _slice("val_id", 2)
    b_scap = _slice("ood_supercap_stream", 2)
    b_syn = _slice("ood_unseen_syntax", 2)
    b_3h = _slice("ood_3hop", 2)
    eval_ss = 2 if model.supports_sleep_scaling else 1

    # 2. Shapes, finiteness, H-Net probe, and strict O(1) memory bound.
    model.eval()
    with torch.no_grad():
        lv, av, mv, iv = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
        ls, as_, ms, _ = model.forward_stream(b_scap.stream_tokens, b_scap.query_tokens, sleep_steps=eval_ss)
        ly, ay, _, _ = model.forward_stream(b_syn.stream_tokens, b_syn.query_tokens, sleep_steps=eval_ss)
        l3, a3, _, _ = model.forward_stream(b_3h.stream_tokens, b_3h.query_tokens, sleep_steps=eval_ss)

    for tag, logits, aux, n_q in (
        ("val_id", lv, av, b_val.query_tokens.shape[1]),
        ("supercap_2560", ls, as_, b_scap.query_tokens.shape[1]),
        ("unseen_syntax", ly, ay, b_syn.query_tokens.shape[1]),
        ("ood_3hop", l3, a3, b_3h.query_tokens.shape[1]),
    ):
        assert logits.shape == (2, n_q, V_ENT), f"{model_key} {tag}: bad logits shape {logits.shape}"
        assert torch.isfinite(logits).all(), f"{model_key} {tag}: non-finite logits"
        assert aux.ndim == 0 and torch.isfinite(aux).all(), f"{model_key} {tag}: bad aux {aux}"

    bytes_512 = measure_state_bytes(mv)
    bytes_2560 = measure_state_bytes(ms)
    if model_key == "s3_ctrl0_swa":
        assert not model.uses_full_context
        assert bytes_512 == 0 and bytes_2560 == 0
    elif model_key == "s3_ctrl1_fullctx":
        assert model.uses_full_context
        assert bytes_2560 > bytes_512, f"{model_key}: fullctx state should grow ({bytes_2560} vs {bytes_512})"
    else:
        assert not model.uses_full_context
        assert bytes_512 > 0, f"{model_key}: memory model returned 0 state bytes"
        assert bytes_2560 <= 1.25 * bytes_512, (
            f"{model_key}: O(1) violated: L=2560 {bytes_2560} > 1.25 * L=512 {bytes_512}"
        )

    if model.supports_hnet_probe:
        assert "hnet_probs" in iv and iv["hnet_probs"] is not None, f"{model_key}: missing hnet_probs"
        hp = iv["hnet_probs"]
        assert hp.shape == b_val.stream_tokens.shape, f"{model_key}: bad hnet_probs shape {hp.shape}"
        assert torch.isfinite(hp).all(), f"{model_key}: non-finite hnet_probs"
        assert float(hp.min().item()) >= 0.0 and float(hp.max().item()) <= 1.0, (
            f"{model_key}: hnet_probs out of [0,1]: [{hp.min().item()}, {hp.max().item()}]"
        )

    # 3. Deterministic eval().
    with torch.no_grad():
        torch.manual_seed(1234)
        da, _, _, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
        torch.manual_seed(1234)
        db, _, _, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
    assert torch.allclose(da, db, atol=1e-6, rtol=1e-5), (
        f"{model_key}: non-deterministic eval() max_diff={(da - db).abs().max().item():.3e}"
    )

    # 4. Sleep scaling sweep [0, 1, 2].
    if model.supports_sleep_scaling:
        with torch.no_grad():
            for s in (0, 1, 2):
                lp, ap, mp, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=s)
                assert lp.shape == (2, b_val.query_tokens.shape[1], V_ENT)
                assert torch.isfinite(lp).all() and torch.isfinite(ap).all()
                assert measure_state_bytes(mp) <= 1.25 * max(bytes_512, 1)

    # 5. Pure query CE early-stream gradient check (exclude aux_loss!).
    if model_key != "s3_ctrl0_swa":
        model.train()
        model.zero_grad(set_to_none=True)
        seg_outputs: list[torch.Tensor] = []
        min_seg_len = min(int(model.chunk_stride), b_val.stream_tokens.shape[1])

        def _hook(_mod: torch.nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            if isinstance(out, torch.Tensor) and out.ndim == 3 and out.shape[0] == 2 and out.shape[1] >= min_seg_len:
                if out.requires_grad:
                    out.retain_grad()
                seg_outputs.append(out)

        handle = model.embedder.register_forward_hook(_hook)
        try:
            logits_g, _, _, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
            assert seg_outputs, f"{model_key}: embedder hook captured no stream segment outputs"
            ce_g = F.cross_entropy(logits_g.float().reshape(-1, V_ENT), b_val.targets.reshape(-1))
            assert torch.isfinite(ce_g).all()
            ce_g.backward()
        finally:
            handle.remove()

        first_seg = seg_outputs[0]
        assert first_seg.grad is not None, f"{model_key}: first-segment embedder grad is None"
        # For carry-prepended H-Net windows (stride + 32), check real segment-0 tokens after carry.
        if first_seg.shape[1] == int(model.chunk_stride) + 32:
            g0 = first_seg.grad[:, 32 : 32 + min_seg_len, :]
        else:
            g0 = first_seg.grad[:, :min_seg_len, :]
        assert torch.isfinite(g0).all(), f"{model_key}: non-finite segment-0 grad"
        assert float(g0.abs().sum().item()) > 0.0, (
            f"{model_key}: segment-0 embedder grad is 0 from pure query CE"
        )

    # 6. Full backward (CE + aux) under CPU BF16 autocast: zero missing/zero/non-finite grads.
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits_bf, aux_bf, _, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
        loss_bf = F.cross_entropy(logits_bf.float().reshape(-1, V_ENT), b_val.targets.reshape(-1)) + aux_bf.float()
    assert torch.isfinite(loss_bf).all(), f"{model_key}: non-finite CPU BF16 loss"
    loss_bf.backward()
    bad_grads = [
        name for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().sum()) == 0.0)
    ]
    assert not bad_grads, f"{model_key}: missing/zero/non-finite grads in CPU BF16 backward: {bad_grads}"
    exploded = [
        (name, float(p.grad.float().norm().item()))
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None and float(p.grad.float().norm().item()) >= 1e4
    ]
    assert not exploded, f"{model_key}: exploded gradient norm (>=1e4) in CPU BF16 backward: {exploded}"
