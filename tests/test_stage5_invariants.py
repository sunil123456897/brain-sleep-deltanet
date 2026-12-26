"""Stage-5 zero-cheat invariant suite for syntax-invariant prose models and extreme L=5120 streams."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from arena_s3 import (
    ProseEpisodeBatch,
    S3_ENT_OFFSET,
    S3_PAD_ID,
    V_ENT,
    generate_s3_batch,
    get_s3_split,
)
from common import (
    D_MODEL,
    DirectionalEntityALiBiBlock,
    HopfieldLateralScanReaderV2,
    N_HEADS,
    ProseTokenEmbedder,
    SyntaxInvariantProseBinder,
    count_trainable_params,
    measure_state_bytes,
)
from models import S5_MODEL_KEYS, load_s5_model

MODELS_DIR = ROOT_DIR / "models"
COMMON_PATH = ROOT_DIR / "common.py"
MIN_PARAMS = 500_000
MAX_PARAMS = 4_000_000
STAGE5_COMMON_CLASSES = (
    "DirectionalEntityALiBiBlock",
    "SyntaxInvariantProseBinder",
    "HopfieldLateralScanReaderV2",
)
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


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def _find_forbidden_in_subtree(tree: ast.AST, doc_ids: set[int]) -> list[str]:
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
    return hits


def _assert_source_hygiene(label: str, path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    doc_ids = _docstring_node_ids(tree)
    hits = _find_forbidden_in_subtree(tree, doc_ids)
    assert not hits, f"{label}: forbidden symbol reference in source: {hits}"


def test_stage5_common_source_hygiene() -> None:
    tree = ast.parse(COMMON_PATH.read_text(encoding="utf-8"), filename=str(COMMON_PATH))
    doc_ids = _docstring_node_ids(tree)
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in STAGE5_COMMON_CLASSES:
            found.add(node.name)
            hits = _find_forbidden_in_subtree(node, doc_ids)
            assert not hits, f"common.py::{node.name}: forbidden symbol reference: {hits}"
    missing = set(STAGE5_COMMON_CLASSES) - found
    assert not missing, f"common.py missing Stage-5 classes: {sorted(missing)}"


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


def _extreme_5120_batch(n_eps: int = 2) -> ProseEpisodeBatch:
    return generate_s3_batch(
        n_eps,
        5120,
        np.random.default_rng(17001),
        n_ent=112,
        n_facts=500,
        n_upd=24,
        unseen=False,
        unseen_syntax=False,
        include_3hop=False,
    )


def test_stage5_binder_invariants() -> None:
    torch.manual_seed(42)
    embedder = ProseTokenEmbedder(S3_ENT_OFFSET, d_model=D_MODEL, pad_id=S3_PAD_ID)
    cb = F.normalize(embedder.ent_codebook.float(), dim=-1)

    # 1. Unseen entities (192..255) have identical 1.0 cb_e alignment as seen entities (0..191).
    seen_ids = torch.arange(S3_ENT_OFFSET, S3_ENT_OFFSET + 192)
    unseen_ids = torch.arange(S3_ENT_OFFSET + 192, S3_ENT_OFFSET + 256)
    with torch.no_grad():
        e_seen = F.normalize(embedder(seen_ids).float(), dim=-1, eps=1e-6)
        e_unseen = F.normalize(embedder(unseen_ids).float(), dim=-1, eps=1e-6)
        cb_e_seen = (e_seen @ cb.t()).max(dim=-1).values
        cb_e_unseen = (e_unseen @ cb.t()).max(dim=-1).values
    assert torch.allclose(cb_e_seen, torch.ones_like(cb_e_seen), atol=1e-5)
    assert torch.allclose(cb_e_unseen, torch.ones_like(cb_e_unseen), atol=1e-5)

    # Sample prose segment + barrier.
    b_val = _slice("val_id", 2)
    seg = b_val.stream_tokens[:, :64]
    pad_mask = seg == S3_PAD_ID
    emb = embedder(seg)
    barrier = torch.rand(2, 64, 64, dtype=torch.float32) * 3.0
    barrier = 0.5 * (barrier + barrier.transpose(-1, -2))

    # 2. use_barrier=False omits barrier params and stays finite with barrier=None and non-None.
    b_off = SyntaxInvariantProseBinder(d_model=D_MODEL, n_heads=N_HEADS, use_barrier=False)
    assert b_off.uv_bar_logit is None
    assert all(isinstance(blk, DirectionalEntityALiBiBlock) and blk.head_bar_logit is None for blk in b_off.enc)
    b_off.eval()
    with torch.no_grad():
        out_none = b_off(emb, embedder.ent_codebook, pad_mask=pad_mask, barrier=None)
        out_bar = b_off(emb, embedder.ent_codebook, pad_mask=pad_mask, barrier=barrier)
    for out in (out_none, out_bar):
        assert len(out) == 5 and all(torch.isfinite(t).all() for t in out)

    # 3. use_barrier=True allocates barrier params and stays finite with barrier=None and non-None.
    b_on = SyntaxInvariantProseBinder(d_model=D_MODEL, n_heads=N_HEADS, use_barrier=True)
    assert b_on.uv_bar_logit is not None
    assert all(isinstance(blk, DirectionalEntityALiBiBlock) and blk.head_bar_logit is not None for blk in b_on.enc)
    b_on.eval()
    with torch.no_grad():
        on_none = b_on(emb, embedder.ent_codebook, pad_mask=pad_mask, barrier=None)
        on_bar = b_on(emb, embedder.ent_codebook, pad_mask=pad_mask, barrier=barrier)
    for out in (on_none, on_bar):
        assert len(out) == 5 and all(torch.isfinite(t).all() for t in out)


def test_stage5_qreader_v2_invariants() -> None:
    torch.manual_seed(42)
    embedder = ProseTokenEmbedder(S3_ENT_OFFSET, d_model=D_MODEL, pad_id=S3_PAD_ID)
    reader = HopfieldLateralScanReaderV2(
        vocab_words=S3_ENT_OFFSET, d_model=D_MODEL, pad_id=S3_PAD_ID, use_cleanup=True
    )
    reader.eval()

    sp_val = get_s3_split("val_id")
    q_tok = sp_val.query_tokens[:4]
    qt_flat = q_tok.reshape(-1, q_tok.shape[-1])
    emb_a = embedder(qt_flat).float()
    emb_b = emb_a.clone()
    emb_b[:, 3:, :] = emb_b[:, 3:, :] + torch.randn_like(emb_b[:, 3:, :]) * 5.0

    qt_b = qt_flat.clone()
    qt_b[:, 3:] = (qt_b[:, 3:] + 7) % S3_ENT_OFFSET

    # 1. Exact 3-token locality on forward_local_features, compute_relation_vectors, and det_embed.
    with torch.no_grad():
        ha = reader.forward_local_features(emb_a)
        hb = reader.forward_local_features(emb_b)
        ra = reader.compute_relation_vectors(qt_flat)
        rb = reader.compute_relation_vectors(qt_b)
        da = reader.det_embed(qt_flat, embedder)
        db = reader.det_embed(qt_b, embedder)
    assert float((ha[:, 0, :] - hb[:, 0, :]).abs().max().item()) == 0.0
    assert float((ha[:, 1, :] - hb[:, 1, :]).abs().max().item()) == 0.0
    assert float((ra[:, 0, :] - rb[:, 0, :]).abs().max().item()) == 0.0
    assert float((ra[:, 1, :] - rb[:, 1, :]).abs().max().item()) == 0.0
    assert float((da[:, 0, :] - db[:, 0, :]).abs().max().item()) == 0.0
    assert float((da[:, 1, :] - db[:, 1, :]).abs().max().item()) == 0.0

    # 2. Step-0 ptr0 entity mass > 0.90 on both val_id and ood_unseen_ent.
    cb = F.normalize(embedder.ent_codebook.float(), dim=-1)
    gain = F.softplus(reader.cb_subj_gain.float()).clamp(4.0, 24.0)
    for split_name in ("val_id", "ood_unseen_ent"):
        sp = get_s3_split(split_name)
        qt = sp.query_tokens[:64].reshape(-1, sp.query_tokens.shape[-1])
        pad_mask = qt == S3_PAD_ID
        ent_mask = qt >= S3_ENT_OFFSET
        assert (ent_mask.sum(dim=-1) == 1).all()
        with torch.no_grad():
            emb_f = embedder(qt).float()
            cb_e = (F.normalize(emb_f.detach(), dim=-1, eps=1e-6) @ cb.t()).max(dim=-1).values
            ptr0 = F.softmax((gain * cb_e).masked_fill(pad_mask, -1e4), dim=-1)
            ent_mass = float((ptr0 * ent_mask.float()).sum(dim=-1).mean().item())
        assert ent_mass > 0.90, f"{split_name}: Step-0 ptr0 mass {ent_mass:.4f} <= 0.90"

    # 3. Stream-drift immunity proof: perturbing word_embed leaves det_embed and total_rel EXACT 0.0 diff.
    sp_3h = get_s3_split("ood_3hop")
    q_sub = sp_3h.query_tokens[:2]

    def _zero_read(u: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(u)

    with torch.no_grad():
        det_before = reader.det_embed(q_sub.reshape(-1, q_sub.shape[-1]), embedder).clone()
        _, trel_before = reader(q_sub, embedder, _zero_read, max_hops=3, cleanup_mode="learned", return_stats=True)
        orig_w = embedder.word_embed.weight.data.clone()
        try:
            embedder.word_embed.weight.data.add_(torch.randn_like(orig_w) * 10.0)
            det_after = reader.det_embed(q_sub.reshape(-1, q_sub.shape[-1]), embedder)
            _, trel_after = reader(q_sub, embedder, _zero_read, max_hops=3, cleanup_mode="learned", return_stats=True)
        finally:
            embedder.word_embed.weight.data.copy_(orig_w)

    assert float((det_before - det_after).abs().max().item()) == 0.0
    assert float((trel_before - trel_after).abs().max().item()) == 0.0

    # 4. Pairwise distinct outputs across cleanup_mode ("learned", "off", "beta32") on max_hops=3.
    # Activate rel_gate bias temporarily (restored in finally) so hop>=1 cleanup is exercised strongly.
    torch.manual_seed(7)
    w_mem = torch.randn(D_MODEL, D_MODEL, dtype=torch.float32) * 0.15
    cb_mix = embedder.ent_codebook[:16].float()

    def _mem_read(u: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return torch.matmul(u + 0.5 * r, w_mem) + 1.5 * cb_mix[0].view(1, 1, -1)

    orig_bias = reader.rel_gate.bias.data.clone()
    outs = {}
    try:
        reader.rel_gate.bias.data.fill_(1.5)
        with torch.no_grad():
            for mode in ("learned", "off", "beta32"):
                out = reader(q_sub, embedder, _mem_read, max_hops=3, cleanup_mode=mode)
                assert out.shape == (2, q_sub.shape[1], D_MODEL)
                assert torch.isfinite(out).all()
                outs[mode] = out
    finally:
        reader.rel_gate.bias.data.copy_(orig_bias)
    for a, b in (("learned", "off"), ("learned", "beta32"), ("off", "beta32")):
        diff = float((outs[a] - outs[b]).abs().max().item())
        assert diff > 1e-3, f"cleanup_mode {a!r} vs {b!r} not distinct: max_diff={diff:.3e}"


def _require_all_s5() -> bool:
    return os.environ.get("REQUIRE_ALL_S5_MODELS", "0").strip() == "1"


@pytest.mark.parametrize("model_key", S5_MODEL_KEYS)
def test_stage5_model_invariants(model_key: str) -> None:
    model_path = MODELS_DIR / f"{model_key}.py"
    if not model_path.exists():
        if _require_all_s5():
            pytest.fail(f"Required Stage-5 model missing: {model_path}")
        pytest.skip(f"Stage-5 model not created yet: {model_path.name}")

    _assert_source_hygiene(model_key, model_path)

    torch.manual_seed(42)
    model = load_s5_model(model_key).to("cpu")
    assert not model.uses_full_context, f"{model_key}: must be O(1)"
    assert hasattr(model, "cleanup_mode"), f"{model_key}: missing cleanup_mode attribute"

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
    b_5120 = _extreme_5120_batch(2)
    eval_ss = 2 if model.supports_sleep_scaling else 1

    # 1. Finite logits/aux across all splits + L=5120 extreme + exact O(1) memory + H-Net probe.
    model.eval()
    with torch.no_grad():
        lv, av, mv, iv = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
        ls, as_, ms, _ = model.forward_stream(b_scap.stream_tokens, b_scap.query_tokens, sleep_steps=eval_ss)
        ly, ay, _, _ = model.forward_stream(b_syn.stream_tokens, b_syn.query_tokens, sleep_steps=eval_ss)
        l3, a3, _, _ = model.forward_stream(b_3h.stream_tokens, b_3h.query_tokens, sleep_steps=eval_ss)
        lx, ax, mx, _ = model.forward_stream(b_5120.stream_tokens, b_5120.query_tokens, sleep_steps=eval_ss)

    for tag, logits, aux, n_q in (
        ("val_id", lv, av, b_val.query_tokens.shape[1]),
        ("supercap_2560", ls, as_, b_scap.query_tokens.shape[1]),
        ("unseen_syntax", ly, ay, b_syn.query_tokens.shape[1]),
        ("ood_3hop", l3, a3, b_3h.query_tokens.shape[1]),
        ("extreme_5120", lx, ax, b_5120.query_tokens.shape[1]),
    ):
        assert logits.shape == (2, n_q, V_ENT), f"{model_key} {tag}: bad shape {logits.shape}"
        assert torch.isfinite(logits).all(), f"{model_key} {tag}: non-finite logits"
        assert aux.ndim == 0 and torch.isfinite(aux).all(), f"{model_key} {tag}: bad aux {aux}"

    bytes_512 = measure_state_bytes(mv)
    bytes_2560 = measure_state_bytes(ms)
    bytes_5120 = measure_state_bytes(mx)
    assert bytes_512 > 0
    assert bytes_2560 <= 1.25 * bytes_512, f"{model_key}: L=2560 {bytes_2560} > 1.25 * L=512 {bytes_512}"
    assert bytes_5120 <= 1.25 * bytes_512, f"{model_key}: L=5120 {bytes_5120} > 1.25 * L=512 {bytes_512}"

    if model.supports_hnet_probe:
        assert "hnet_probs" in iv and iv["hnet_probs"] is not None
        hp = iv["hnet_probs"]
        assert hp.shape == b_val.stream_tokens.shape
        assert torch.isfinite(hp).all()
        assert float(hp.min().item()) >= 0.0 and float(hp.max().item()) <= 1.0

    # 2. Deterministic eval().
    with torch.no_grad():
        torch.manual_seed(1234)
        da, _, _, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
        torch.manual_seed(1234)
        db, _, _, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
    assert torch.allclose(da, db, atol=1e-6, rtol=1e-5)

    # 3. cleanup_mode round-trip.
    prev = model.cleanup_mode
    try:
        with torch.no_grad():
            for mode in ("learned", "off", "beta32"):
                model.cleanup_mode = mode
                lm, _, _, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
                assert lm.shape == (2, b_val.query_tokens.shape[1], V_ENT)
                assert torch.isfinite(lm).all()
    finally:
        model.cleanup_mode = prev
    assert model.cleanup_mode == prev

    # 4. Sleep scaling sweep (0, 1, 2).
    if model.supports_sleep_scaling:
        with torch.no_grad():
            for s in (0, 1, 2):
                lp, ap, mp, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=s)
                assert lp.shape == (2, b_val.query_tokens.shape[1], V_ENT)
                assert torch.isfinite(lp).all() and torch.isfinite(ap).all()
                assert measure_state_bytes(mp) <= 1.25 * bytes_512

    # 5. Pure query CE seg-0 embedder grad > 0 (exclude aux_loss).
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
        assert seg_outputs, f"{model_key}: embedder hook captured no segment outputs"
        ce_g = F.cross_entropy(logits_g.float().reshape(-1, V_ENT), b_val.targets.reshape(-1))
        assert torch.isfinite(ce_g).all()
        ce_g.backward()
    finally:
        handle.remove()

    first_seg = seg_outputs[0]
    assert first_seg.grad is not None, f"{model_key}: seg-0 embedder grad is None"
    if first_seg.shape[1] == int(model.chunk_stride) + 32:
        g0 = first_seg.grad[:, 32 : 32 + min_seg_len, :]
    else:
        g0 = first_seg.grad[:, :min_seg_len, :]
    assert torch.isfinite(g0).all()
    assert float(g0.abs().sum().item()) > 0.0, f"{model_key}: seg-0 embedder grad is 0"

    # 6. Full backward (CE + aux) under CPU BF16 autocast: zero missing/zero/non-finite/exploded (>1e4) grads.
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits_bf, aux_bf, _, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
        loss_bf = F.cross_entropy(logits_bf.float().reshape(-1, V_ENT), b_val.targets.reshape(-1)) + aux_bf.float()
    assert torch.isfinite(loss_bf).all()
    loss_bf.backward()

    bad = [
        name for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().sum()) == 0.0)
    ]
    assert not bad, f"{model_key}: missing/zero/non-finite grads: {bad}"
    exploded = [
        (name, float(p.grad.float().norm().item()))
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None and float(p.grad.float().norm().item()) > 1e4
    ]
    assert not exploded, f"{model_key}: exploded grads (>1e4): {exploded}"
