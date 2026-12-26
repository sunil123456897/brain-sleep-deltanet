"""Stage-4 zero-cheat invariant suite for HopfieldLocalPointerWalkReader and s4_* models."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
import torch
import torch.nn.functional as F

from arena_s3 import (
    ProseEpisodeBatch,
    S3_ENT_OFFSET,
    S3_PAD_ID,
    V_ENT,
    get_s3_split,
)
from common import (
    D_MODEL,
    HopfieldLateralScanReader,
    ProseTokenEmbedder,
    count_trainable_params,
    measure_state_bytes,
)
from models import S4_MODEL_KEYS, load_s4_model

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


def test_stage4_qreader_locality_and_entity_anchor() -> None:
    torch.manual_seed(42)
    embedder = ProseTokenEmbedder(S3_ENT_OFFSET, d_model=D_MODEL, pad_id=S3_PAD_ID)
    reader = HopfieldLateralScanReader(
        vocab_words=S3_ENT_OFFSET, d_model=D_MODEL, pad_id=S3_PAD_ID, use_cleanup=True
    )
    reader.eval()

    # 1. Exact 3-token locality on BOTH forward_local_features(emb_f) AND compute_relation_vectors(qt).
    sp_val = get_s3_split("val_id")
    q_tok = sp_val.query_tokens[:4]  # [B, Q, 24]
    qt_flat = q_tok.reshape(-1, q_tok.shape[-1])
    emb_a = embedder(qt_flat).float()
    emb_b = emb_a.clone()
    emb_b[:, 3:, :] = emb_b[:, 3:, :] + torch.randn_like(emb_b[:, 3:, :]) * 5.0

    qt_b = qt_flat.clone()
    # Perturb token positions j >= 3 to different valid word tokens.
    qt_b[:, 3:] = (qt_b[:, 3:] + 7) % S3_ENT_OFFSET
    with torch.no_grad():
        ha = reader.forward_local_features(emb_a)
        hb = reader.forward_local_features(emb_b)
        ra = reader.compute_relation_vectors(qt_flat)
        rb = reader.compute_relation_vectors(qt_b)
    d0 = float((ha[:, 0, :] - hb[:, 0, :]).abs().max().item())
    d1 = float((ha[:, 1, :] - hb[:, 1, :]).abs().max().item())
    assert d0 == 0.0, f"forward_local_features pos 0 leaked j>=3: max_diff={d0}"
    assert d1 == 0.0, f"forward_local_features pos 1 leaked j>=3: max_diff={d1}"

    r0 = float((ra[:, 0, :] - rb[:, 0, :]).abs().max().item())
    r1 = float((ra[:, 1, :] - rb[:, 1, :]).abs().max().item())
    assert r0 == 0.0, f"compute_relation_vectors pos 0 leaked j>=3: max_diff={r0}"
    assert r1 == 0.0, f"compute_relation_vectors pos 1 leaked j>=3: max_diff={r1}"

    # 2. Step-0 entity-manifold ptr0 puts > 0.90 mean mass on the true entity token (ID & unseen).
    cb = F.normalize(embedder.ent_codebook.float(), dim=-1)
    gain = F.softplus(reader.cb_subj_gain.float()).clamp(4.0, 24.0)
    for split_name in ("val_id", "ood_unseen_ent"):
        sp = get_s3_split(split_name)
        qt = sp.query_tokens[:64].reshape(-1, sp.query_tokens.shape[-1])
        pad_mask = qt == S3_PAD_ID
        ent_mask = qt >= S3_ENT_OFFSET
        assert (ent_mask.sum(dim=-1) == 1).all(), f"{split_name}: expected exactly 1 entity token per query"
        with torch.no_grad():
            emb_f = embedder(qt).float()
            cb_e = (F.normalize(emb_f.detach(), dim=-1, eps=1e-6) @ cb.t()).max(dim=-1).values
            ptr0 = F.softmax((gain * cb_e).masked_fill(pad_mask, -1e4), dim=-1)
            ent_mass = float((ptr0 * ent_mask.float()).sum(dim=-1).mean().item())
        assert ent_mass > 0.90, f"{split_name}: Step-0 ptr0 entity mass {ent_mass:.4f} <= 0.90"

    # 3. cleanup_mode ("learned", "off", "beta32") all finite and pairwise distinct on max_hops=3.
    sp_3h = get_s3_split("ood_3hop")
    q_sub = sp_3h.query_tokens[:2]
    torch.manual_seed(7)
    w_mem = torch.randn(D_MODEL, D_MODEL, dtype=torch.float32) * 0.15
    cb_mix = embedder.ent_codebook[:16].float()

    def _mem_read(u: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        raw = torch.matmul(u + 0.5 * r, w_mem)
        return raw + 1.2 * cb_mix[0].view(1, 1, -1)

    outs = {}
    with torch.no_grad():
        for mode in ("learned", "off", "beta32"):
            out = reader(q_sub, embedder, _mem_read, max_hops=3, cleanup_mode=mode)
            assert out.shape == (2, q_sub.shape[1], D_MODEL)
            assert torch.isfinite(out).all(), f"cleanup_mode={mode}: non-finite output"
            outs[mode] = out

    for a, b in (("learned", "off"), ("learned", "beta32"), ("off", "beta32")):
        diff = float((outs[a] - outs[b]).abs().max().item())
        assert diff > 1e-4, f"cleanup_mode {a!r} vs {b!r} not distinct: max_diff={diff:.3e}"


def _require_all_s4() -> bool:
    return os.environ.get("REQUIRE_ALL_S4_MODELS", "0").strip() == "1"


@pytest.mark.parametrize("model_key", S4_MODEL_KEYS)
def test_stage4_model_invariants(model_key: str) -> None:
    model_path = MODELS_DIR / f"{model_key}.py"
    if not model_path.exists():
        if _require_all_s4():
            pytest.fail(f"Required Stage-4 model missing: {model_path}")
        pytest.skip(f"Stage-4 model not created yet: {model_path.name}")

    _assert_source_hygiene(model_key, model_path)

    torch.manual_seed(42)
    model = load_s4_model(model_key).to("cpu")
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
    eval_ss = 2 if model.supports_sleep_scaling else 1

    # 1. Shapes, finiteness, O(1) memory, and H-Net probe.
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
        assert logits.shape == (2, n_q, V_ENT), f"{model_key} {tag}: bad shape {logits.shape}"
        assert torch.isfinite(logits).all(), f"{model_key} {tag}: non-finite logits"
        assert aux.ndim == 0 and torch.isfinite(aux).all(), f"{model_key} {tag}: bad aux {aux}"

    bytes_512 = measure_state_bytes(mv)
    bytes_2560 = measure_state_bytes(ms)
    assert bytes_512 > 0, f"{model_key}: returned 0 state bytes"
    assert bytes_2560 <= 1.25 * bytes_512, (
        f"{model_key}: O(1) violated: L=2560 {bytes_2560} > 1.25 * L=512 {bytes_512}"
    )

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

    # 3. cleanup_mode ("learned", "off", "beta32") finite and restored cleanly.
    prev = model.cleanup_mode
    try:
        with torch.no_grad():
            for mode in ("learned", "off", "beta32"):
                model.cleanup_mode = mode
                lm, _, _, _ = model.forward_stream(b_val.stream_tokens, b_val.query_tokens, sleep_steps=eval_ss)
                assert lm.shape == (2, b_val.query_tokens.shape[1], V_ENT)
                assert torch.isfinite(lm).all(), f"{model_key} cleanup_mode={mode}: non-finite"
    finally:
        model.cleanup_mode = prev
    assert model.cleanup_mode == "learned"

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

    # 6. Full backward (CE + aux) under CPU BF16 autocast: zero missing/zero/non-finite/exploded grads.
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
        if p.requires_grad and p.grad is not None and float(p.grad.float().norm().item()) >= 1e4
    ]
    assert not exploded, f"{model_key}: exploded grads (>=1e4): {exploded}"
