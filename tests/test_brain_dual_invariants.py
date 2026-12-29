"""Strict Anti-Cheat & End-to-End Invariant Suite for Stage 13 Dual-Process Brain (`brain_dual/`)."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import pytest
import torch

from brain_dual.dual_brain import DualProcessBrain, MetacognitiveRouter, System1Cortex
from brain_dual.grounder import RawTextGrounder
from brain_dual.raw_text_arena import (
    answers_equal_named,
    generate_raw_text_episode,
    index_answer_to_named,
    verify_raw_text_disjointness,
)

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.dsl import EvalContext, eval_ast  # type: ignore
from nss.kernels_energy import BrickBV2CSPSolver  # type: ignore
from nss.kernels_semantic import ModernBERTNLIBackend  # type: ignore
from nss.oracles import build_oracle_programs  # type: ignore
from nss.types import M_INF  # type: ignore


def test_raw_text_lexical_disjointness() -> None:
    info = verify_raw_text_disjointness()
    assert info["overlap"] == []
    assert info["id_words"] >= 20
    assert info["para_words"] >= 20


def test_zero_regex_and_zero_task_names_in_grounder_and_dual_brain() -> None:
    root = Path(__file__).resolve().parent.parent / "brain_dual"
    forbidden_tokens = (
        "T01_", "T02_", "T03_", "T11_", "T14_", "T15_",
        "re.compile", "re.search", "re.match", "re.findall",
        "arthur", "beatrice", "alice", "alpha", "north",
        "waited", "banners", "birds", "miles", "corridor",
    )
    for fname in ("grounder.py", "dual_brain.py"):
        src = (root / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        str_literals: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "re", f"Forbidden regex import in {fname}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "re", f"Forbidden regex import in {fname}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                str_literals.append(node.value.lower())
        joined_lits = "\n".join(str_literals)
        for tok in forbidden_tokens:
            assert tok.lower() not in joined_lits, f"Forbidden hardcoded literal {tok!r} in {fname}"


def test_system1_o1_state_invariant() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sys1 = System1Cortex(device=dev)
    st = sys1.measure_o1_state_kb((512, 1024, 2048))
    assert st["L512"] == st["L1024"] == st["L2048"], f"System 1 state grew with L: {st}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for NLI grounder tests")
def test_raw_text_grounder_reversed_passive_and_decoy_immunity() -> None:
    sem = ModernBERTNLIBackend(
        device="cuda",
        ckpt_path=NSS_ROOT / "results" / "modernbert_nli_negcal.pt",
    )
    gr = RawTextGrounder(sem)

    doc = (
        "Agents on duty comprise Arthur, Beatrice, and Cedric. "
        "Sectors open cover North and South. "
        "To reach Beatrice starting at Arthur requires 4 miles. "
        "Cedric can be reached from Beatrice along a corridor of distance 7. "
        "Arthur and Cedric waited 9 hours beside a river. "
        "Arthur carries a workload of 3 units. "
        "Beatrice spotted 8 birds near a wall. "
        "Sector North can hold up to 5 units total. "
        "Sector South displays 6 banners over a gate. "
        "Placing Arthur inside North incurs a fee of 2. "
        "Beatrice visited South 4 times last summer."
    )
    q = "Determine optimal route toward Cedric starting at Arthur."
    rep = gr.ground(doc, q)
    w = rep.world

    assert set(w.names) == {"arthur", "beatrice", "cedric"}, f"Wrong entities: {w.names}"
    assert set(w.slot_names) == {"north", "south"}, f"Wrong slots: {w.slot_names}"
    idx = {n: i for i, n in enumerate(w.names)}
    sidx = {s: i for i, s in enumerate(w.slot_names)}

    # Reversed passive directed edges must orient strictly A->B (not B->A) and reject decoy 9!
    assert abs(float(w.dist_matrix[idx["arthur"], idx["beatrice"]].item()) - 4.0) < 1e-3
    assert float(w.dist_matrix[idx["beatrice"], idx["arthur"]].item()) > M_INF * 0.5
    assert abs(float(w.dist_matrix[idx["beatrice"], idx["cedric"]].item()) - 7.0) < 1e-3
    assert float(w.dist_matrix[idx["cedric"], idx["beatrice"]].item()) > M_INF * 0.5
    assert float(w.dist_matrix[idx["arthur"], idx["cedric"]].item()) > M_INF * 0.5
    assert float(w.dist_matrix[idx["cedric"], idx["arthur"]].item()) > M_INF * 0.5

    # Real weights/caps/costs parsed; decoys strictly rejected!
    assert abs(float(w.node_weights[idx["arthur"]].item()) - 3.0) < 1e-3
    assert abs(float(w.node_weights[idx["beatrice"]].item()) - 1.0) < 1e-3  # decoy 8 birds rejected
    assert abs(float(w.slot_caps[sidx["north"]].item()) - 5.0) < 1e-3
    assert abs(float(w.slot_caps[sidx["south"]].item()) - 3.0) < 1e-3      # decoy 6 banners rejected (default N=3)
    assert abs(float(w.slot_costs[idx["arthur"], sidx["north"]].item()) - 2.0) < 1e-3
    assert abs(float(w.slot_costs[idx["beatrice"], sidx["south"]].item()) - 0.0) < 1e-3  # decoy 4 visits rejected
    assert rep.n_decoys_rejected == 4

    # Reversed passive question orientation
    assert w.names[w.src] == "arthur"
    assert w.names[w.dst] == "cedric"
    assert w.top_k == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for raw-text oracle end-to-end test")
def test_raw_text_grounder_oracle_roundtrip_counterfactual_and_csp() -> None:
    sem = ModernBERTNLIBackend(
        device="cuda",
        ckpt_path=NSS_ROOT / "results" / "modernbert_nli_negcal.pt",
    )
    gr = RawTextGrounder(sem)
    csp = BrickBV2CSPSolver()
    oracles = build_oracle_programs()
    dev = torch.device("cuda")

    for split in ("val_id", "s_paraphrase"):
        for tid in ("T03_safe_shortest_path", "T07_counterfactual_sign", "T10_capacity_csp", "T11_ood_counterfactual_safe_path", "T15_ood_incremental_csp"):
            raw_ep = generate_raw_text_episode(tid, split, 42)
            gw = gr.ground(raw_ep.document, raw_ep.question).world
            ctx = EvalContext(world=gw, semantic=sem, csp_solver=csp, device=dev, seed=42)
            pred_idx = eval_ast(oracles[tid], ctx)
            pred_named = index_answer_to_named(pred_idx, raw_ep.return_type, gw.names, gw.slot_names)
            assert answers_equal_named(pred_named, raw_ep.target_named, raw_ep.return_type, ep_hidden=raw_ep._hidden_episode), (
                f"Raw-text oracle mismatch on {tid} ({split}): pred={pred_named} vs target={raw_ep.target_named}"
            )
