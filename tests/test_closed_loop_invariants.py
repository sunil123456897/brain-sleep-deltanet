"""Strict Anti-Cheat & Closed-Loop Invariants for Stage 15 (`brain_dual/closed_loop.py` + `dual_brain_chat.py`)."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import pytest
import torch

from brain_dual.closed_loop import (
    EpisodicTrace,
    ProceduralCortex,
    STRUCT_FEAT_DIM,
    select_disambiguating_example,
)

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.dsl import TERMINAL_TYPES  # type: ignore
from nss.library import Library  # type: ignore
from nss.types import ASTNode, DSLType, M_INF, World  # type: ignore


def test_zero_regex_and_zero_hardcoded_task_ids_in_closed_loop() -> None:
    """AST check: zero `re` imports and zero task-ID hardcoding in `brain_dual/closed_loop.py`."""
    path = Path(__file__).resolve().parent.parent / "brain_dual" / "closed_loop.py"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = ("T01_", "T02_", "T03_", "T11_", "T12_", "T13_", "T14_", "T15_", "re.compile", "re.search")
    lits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "re", "Forbidden regex import in closed_loop.py"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "re", "Forbidden regex import in closed_loop.py"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            lits.append(node.value)
    joined = "\n".join(lits)
    for tok in forbidden:
        assert tok not in joined, f"Forbidden literal {tok!r} in closed_loop.py"


def test_procedural_cortex_continual_night2_zero_forgetting() -> None:
    """Verify Night-2 continual replay adds new skills while keeping 100% recall on Night-1 skills."""
    torch.manual_seed(0)
    dev = torch.device("cpu")
    pc = ProceduralCortex(s1_dim=64, struct_dim=STRUCT_FEAT_DIM, hidden=32, max_skills=16).to(dev)

    # Register 3 Day-1 skills with distinct structural patterns
    traces: list[EpisodicTrace] = []
    centers_s1 = [torch.randn(64) for _ in range(5)]
    centers_st = [torch.zeros(STRUCT_FEAT_DIM) for _ in range(5)]
    for i in range(5):
        centers_st[i][i % 4] = 1.0
        centers_st[i][4 + i] = 1.0

    for sid in range(3):
        ast_n = ASTNode(op=f"skill_{sid}", args=(), out_type=DSLType.NODE_SET)
        idx = pc.register_skill(ast_n, DSLType.NODE_SET, day=1)
        assert idx == sid
        for _ in range(12):
            traces.append(
                EpisodicTrace(
                    s1_embed=centers_s1[sid] + 0.1 * torch.randn(64),
                    struct_feat=centers_st[sid] + 0.02 * torch.randn(STRUCT_FEAT_DIM),
                    return_type=DSLType.NODE_SET,
                    skill_idx=sid,
                    day_learned=1,
                )
            )
    st1 = pc.sleep_consolidate(traces, dev, epochs=120, seed=42)
    assert st1["train_acc"] >= 0.95

    # Night 2: add 2 brand-new OOD skills and replay combined episodic memory
    for sid in (3, 4):
        ast_n = ASTNode(op=f"skill_{sid}", args=(), out_type=DSLType.NODE_SET)
        idx = pc.register_skill(ast_n, DSLType.NODE_SET, day=2)
        assert idx == sid
        for _ in range(12):
            traces.append(
                EpisodicTrace(
                    s1_embed=centers_s1[sid] + 0.1 * torch.randn(64),
                    struct_feat=centers_st[sid] + 0.02 * torch.randn(STRUCT_FEAT_DIM),
                    return_type=DSLType.NODE_SET,
                    skill_idx=sid,
                    day_learned=2,
                )
            )
    st2 = pc.sleep_consolidate(traces, dev, epochs=140, seed=43)
    assert st2["n_skills"] == 5 and st2["train_acc"] >= 0.95

    # Verify zero forgetting on Day-1 skills EVEN with zeroed S1 embedding (simulating unseen paraphrase!)
    for sid in range(5):
        ranked = pc.rank_skills(torch.zeros(1, 64), centers_st[sid].unsqueeze(0), DSLType.NODE_SET, dev, top_k=1)
        assert ranked and ranked[0][0] == sid, f"Forgot/missed skill {sid} under unseen-paraphrase zero S1 embed: {ranked}"


def test_active_query_by_committee_selects_disagreement_example_without_labels() -> None:
    """Verify Query-by-Committee deterministically picks the unlabeled world where 2 programs disagree."""
    lib = Library()
    # Real NODE_SET programs: finite_set(tropical_sp(WORLD_DIST, SRC_MASK)) vs finite_set(tropical_sp(WORLD_DIST, DST_MASK))
    w_dist = ASTNode(op="WORLD_DIST", args=(), out_type=DSLType.DIST_MAT)
    p1 = ASTNode(
        op="finite_set",
        args=(ASTNode(op="tropical_sp", args=(w_dist, ASTNode(op="SRC_MASK", args=(), out_type=TERMINAL_TYPES["SRC_MASK"])), out_type=DSLType.DIST_VEC),),
        out_type=DSLType.NODE_SET,
    )
    p2 = ASTNode(
        op="finite_set",
        args=(ASTNode(op="tropical_sp", args=(w_dist, ASTNode(op="DST_MASK", args=(), out_type=TERMINAL_TYPES["DST_MASK"])), out_type=DSLType.DIST_VEC),),
        out_type=DSLType.NODE_SET,
    )

    def _mk_world(src: int, dst: int) -> World:
        # Disconnected 3-node graph (only self-loops finite = 0.0, off-diagonal = M_INF)
        dm = torch.full((3, 3), M_INF, dtype=torch.float32)
        dm.fill_diagonal_(0.0)
        return World(
            n_nodes=3,
            names=("a", "b", "c"),
            slot_names=("s0", "s1"),
            sentences=(),
            dist_matrix=dm,
            src=src,
            dst=dst,
            k_groups=2,
            top_k=1,
            node_weights=torch.ones(3),
            slot_caps=torch.full((2,), 3.0),
            slot_costs=torch.zeros(3, 2),
        )

    # World 0: src==dst==0 -> p1 and p2 AGREE ({0}); World 1: src=0, dst=2 -> p1 ({0}) != p2 ({2}) DISAGREE!
    unlabeled = [_mk_world(0, 0), _mk_world(0, 2), _mk_world(1, 1)]
    idx, n_dist = select_disambiguating_example([p1, p2], unlabeled, DSLType.NODE_SET, lib, None, None, torch.device("cpu"))
    assert idx == 1 and n_dist == 2, f"Expected disambiguating idx=1 (2 distinct), got idx={idx}, n_dist={n_dist}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for end-to-end demo check")
def test_dual_brain_chat_demo_end_to_end() -> None:
    """Verify live closed-loop CLI demo runs end-to-end (prose -> S1, puzzles -> habit, UNSAT -> refusal, /sleep -> OOD habit)."""
    from dual_brain_chat import bootstrap_brain, run_demo

    cl = bootstrap_brain(torch.device("cuda"), seed=42)
    run_demo(cl)
