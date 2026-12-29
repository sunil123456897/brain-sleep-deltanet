"""Strict Anti-Cheat & Mathematical Invariants for Stage 14 External CLUTRR Dual-Process Wake-Sleep."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from brain_dual.clutrr_grounder import (
    ATOMIC_RELS_20,
    CLUTRRGraphExtractor,
    NONE_IDX,
    NeuralEdgeGrounder,
    build_unsolvable_cross_family_story,
    corrupt_story_disconnect,
    mark_entity_pair_text,
)
from brain_dual.clutrr_wake_sleep import TropicalFloydWarshallAlgebra


def test_zero_regex_and_zero_hardcoded_kinship_rules_in_stage14() -> None:
    """AST check: strictly zero `re` imports and zero hardcoded kinship composition dicts/rules."""
    root = Path(__file__).resolve().parent.parent / "brain_dual"
    for fname in ("clutrr_grounder.py", "clutrr_wake_sleep.py"):
        src = (root / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "re", f"Forbidden regex import in {fname}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "re", f"Forbidden regex import in {fname}"
            elif isinstance(node, ast.Dict):
                for k in node.keys:
                    if isinstance(k, ast.Tuple) and len(k.elts) == 2:
                        if all(isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value in ATOMIC_RELS_20 for e in k.elts):
                            raise AssertionError(f"Forbidden hardcoded kinship rule dict in {fname}")


def test_bottleneck_floyd_warshall_length_invariance_disconnected_refusal_and_grads() -> None:
    """Verify: (1) 10-hop bottleneck existence does NOT decay exponentially; (2) disconnected graph -> exist=0; (3) exact grads."""
    torch.manual_seed(0)
    alg = TropicalFloydWarshallAlgebra(n_rels=20)
    assert float(alg.comp_logits.abs().max().item()) < 0.30, "Algebra must start near-uniform (zero hardcoded rules)"

    # Build a 10-hop chain 0 -> 1 -> 2 -> ... -> 10 with edge exist = 0.90 (NONE = 0.10)
    n = 11
    uv = [(i, i + 1) for i in range(10)]
    raw_lg = torch.randn(10, 21, requires_grad=True)
    # Force strong edge existence (NONE logit = -2.2 -> p_NONE ~ 0.10, exist ~ 0.90)
    bias = torch.zeros(10, 21)
    bias[:, NONE_IDX] = -4.0
    ep = torch.softmax(raw_lg + bias, dim=-1)
    G, ex = alg.close_graph(n, uv, ep, n_doublings=4, temperature=0.5)
    assert float(ex[0, 10].item()) > 0.80, f"10-hop bottleneck existence decayed unexpectedly: {ex[0, 10].item()}"
    assert abs(float(G[0, 10].sum().item()) - 1.0) < 1e-4

    # Exact gradients through 4 doublings back to BOTH comp_logits and raw_lg
    loss = -G[0, 10, 3].clamp_min(1e-7).log()
    loss.backward()
    assert alg.comp_logits.grad is not None and float(alg.comp_logits.grad.abs().sum().item()) > 0.0
    assert raw_lg.grad is not None and float(raw_lg.grad.abs().sum().item()) > 0.0

    # Disconnected graph (drop middle edge 5->6) -> exist[0, 10] MUST be ~0.0!
    uv_disc = [e for e in uv if e != (5, 6)]
    with torch.no_grad():
        _, ex_disc = alg.close_graph(n, uv_disc, ep[:9].detach(), n_doublings=4)
    assert float(ex_disc[0, 10].item()) < 1e-3, f"Disconnected graph leaked existence: {ex_disc[0, 10].item()}"

    # MDL crystallization preserves exact simplex
    cryst = alg.crystallize_mdl(temperature=0.15, prune_eps=0.04, min_rule_conf=0.30)
    assert cryst["n_crisp_rules"] >= 0
    row_sums = alg.transition_tensor().sum(dim=-1)
    assert float((row_sums - 1.0).abs().max().item()) < 1e-5


def test_clutrr_graph_extractor_and_disconnect_refusal() -> None:
    """Verify zero-regex entity/graph extraction, directional marking, and E4 disconnect corruption."""
    story = (
        "Ashley's daughter, Lillian, asked her mom to read her a story. "
        "Lillian's brother, Marcus, painted the fence. "
        "Marcus went hiking with his son, David."
    )
    query = "How is David related to Ashley?"
    ext = CLUTRRGraphExtractor(semantic=None)
    ext.fit_corpus_case_stats([story, "the mom asked her brother and his son to read a story."])
    res = ext.extract_batch([story], [query], labels=[9], hops_list=[3], collect_negatives=True)[0]

    assert res.head == "Ashley" and res.tail == "David"
    assert set(res.entities) == {"Ashley", "Lillian", "Marcus", "David"}
    edge_pairs = {(res.entities[u], res.entities[v]) for u, v, _, _, _, _ in res.edges}
    assert ("Ashley", "Lillian") in edge_pairs and ("Lillian", "Marcus") in edge_pairs and ("Marcus", "David") in edge_pairs
    marked = mark_entity_pair_text(res.edges[0][3], "Ashley", "Lillian")
    assert "[A] Ashley's [/A]" in marked and "[B] Lillian, [/B]" in marked

    corrupted = corrupt_story_disconnect(story, "Ashley", "David")
    assert corrupted is not None and "painted the fence" not in corrupted
    res_bad = ext.extract_batch([corrupted], [query], allow_fallback_bridge=False)[0]
    bad_pairs = {(res_bad.entities[u], res_bad.entities[v]) for u, v, _, _, _, _ in res_bad.edges}
    assert ("Lillian", "Marcus") not in bad_pairs

    # Verify E4 unsolvable cross-family splicing guarantees strictly disconnected graph
    row_a = {"story": "Ashley went hiking with her daughter Lillian.", "head": "Ashley", "tail": "Lillian"}
    row_b = {"story": "Marcus drove with his son David.", "head": "Marcus", "tail": "David"}
    spliced = build_unsolvable_cross_family_story(row_a, row_b)
    assert spliced is not None
    res_sp = ext.extract_batch([spliced[0]], [spliced[1]], allow_fallback_bridge=False)[0]
    assert res_sp.head == "Ashley" and res_sp.tail == "David"
    sp_pairs = {(res_sp.entities[u], res_sp.entities[v]) for u, v, _, _, _, _ in res_sp.edges}
    assert ("Ashley", "David") not in sp_pairs and ("Lillian", "Marcus") not in sp_pairs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for NeuralEdgeGrounder check")
def test_neural_edge_grounder_antisymmetric_direction_and_grads() -> None:
    """Verify NeuralEdgeGrounder produces distinct directional logits for `u->v` vs `v->u` and flows grads."""
    dev = torch.device("cuda")
    gr = NeuralEdgeGrounder(freeze_bottom_layers=18).to(dev)
    s = "Ashley's daughter, Lillian, asked her mom to read her a story."
    t_fwd = mark_entity_pair_text(s, "Ashley", "Lillian")
    t_rev = mark_entity_pair_text(s, "Lillian", "Ashley")
    enc = gr.encode_pairs([t_fwd, t_rev], dev)
    lg = gr(enc["input_ids"], enc["attention_mask"], enc["mask_a"], enc["mask_b"])
    assert lg.shape == (2, 21)
    assert float((lg[0] - lg[1]).abs().max().item()) > 1e-4, "Directional edge logits collapsed symmetrically!"
    loss = lg.pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0 for p in gr.head.parameters())
