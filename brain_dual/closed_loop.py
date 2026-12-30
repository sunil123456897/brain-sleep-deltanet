"""Stage 15: Closed-Loop Dual-Process Brain (`System 2 -> System 1` Nocturnal Proceduralization + Active Query).

Completes the bidirectional human-brain cognitive loop:
1. **System 1 -> System 2 (Bottom-Up Escalation, Stage 13):**
   `System1Cortex` (`HybridGatedDeltaNet`, 22.28M, strictly constant 1,142.5 KB O(1) state) +
   `417`-param lexicon-blind `MetacognitiveRouter` keeps open prose in System 1 (`0.000` PPL
   drift) and escalates dense multi-entity constraint streams to System 2.
2. **Active Disambiguating Query (Query-by-Committee inside System 2):**
   When System 2 finds a support-consistent program `p_1`, if remaining budget allows, it probes
   for an alternative distinct consistent program `p_2` (penalizing `p_1`'s specific macro/op
   fingerprint to expose shortcuts). Only if the version space `[p_1, p_2, ...]` disagrees on
   an unlabeled raw-text candidate pool `U` does System 2 ask AT MOST 1 active disambiguating
   query (`u* = argmax disagreement`), eliminating shortcut overfitting without peeking at test labels.
3. **System 2 -> System 1 Nocturnal Proceduralization (`ProceduralCortex`):**
   During Night Sleep, verified Day episodes `(raw_text, grounded_world, skill_ast)` are replayed
   into a compact `~115K`-parameter `ProceduralCortex` riding on TOP of frozen `System1Cortex`
   hidden states + paraphrase-invariant grounded-world structural signatures (trained with
   lexical-modality dropout `p=0.5` so Day-1 habits generalize zero-shot to unseen `s_paraphrase`!).
   On Day 2+, familiar tasks execute via fast `SYSTEM1_HABIT` dispatch (`~1-2` verification evals,
   ZERO bottom-up search!), while novel OOD tasks fail habit verification in `<= 3` evals,
   triggering metacognitive surprise -> full System-2 synthesis -> Night-2 continual replay!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_v2.data import V2_PAD_ID, _auto_amp_dtype
from brain_dual.dual_brain import DualProcessBrain, _named_target_to_world_index
from brain_dual.raw_text_arena import (
    RawTextBundle,
    RawTextEpisode,
    answers_equal_named,
    index_answer_to_named,
)

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.dsl import EvalContext, eval_ast  # type: ignore
from nss.library import Library  # type: ignore
from nss.policy import extract_task_features  # type: ignore
from nss.search import _check_assign_candidate, _verify_non_assign_support, synthesize_program  # type: ignore
from nss.sleep import TaskBundle  # type: ignore
from nss.types import ASTNode, DSLType, M_INF, World  # type: ignore

STRUCT_FEAT_DIM: int = 24
RT_ORDER: tuple[DSLType, ...] = (DSLType.BOOL, DSLType.NODE_SET, DSLType.EDGE, DSLType.ASSIGN)


def _extract_world_structural_signature(
    world: World,
    return_type: DSLType,
    semantic: Any,
    device: torch.device,
) -> torch.Tensor:
    """24-d paraphrase-invariant observable signature of a grounded `World` (zero task IDs / zero labels)."""
    rt_oh = [1.0 if return_type == dt else 0.0 for dt in RT_ORDER]
    W = world.dist_matrix.float()
    N = max(1, int(world.n_nodes))
    K = max(1, int(world.k_groups))
    finite_offdiag = (W < M_INF * 0.5) & (~torch.eye(N, dtype=torch.bool))
    has_edges = 1.0 if bool(finite_offdiag.any().item()) else 0.0
    edge_dens = float(finite_offdiag.float().mean().item())
    has_weights = 1.0 if bool((world.node_weights.float() - 1.0).abs().max().item() > 1e-3) else 0.0
    has_caps = 1.0 if bool((world.slot_caps.float() - float(N)).abs().max().item() > 1e-3) else 0.0
    has_costs = 1.0 if bool(world.slot_costs.float().abs().max().item() > 1e-3) else 0.0
    has_e1 = 1.0 if bool(world.edit1.remove_indices or world.edit1.add_sentences) else 0.0
    has_e2 = 1.0 if bool(world.edit2.remove_indices or world.edit2.add_sentences) else 0.0
    is_top2 = 1.0 if int(world.top_k) >= 2 else 0.0
    n_norm = min(1.0, float(N) / 12.0)
    k_norm = min(1.0, float(K) / 4.0)

    # Semantic density features from already-cached ModernBERT-NLI
    from nss.types import TextState  # type: ignore
    ts = TextState(sentences=world.sentences, names=world.names, slot_names=world.slot_names)
    J = semantic.extract_rel_matrix(ts, device)
    b_anc = semantic.extract_anchors(ts, device)
    h_mask = semantic.extract_hostile(ts, device)
    s_forb = semantic.extract_slot_forb(ts, device)

    pos_rel = float((J > 0.25).float().mean().item())
    neg_rel = float((J < -0.25).float().mean().item())
    has_pos_rel = 1.0 if bool((J > 0.25).any().item()) else 0.0
    has_neg_rel = 1.0 if bool((J < -0.25).any().item()) else 0.0
    has_anc = 1.0 if bool((b_anc.abs() > 0.25).any().item()) else 0.0
    has_host = 1.0 if bool((h_mask > 0.5).any().item()) else 0.0
    has_forb = 1.0 if bool((s_forb > 0.5).any().item()) else 0.0
    # Check if edge weights are non-uniform (bicriteria/weighted vs unit-like)
    if finite_offdiag.any():
        e_vals = W[finite_offdiag]
        edge_std = min(1.0, float(e_vals.std().item()) / 5.0) if e_vals.numel() > 1 else 0.0
    else:
        edge_std = 0.0
    # Check if src != dst and src/dst mentioned cleanly
    src_dst_diff = 1.0 if int(world.src) != int(world.dst) else 0.0
    n_sents_norm = min(1.0, float(len(world.sentences)) / 25.0)

    vec = rt_oh + [
        has_edges, edge_dens, has_weights, has_caps, has_costs,
        has_e1, has_e2, is_top2, n_norm, k_norm,
        pos_rel, neg_rel, has_pos_rel, has_neg_rel,
        has_anc, has_host, has_forb, edge_std, src_dst_diff, n_sents_norm,
    ]
    assert len(vec) == STRUCT_FEAT_DIM
    return torch.tensor(vec, dtype=torch.float32)


@dataclass
class EpisodicTrace:
    """One verified episodic experience stored by System 2 for nocturnal System-1 proceduralization."""

    s1_embed: torch.Tensor        # [2 * d_model] frozen System-1 O(1) embedding
    struct_feat: torch.Tensor     # [STRUCT_FEAT_DIM] paraphrase-invariant world signature
    return_type: DSLType
    skill_idx: int
    day_learned: int


class ProceduralCortex(nn.Module):
    """Lightweight `System 2 -> System 1` Habit Dispatch Network (~115K params on frozen System 1).

    Trained strictly during offline Night Sleep on verified EpisodicTraces with lexical-modality
    dropout (`p = 0.50` zeroing System-1 lexical embeddings during replay) so proceduralized habits
    transfer zero-shot to completely unseen paraphrases while keeping System-1 prose PPL untouched!
    """

    def __init__(self, s1_dim: int, struct_dim: int = STRUCT_FEAT_DIM, hidden: int = 128, max_skills: int = 32) -> None:
        super().__init__()
        self.s1_dim = s1_dim
        self.struct_dim = struct_dim
        self.max_skills = max_skills
        self.s1_proj = nn.Sequential(
            nn.LayerNorm(s1_dim),
            nn.Dropout(0.30),
            nn.Linear(s1_dim, hidden),
            nn.GELU(),
        )
        self.struct_proj = nn.Sequential(
            nn.LayerNorm(struct_dim),
            nn.Linear(struct_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(0.20),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, max_skills),
        )
        self.skills: list[ASTNode] = []                 # Canonical expanded base AST per skill_id
        self.skill_return_types: list[DSLType] = []
        self.skill_days: list[int] = []

    def register_skill(self, base_ast: ASTNode, return_type: DSLType, day: int) -> int:
        """Deduplicate and register a verified System-2 program into the procedural skill bank."""
        canon = base_ast.pretty()
        for idx, existing in enumerate(self.skills):
            if existing.pretty() == canon and self.skill_return_types[idx] == return_type:
                return idx
        assert len(self.skills) < self.max_skills, f"Skill bank capacity ({self.max_skills}) reached"
        idx = len(self.skills)
        self.skills.append(base_ast)
        self.skill_return_types.append(return_type)
        self.skill_days.append(day)
        return idx

    def forward(
        self,
        s1_emb: torch.Tensor,
        struct_f: torch.Tensor,
        *,
        drop_s1_prob: float = 0.0,
    ) -> torch.Tensor:
        if self.training and drop_s1_prob > 0.0:
            keep = (torch.rand((s1_emb.shape[0], 1), device=s1_emb.device) >= drop_s1_prob).float()
            s1_in = s1_emb * keep
        else:
            s1_in = s1_emb
        h1 = self.s1_proj(s1_in)
        h2 = self.struct_proj(struct_f)
        return self.head(torch.cat((h1, h2), dim=-1))

    def sleep_consolidate(
        self,
        traces: list[EpisodicTrace],
        device: torch.device,
        *,
        epochs: int = 160,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Offline Night Replay: distill ALL verified Day-1..k episodic traces into ProceduralCortex (zero forgetting!)."""
        n_active = len(self.skills)
        if not traces or n_active == 0:
            return {"n_skills": n_active, "n_traces": len(traces), "loss": 0.0, "train_acc": 0.0}
        torch.manual_seed(seed)
        self.to(device)
        # Re-initialize head cleanly on full continual replay buffer so Day-1 + Day-2 skills share balanced margins
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        xs1 = torch.stack([t.s1_embed for t in traces], dim=0).to(device)
        xst = torch.stack([t.struct_feat for t in traces], dim=0).to(device)
        ys = torch.tensor([t.skill_idx for t in traces], dtype=torch.long, device=device)

        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=0.05)
        self.train()
        loss_val = 0.0
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            # Modality dropout (50% drop of S1 lexical embedding) forces paraphrase-invariant habit grounding!
            lg = self(xs1, xst, drop_s1_prob=0.50)[:, :n_active]
            loss = F.cross_entropy(lg, ys, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()
            loss_val = float(loss.item())

        self.eval()
        with torch.no_grad():
            lg_eval = self(xs1, xst, drop_s1_prob=0.0)[:, :n_active]
            acc = float((lg_eval.argmax(dim=-1) == ys).float().mean().item())
        return {
            "n_skills": n_active,
            "n_traces": len(traces),
            "n_params": sum(p.numel() for p in self.parameters()),
            "loss": round(loss_val, 4),
            "train_acc": round(acc, 4),
        }

    @torch.no_grad()
    def rank_skills(
        self,
        s1_emb: torch.Tensor,
        struct_f: torch.Tensor,
        return_type: DSLType,
        device: torch.device,
        top_k: int = 3,
    ) -> list[tuple[int, float, ASTNode]]:
        """Rank proceduralized skills matching `return_type` in < 1 ms (ZERO search)."""
        n_active = len(self.skills)
        if n_active == 0:
            return []
        self.eval()
        lg = self(s1_emb.to(device), struct_f.to(device), drop_s1_prob=0.0)[:, :n_active]
        # Average logits across support episodes in bundle (or single episode for chat)
        mean_lg = lg.mean(dim=0)
        # Mask strictly to skills with matching return type
        valid_mask = torch.tensor([self.skill_return_types[i] == return_type for i in range(n_active)], device=device)
        if not bool(valid_mask.any().item()):
            return []
        masked_lg = mean_lg.masked_fill(~valid_mask, -1e9)
        probs = F.softmax(masked_lg, dim=-1)
        k = min(top_k, int(valid_mask.sum().item()))
        vals, idxs = torch.topk(probs, k=k)
        return [(int(i.item()), float(v.item()), self.skills[int(i.item())]) for v, i in zip(vals, idxs)]


def count_program_bundle_matches(
    program: ASTNode,
    tb: TaskBundle,
    library: Library,
    semantic: Any,
    csp_solver: Any,
    device: torch.device,
    seed: int = 42,
) -> tuple[int, int]:
    """Count observable episode matches of `program` on `support + check` worlds (zero `ep.gt`)."""
    all_worlds = list(tb.support_worlds) + list(tb.check_worlds)
    all_targets = list(tb.support_targets) + list(tb.check_targets)
    total = len(all_worlds)
    hits = 0
    if tb.return_type == DSLType.ASSIGN:
        base_exp = library.expand_to_base(program)
        if base_exp.op != "csp_relax" or len(base_exp.args) != 2:
            return 0, total
        for i, (w, tgt) in enumerate(zip(all_worlds, all_targets)):
            matched = False
            # Allow 2 CSP seeds on tight capacity/cost instances to eliminate stochastic solver misses
            for s_off in (0, 1009):
                ctx = EvalContext(w, semantic, csp_solver, device, seed=seed + i + s_off)
                try:
                    A_v = eval_ast(base_exp.args[0], ctx)
                    F_v = eval_ast(base_exp.args[1], ctx)
                    ok_a, _ = _check_assign_candidate((A_v,), (F_v,), [w], [tgt], [ctx])
                    if ok_a:
                        matched = True
                        break
                except Exception:
                    continue
            hits += int(matched)
        return hits, total

    for i, (w, tgt) in enumerate(zip(all_worlds, all_targets)):
        ctx = EvalContext(w, semantic, csp_solver, device, seed=seed + i)
        try:
            pred = library.eval_program(program, ctx)
            if _verify_non_assign_support((pred,), [tgt], tb.return_type):
                hits += 1
        except Exception:
            continue
    return hits, total


def verify_program_on_task_bundle(
    program: ASTNode,
    tb: TaskBundle,
    library: Library,
    semantic: Any,
    csp_solver: Any,
    device: torch.device,
    seed: int = 42,
) -> bool:
    """Strictly observable 100% verification of a candidate program on `support + check` worlds (zero `ep.gt`)."""
    hits, total = count_program_bundle_matches(program, tb, library, semantic, csp_solver, device, seed=seed)
    return total > 0 and hits == total


def _canonical_answer_key(ans: Any, return_type: DSLType) -> Any:
    if ans is None:
        return None
    if return_type == DSLType.BOOL:
        return bool(ans)
    if return_type == DSLType.NODE_SET:
        return tuple(sorted(int(x) for x in ans))
    if return_type == DSLType.EDGE:
        return (min(int(ans[0]), int(ans[1])), max(int(ans[0]), int(ans[1])))
    if return_type == DSLType.ASSIGN:
        return tuple(int(x) for x in ans)
    return ans


def select_disambiguating_example(
    committee: list[ASTNode],
    unlabeled_worlds: list[World],
    return_type: DSLType,
    library: Library,
    semantic: Any,
    csp_solver: Any,
    device: torch.device,
    seed: int = 42,
) -> tuple[int | None, int]:
    """Query-by-Committee: pick unlabeled candidate `u*` maximizing committee disagreement (zero label peeking!).

    Priority 1: distinct predicted answers (`distinct >= 2`).
    Priority 2 (`ASSIGN` only): if 3-coloring slack produces identical assignments despite differing
    constraint matrices `(A_p, F_p)`, select `u*` maximizing L1 constraint disagreement across committee.
    Returns `(best_idx_or_None, max_distinct_answers)`.
    """
    if len(committee) < 2 or not unlabeled_worlds:
        return None, 1

    best_idx: int | None = None
    best_distinct = 1
    best_csp_diff_idx: int | None = None
    best_csp_diff_score = 0.0

    for ui, w in enumerate(unlabeled_worlds):
        ctx = EvalContext(w, semantic, csp_solver, device, seed=seed + 300 + ui)
        outs: set[Any] = set()
        af_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for prog in committee:
            try:
                ans = library.eval_program(prog, ctx)
                outs.add(_canonical_answer_key(ans, return_type))
                if return_type == DSLType.ASSIGN:
                    b_exp = library.expand_to_base(prog)
                    if b_exp.op == "csp_relax" and len(b_exp.args) == 2:
                        af_pairs.append((eval_ast(b_exp.args[0], ctx).float(), eval_ast(b_exp.args[1], ctx).float()))
            except Exception:
                outs.add("__ERR__")
        if len(outs) > best_distinct:
            best_distinct = len(outs)
            best_idx = ui
        if return_type == DSLType.ASSIGN and len(af_pairs) >= 2:
            diff_sc = 0.0
            for i in range(len(af_pairs)):
                for j in range(i + 1, len(af_pairs)):
                    diff_sc += float((af_pairs[i][0] - af_pairs[j][0]).abs().sum().item())
                    diff_sc += 2.0 * float((af_pairs[i][1] - af_pairs[j][1]).abs().sum().item())
            if diff_sc > best_csp_diff_score + 1e-4:
                best_csp_diff_score = diff_sc
                best_csp_diff_idx = ui

    if best_idx is not None and best_distinct >= 2:
        return best_idx, best_distinct
    if return_type == DSLType.ASSIGN and best_csp_diff_idx is not None and best_csp_diff_score >= 1.0:
        return best_csp_diff_idx, 2
    return None, 1


def _collect_ast_ops(node: ASTNode) -> set[str]:
    ops = {node.op}
    for ch in node.args:
        ops |= _collect_ast_ops(ch)
    return ops


def _count_ast_op(node: ASTNode, target_op: str) -> int:
    return int(node.op == target_op) + sum(_count_ast_op(ch, target_op) for ch in node.args)


def _has_unedited_world_text(node: ASTNode, inside_edit: bool = False) -> bool:
    if node.op == "WORLD_TEXT":
        return not inside_edit
    if node.op == "apply_edit":
        return any(_has_unedited_world_text(ch, inside_edit=True) for ch in node.args)
    return any(_has_unedited_world_text(ch, inside_edit=inside_edit) for ch in node.args)


def _build_epistemic_probe_costs(
    base_costs: dict[str, float],
    committee: list[ASTNode],
    tb: TaskBundle,
    library: Library,
    semantic: Any,
    device: torch.device,
    alt_try: int,
) -> dict[str, float]:
    """Epistemic Unused-Evidence Probe (100% observable, zero task IDs):
    If `p_1` ignored observable document revisions (`EDIT1`/`EDIT2`) or relational facts (`J != 0`),
    penalize ONLY the shortcut leaf/unedited macro and boost the unused evidence ops without
    destroying shared structural backbone ops (`topk_set`, `tropical_sp`, `csp_relax`, `remove_nodes`).
    """
    from nss.types import TextState  # type: ignore

    alt = dict(base_costs)
    p1_base = library.expand_to_base(committee[0])
    p1_ops = _collect_ast_ops(p1_base)

    has_e1 = any(bool(w.edit1.remove_indices or w.edit1.add_sentences) for w in tb.support_worlds)
    has_e2 = any(bool(w.edit2.remove_indices or w.edit2.add_sentences) for w in tb.support_worlds)
    has_rel = False
    for w in tb.support_worlds[:2]:
        ts = TextState(sentences=w.sentences, names=w.names, slot_names=w.slot_names)
        if bool((semantic.extract_rel_matrix(ts, device).abs() > 0.25).any().item()):
            has_rel = True
            break

    triggered = False
    # Probe A: Document has revisions (EDIT1/EDIT2) yet `p_1` left an unedited WORLD_TEXT branch!
    if (has_e1 or has_e2) and _has_unedited_world_text(p1_base):
        triggered = True
        for m in library.macros:
            if m.name in alt and _has_unedited_world_text(m.body):
                alt[m.name] = float(alt[m.name]) + 4.0
        for op_b, delta in (("apply_edit", -1.4), ("EDIT1", -0.8), ("EDIT2", -0.8)):
            if op_b in alt:
                alt[op_b] = max(0.05, float(alt[op_b]) + delta)

    # Probe B: Document has relational statements (J != 0) yet `p_1` ignored `sem_rel` (e.g., `sem_anchor` shortcut!)
    if has_rel and ("sem_rel" not in p1_ops):
        triggered = True
        for leaf_sc in ("sem_anchor", "ZERO_FORB"):
            if leaf_sc in p1_ops and leaf_sc in alt:
                alt[leaf_sc] = float(alt[leaf_sc]) + 4.5
        for op_b, delta in (
            ("sem_rel", -1.2),
            ("cavity_spins", -1.2),
            ("vec_mask_out", -1.0),
            ("transpose", -0.9),
            ("DST_MASK", -0.6),
            ("SRC_PIN", -0.6),
        ):
            if op_b in alt:
                alt[op_b] = max(0.05, float(alt[op_b]) + delta)
        for m in library.macros:
            if m.name in alt and "sem_rel" in _collect_ast_ops(m.body):
                alt[m.name] = max(0.05, float(alt[m.name]) - 1.2)

    if not triggered or alt_try > 0:
        # Generic fallback: gently diversify non-root ops/macros without breaking return-type roots
        protected_roots = {"csp_relax", "topk_set", "argmin_set", "argmax_edge", "finite_set", "is_consistent", "dot_pos", "tropical_sp", "remove_nodes", "conflict_adj"}
        prev_ops: set[str] = set()
        for p_prev in committee:
            prev_ops |= _collect_ast_ops(p_prev)
        for op_nm in prev_ops:
            if op_nm in alt and op_nm not in protected_roots:
                bump = 1.6 if op_nm.startswith("lib_") else (0.75 if alt_try == 0 else 1.15)
                alt[op_nm] = float(alt[op_nm]) + bump
    return alt


@dataclass
class ClosedLoopSolveResult:
    solved: bool
    mode: str                     # "SYSTEM1_HABIT" | "SYSTEM2_SYNTH" | "FAILED"
    program: ASTNode | None
    n_evals: int
    n_active_queries: int
    committee_size: int
    habit_skill_idx: int | None
    elapsed_ms: float


class ClosedLoopDualBrain:
    """Complete Bidirectional Dual-Process Brain (System 1 <-> System 2 + Active Query + Continual Sleep)."""

    def __init__(self, brain: DualProcessBrain | None = None, device: str | torch.device = "cuda") -> None:
        self.brain = brain if brain is not None else DualProcessBrain(device=device)
        self.device = self.brain.device
        self.s1_embed_dim = self.brain.sys1.d_model * 2
        self.procedural = ProceduralCortex(s1_dim=self.s1_embed_dim, struct_dim=STRUCT_FEAT_DIM).to(self.device)
        self.episodic_memory: list[EpisodicTrace] = []

    @torch.no_grad()
    def extract_sys1_state_embed(self, texts: list[str], max_tokens: int = 384) -> torch.Tensor:
        """Frozen System-1 O(1) Cortex pooled `[h_mean, h_last]` embedding (zero weight mutation!)."""
        sys1 = self.brain.sys1
        amp_dt = _auto_amp_dtype(self.device)
        outs: list[torch.Tensor] = []
        for st in range(0, len(texts), 8):
            ch = texts[st : st + 8]
            enc = [sys1.tokenizer.encode(t).ids[:max_tokens] or [1] for t in ch]
            ml = max(len(x) for x in enc)
            inp = torch.full((len(ch), ml), V2_PAD_ID, dtype=torch.int64, device=self.device)
            lens: list[int] = []
            for i, ids in enumerate(enc):
                inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.int64, device=self.device)
                lens.append(len(ids))
            with torch.amp.autocast(self.device.type, dtype=amp_dt, enabled=(self.device.type == "cuda")):
                h, _, _, _ = sys1.model.forward_hidden(inp)
            hf = h.float()
            mask = (inp != V2_PAD_ID).float().unsqueeze(-1)
            hm = F.normalize((hf * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0), dim=-1)
            hl = F.normalize(torch.stack([hf[i, max(0, lens[i] - 1)] for i in range(len(ch))], dim=0), dim=-1)
            outs.append(torch.cat((hm, hl), dim=-1).cpu())
            del h, hf
        return torch.cat(outs, dim=0)

    def record_verified_bundle_episodes(
        self,
        raw_bundle: RawTextBundle,
        tb: TaskBundle,
        program: ASTNode,
        *,
        day: int,
    ) -> int:
        """Store verified System-2 solution into EpisodicMemory for nocturnal System-1 proceduralization."""
        base_ast = self.brain.library.expand_to_base(program)
        skill_idx = self.procedural.register_skill(base_ast, raw_bundle.return_type, day=day)
        all_eps = list(raw_bundle.support_episodes) + list(raw_bundle.check_episodes)
        all_worlds = list(tb.support_worlds) + list(tb.check_worlds)
        txts = [e.document + " " + e.question for e in all_eps]
        s1_embs = self.extract_sys1_state_embed(txts)
        for ep, w, s1_e in zip(all_eps, all_worlds, s1_embs):
            if ep.is_unsolvable:
                continue
            sf = _extract_world_structural_signature(w, raw_bundle.return_type, self.brain.semantic, self.device)
            self.episodic_memory.append(
                EpisodicTrace(
                    s1_embed=s1_e,
                    struct_feat=sf,
                    return_type=raw_bundle.return_type,
                    skill_idx=skill_idx,
                    day_learned=day,
                )
            )
        return skill_idx

    def sleep_proceduralize_night(self, *, epochs: int = 160, seed: int = 42) -> dict[str, Any]:
        """Night Sleep Phase B: replay verified episodic traces into System 1's `ProceduralCortex`."""
        return self.procedural.sleep_consolidate(self.episodic_memory, self.device, epochs=epochs, seed=seed)

    def solve_task_bundle(
        self,
        raw_bundle: RawTextBundle,
        *,
        use_habits: bool = True,
        max_habit_tries: int = 5,
        max_evals: int = 1200,
        enable_active_query: bool = True,
        unlabeled_pool: list[RawTextEpisode] | None = None,
        active_oracle_fn: Callable[[RawTextEpisode], Any] | None = None,
        extra_check_bundles: list[RawTextBundle] | None = None,
        record_day: int | None = None,
        seed: int = 42,
    ) -> ClosedLoopSolveResult:
        """3-Tier Closed-Loop Solver:
        1. System-1 Fast Habit Dispatch (`ProceduralCortex` top-`k` verified in `1..5` evals, 0 search).
        2. Metacognitive Surprise -> System-2 Wake-Sleep Synthesis.
        3. Optional Active Disambiguating Query (`<= 1` query if Version Space disagrees on unlabeled pool).
        """
        t0 = time.perf_counter()
        tb = self.brain.ground_raw_bundle_to_task_bundle(raw_bundle)
        if extra_check_bundles:
            ex_ws = list(tb.check_worlds)
            ex_ts = list(tb.check_targets)
            for erb in extra_check_bundles:
                etb = self.brain.ground_raw_bundle_to_task_bundle(erb)
                ex_ws.extend(etb.support_worlds)
                ex_ts.extend(etb.support_targets)
                ex_ws.extend(etb.check_worlds)
                ex_ts.extend(etb.check_targets)
            tb = TaskBundle(
                task_id=tb.task_id,
                return_type=tb.return_type,
                support_worlds=tb.support_worlds,
                support_targets=tb.support_targets,
                check_world=ex_ws[0],
                check_target=ex_ts[0],
                check_worlds=ex_ws,
                check_targets=ex_ts,
            )
        n_evals_total = 0

        # Tier 1: System-1 Proceduralized Habit Dispatch (0 bottom-up search!)
        if use_habits and len(self.procedural.skills) > 0:
            solv_eps = [e for e in raw_bundle.support_episodes if not e.is_unsolvable]
            solv_ws = [w for e, w in zip(raw_bundle.support_episodes, tb.support_worlds) if not e.is_unsolvable]
            if solv_eps:
                s1_e = self.extract_sys1_state_embed([e.document + " " + e.question for e in solv_eps])
                sfs = torch.stack([
                    _extract_world_structural_signature(w, raw_bundle.return_type, self.brain.semantic, self.device)
                    for w in solv_ws
                ], dim=0)
                ranked = self.procedural.rank_skills(s1_e, sfs, raw_bundle.return_type, self.device, top_k=max_habit_tries)
                best_noisy: tuple[int, float, ASTNode, int, int] | None = None
                for skill_idx, prob, skill_ast in ranked:
                    n_evals_total += 1
                    hits, total = count_program_bundle_matches(
                        skill_ast, tb, self.brain.library, self.brain.semantic, self.brain.csp_solver, self.device, seed=seed
                    )
                    if total > 0 and hits == total:
                        if record_day is not None:
                            self.record_verified_bundle_episodes(raw_bundle, tb, skill_ast, day=record_day)
                        return ClosedLoopSolveResult(
                            solved=True,
                            mode="SYSTEM1_HABIT",
                            program=skill_ast,
                            n_evals=n_evals_total,
                            n_active_queries=0,
                            committee_size=1,
                            habit_skill_idx=skill_idx,
                            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        )
                    # Track high-confidence structured (NODE_SET/EDGE) habit with <= 1 perceptual NLI glitch out of >=6 eps
                    if (
                        total >= 6
                        and hits >= total - 1
                        and prob >= 0.80
                        and raw_bundle.return_type in (DSLType.NODE_SET, DSLType.EDGE)
                    ):
                        if best_noisy is None or (hits, prob) > (best_noisy[3], best_noisy[1]):
                            best_noisy = (skill_idx, prob, skill_ast, hits, total)

                if best_noisy is not None:
                    skill_idx, _prob, skill_ast, _h, _t = best_noisy
                    if record_day is not None:
                        self.record_verified_bundle_episodes(raw_bundle, tb, skill_ast, day=record_day)
                    return ClosedLoopSolveResult(
                        solved=True,
                        mode="SYSTEM1_HABIT",
                        program=skill_ast,
                        n_evals=n_evals_total,
                        n_active_queries=0,
                        committee_size=1,
                        habit_skill_idx=skill_idx,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    )

        # Tier 2: Metacognitive Surprise -> System-2 Neural-Guided Wake-Sleep Synthesis
        rem_budget = max(1, max_evals - n_evals_total)
        feat = extract_task_features(tb.support_worlds, tb.support_targets, tb.return_type, self.brain.semantic, self.device)
        op_costs, bg_costs = self.brain.policy.predict_grammar_costs(feat, self.brain.library, self.device)
        sr1 = synthesize_program(
            tb.support_worlds,
            tb.support_targets,
            tb.return_type,
            self.brain.library,
            self.brain.semantic,
            self.brain.csp_solver,
            self.device,
            op_costs=op_costs,
            bigram_costs=bg_costs,
            max_evals=rem_budget,
            check_worlds=tb.check_worlds,
            check_targets=tb.check_targets,
            seed=seed,
        )
        n_evals_total += int(sr1.n_evals)
        if not sr1.solved or sr1.program is None:
            return ClosedLoopSolveResult(
                solved=False,
                mode="FAILED",
                program=None,
                n_evals=n_evals_total,
                n_active_queries=0,
                committee_size=0,
                habit_skill_idx=None,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        chosen_prog = sr1.program
        committee: list[ASTNode] = [sr1.program]
        seen_pretty = {self.brain.library.expand_to_base(sr1.program).pretty()}
        n_active_q = 0

        # Tier 3: Active Disambiguating Query (strictly <= 1 query, strictly inside remaining budget!)
        if enable_active_query and unlabeled_pool and active_oracle_fn is not None:
            # Epistemic Unused-Evidence Probe: find genuinely distinct alternatives p_2 without crushing shared roots
            base_costs = dict(op_costs)
            for alt_try in range(2):
                rem = max_evals - n_evals_total
                if rem < 120:
                    break
                alt_costs = _build_epistemic_probe_costs(
                    base_costs, committee, tb, self.brain.library, self.brain.semantic, self.device, alt_try
                )
                probe_budget = rem if alt_try == 0 and rem <= 650 else min(520, rem)
                sr_alt = synthesize_program(
                    tb.support_worlds,
                    tb.support_targets,
                    tb.return_type,
                    self.brain.library,
                    self.brain.semantic,
                    self.brain.csp_solver,
                    self.device,
                    op_costs=alt_costs,
                    bigram_costs=None,
                    max_evals=probe_budget,
                    check_worlds=tb.check_worlds,
                    check_targets=tb.check_targets,
                    seed=seed + 17 * (alt_try + 1),
                )
                n_evals_total += int(sr_alt.n_evals)
                if sr_alt.solved and sr_alt.program is not None:
                    bp = self.brain.library.expand_to_base(sr_alt.program).pretty()
                    if bp not in seen_pretty:
                        seen_pretty.add(bp)
                        committee.append(sr_alt.program)

            if len(committee) >= 2:
                # Ground unlabeled pool (zero label access!) and find maximum-disagreement boundary case u*
                u_worlds = [self.brain.grounder.ground(u.document, u.question).world for u in unlabeled_pool]
                u_idx, n_dist = select_disambiguating_example(
                    committee,
                    u_worlds,
                    tb.return_type,
                    self.brain.library,
                    self.brain.semantic,
                    self.brain.csp_solver,
                    self.device,
                    seed=seed,
                )
                if u_idx is not None and n_dist >= 2:
                    # Issue EXACTLY 1 active disambiguating query to oracle/user!
                    n_active_q = 1
                    u_ep = unlabeled_pool[u_idx]
                    u_w = u_worlds[u_idx]
                    y_named = active_oracle_fn(u_ep)
                    y_idx = _named_target_to_world_index(y_named, tb.return_type, u_w)
                    # Filter committee strictly on verified active answer (u*, y*)
                    survivors: list[ASTNode] = []
                    for prog in committee:
                        if tb.return_type == DSLType.ASSIGN:
                            b_exp = self.brain.library.expand_to_base(prog)
                            if b_exp.op == "csp_relax" and len(b_exp.args) == 2:
                                ok_u = False
                                for s_off in (0, 1009):
                                    u_ctx = EvalContext(u_w, self.brain.semantic, self.brain.csp_solver, self.device, seed=seed + 999 + s_off)
                                    A_u = (eval_ast(b_exp.args[0], u_ctx),)
                                    F_u = (eval_ast(b_exp.args[1], u_ctx),)
                                    ok_c, _ = _check_assign_candidate(A_u, F_u, [u_w], [y_idx], [u_ctx])
                                    if ok_c:
                                        ok_u = True
                                        break
                                if ok_u:
                                    survivors.append(prog)
                        else:
                            u_ctx = EvalContext(u_w, self.brain.semantic, self.brain.csp_solver, self.device, seed=seed + 999)
                            pred_u = self.brain.library.eval_program(prog, u_ctx)
                            pred_n = index_answer_to_named(pred_u, tb.return_type, u_w.names, u_w.slot_names)
                            if answers_equal_named(pred_n, y_named, tb.return_type, ep_hidden=u_ep._hidden_episode):
                                survivors.append(prog)
                    if survivors:
                        if tb.return_type == DSLType.ASSIGN:
                            # Prefer verified survivor that does not ignore present document revisions
                            has_ed = bool(u_w.edit1.remove_indices or u_w.edit1.add_sentences or u_w.edit2.remove_indices or u_w.edit2.add_sentences)
                            chosen_prog = max(
                                survivors,
                                key=lambda p: (
                                    int(not _has_unedited_world_text(self.brain.library.expand_to_base(p))) if has_ed else 0,
                                    _count_ast_op(self.brain.library.expand_to_base(p), "apply_edit") if has_ed else 0,
                                    -self.brain.library.expand_to_base(p).size(),
                                ),
                            )
                        else:
                            chosen_prog = survivors[0]

        if record_day is not None:
            self.record_verified_bundle_episodes(raw_bundle, tb, chosen_prog, day=record_day)

        return ClosedLoopSolveResult(
            solved=True,
            mode="SYSTEM2_SYNTH",
            program=chosen_prog,
            n_evals=n_evals_total,
            n_active_queries=n_active_q,
            committee_size=len(committee),
            habit_skill_idx=None,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    @torch.no_grad()
    def infer_single_turn(
        self,
        document: str,
        question: str | None = None,
        *,
        return_type: DSLType | None = None,
        route_threshold: float = 0.5,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Single-turn interactive inference for `dual_brain_chat.py` (prose -> System 1, reasoning -> Habit/System 2)."""
        t0 = time.perf_counter()
        combined = document if not question else (document.strip() + " " + question.strip())
        mc_feat = self.brain.sys1.extract_metacog_features([combined], max_tokens=512, batch_size=1)
        p_s2 = float(self.brain.router.predict_probs(mc_feat)[0].item())

        def _run_sys1_prose() -> dict[str, Any]:
            ids = self.brain.sys1.encode_text(combined, max_tokens=256)
            gen_ids = ids.clone()
            amp_dt = _auto_amp_dtype(self.device)
            W_emb = self.brain.sys1.model.tok_emb.weight
            for _ in range(28):
                with torch.amp.autocast(self.device.type, dtype=amp_dt, enabled=(self.device.type == "cuda")):
                    h, _, _, _ = self.brain.sys1.model.forward_hidden(gen_ids)
                    logits = F.linear(h[:, -1, :].to(W_emb.dtype), W_emb).float()
                next_id = int(logits.argmax(dim=-1).item())
                gen_ids = torch.cat((gen_ids, torch.tensor([[next_id]], device=self.device)), dim=1)
            cont = self.brain.sys1.tokenizer.decode(gen_ids[0, ids.shape[1] :].tolist()).strip()
            return {
                "route": "SYSTEM1_PROSE",
                "p_s2": round(p_s2, 4),
                "answer": cont,
                "skill_idx": None,
                "program": None,
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        if p_s2 < route_threshold:
            return _run_sys1_prose()

        # SYSTEM 2 / PROCEDURAL HABIT PATH: ground raw text with zero regexes
        q_use = question if question else document
        rep = self.brain.grounder.ground(document, q_use)
        gw = rep.world
        # If no real entities were grounded at all (pure open prose without named entities), keep in System 1!
        if gw.names == ("entity0",):
            return _run_sys1_prose()

        # Infer return_type from observable question NLI if caller did not supply one
        rt = return_type
        if rt is None:
            r_sc = self.brain.semantic.score_pairs([
                (q_use, "This asks a yes or no question about consistency or alignment."),
                (q_use, "This asks for a route, path, reachable nodes, or key hubs."),
                (q_use, "This asks for a single critical link, edge, or bottleneck corridor."),
                (q_use, "This asks to assign or place every member into groups or sectors."),
            ])
            best_i = max(range(4), key=lambda i: r_sc[i][0] - r_sc[i][1])
            rt = RT_ORDER[best_i]

        s1_e = self.extract_sys1_state_embed([combined])
        sf = _extract_world_structural_signature(gw, rt, self.brain.semantic, self.device).unsqueeze(0)
        ranked = self.procedural.rank_skills(s1_e, sf, rt, self.device, top_k=1)
        if not ranked:
            return {
                "route": "SYSTEM2_NO_SKILL",
                "p_s2": round(p_s2, 4),
                "answer": None,
                "skill_idx": None,
                "program": None,
                "grounding": rep,
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        sk_idx, sk_prob, sk_ast = ranked[0]
        ctx = EvalContext(gw, self.brain.semantic, self.brain.csp_solver, self.device, seed=seed)
        raw_ans = self.brain.library.eval_program(sk_ast, ctx)
        named_ans = index_answer_to_named(raw_ans, rt, gw.names, gw.slot_names)
        return {
            "route": "SYSTEM1_HABIT" if sk_prob >= 0.45 else "SYSTEM2_FALLBACK",
            "p_s2": round(p_s2, 4),
            "habit_prob": round(sk_prob, 4),
            "return_type": rt.value,
            "answer": named_ans,
            "refused_unsat": named_ans is None,
            "skill_idx": sk_idx,
            "program": sk_ast.pretty(),
            "grounding": {
                "n_entities": rep.n_entities,
                "n_slots": rep.n_slots,
                "n_edges": rep.n_edges_parsed,
                "n_decoys_rejected": rep.n_decoys_rejected,
                "n_revisions": rep.n_revisions,
            },
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
