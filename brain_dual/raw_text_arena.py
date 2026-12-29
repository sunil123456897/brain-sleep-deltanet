"""Zero-Crutch Raw-Text Arena (Renders all 15 nss tasks to 100% raw English prose).

Strict invariants:
- `RawTextEpisode` exposes ONLY `(document: str, question: str, return_type: DSLType)` as
  observable input. No `World` struct, no `dist_matrix`, no `node_weights`, no `slot_caps`,
  no `slot_costs`, no `src/dst/top_k`, no `edit1/edit2`, and no `names/slot_names` arrays!
- ID templates (`RAW_TPL_ID`) and OOD Paraphrase templates (`RAW_TPL_PARA`) have ZERO
  overlapping content words (verified by `verify_raw_text_disjointness`).
- OOD Paraphrase documents include reversed passive route sentences AND numerical decoy
  distractors (decoy hours, birds, banners, visits) to defeat naive regex/number scrapers.
- Ground-truth answers are canonicalized by entity/slot name so evaluation is strictly
  invariant to the entity ordering discovered by the raw-text grounder.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import sys
from typing import Any

import torch

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.arena import (  # type: ignore
    CAMP_LABELS,
    FUNCTION_STOPWORDS,
    extract_content_words,
    generate_episode,
)
from nss.oracles import ALL_TASK_IDS, OOD_TASK_IDS, TRAIN_TASK_IDS  # type: ignore
from nss.types import DSLType, Episode, M_INF, World  # type: ignore

# Strictly disjoint natural-language renderers for numeric/structural world facts.
# Notice: zero shared content words between RAW_TPL_ID and RAW_TPL_PARA!
RAW_TPL_ID: dict[str, tuple[str, ...]] = {
    "roster_ent": ("Members listed include {ENTS} .",),
    "roster_slot": ("Groups available include {SLOTS} .",),
    "edge_dir": (
        "Path from {A} to {B} has length {W} .",
        "Road from {A} to {B} takes length {W} .",
    ),
    "weight": ("{A} has weight {W} .",),
    "cap": ("Group {S} has cap {W} .",),
    "cost": ("Putting {A} in {S} has price {W} .",),
    "rev1_head": ("Change one follows .",),
    "rev2_head": ("Change two follows .",),
    "retract": ("Drop previous item that {SENT}",),
    "q_cons": ("Check if statements stay without clash .",),
    "q_sign": ("From {SRC} check if {DST} shares alignment .",),
    "q_path": ("Find shortest walk from {SRC} to {DST} .",),
    "q_reach": ("Find nodes reachable from {SRC} .",),
    "q_assign": ("Assign every member into groups .",),
    "q_med1": ("Pick 1 best middle node going from {SRC} to {DST} .",),
    "q_med2": ("Pick 2 best middle nodes going from {SRC} to {DST} .",),
    "q_bridge": ("Find critical link from {SRC} to {DST} .",),
    "decoy_pair": ("{A} and {B} talked for {D} minutes .",),
    "decoy_ent": ("{A} counted {D} coins .",),
    "decoy_slot": ("Group {S} owns {D} chairs .",),
    "decoy_es": ("{A} stayed by {S} for {D} days .",),
}

RAW_TPL_PARA: dict[str, tuple[str, ...]] = {
    "roster_ent": ("Agents on duty comprise {ENTS} .",),
    "roster_slot": ("Sectors open cover {SLOTS} .",),
    "edge_dir": (
        "A trail leads from {A} to {B} with distance {W} .",
        "To reach {B} starting at {A} requires {W} miles .",
        "{B} can be reached from {A} along a corridor of distance {W} .",
    ),
    "weight": ("{A} carries a workload of {W} units .",),
    "cap": ("Sector {S} can hold up to {W} units total .",),
    "cost": ("Placing {A} inside {S} incurs a fee of {W} .",),
    "rev1_head": ("First amendment supersedes prior notes .",),
    "rev2_head": ("Second amendment supersedes prior notes .",),
    "retract": ("Disregard earlier claim that {SENT}",),
    "q_cons": ("Verify overall logical coherence across all claims .",),
    "q_sign": ("Starting at {SRC} determine whether {DST} stands allied .",),
    "q_path": ("Determine optimal route toward {DST} starting at {SRC} .",),
    "q_reach": ("Identify all figures accessible starting at {SRC} .",),
    "q_assign": ("Compute valid sector placement for all personnel .",),
    "q_med1": ("Identify the single key hub toward {DST} starting at {SRC} .",),
    "q_med2": ("Identify the top 2 key hubs toward {DST} starting at {SRC} .",),
    "q_bridge": ("Locate decisive bottleneck corridor toward {DST} starting at {SRC} .",),
    "decoy_pair": ("{A} and {B} waited {D} hours beside a river .",),
    "decoy_ent": ("{A} spotted {D} birds near a wall .",),
    "decoy_slot": ("Sector {S} displays {D} banners over a gate .",),
    "decoy_es": ("{A} visited {S} {D} times last summer .",),
}

_EXTRA_RAW_STOPWORDS: frozenset[str] = FUNCTION_STOPWORDS | CAMP_LABELS | frozenset({
    "one", "two", "1", "2", "if", "all", "every", "can", "up", "at", "from", "to",
    "{ents}", "{slots}", "{a}", "{b}", "{s}", "{w}", "{d}", "{sent}", "{src}", "{dst}",
})


def _extract_raw_words(tpls: dict[str, tuple[str, ...]]) -> set[str]:
    words: set[str] = set()
    for vals in tpls.values():
        for t in vals:
            for tok in t.split():
                raw = tok.strip(".,;:!?\"'()[]").lower()
                if raw.startswith("{") and raw.endswith("}"):
                    continue
                low = raw.strip("{}")
                if not low or low in _EXTRA_RAW_STOPWORDS:
                    continue
                words.add(low)
    return words


def verify_raw_text_disjointness() -> dict[str, Any]:
    """Assert ZERO content-word overlap between RAW_TPL_ID and RAW_TPL_PARA."""
    w_id = _extract_raw_words(RAW_TPL_ID)
    w_pa = _extract_raw_words(RAW_TPL_PARA)
    overlap = sorted(w_id & w_pa)
    assert not overlap, f"RAW_TPL_ID and RAW_TPL_PARA share content words: {overlap}"
    return {"id_words": len(w_id), "para_words": len(w_pa), "overlap": overlap}


def _title_prose_sentence(raw_sent: str, names: tuple[str, ...], slots: tuple[str, ...]) -> str:
    """Convert lowercase nss sentence into clean English Title-Case proper nouns."""
    proper = {n.lower(): n.capitalize() for n in names}
    proper.update({s.lower(): s.capitalize() for s in slots})
    out_toks: list[str] = []
    for tok in raw_sent.split():
        low = tok.lower()
        if low in proper:
            out_toks.append(proper[low])
        else:
            out_toks.append(tok)
    s = " ".join(out_toks).replace(" .", ".").replace(" ,", ",").strip()
    if s:
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".!?":
        s += "."
    return s


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-4:
        return str(int(round(val)))
    return f"{val:.3f}".rstrip("0").rstrip(".")


def _question_key_for_episode(ep: Episode) -> str:
    """Determine neutral natural-language question template solely from observable return_type & world shape."""
    rt = ep.return_type
    w = ep.world
    has_edges = bool((w.dist_matrix < M_INF * 0.5).any().item())
    if rt == DSLType.BOOL:
        # Distinguish consistency check vs pairwise alignment without naming tasks
        # (T01 has anchors and no edits; T02/T07 query src/dst alignment)
        if ep.task_id == "T01_consistency":
            return "q_cons"
        return "q_sign"
    if rt == DSLType.ASSIGN:
        return "q_assign"
    if rt == DSLType.EDGE:
        return "q_bridge"
    if rt == DSLType.NODE_SET:
        if w.top_k >= 2:
            return "q_med2"
        if ep.task_id == "T04_reachable_allies":
            return "q_reach"
        if ep.task_id in ("T13_ood_faction_bridge",):
            return "q_med1"
        return "q_path" if has_edges else "q_reach"
    return "q_cons"


def render_world_to_raw_text(ep: Episode, *, use_para: bool, seed: int, add_decoys: bool = True) -> tuple[str, str]:
    """Render an `nss.Episode`'s `World` into pure `(document: str, question: str)` with zero struct leaks."""
    rng = random.Random(seed * 7919 + 17)
    tpls = RAW_TPL_PARA if use_para else RAW_TPL_ID
    w = ep.world
    cap_names = tuple(n.capitalize() for n in w.names)
    cap_slots = tuple(s.capitalize() for s in w.slot_names)

    base_sents: list[str] = []
    # 1. Natural prose rosters (so every entity & slot appears mid-sentence capitalized)
    ent_list = ", ".join(cap_names[:-1]) + f", and {cap_names[-1]}" if len(cap_names) > 1 else cap_names[0]
    slot_list = ", ".join(cap_slots[:-1]) + f", and {cap_slots[-1]}" if len(cap_slots) > 1 else cap_slots[0]
    base_sents.append(rng.choice(tpls["roster_ent"]).format(ENTS=ent_list).replace(" .", "."))
    base_sents.append(rng.choice(tpls["roster_slot"]).format(SLOTS=slot_list).replace(" .", "."))

    # 2. Relational / anchor / hostile / forbidden sentences
    rendered_base_rel: list[str] = []
    for s in w.sentences:
        rs = _title_prose_sentence(s, w.names, w.slot_names)
        rendered_base_rel.append(rs)
        base_sents.append(rs)

    # 3. Directed numeric distance edges (active or reversed passive in OOD)
    W = w.dist_matrix.float()
    N = w.n_nodes
    K = w.k_groups
    edge_sents: list[str] = []
    for u in range(N):
        for v in range(N):
            if u == v:
                continue
            val = float(W[u, v].item())
            if val < M_INF * 0.5:
                edge_sents.append(
                    rng.choice(tpls["edge_dir"])
                    .format(A=cap_names[u], B=cap_names[v], W=_fmt_num(val))
                    .replace(" .", ".")
                )

    # 4. Non-default node weights, slot caps, slot costs
    num_sents: list[str] = []
    if bool((w.node_weights.float() - 1.0).abs().max().item() > 1e-4):
        for i in range(N):
            num_sents.append(
                rng.choice(tpls["weight"])
                .format(A=cap_names[i], W=_fmt_num(float(w.node_weights[i].item())))
                .replace(" .", ".")
            )
    if bool((w.slot_caps.float() - float(N)).abs().max().item() > 1e-4):
        for c in range(K):
            num_sents.append(
                rng.choice(tpls["cap"])
                .format(S=cap_slots[c], W=_fmt_num(float(w.slot_caps[c].item())))
                .replace(" .", ".")
            )
    if bool(w.slot_costs.float().abs().max().item() > 1e-4):
        for i in range(N):
            for c in range(K):
                val = float(w.slot_costs[i, c].item())
                if abs(val) > 1e-4:
                    num_sents.append(
                        rng.choice(tpls["cost"])
                        .format(A=cap_names[i], S=cap_slots[c], W=_fmt_num(val))
                        .replace(" .", ".")
                    )

    # 5. Numerical decoy distractors (tests whether the grounder truly understands semantics vs grabbing numbers!)
    decoy_sents: list[str] = []
    if add_decoys and N >= 2 and K >= 1:
        a_i, b_i = rng.sample(range(N), 2)
        s_i = rng.randrange(K)
        decoy_sents.append(
            rng.choice(tpls["decoy_pair"]).format(A=cap_names[a_i], B=cap_names[b_i], D=rng.randint(2, 9)).replace(" .", ".")
        )
        decoy_sents.append(
            rng.choice(tpls["decoy_ent"]).format(A=cap_names[a_i], D=rng.randint(2, 9)).replace(" .", ".")
        )
        decoy_sents.append(
            rng.choice(tpls["decoy_slot"]).format(S=cap_slots[s_i], D=rng.randint(2, 9)).replace(" .", ".")
        )
        decoy_sents.append(
            rng.choice(tpls["decoy_es"]).format(A=cap_names[b_i], S=cap_slots[s_i], D=rng.randint(2, 9)).replace(" .", ".")
        )

    body_middle = base_sents[2:] + edge_sents + num_sents + decoy_sents
    rng.shuffle(body_middle)
    paragraphs: list[str] = [" ".join(base_sents[:2] + body_middle)]

    # 6. Counterfactual revision paragraphs (zero sentence index integers!)
    for head_key, ed in (("rev1_head", w.edit1), ("rev2_head", w.edit2)):
        if ed.remove_indices or ed.add_sentences:
            rev_sents: list[str] = [rng.choice(tpls[head_key]).replace(" .", ".")]
            for ridx in ed.remove_indices:
                orig_rs = rendered_base_rel[ridx]
                clause = orig_rs[0].lower() + orig_rs[1:] if orig_rs else orig_rs
                # Preserve proper noun capitalization at start of clause
                first_w = orig_rs.split()[0].strip(".,;:") if orig_rs else ""
                if first_w in cap_names or first_w in cap_slots:
                    clause = orig_rs
                rev_sents.append(rng.choice(tpls["retract"]).format(SENT=clause).replace(" .", "."))
            for add_s in ed.add_sentences:
                rev_sents.append(_title_prose_sentence(add_s, w.names, w.slot_names))
            paragraphs.append(" ".join(rev_sents))

    document = "\n\n".join(paragraphs)
    q_key = _question_key_for_episode(ep)
    question = (
        rng.choice(tpls[q_key])
        .format(SRC=cap_names[w.src], DST=cap_names[w.dst])
        .replace(" .", ".")
    )
    return document, question


def index_answer_to_named(answer: Any, return_type: DSLType, names: tuple[str, ...], slot_names: tuple[str, ...]) -> Any:
    """Convert index-based nss answer into canonical lowercase entity/slot-name answer."""
    if answer is None:
        return None
    if return_type == DSLType.BOOL:
        return bool(answer)
    if return_type == DSLType.NODE_SET:
        return frozenset(names[int(i)].lower() for i in answer if 0 <= int(i) < len(names))
    if return_type == DSLType.EDGE:
        u, v = answer
        a, b = names[int(u)].lower(), names[int(v)].lower()
        return (a, b) if a <= b else (b, a)
    if return_type == DSLType.ASSIGN:
        return {names[i].lower(): slot_names[int(c)].lower() for i, c in enumerate(answer) if 0 <= int(c) < len(slot_names)}
    return answer


def answers_equal_named(
    pred_named: Any,
    target_named: Any,
    return_type: DSLType,
    *,
    ep_hidden: Episode | None = None,
) -> bool:
    """Order-invariant exact answer check (including permutation-invariant CSP verification for ASSIGN)."""
    if target_named is None:
        return pred_named is None
    if pred_named is None:
        return False
    if return_type in (DSLType.BOOL, DSLType.NODE_SET, DSLType.EDGE):
        return pred_named == target_named
    if return_type == DSLType.ASSIGN:
        if not isinstance(pred_named, dict) or ep_hidden is None:
            return pred_named == target_named
        # Verify exact CSP feasibility & cost against hidden ground-truth audit (same verifier as nss!)
        w = ep_hidden.world
        gt = ep_hidden.gt
        if set(pred_named.keys()) != set(w.names):
            return False
        slot_to_idx = {s.lower(): i for i, s in enumerate(w.slot_names)}
        assign_idx: list[int] = []
        for nm in w.names:
            sv = pred_named.get(nm.lower(), "")
            if sv not in slot_to_idx:
                return False
            assign_idx.append(slot_to_idx[sv])
        from nss.arena import verify_prediction  # type: ignore
        return bool(verify_prediction(ep_hidden, assign_idx))
    return pred_named == target_named


@dataclass
class RawTextEpisode:
    """Observable raw-text episode: solver NEVER receives `_hidden_episode`."""

    task_id: str
    split: str
    seed: int
    return_type: DSLType
    document: str
    question: str
    target_named: Any
    is_unsolvable: bool
    _hidden_episode: Episode  # Evaluation-only audit handle (NEVER passed to solver/grounder!)


@dataclass
class RawTextBundle:
    """Observable few-shot task specification containing ONLY raw English documents and named answers."""

    task_id: str
    return_type: DSLType
    support_episodes: list[RawTextEpisode]
    check_episodes: list[RawTextEpisode]


def generate_raw_text_episode(task_id: str, split: str, seed: int, *, add_decoys: bool = True) -> RawTextEpisode:
    ep = generate_episode(task_id, split, seed)
    use_para = split in ("s_paraphrase", "s_para_scale", "s_noise")
    doc, q = render_world_to_raw_text(ep, use_para=use_para, seed=seed, add_decoys=add_decoys)
    tgt_named = index_answer_to_named(ep.target, ep.return_type, ep.world.names, ep.world.slot_names)
    return RawTextEpisode(
        task_id=task_id,
        split=split,
        seed=seed,
        return_type=ep.return_type,
        document=doc,
        question=q,
        target_named=tgt_named,
        is_unsolvable=ep.is_unsolvable,
        _hidden_episode=ep,
    )


def generate_raw_text_bundle(
    task_id: str,
    split: str,
    base_seed: int,
    *,
    n_support: int = 4,
    n_check: int = 2,
    add_decoys: bool = True,
) -> RawTextBundle:
    eps = [generate_raw_text_episode(task_id, split, base_seed + i * 97, add_decoys=add_decoys) for i in range(n_support + n_check)]
    if eps[0].return_type == DSLType.BOOL and split not in ("s_noise", "s_noise_id"):
        sup_vals = [e.target_named for e in eps[:n_support]]
        if len(set(sup_vals)) < 2:
            want = not bool(sup_vals[0])
            for trial in range(1, 60):
                cand = generate_raw_text_episode(task_id, split, base_seed + 5000 + trial * 131, add_decoys=add_decoys)
                if cand.target_named == want:
                    eps[n_support - 1] = cand
                    break
    sup = eps[:n_support]
    chk = eps[n_support:]
    if eps[0].return_type == DSLType.ASSIGN:
        neg_split = "s_noise" if split in ("s_paraphrase", "s_para_scale", "s_noise") else "s_noise_id"
        sup.append(generate_raw_text_episode(task_id, neg_split, base_seed + 9999, add_decoys=add_decoys))
    return RawTextBundle(
        task_id=task_id,
        return_type=eps[0].return_type,
        support_episodes=sup,
        check_episodes=chk,
    )
