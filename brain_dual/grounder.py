"""Zero-Regex NLI Raw-Text Grounder: `(document: str, question: str) -> World`.

Strict zero-cheat invariants:
- ZERO regexes (`re` is NOT imported!)
- ZERO hardcoded domain keywords, entity lists, slot lists, or task names.
- Entity/slot discovery uses purely syntactic mid-sentence capitalization + sentence-local
  contrastive NLI (`person/agent` vs `zone/sector/group`).
- Numeric facts (directed edges, node weights, slot capacities, assignment costs) and decoy
  rejection use batched contrastive NLI (`ModernBERT-NLI-NegCal`).
- Directed edge orientation & query `src`/`dst` use NLI role margins `start(A-B) + dst(B-A)`,
  handling both active and reversed passive syntax zero-shot.
- Counterfactual retractions match earlier sentences via NLI entailment/conflict overlap
  without sentence indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import torch

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.kernels_semantic import ModernBERTNLIBackend, find_mentioned_items  # type: ignore
from nss.types import DSLType, FactEdit, M_INF, World  # type: ignore


@dataclass
class GroundingReport:
    """Telemetry from grounding a raw English document into a typed `World`."""

    world: World
    n_entities: int
    n_slots: int
    n_edges_parsed: int
    n_decoys_rejected: int
    n_revisions: int
    n_retractions: int


def _split_sentences(paragraph: str) -> list[str]:
    """Minimal punctuation sentence splitter (zero regexes, preserves decimals like 3.93)."""
    sents: list[str] = []
    cur: list[str] = []
    text = paragraph.strip()
    n = len(text)
    for i, ch in enumerate(text):
        cur.append(ch)
        is_term = ch in "!?" or (
            ch == "."
            and not (i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit())
        )
        if is_term:
            s = "".join(cur).strip()
            if s:
                sents.append(s)
            cur = []
    rem = "".join(cur).strip()
    if rem:
        sents.append(rem)
    return sents


def _extract_numbers(sentence: str) -> list[float]:
    """Extract numeric literals cleanly without regexes."""
    nums: list[float] = []
    for raw in sentence.split():
        clean = raw.strip(".,;:!?\"'()[]{}")
        if not clean:
            continue
        try:
            nums.append(float(clean))
        except ValueError:
            continue
    return nums


def _is_proper_mid_token(tok: str) -> str | None:
    clean = tok.strip(".,;:!?\"'()[]{}")
    if len(clean) >= 2 and clean[0].isupper() and clean[1:].islower() and clean.isalpha():
        return clean
    return None


def _normalize_for_nss(sentence: str) -> str:
    """Lowercase and add space before trailing period matching nss TextState token style."""
    s = sentence.strip().lower()
    if s.endswith(".") and not s.endswith(" ."):
        s = s[:-1].rstrip() + " ."
    return s


class RawTextGrounder:
    """Zero-regex, zero-template semantic grounder powered by `ModernBERT-NLI-NegCal`."""

    def __init__(self, semantic: ModernBERTNLIBackend) -> None:
        self.semantic = semantic

    def _discover_entities_and_slots(self, base_sents: list[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Discover entities and slots from mid-sentence proper nouns via sentence-level NLI role classification."""
        # Collect sentences containing >= 2 mid-sentence proper nouns (roster/summary sentences first),
        # plus fallback per-token sentences for any proper noun not in a multi-item sentence.
        roster_sents: list[tuple[str, list[str]]] = []
        tok_first_sent: dict[str, str] = {}
        for s in base_sents:
            toks = s.split()
            mids: list[str] = []
            for ti in range(1, len(toks)):
                w = _is_proper_mid_token(toks[ti])
                if w is not None:
                    if w not in mids:
                        mids.append(w)
                    if w not in tok_first_sent:
                        tok_first_sent[w] = s
            if len(mids) >= 2 and not _extract_numbers(s):
                roster_sents.append((s, mids))

        entities: list[str] = []
        slots: list[str] = []
        assigned: set[str] = set()

        # Classify multi-item roster sentences (highest signal, works for arbitrary slot labels like Alpha/North)
        if roster_sents:
            r_pairs: list[tuple[str, str]] = []
            for s, _ in roster_sents:
                r_pairs.append((s, "This mentions individual people."))
                r_pairs.append((s, "This mentions categories, zones, or slots."))
            r_scores = self.semantic.score_pairs(r_pairs)
            # Prioritize largest-cardinality roster sentences (true rosters have >= 2 entities/slots)
            for idx, (s, mids) in enumerate(roster_sents):
                if len(mids) < 2:
                    continue
                # Skip ordinary binary relational sentences when we already have bigger roster sentences
                if len(mids) == 2 and any(len(m2) >= 3 for _, m2 in roster_sents):
                    # Still classify 2-slot rosters (e.g., "Sectors open cover North and South.")
                    pass
                tp, fp, _ = r_scores[2 * idx]
                ts, fs, _ = r_scores[2 * idx + 1]
                margin = (tp - fp) - (ts - fs)
                if margin >= 0.15:
                    for w in mids:
                        wl = w.lower()
                        if wl not in assigned:
                            entities.append(wl)
                            assigned.add(wl)
                elif margin <= -0.15:
                    for w in mids:
                        wl = w.lower()
                        if wl not in assigned:
                            slots.append(wl)
                            assigned.add(wl)

        # Fallback for any remaining mid-sentence proper noun not yet assigned
        rem_words = [w for w in tok_first_sent if w.lower() not in assigned]
        if rem_words:
            f_pairs: list[tuple[str, str]] = []
            for w in rem_words:
                s = tok_first_sent[w]
                f_pairs.append((s, f"{w} is an individual person."))
                f_pairs.append((s, f"{w} is a category, zone, or slot."))
            f_scores = self.semantic.score_pairs(f_pairs)
            for idx, w in enumerate(rem_words):
                tp, fp, _ = f_scores[2 * idx]
                ts, fs, _ = f_scores[2 * idx + 1]
                if max(tp, ts) < 0.30:
                    continue
                if (tp - fp) >= (ts - fs):
                    entities.append(w.lower())
                else:
                    slots.append(w.lower())

        if not entities:
            entities = ["entity0"]
        if not slots:
            slots = ["slot0", "slot1", "slot2"]
        return tuple(entities), tuple(slots)

    def _classify_numeric_sentences(
        self,
        num_records: list[tuple[str, list[int], list[int], float]],
        names: tuple[str, ...],
        slots: tuple[str, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        N = len(names)
        K = len(slots)
        cap_n = tuple(x.capitalize() for x in names)
        cap_s = tuple(x.capitalize() for x in slots)

        dist_mat = torch.full((N, N), M_INF, dtype=torch.float32)
        dist_mat.fill_diagonal_(0.0)
        node_weights = torch.ones((N,), dtype=torch.float32)
        slot_caps = torch.full((K,), float(N), dtype=torch.float32)
        slot_costs = torch.zeros((N, K), dtype=torch.float32)

        if not num_records:
            return dist_mat, node_weights, slot_caps, slot_costs, 0, 0

        # Batch 1: classify whether each numeric sentence is a genuine fact vs decoy
        cls_pairs: list[tuple[str, str]] = []
        kinds: list[str] = []
        for s, ents, sls, val in num_records:
            v_str = str(int(val)) if abs(val - round(val)) < 1e-4 else f"{val:.3f}".rstrip("0").rstrip(".")
            if len(ents) == 2 and len(sls) == 0:
                a, b = cap_n[ents[0]], cap_n[ents[1]]
                cls_pairs.append((s, f"There is a route, path, or road connecting {a} and {b}."))
                kinds.append("edge")
            elif len(ents) == 1 and len(sls) == 0:
                a = cap_n[ents[0]]
                cls_pairs.append((s, f"This specifies the weight or burden of {a}."))
                kinds.append("weight")
            elif len(ents) == 0 and len(sls) == 1:
                sl = cap_s[sls[0]]
                cls_pairs.append((s, f"{sl} has a maximum capacity limit of {v_str}."))
                kinds.append("cap")
            elif len(ents) == 1 and len(sls) == 1:
                a, sl = cap_n[ents[0]], cap_s[sls[0]]
                cls_pairs.append((s, f"Assigning {a} to {sl} has cost or fee {v_str}."))
                kinds.append("cost")
            else:
                cls_pairs.append((s, "This states a numeric rule."))
                kinds.append("other")

        cls_scores = self.semantic.score_pairs(cls_pairs)

        # Collect accepted directed edge sentences for batched orientation scoring;
        # keep highest-confidence NLI fact if multiple sentences target the same entity/slot.
        dir_indices: list[int] = []
        dir_pairs: list[tuple[str, str]] = []
        best_w_sc: dict[int, float] = {}
        best_c_sc: dict[int, float] = {}
        best_u_sc: dict[tuple[int, int], float] = {}
        n_decoys = 0
        for idx, ((s, ents, sls, val), kind, (t_p, f_p, _)) in enumerate(zip(num_records, kinds, cls_scores)):
            margin = t_p - f_p
            if margin < 0.50:
                n_decoys += 1
                continue
            if kind == "edge":
                a, b = cap_n[ents[0]], cap_n[ents[1]]
                dir_indices.append(idx)
                dir_pairs.extend([
                    (s, f"You start at {a} and go to {b}."),
                    (s, f"You start at {b} and go to {a}."),
                ])
            elif kind == "weight":
                ei = ents[0]
                if margin >= best_w_sc.get(ei, -1e9):
                    best_w_sc[ei] = margin
                    node_weights[ei] = float(val)
            elif kind == "cap":
                si = sls[0]
                if margin >= best_c_sc.get(si, -1e9):
                    best_c_sc[si] = margin
                    slot_caps[si] = float(val)
            elif kind == "cost":
                key_es = (ents[0], sls[0])
                if margin >= best_u_sc.get(key_es, -1e9):
                    best_u_sc[key_es] = margin
                    slot_costs[ents[0], sls[0]] = float(val)

        n_edges = 0
        if dir_pairs:
            d_scores = self.semantic.score_pairs(dir_pairs)
            for k_i, rec_idx in enumerate(dir_indices):
                _, ents, _, val = num_records[rec_idx]
                u, v = ents[0], ents[1]
                s_ab, s_ba = d_scores[2 * k_i], d_scores[2 * k_i + 1]
                margin_uv = (s_ab[0] - s_ab[1]) - (s_ba[0] - s_ba[1])
                if margin_uv >= 0.0:
                    dist_mat[u, v] = float(val)
                else:
                    dist_mat[v, u] = float(val)
                n_edges += 1

        return dist_mat, node_weights, slot_caps, slot_costs, n_edges, n_decoys

    def _parse_revision_paragraph(
        self,
        rev_sents: list[str],
        base_rel_raw: list[str],
        names: tuple[str, ...],
        slots: tuple[str, ...],
    ) -> tuple[FactEdit, int]:
        """Ground a natural-language revision paragraph into `FactEdit(remove_indices, add_sentences)`."""
        # Skip header sentence (mentions 0 entities and 0 slots)
        active = [
            s for s in rev_sents
            if find_mentioned_items(s, names) or find_mentioned_items(s, slots)
        ]
        if not active:
            return FactEdit(), 0

        ret_scores = self.semantic.score_pairs([
            (s, "This tells you to ignore or remove an earlier statement.") for s in active
        ])

        remove_indices: list[int] = []
        add_sentences: list[str] = []
        for s, (t_r, f_r, _) in zip(active, ret_scores):
            if (t_r - f_r) > 0.35:
                # Match against base sentences sharing the same entities and slots
                r_ents = set(find_mentioned_items(s, names))
                r_slots = set(find_mentioned_items(s, slots))
                cands = [
                    bi for bi, bs in enumerate(base_rel_raw)
                    if set(find_mentioned_items(bs, names)) == r_ents
                    and set(find_mentioned_items(bs, slots)) == r_slots
                ]
                if len(cands) == 1:
                    if cands[0] not in remove_indices:
                        remove_indices.append(cands[0])
                elif len(cands) > 1:
                    # Break ties via highest NLI entailment margin that the retraction refers to the candidate
                    m_pairs = [(s, f"The earlier statement was: {base_rel_raw[bi]}") for bi in cands]
                    m_sc = self.semantic.score_pairs(m_pairs)
                    best_bi = max(zip(cands, m_sc), key=lambda x: x[1][0] - x[1][1])[0]
                    if best_bi not in remove_indices:
                        remove_indices.append(best_bi)
            else:
                add_sentences.append(_normalize_for_nss(s))

        return FactEdit(remove_indices=tuple(remove_indices), add_sentences=tuple(add_sentences)), len(remove_indices)

    def _parse_question(self, question: str, names: tuple[str, ...]) -> tuple[int, int, int]:
        """Extract `(src, dst, top_k)` from raw English question via NLI role margins."""
        ents = find_mentioned_items(question, names)
        cap_n = tuple(x.capitalize() for x in names)
        src, dst = 0, (1 if len(names) > 1 else 0)
        if len(ents) == 1:
            src = ents[0]
            dst = (src + 1) % max(1, len(names))
        elif len(ents) >= 2:
            u, v = ents[0], ents[1]
            a, b = cap_n[u], cap_n[v]
            r = self.semantic.score_pairs([
                (question, f"You start at {a} and go to {b}."),
                (question, f"You start at {b} and go to {a}."),
                (question, f"{a} is the starting point."),
                (question, f"{b} is the starting point."),
                (question, f"{a} is the destination."),
                (question, f"{b} is the destination."),
            ])
            m_sg = (r[0][0] - r[0][1]) - (r[1][0] - r[1][1])
            m_sd = ((r[2][0] - r[2][1]) - (r[3][0] - r[3][1])) + ((r[5][0] - r[5][1]) - (r[4][0] - r[4][1]))
            margin_uv = m_sg + 0.5 * m_sd
            if margin_uv >= 0.0:
                src, dst = u, v
            else:
                src, dst = v, u

        tk_scores = self.semantic.score_pairs([
            (question, "The question asks for 2 items."),
            (question, "The question asks for 1 item."),
        ])
        m2 = (tk_scores[0][0] - tk_scores[0][1]) - (tk_scores[1][0] - tk_scores[1][1])
        top_k = 2 if m2 > 1.0 else 1
        return src, dst, top_k

    def ground(self, document: str, question: str) -> GroundingReport:
        """Ground pure `(document, question)` strings into a typed `nss.World` with zero struct metadata."""
        raw_paras = [p.strip() for p in document.strip().split("\n\n") if p.strip()]
        if not raw_paras:
            raw_paras = [document.strip()]
        base_sents = _split_sentences(raw_paras[0])
        names, slots = self._discover_entities_and_slots(base_sents)

        # Separate non-numeric relational sentences from numeric sentences (and skip multi-item roster sentences)
        base_rel_raw: list[str] = []
        base_rel_nss: list[str] = []
        num_records: list[tuple[str, list[int], list[int], float]] = []

        for s in base_sents:
            ents = find_mentioned_items(s, names)
            sls = find_mentioned_items(s, slots)
            nums = _extract_numbers(s)
            if len(ents) > 2 or len(sls) > 1:
                continue  # Roster / summary sentence
            if nums:
                num_records.append((s, ents, sls, nums[0]))
            elif ents or sls:
                base_rel_raw.append(s)
                base_rel_nss.append(_normalize_for_nss(s))

        dist_mat, node_weights, slot_caps, slot_costs, n_edges, n_decoys = self._classify_numeric_sentences(
            num_records, names, slots
        )

        # Ground optional revision paragraphs (edit1, edit2)
        edit1 = FactEdit()
        edit2 = FactEdit()
        n_revisions = 0
        n_retractions = 0
        if len(raw_paras) >= 2:
            rev_checks = self.semantic.score_pairs([
                (p, "This announces a change, update, or revision.")
                for p in raw_paras[1:3]
            ])
            rev_edits: list[FactEdit] = []
            for p_txt, (t_u, f_u, _) in zip(raw_paras[1:3], rev_checks):
                if (t_u - f_u) > -0.25:
                    ed, n_ret = self._parse_revision_paragraph(_split_sentences(p_txt), base_rel_raw, names, slots)
                    rev_edits.append(ed)
                    n_revisions += 1
                    n_retractions += n_ret
            if len(rev_edits) >= 1:
                edit1 = rev_edits[0]
            if len(rev_edits) >= 2:
                edit2 = rev_edits[1]

        src, dst, top_k = self._parse_question(question, names)
        world = World(
            n_nodes=len(names),
            names=names,
            slot_names=slots,
            sentences=tuple(base_rel_nss),
            dist_matrix=dist_mat,
            src=src,
            dst=dst,
            k_groups=len(slots),
            top_k=top_k,
            node_weights=node_weights,
            slot_caps=slot_caps,
            slot_costs=slot_costs,
            edit1=edit1,
            edit2=edit2,
        )
        return GroundingReport(
            world=world,
            n_entities=len(names),
            n_slots=len(slots),
            n_edges_parsed=n_edges,
            n_decoys_rejected=n_decoys,
            n_revisions=n_revisions,
            n_retractions=n_retractions,
        )
