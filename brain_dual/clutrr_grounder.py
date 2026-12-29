"""Zero-Regex External Raw-Text Graph Grounder for CLUTRR (`tasksource/clutrr`).

Strict zero-cheat invariants:
- ZERO regexes (`re` is NOT imported!).
- ZERO hardcoded person names, stopword lists, or kinship composition rules.
- Person entity discovery combines distributional capitalization statistics learned strictly
  on the training corpus with optional `ModernBERT-NLI` semantic filtering (`person` vs
  `place/event/holiday/day/movie`).
- Extracts the FULL candidate directed entity graph per raw English story (`same-sentence`
  pairs + `1-entity` pronoun bridges + fallback adjacent bridges only when disconnected),
  avoiding brittle greedy single-path shortcuts on crowdsourced missing-period run-ons.
- `NeuralEdgeGrounder` wraps `ModernBERT-base` with entity span markers (`[A]` / `[B]`)
  and antisymmetric pairwise readout `[h_cls, h_u, h_v, h_u - h_v, h_u * h_v]` predicting
  20 directed atomic kinship relations + `NONE` in a single forward pass per edge, trained
  strictly via Wake-Sleep compositional supervision (ZERO gold intermediate edge labels!).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import random
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

NSS_ROOT = Path(r"E:\эксперименты\neuro_symbolic_sleep")
if str(NSS_ROOT) not in sys.path:
    sys.path.insert(0, str(NSS_ROOT))

from nss.kernels_semantic import MODERNBERT_BACKBONE, ModernBERTNLIBackend  # type: ignore

# 18 official CLUTRR target relation classes + 2 intermediate atomic predicates (husband, wife) + NONE
CLUTRR_TARGET_RELS: tuple[str, ...] = (
    "aunt", "brother", "daughter", "daughter-in-law", "father", "father-in-law",
    "granddaughter", "grandfather", "grandmother", "grandson", "mother", "mother-in-law",
    "nephew", "niece", "sister", "son", "son-in-law", "uncle",
)
ATOMIC_RELS_20: tuple[str, ...] = CLUTRR_TARGET_RELS + ("husband", "wife")
NONE_IDX: int = len(ATOMIC_RELS_20)       # 20 = no direct relation stated between (u, v)
NUM_EDGE_CLASSES: int = len(ATOMIC_RELS_20) + 1  # 21


def split_sentences_noregex(text: str) -> list[str]:
    """Minimal punctuation sentence splitter (zero regexes)."""
    sents: list[str] = []
    cur: list[str] = []
    for ch in text.strip():
        cur.append(ch)
        if ch in ".!?":
            s = "".join(cur).strip()
            if s:
                sents.append(s)
            cur = []
    rem = "".join(cur).strip()
    if rem:
        sents.append(rem)
    return sents


def _clean_token(raw: str) -> tuple[str, bool]:
    clean = raw.strip(".,;:!?\"'()[]{}")
    poss = clean.endswith("'s") or clean.endswith("\u2019s")
    if poss:
        clean = clean[:-2]
    return clean, poss


def extract_cap_words(sentence: str) -> list[str]:
    """Extract capitalized alphabetic words (handling possessives, zero regexes)."""
    out: list[str] = []
    for raw in sentence.split():
        clean, _ = _clean_token(raw)
        if len(clean) >= 2 and clean[0].isupper() and clean[1:].islower() and clean.isalpha():
            out.append(clean)
    return out


def mark_entity_pair_text(ctx: str, u: str, v: str) -> str:
    """Wrap entity tokens `u` (source) and `v` (target) with explicit directional markers (zero regexes)."""
    out_toks: list[str] = []
    for raw in ctx.split():
        clean, _ = _clean_token(raw)
        if clean == u:
            out_toks.extend(("[A]", raw, "[/A]"))
        elif clean == v:
            out_toks.extend(("[B]", raw, "[/B]"))
        else:
            out_toks.append(raw)
    return f"{u} -> {v} : " + " ".join(out_toks)


@dataclass
class GroundedCLUTRRGraph:
    """Full candidate entity graph extracted purely from raw English `(story, query)`."""

    story: str
    query: str
    head: str
    tail: str
    entities: tuple[str, ...]
    head_idx: int
    tail_idx: int
    # Each edge: (u_idx, v_idx, marked_text, raw_ctx, u_name, v_name)
    edges: tuple[tuple[int, int, str, str, str, str], ...]
    # Hard-negative (NONE) marked texts (distant + missing-period merged unrelated sentences)
    negative_texts: tuple[str, ...]
    label: int | None = None
    hops: int = 0


class CLUTRRGraphExtractor:
    """Zero-regex, zero-stopword entity & full candidate-graph extractor for external CLUTRR prose."""

    def __init__(self, semantic: ModernBERTNLIBackend | None = None, max_entities: int = 14) -> None:
        self.semantic = semantic
        self.max_entities = max_entities
        self.cap_cnt: Counter[str] = Counter()
        self.low_cnt: Counter[str] = Counter()
        self._person_cache: dict[tuple[str, str], bool] = {}

    def fit_corpus_case_stats(self, train_stories: list[str]) -> None:
        """Compute purely distributional capitalization statistics strictly on training prose."""
        self.cap_cnt.clear()
        self.low_cnt.clear()
        for st in train_stories:
            for raw in st.split():
                c, _ = _clean_token(raw)
                if len(c) >= 2 and c.isalpha():
                    if c[0].isupper() and c[1:].islower():
                        self.cap_cnt[c.lower()] += 1
                    elif c.islower():
                        self.low_cnt[c] += 1

    def is_dist_proper(self, word: str) -> bool:
        wl = word.lower()
        c, l = self.cap_cnt[wl], self.low_cnt[wl]
        if c + l == 0:
            return True  # Unseen capitalized word (e.g. unseen OOD person name)
        return (c / (c + l)) >= 0.80

    def _batch_filter_persons(self, word_sent_pairs: list[tuple[str, str]]) -> dict[tuple[str, str], bool]:
        missing = [ws for ws in dict.fromkeys(word_sent_pairs) if ws not in self._person_cache]
        if missing:
            if self.semantic is None:
                for ws in missing:
                    self._person_cache[ws] = True
            else:
                nli_pairs: list[tuple[str, str]] = []
                for w, s in missing:
                    nli_pairs.append((s, f"{w} is a person."))
                    nli_pairs.append((s, f"{w} is a place, event, holiday, day of the week, or movie."))
                scores = self.semantic.score_pairs(nli_pairs)
                for idx, ws in enumerate(missing):
                    tp, fp, _ = scores[2 * idx]
                    tn, fn, _ = scores[2 * idx + 1]
                    self._person_cache[ws] = ((tp - fp) - (tn - fn)) > 0.65
        return {ws: self._person_cache[ws] for ws in word_sent_pairs}

    def _parse_query_head_tail(self, query: str) -> tuple[str, str]:
        """Extract `(head, tail)` strictly from raw English query (zero dataset metadata peeking)."""
        toks = query.split()
        caps: list[str] = []
        for raw in toks[1:]:
            for w in extract_cap_words(raw):
                if w not in caps:
                    caps.append(w)
        if len(caps) >= 2:
            tail, head = caps[0], caps[1]
            if self.semantic is not None:
                r = self.semantic.score_pairs([
                    (query, f"The question asks what relation {caps[0]} has to {caps[1]}."),
                    (query, f"The question asks what relation {caps[1]} has to {caps[0]}."),
                ])
                if (r[1][0] - r[1][1]) > (r[0][0] - r[0][1]) + 0.15:
                    tail, head = caps[1], caps[0]
            return head, tail
        if len(caps) == 1:
            return caps[0], caps[0]
        return "", ""

    def extract_batch(
        self,
        stories: list[str],
        queries: list[str],
        *,
        labels: list[int] | None = None,
        hops_list: list[int] | None = None,
        collect_negatives: bool = False,
        allow_fallback_bridge: bool = False,
        seed: int = 42,
    ) -> list[GroundedCLUTRRGraph]:
        """Extract full candidate directed entity graphs from raw `(story, query)` batches."""
        rng = random.Random(seed)
        sents_all: list[list[str]] = []
        cand_map_all: list[dict[str, str]] = []
        all_ws: list[tuple[str, str]] = []

        for st in stories:
            sents = split_sentences_noregex(st)
            sents_all.append(sents)
            w2s: dict[str, str] = {}
            for s in sents:
                for w in extract_cap_words(s):
                    if self.is_dist_proper(w) and w not in w2s:
                        w2s[w] = s
                        all_ws.append((w, s))
            cand_map_all.append(w2s)

        is_person = self._batch_filter_persons(all_ws)
        results: list[GroundedCLUTRRGraph] = []

        for idx, (st, q) in enumerate(zip(stories, queries)):
            sents = sents_all[idx]
            w2s = cand_map_all[idx]
            head, tail = self._parse_query_head_tail(q)

            ents: list[str] = [w for w, s in w2s.items() if is_person.get((w, s), False)]
            for qe in (head, tail):
                if qe and qe not in ents:
                    ents.append(qe)
            if len(ents) > self.max_entities:
                keep = [e for e in (head, tail) if e]
                ents = keep + [e for e in ents if e not in keep][: self.max_entities - len(keep)]
            e2i = {e: i for i, e in enumerate(ents)}
            sent_ents = [[w for w in dict.fromkeys(extract_cap_words(s)) if w in e2i] for s in sents]

            # 1. Same-sentence candidate edges
            pair_ctx: dict[tuple[int, int], str] = {}
            for s, in_s in zip(sents, sent_ents):
                for a in in_s:
                    for b in in_s:
                        if a != b:
                            key = (e2i[a], e2i[b])
                            if key not in pair_ctx:
                                pair_ctx[key] = s

            # 2. Adjacent 2-sentence pronoun/name-reveal bridges (when either sentence has <= 1 entity)
            for si in range(len(sents) - 1):
                if len(sent_ents[si]) <= 1 or len(sent_ents[si + 1]) <= 1:
                    w2 = sents[si] + " " + sents[si + 1]
                    in_w = list(dict.fromkeys(sent_ents[si] + sent_ents[si + 1]))
                    for a in in_w:
                        for b in in_w:
                            if a != b:
                                key = (e2i[a], e2i[b])
                                if key not in pair_ctx:
                                    pair_ctx[key] = w2

            def _is_conn() -> bool:
                if head not in e2i or tail not in e2i:
                    return False
                vis = {e2i[head]}
                q_bfs = [e2i[head]]
                while q_bfs:
                    u = q_bfs.pop(0)
                    if u == e2i[tail]:
                        return True
                    for a, b in pair_ctx:
                        if a == u and b not in vis:
                            vis.add(b)
                            q_bfs.append(b)
                return False

            # 3. Fallback adjacent-sentence candidate bridges ONLY when head & tail are still disconnected
            if allow_fallback_bridge and not _is_conn():
                for si in range(len(sents) - 1):
                    w2 = sents[si] + " " + sents[si + 1]
                    in_w = list(dict.fromkeys(sent_ents[si] + sent_ents[si + 1]))
                    for a in in_w:
                        for b in in_w:
                            if a != b:
                                key = (e2i[a], e2i[b])
                                if key not in pair_ctx:
                                    pair_ctx[key] = w2

            # Hard negatives (unrelated distant >=2-entity sentences, preserving 1-entity pronoun bridges!)
            negs: list[str] = []
            if collect_negatives and len(sents) >= 3:
                cand_n: list[str] = []
                for s1 in range(len(sents)):
                    if len(sent_ents[s1]) < 2:
                        continue
                    for s2 in range(s1 + 2, len(sents)):
                        if len(sent_ents[s2]) < 2:
                            continue
                        for a in sent_ents[s1]:
                            for b in sent_ents[s2]:
                                if a != b and (e2i[a], e2i[b]) not in pair_ctx:
                                    if rng.random() < 0.5:
                                        ctx_m = sents[s1].rstrip(".!?") + " " + sents[s2]
                                    else:
                                        ctx_m = sents[s1] + " " + sents[s2]
                                    cand_n.append(mark_entity_pair_text(ctx_m, a, b))
                if cand_n:
                    rng.shuffle(cand_n)
                    negs = cand_n[:3]

            edges = tuple(
                (u, v, mark_entity_pair_text(ctx, ents[u], ents[v]), ctx, ents[u], ents[v])
                for (u, v), ctx in pair_ctx.items()
            )
            results.append(
                GroundedCLUTRRGraph(
                    story=st,
                    query=q,
                    head=head,
                    tail=tail,
                    entities=tuple(ents),
                    head_idx=e2i.get(head, -1),
                    tail_idx=e2i.get(tail, -1),
                    edges=edges,
                    negative_texts=tuple(negs),
                    label=labels[idx] if labels is not None else None,
                    hops=hops_list[idx] if hops_list is not None else 0,
                )
            )
        return results


def corrupt_story_disconnect(story: str, head: str, tail: str) -> str | None:
    """Create an E4 unsolvable/disconnected external story by deleting a true middle bridge sentence."""
    sents = split_sentences_noregex(story)
    if len(sents) < 3:
        return None
    mid_indices = [
        i for i, s in enumerate(sents)
        if head not in extract_cap_words(s) and tail not in extract_cap_words(s)
    ]
    if not mid_indices:
        return None
    drop_i = mid_indices[len(mid_indices) // 2]
    kept = [s for i, s in enumerate(sents) if i != drop_i]
    return " ".join(kept)


def build_unsolvable_cross_family_story(
    row_a: dict[str, Any],
    row_b: dict[str, Any],
) -> tuple[str, str] | None:
    """Create a 100%-guaranteed unsolvable E4 external story by splicing two disjoint CLUTRR families."""
    ents_a = set(extract_cap_words(row_a["story"]))
    ents_b = set(extract_cap_words(row_b["story"]))
    # Ensure strictly disjoint proper-noun vocabularies so zero family connection can exist
    if (row_a["head"] in ents_b) or (row_b["tail"] in ents_a) or (ents_a & ents_b):
        return None
    st_a = row_a["story"].strip()
    if st_a and st_a[-1] not in ".!?":
        st_a += "."
    story = st_a + " " + row_b["story"].strip()
    query = f"How is {row_b['tail']} related to {row_a['head']}?"
    return story, query


class NeuralEdgeGrounder(nn.Module):
    """Single-pass directional entity-pair relation grounder built on local `ModernBERT-base`.

    Supports pre-tokenized caching (`pretokenize_texts`) for 4x faster training/inference.
    """

    def __init__(self, backbone_name: str = MODERNBERT_BACKBONE, freeze_bottom_layers: int = 14) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(backbone_name, local_files_only=True)
        self.backbone = AutoModel.from_pretrained(backbone_name, local_files_only=True)
        d = int(self.backbone.config.hidden_size)

        if hasattr(self.backbone, "embeddings"):
            for p in self.backbone.embeddings.parameters():
                p.requires_grad_(False)
        if hasattr(self.backbone, "layers"):
            for li, layer in enumerate(self.backbone.layers):
                if li < freeze_bottom_layers:
                    for p in layer.parameters():
                        p.requires_grad_(False)

        self.head = nn.Sequential(
            nn.LayerNorm(5 * d),
            nn.Dropout(0.15),
            nn.Linear(5 * d, 384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, NUM_EDGE_CLASSES),
        )
        self._tok_a_open = self.tokenizer.encode("[A]", add_special_tokens=False)
        self._tok_a_close = self.tokenizer.encode("[/A]", add_special_tokens=False)
        self._tok_b_open = self.tokenizer.encode("[B]", add_special_tokens=False)
        self._tok_b_close = self.tokenizer.encode("[/B]", add_special_tokens=False)
        self._pad_id = int(self.tokenizer.pad_token_id or 0)
        # CPU token cache: marked_text -> (ids_tuple, sa, ea, sb, eb)
        self._tok_cache: dict[str, tuple[list[int], int, int, int, int]] = {}

    def _find_span(self, ids_row: list[int], open_seq: list[int], close_seq: list[int]) -> tuple[int, int]:
        n = len(ids_row)
        lo, lc = len(open_seq), len(close_seq)
        start = -1
        for i in range(n - lo + 1):
            if ids_row[i : i + lo] == open_seq:
                start = i + lo
                break
        if start < 0:
            return 0, 1
        end = min(n, start + 3)
        for j in range(start, n - lc + 1):
            if ids_row[j : j + lc] == close_seq:
                end = max(start + 1, j)
                break
        return start, end

    def pretokenize(self, marked_texts: list[str], max_length: int = 84) -> None:
        missing = [t for t in dict.fromkeys(marked_texts) if t not in self._tok_cache]
        if not missing:
            return
        for st in range(0, len(missing), 2048):
            ch = missing[st : st + 2048]
            enc = self.tokenizer(ch, padding=False, truncation=True, max_length=max_length)
            for txt, ids_row in zip(ch, enc["input_ids"]):
                sa, ea = self._find_span(ids_row, self._tok_a_open, self._tok_a_close)
                sb, eb = self._find_span(ids_row, self._tok_b_open, self._tok_b_close)
                self._tok_cache[txt] = (ids_row, sa, ea, sb, eb)

    def encode_pairs(
        self,
        marked_texts: list[str],
        device: torch.device,
        max_length: int = 84,
    ) -> dict[str, torch.Tensor]:
        self.pretokenize(marked_texts, max_length=max_length)
        items = [self._tok_cache[t] for t in marked_texts]
        B = len(items)
        T = max(len(x[0]) for x in items) if items else 1
        input_ids = torch.full((B, T), self._pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, T), dtype=torch.long)
        mask_a = torch.zeros((B, T), dtype=torch.float32)
        mask_b = torch.zeros((B, T), dtype=torch.float32)
        for i, (ids_row, sa, ea, sb, eb) in enumerate(items):
            L = len(ids_row)
            input_ids[i, :L] = torch.tensor(ids_row, dtype=torch.long)
            attention_mask[i, :L] = 1
            mask_a[i, sa : min(ea, L)] = 1.0
            mask_b[i, sb : min(eb, L)] = 1.0
        return {
            "input_ids": input_ids.to(device, non_blocking=True),
            "attention_mask": attention_mask.to(device, non_blocking=True),
            "mask_a": mask_a.to(device, non_blocking=True),
            "mask_b": mask_b.to(device, non_blocking=True),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
    ) -> torch.Tensor:
        use_bf16 = input_ids.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        hf = h.float()
        h_cls = hf[:, 0, :]
        ma = mask_a.unsqueeze(-1)
        mb = mask_b.unsqueeze(-1)
        h_u = (hf * ma).sum(dim=1) / ma.sum(dim=1).clamp_min(1.0)
        h_v = (hf * mb).sum(dim=1) / mb.sum(dim=1).clamp_min(1.0)
        feat = torch.cat((h_cls, h_u, h_v, h_u - h_v, h_u * h_v), dim=-1)
        return self.head(feat)

    @torch.no_grad()
    def predict_edge_probs(
        self,
        marked_texts: list[str],
        device: torch.device,
        batch_size: int = 192,
    ) -> torch.Tensor:
        self.eval()
        self.pretokenize(marked_texts)
        outs: list[torch.Tensor] = []
        for st in range(0, len(marked_texts), batch_size):
            batch = self.encode_pairs(marked_texts[st : st + batch_size], device)
            lg = self(batch["input_ids"], batch["attention_mask"], batch["mask_a"], batch["mask_b"])
            outs.append(F.softmax(lg, dim=-1).cpu())
        return torch.cat(outs, dim=0) if outs else torch.zeros((0, NUM_EDGE_CLASSES))
