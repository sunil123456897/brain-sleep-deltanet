"""Stage-3 ContinualProseWorld: raw natural-English continual prose benchmark.

Zero structural tags (no DAY_START, DAY_END, FACT_ID, UPDATE, Q_*HOP).
Entities use integer IDs at S3_ENT_OFFSET..S3_ENT_OFFSET+255 (seen 0..191, unseen 192..255).
Every word appearing in `ood_unseen_syntax` templates also appears in `train` sentences
and distractors (zero OOV words, verified programmatically by `get_s3_vocab_stats`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from arena import (
    Q_TYPE_NAMES,
    Q_TYPE_OOD_3HOP,
    Q_TYPE_RET,
    Q_TYPE_UPD,
    Q_TYPE_XHOP,
    Q_TYPE_XHOP_UPD,
    SEEN_ENT_END,
    SEEN_ENT_START,
    UNSEEN_ENT_END,
    UNSEEN_ENT_START,
    V_ENT,
)

S3_PAD_ID = 0
S3_QUERY_LEN = 24
S3_TRAIN_SEED = 10001

# Relation IDs
REL_HOME_CITY = 0
REL_MENTOR = 1
REL_BOSS = 2
REL_ALLY = 3
REL_ARTIFACT = 4
REL_SCHOOL = 5
S3_N_REL = 6

# Relation templates: train (active + reversed o-before-s) and held-out unseen syntax.
TRAIN_FACT_TEMPLATES: Dict[int, Tuple[str, ...]] = {
    REL_HOME_CITY: (
        "{s} lives in {o} .",
        "{s} is based in {o} .",
        "in {o} , {s} currently resides .",
        "{o} is the hometown of {s} .",
    ),
    REL_MENTOR: (
        "{o} mentors {s} .",
        "{s} is guided by {o} .",
        "{o} is the mentor of {s} .",
        "{s} has advisor {o} .",
    ),
    REL_BOSS: (
        "{o} leads {s} .",
        "{s} works for {o} .",
        "{o} is the chief of {s} .",
        "{s} is managed by {o} .",
    ),
    REL_ALLY: (
        "{s} is allied with {o} .",
        "{o} is the trusted partner of {s} .",
        "{s} partners with {o} .",
        "{o} supports {s} .",
    ),
    REL_ARTIFACT: (
        "{s} holds {o} .",
        "{o} is carried by {s} .",
        "{s} owns the relic {o} .",
        "{o} is the artifact of {s} .",
    ),
    REL_SCHOOL: (
        "{s} studied at {o} .",
        "{o} is the academy of {s} .",
        "{s} trained at {o} .",
        "at {o} , {s} studied .",
    ),
}

UNSEEN_FACT_TEMPLATES: Dict[int, Tuple[str, ...]] = {
    REL_HOME_CITY: (
        "today , {s} currently lives in {o} .",
        "note that {s} , formerly near the river , is based in {o} .",
        "in {o} , as reports note , {s} currently resides .",
        "note that {o} is currently the hometown of {s} .",
    ),
    REL_MENTOR: (
        "today , {o} mentors {s} .",
        "note that {s} , formerly near the river , is guided by {o} .",
        "as reports note , {o} is the mentor of {s} .",
        "note that {s} currently has advisor {o} .",
    ),
    REL_BOSS: (
        "today , {o} leads {s} .",
        "note that {s} , formerly near the river , works for {o} .",
        "as reports note , {o} is the chief of {s} .",
        "note that {s} is managed by {o} .",
    ),
    REL_ALLY: (
        "today , {s} is allied with {o} .",
        "note that {o} , formerly near the river , supports {s} .",
        "as reports note , {s} partners with {o} .",
        "note that {o} is currently the trusted partner of {s} .",
    ),
    REL_ARTIFACT: (
        "today , {s} holds {o} .",
        "note that {o} , formerly near the river , is carried by {s} .",
        "as reports note , {s} owns the relic {o} .",
        "note that {o} is currently the artifact of {s} .",
    ),
    REL_SCHOOL: (
        "today , {s} studied at {o} .",
        "note that {s} , formerly near the river , trained at {o} .",
        "at {o} , as reports note , {s} studied .",
        "note that {o} is currently the academy of {s} .",
    ),
}

TRAIN_UPDATE_FRAMES: Tuple[str, ...] = (
    "earlier reports were wrong ; {s} is no longer linked to {old} , instead {fact}",
    "correction : not {old} , now {fact}",
    "update : formerly {old} , currently {fact}",
)

UNSEEN_UPDATE_FRAMES: Tuple[str, ...] = (
    "note that {old} is no longer current ; actually {fact}",
    "however , earlier reports were wrong ; rather {fact}",
)

REL_Q_PHRASES: Dict[int, Tuple[str, ...]] = {
    REL_HOME_CITY: ("home city", "hometown", "city"),
    REL_MENTOR: ("mentor", "advisor"),
    REL_BOSS: ("boss", "chief"),
    REL_ALLY: ("ally", "partner"),
    REL_ARTIFACT: ("artifact", "relic"),
    REL_SCHOOL: ("academy", "school"),
}

TRAIN_Q_PREFIXES: Tuple[str, ...] = (
    "what is the",
    "who is the",
    "find the",
    "name the",
)

UNSEEN_Q_PREFIXES: Tuple[str, ...] = (
    "report the",
    "tell me the",
)

# Entity-bearing distractors: never express the 6 target relations, cover all unseen wrapper words.
DISTRACTOR_TEMPLATES: Tuple[str, ...] = (
    "{a} walked near the river today .",
    "note that {a} met {b} near the market .",
    "as reports note , {a} spoke with {b} .",
    "{a} was formerly at the old hall .",
    "however , {a} actually read the short letter .",
    "{a} will report the current story to {b} .",
    "{a} said {b} rather liked the quiet road .",
    "{a} saw {b} across the stone bridge .",
    "{a} 's letter reached {b} this morning .",
    "{a} wrote a long note about {b} .",
    "tell me if {a} waited for {b} today .",
    "{a} and {b} visited the calm hill .",
    "{a} heard {b} speak after dusk .",
    "{a} stayed near the river with {b} .",
)


def _extract_words(templates: Tuple[str, ...]) -> List[str]:
    out: List[str] = []
    for tpl in templates:
        for tok in tpl.split():
            if tok.startswith("{") and tok.endswith("}"):
                continue
            out.append(tok)
    return out


def _build_word_vocab() -> Tuple[str, ...]:
    words: List[str] = ["<pad>"]
    seen = set(words)

    def add_all(items: List[str]) -> None:
        for w in items:
            if w not in seen:
                seen.add(w)
                words.append(w)

    # Punctuation first for clean inspection, then train templates, distractors, and unseen check.
    add_all([".", ",", ";", ":", "?", "'s"])
    for r in range(S3_N_REL):
        add_all(_extract_words(TRAIN_FACT_TEMPLATES[r]))
    add_all(_extract_words(TRAIN_UPDATE_FRAMES))
    for r in range(S3_N_REL):
        add_all(_extract_words(REL_Q_PHRASES[r]))
    add_all(_extract_words(TRAIN_Q_PREFIXES))
    add_all(["of", "the"])
    add_all(_extract_words(DISTRACTOR_TEMPLATES))
    # Guarantee unseen templates introduce zero new words:
    unseen_words: set[str] = set()
    for r in range(S3_N_REL):
        unseen_words.update(_extract_words(UNSEEN_FACT_TEMPLATES[r]))
    unseen_words.update(_extract_words(UNSEEN_UPDATE_FRAMES))
    unseen_words.update(_extract_words(UNSEEN_Q_PREFIXES))
    missing = sorted(unseen_words - seen)
    if missing:
        raise RuntimeError(f"Unseen syntax templates contain OOV words not in train: {missing}")
    return tuple(words)


S3_WORDS: Tuple[str, ...] = _build_word_vocab()
S3_W2I: Dict[str, int] = {w: i for i, w in enumerate(S3_WORDS)}
S3_ENT_OFFSET = len(S3_WORDS)
S3_VOCAB_SIZE = S3_ENT_OFFSET + V_ENT

_MIN_DISTRACTOR_LEN = min(len(t.split()) for t in DISTRACTOR_TEMPLATES)

S3_TRAIN_SPECS: Dict[int, Dict[str, int]] = {
    384: {"n_ent": 18, "n_facts": 18, "n_upd": 5},
    512: {"n_ent": 18, "n_facts": 22, "n_upd": 6},
    640: {"n_ent": 18, "n_facts": 26, "n_upd": 7},
}

S3_SPLIT_SPECS: Dict[str, Dict[str, object]] = {
    "val_id": {
        "n_episodes": 400, "seed": 11001, "l_stream": 512,
        "n_ent": 18, "n_facts": 22, "n_upd": 6,
        "unseen": False, "unseen_syntax": False, "include_3hop": False,
    },
    "ood_long_stream": {
        "n_episodes": 250, "seed": 12001, "l_stream": 1536,
        "n_ent": 32, "n_facts": 90, "n_upd": 12,
        "unseen": False, "unseen_syntax": False, "include_3hop": False,
    },
    "ood_supercap_stream": {
        "n_episodes": 200, "seed": 13001, "l_stream": 2560,
        "n_ent": 64, "n_facts": 260, "n_upd": 18,
        "unseen": False, "unseen_syntax": False, "include_3hop": False,
    },
    "ood_unseen_ent": {
        "n_episodes": 250, "seed": 14001, "l_stream": 512,
        "n_ent": 18, "n_facts": 22, "n_upd": 6,
        "unseen": True, "unseen_syntax": False, "include_3hop": False,
    },
    "ood_unseen_syntax": {
        "n_episodes": 250, "seed": 15001, "l_stream": 512,
        "n_ent": 18, "n_facts": 22, "n_upd": 6,
        "unseen": False, "unseen_syntax": True, "include_3hop": False,
    },
    "ood_3hop": {
        "n_episodes": 250, "seed": 16001, "l_stream": 640,
        "n_ent": 22, "n_facts": 26, "n_upd": 6,
        "unseen": False, "unseen_syntax": False, "include_3hop": True,
    },
}

S3_EVAL_SPLITS: Tuple[str, ...] = (
    "val_id",
    "ood_long_stream",
    "ood_supercap_stream",
    "ood_unseen_ent",
    "ood_unseen_syntax",
    "ood_3hop",
)


@dataclass(frozen=True)
class ProseEpisodeBatch:
    stream_tokens: torch.Tensor  # [B, L_STREAM], int64
    query_tokens: torch.Tensor   # [B, Q, 24], int64 (right-padded with S3_PAD_ID=0)
    targets: torch.Tensor        # [B, Q], int64 entity index 0..255
    stale_targets: torch.Tensor  # [B, Q], int64 entity index 0..255 or -1
    q_types: torch.Tensor        # [B, Q], int64 0..4 (METRICS ONLY)
    sent_bounds: torch.Tensor    # [B, L_STREAM], bool (METRICS ONLY: True at new sentence start t>0)

    def to(self, device: torch.device | str) -> "ProseEpisodeBatch":
        return ProseEpisodeBatch(
            stream_tokens=self.stream_tokens.to(device, non_blocking=True),
            query_tokens=self.query_tokens.to(device, non_blocking=True),
            targets=self.targets.to(device, non_blocking=True),
            stale_targets=self.stale_targets.to(device, non_blocking=True),
            q_types=self.q_types.to(device, non_blocking=True),
            sent_bounds=self.sent_bounds.to(device, non_blocking=True),
        )


def _encode_template(tpl: str, **ent_map: int) -> List[int]:
    ids: List[int] = []
    for tok in tpl.split():
        if tok.startswith("{") and tok.endswith("}"):
            key = tok[1:-1]
            ids.append(S3_ENT_OFFSET + ent_map[key])
        else:
            ids.append(S3_W2I[tok])
    return ids


def _render_fact(s: int, r: int, o: int, rng: np.random.Generator, unseen_syntax: bool) -> List[int]:
    bank = UNSEEN_FACT_TEMPLATES[r] if unseen_syntax else TRAIN_FACT_TEMPLATES[r]
    tpl = bank[int(rng.integers(0, len(bank)))]
    return _encode_template(tpl, s=s, o=o)


def _render_update(
    s: int, r: int, old_o: int, new_o: int, rng: np.random.Generator, unseen_syntax: bool
) -> List[int]:
    fact_ids = _render_fact(s, r, new_o, rng, unseen_syntax)
    bank = UNSEEN_UPDATE_FRAMES if unseen_syntax else TRAIN_UPDATE_FRAMES
    frame = bank[int(rng.integers(0, len(bank)))]
    ids: List[int] = []
    for tok in frame.split():
        if tok == "{s}":
            ids.append(S3_ENT_OFFSET + s)
        elif tok == "{old}":
            ids.append(S3_ENT_OFFSET + old_o)
        elif tok == "{fact}":
            ids.extend(fact_ids)
        else:
            ids.append(S3_W2I[tok])
    return ids


def _render_distractor(pool: np.ndarray, rng: np.random.Generator, max_len: int) -> List[int] | None:
    cands = [t for t in DISTRACTOR_TEMPLATES if len(t.split()) <= max_len]
    if not cands:
        return None
    tpl = cands[int(rng.integers(0, len(cands)))]
    a, b = [int(x) for x in rng.choice(pool, size=2, replace=False)]
    return _encode_template(tpl, a=a, b=b)


def _render_question(
    subj: int, rels: Tuple[int, ...], rng: np.random.Generator, unseen_syntax: bool
) -> List[int]:
    prefixes = UNSEEN_Q_PREFIXES if unseen_syntax else TRAIN_Q_PREFIXES
    prefix = prefixes[int(rng.integers(0, len(prefixes)))]
    words = prefix.split()
    # Right-to-left English composition: r_k of the ... of the r_1 of subj ?
    for idx, r in enumerate(reversed(rels)):
        phrase = REL_Q_PHRASES[r][int(rng.integers(0, len(REL_Q_PHRASES[r])))]
        words.extend(phrase.split())
        words.append("of")
        if idx < len(rels) - 1:
            words.append("the")
    ids = [S3_W2I[w] for w in words]
    ids.append(S3_ENT_OFFSET + subj)
    ids.append(S3_W2I["?"])
    if len(ids) > S3_QUERY_LEN:
        raise RuntimeError(f"Question length {len(ids)} exceeds S3_QUERY_LEN={S3_QUERY_LEN}")
    ids.extend([S3_PAD_ID] * (S3_QUERY_LEN - len(ids)))
    return ids


def _generate_s3_episode_into(
    stream_out: np.ndarray,
    q_out: np.ndarray,
    tgt_out: np.ndarray,
    stale_out: np.ndarray,
    qtype_out: np.ndarray,
    bound_out: np.ndarray,
    rng: np.random.Generator,
    *,
    l_stream: int,
    n_ent: int,
    n_facts: int,
    n_upd: int,
    unseen: bool,
    unseen_syntax: bool,
    include_3hop: bool,
) -> None:
    lo = UNSEEN_ENT_START if unseen else SEEN_ENT_START
    hi = UNSEEN_ENT_END if unseen else SEEN_ENT_END
    pool = rng.choice(hi - lo, size=n_ent, replace=False) + lo

    protected_keys: set[Tuple[int, int]] = set()
    # 3 ordered buckets (early, mid, late) guarantee strict temporal ordering without tags.
    buckets: List[List[List[int]]] = [[], [], []]
    queries: List[Tuple[List[int], int, int, int]] = []
    base_facts_placed = 0
    upd_placed = 0

    def pick_free_key(subj: int) -> int:
        for r in rng.permutation(S3_N_REL):
            ri = int(r)
            if (subj, ri) not in protected_keys:
                return ri
        raise RuntimeError(f"Exhausted free relations for subject {subj}")

    def pick_distinct(exclude: set[int]) -> int:
        for idx in rng.permutation(n_ent):
            e = int(pool[idx])
            if e not in exclude:
                return e
        raise RuntimeError("Exhausted distinct entities")

    # 1. Ret (3): early, never overwritten.
    for s_raw in rng.choice(pool, size=3, replace=False):
        s = int(s_raw)
        r = pick_free_key(s)
        o = pick_distinct({s})
        protected_keys.add((s, r))
        buckets[0].append(_render_fact(s, r, o, rng, unseen_syntax))
        base_facts_placed += 1
        queries.append((_render_question(s, (r,), rng, unseen_syntax), o, -1, Q_TYPE_RET))

    # 2. Upd (3): early initial -> late negation/correction overwrite.
    for _ in range(3):
        s = int(pool[rng.integers(0, n_ent)])
        r = pick_free_key(s)
        old_o = pick_distinct({s})
        new_o = pick_distinct({s, old_o})
        protected_keys.add((s, r))
        buckets[0].append(_render_fact(s, r, old_o, rng, unseen_syntax))
        buckets[2].append(_render_update(s, r, old_o, new_o, rng, unseen_syntax))
        base_facts_placed += 1
        upd_placed += 1
        queries.append((_render_question(s, (r,), rng, unseen_syntax), new_o, old_o, Q_TYPE_UPD))

    # 3. XHop (3): (a,r1)->m early, (m,r2)->c late.
    for _ in range(3):
        a = int(pool[rng.integers(0, n_ent)])
        r1 = pick_free_key(a)
        m = pick_distinct({a})
        r2 = pick_free_key(m)
        c = pick_distinct({a, m})
        protected_keys.add((a, r1))
        protected_keys.add((m, r2))
        buckets[0].append(_render_fact(a, r1, m, rng, unseen_syntax))
        buckets[2].append(_render_fact(m, r2, c, rng, unseen_syntax))
        base_facts_placed += 2
        queries.append((_render_question(a, (r1, r2), rng, unseen_syntax), c, -1, Q_TYPE_XHOP))

    # 4. XHop_Upd (1): early m_old -> mid m_new, late (m_old,r2)->c_old & (m_new,r2)->c_new.
    a = int(pool[rng.integers(0, n_ent)])
    r1 = pick_free_key(a)
    m_old = pick_distinct({a})
    m_new = pick_distinct({a, m_old})
    r2 = -1
    for rc in rng.permutation(S3_N_REL):
        ri = int(rc)
        if (m_old, ri) not in protected_keys and (m_new, ri) not in protected_keys:
            r2 = ri
            break
    if r2 < 0:
        # Rare collision fallback (zero extra RNG draws on normal episodes): retry (m_old, m_new).
        for _ in range(32):
            m_old = pick_distinct({a})
            m_new = pick_distinct({a, m_old})
            for rc in rng.permutation(S3_N_REL):
                ri = int(rc)
                if (m_old, ri) not in protected_keys and (m_new, ri) not in protected_keys:
                    r2 = ri
                    break
            if r2 >= 0:
                break
    if r2 < 0:
        for _ in range(64):
            a = int(pool[rng.integers(0, n_ent)])
            try:
                r1 = pick_free_key(a)
            except RuntimeError:
                continue
            m_old = pick_distinct({a})
            m_new = pick_distinct({a, m_old})
            for rc in rng.permutation(S3_N_REL):
                ri = int(rc)
                if (m_old, ri) not in protected_keys and (m_new, ri) not in protected_keys:
                    r2 = ri
                    break
            if r2 >= 0:
                break
    if r2 < 0:
        raise RuntimeError("No shared r2 for XHop_Upd")
    c_old = pick_distinct({a, m_old, m_new})
    c_new = pick_distinct({a, m_old, m_new, c_old})
    protected_keys.add((a, r1))
    protected_keys.add((m_old, r2))
    protected_keys.add((m_new, r2))
    buckets[0].append(_render_fact(a, r1, m_old, rng, unseen_syntax))
    buckets[1].append(_render_update(a, r1, m_old, m_new, rng, unseen_syntax))
    buckets[2].append(_render_fact(m_old, r2, c_old, rng, unseen_syntax))
    buckets[2].append(_render_fact(m_new, r2, c_new, rng, unseen_syntax))
    base_facts_placed += 3
    upd_placed += 1
    queries.append((_render_question(a, (r1, r2), rng, unseen_syntax), c_new, c_old, Q_TYPE_XHOP_UPD))

    # 5. OOD_3Hop (3) on ood_3hop only: early -> mid -> late.
    if include_3hop:
        for _ in range(3):
            a3 = int(pool[rng.integers(0, n_ent)])
            r1_3 = pick_free_key(a3)
            m1 = pick_distinct({a3})
            r2_3 = pick_free_key(m1)
            m2 = pick_distinct({a3, m1})
            r3_3 = pick_free_key(m2)
            c3 = pick_distinct({a3, m1, m2})
            protected_keys.add((a3, r1_3))
            protected_keys.add((m1, r2_3))
            protected_keys.add((m2, r3_3))
            buckets[0].append(_render_fact(a3, r1_3, m1, rng, unseen_syntax))
            buckets[1].append(_render_fact(m1, r2_3, m2, rng, unseen_syntax))
            buckets[2].append(_render_fact(m2, r3_3, c3, rng, unseen_syntax))
            base_facts_placed += 3
            queries.append(
                (_render_question(a3, (r1_3, r2_3, r3_3), rng, unseen_syntax), c3, -1, Q_TYPE_OOD_3HOP)
            )

    # Fill remaining non-colliding facts + non-interfering updates spread across buckets.
    extra_facts = n_facts - base_facts_placed
    extra_upd = n_upd - upd_placed
    if extra_facts < 0 or extra_upd < 0:
        raise RuntimeError(
            f"Config too small: placed facts={base_facts_placed}/{n_facts}, upd={upd_placed}/{n_upd}"
        )

    free_keys = [
        (int(s), int(r))
        for s in pool
        for r in range(S3_N_REL)
        if (int(s), int(r)) not in protected_keys
    ]
    if extra_facts + extra_upd > len(free_keys):
        raise RuntimeError(f"Need {extra_facts + extra_upd} free keys, only {len(free_keys)} available")

    free_order = rng.permutation(len(free_keys))
    cursor = 0
    for _ in range(extra_upd):
        ds, dr = free_keys[int(free_order[cursor])]
        cursor += 1
        old_d = pick_distinct({ds})
        new_d = pick_distinct({ds, old_d})
        buckets[0].append(_render_fact(ds, dr, old_d, rng, unseen_syntax))
        b_late = 1 if int(rng.integers(0, 2)) == 0 else 2
        buckets[b_late].append(_render_update(ds, dr, old_d, new_d, rng, unseen_syntax))

    # Each extra update already added 1 base fact above; remaining base facts:
    rem_facts = extra_facts - extra_upd
    if rem_facts < 0:
        raise RuntimeError(f"extra_upd={extra_upd} exceeds extra_facts={extra_facts}")
    for i in range(rem_facts):
        ds, dr = free_keys[int(free_order[cursor])]
        cursor += 1
        do = pick_distinct({ds})
        buckets[i % 3].append(_render_fact(ds, dr, do, rng, unseen_syntax))

    used = sum(len(sent) for bkt in buckets for sent in bkt)
    if used > l_stream:
        raise RuntimeError(f"Fact/update sentences overflow l_stream={l_stream}: used={used}")

    # Fill remaining space uniformly with entity-bearing distractors.
    rem = l_stream - used
    while rem >= _MIN_DISTRACTOR_LEN:
        dist_sent = _render_distractor(pool, rng, rem)
        if dist_sent is None:
            break
        buckets[int(rng.integers(0, 3))].append(dist_sent)
        rem -= len(dist_sent)

    # Shuffle sentences inside each bucket, then flatten preserving early -> mid -> late order.
    stream_out.fill(S3_PAD_ID)
    bound_out.fill(False)
    pos = 0
    for bkt in buckets:
        perm = rng.permutation(len(bkt))
        for si in perm:
            sent = bkt[int(si)]
            if pos > 0:
                bound_out[pos] = True
            end = pos + len(sent)
            assert end <= l_stream
            stream_out[pos:end] = sent
            pos = end

    # Shuffle queries per episode so slot index carries zero type cue.
    q_perm = rng.permutation(len(queries))
    for qi, oi in enumerate(q_perm):
        qt, tgt, stale, qtype = queries[int(oi)]
        q_out[qi] = qt
        tgt_out[qi] = tgt
        stale_out[qi] = stale
        qtype_out[qi] = qtype


def generate_s3_batch(
    batch_size: int,
    l_stream: int,
    rng: np.random.Generator,
    *,
    n_ent: int,
    n_facts: int,
    n_upd: int,
    unseen: bool = False,
    unseen_syntax: bool = False,
    include_3hop: bool = False,
) -> ProseEpisodeBatch:
    n_q = 10 + (3 if include_3hop else 0)
    stream_arr = np.empty((batch_size, l_stream), dtype=np.int64)
    q_arr = np.empty((batch_size, n_q, S3_QUERY_LEN), dtype=np.int64)
    tgt_arr = np.empty((batch_size, n_q), dtype=np.int64)
    stale_arr = np.empty((batch_size, n_q), dtype=np.int64)
    qtype_arr = np.empty((batch_size, n_q), dtype=np.int64)
    bound_arr = np.empty((batch_size, l_stream), dtype=np.bool_)

    for b in range(batch_size):
        _generate_s3_episode_into(
            stream_arr[b], q_arr[b], tgt_arr[b], stale_arr[b], qtype_arr[b], bound_arr[b],
            rng,
            l_stream=l_stream,
            n_ent=n_ent,
            n_facts=n_facts,
            n_upd=n_upd,
            unseen=unseen,
            unseen_syntax=unseen_syntax,
            include_3hop=include_3hop,
        )

    return ProseEpisodeBatch(
        stream_tokens=torch.from_numpy(stream_arr),
        query_tokens=torch.from_numpy(q_arr),
        targets=torch.from_numpy(tgt_arr),
        stale_targets=torch.from_numpy(stale_arr),
        q_types=torch.from_numpy(qtype_arr),
        sent_bounds=torch.from_numpy(bound_arr),
    )


def sample_s3_train_pool(n_per_len: int = 6000, seed: int = S3_TRAIN_SEED) -> Dict[int, ProseEpisodeBatch]:
    rng = np.random.default_rng(seed)
    return {
        l_stream: generate_s3_batch(
            n_per_len,
            l_stream,
            rng,
            n_ent=cfg["n_ent"],
            n_facts=cfg["n_facts"],
            n_upd=cfg["n_upd"],
            unseen=False,
            unseen_syntax=False,
            include_3hop=False,
        )
        for l_stream, cfg in S3_TRAIN_SPECS.items()
    }


_S3_SPLIT_CACHE: Dict[str, ProseEpisodeBatch] = {}


def get_s3_split(split_name: str, *, use_cache: bool = True) -> ProseEpisodeBatch:
    if split_name not in S3_SPLIT_SPECS:
        raise ValueError(f"Unknown Stage-3 split {split_name!r}; valid: {S3_EVAL_SPLITS}")
    if use_cache and split_name in _S3_SPLIT_CACHE:
        return _S3_SPLIT_CACHE[split_name]

    spec = S3_SPLIT_SPECS[split_name]
    rng = np.random.default_rng(int(spec["seed"]))
    batch = generate_s3_batch(
        int(spec["n_episodes"]),
        int(spec["l_stream"]),
        rng,
        n_ent=int(spec["n_ent"]),
        n_facts=int(spec["n_facts"]),
        n_upd=int(spec["n_upd"]),
        unseen=bool(spec["unseen"]),
        unseen_syntax=bool(spec["unseen_syntax"]),
        include_3hop=bool(spec["include_3hop"]),
    )
    if use_cache:
        _S3_SPLIT_CACHE[split_name] = batch
    return batch


def _compile_pattern(tpl: str) -> List[str]:
    return tpl.split()


def _match_pattern(toks: List[int], pattern: List[str]) -> Dict[str, int] | None:
    if len(toks) != len(pattern):
        return None
    out: Dict[str, int] = {}
    for t, p in zip(toks, pattern):
        if p.startswith("{") and p.endswith("}"):
            if t < S3_ENT_OFFSET or t >= S3_VOCAB_SIZE:
                return None
            out[p[1:-1]] = t - S3_ENT_OFFSET
        else:
            if t != S3_W2I[p]:
                return None
    return out


_TRAIN_FACT_PATS = [(r, _compile_pattern(t)) for r in range(S3_N_REL) for t in TRAIN_FACT_TEMPLATES[r]]
_UNSEEN_FACT_PATS = [(r, _compile_pattern(t)) for r in range(S3_N_REL) for t in UNSEEN_FACT_TEMPLATES[r]]
_TRAIN_UPD_PREFIX_PATS = [
    _compile_pattern(t.replace("{fact}", "").strip()) for t in TRAIN_UPDATE_FRAMES
]
_UNSEEN_UPD_PREFIX_PATS = [
    _compile_pattern(t.replace("{fact}", "").strip()) for t in UNSEEN_UPDATE_FRAMES
]
_DIST_PATS = [_compile_pattern(t) for t in DISTRACTOR_TEMPLATES]
_PHRASE_TO_REL: Dict[Tuple[str, ...], int] = {
    tuple(p.split()): r for r in range(S3_N_REL) for p in REL_Q_PHRASES[r]
}


def _parse_fact_sentence(toks: List[int], unseen_syntax: bool) -> Tuple[int, int, int] | None:
    pats = _UNSEEN_FACT_PATS if unseen_syntax else _TRAIN_FACT_PATS
    for r, pat in pats:
        m = _match_pattern(toks, pat)
        if m is not None:
            return m["s"], r, m["o"]
    return None


def _parse_update_sentence(toks: List[int], unseen_syntax: bool) -> Tuple[int, int, int, int | None] | None:
    pats = _UNSEEN_UPD_PREFIX_PATS if unseen_syntax else _TRAIN_UPD_PREFIX_PATS
    for pat in pats:
        if len(toks) > len(pat):
            m = _match_pattern(toks[: len(pat)], pat)
            if m is not None:
                parsed = _parse_fact_sentence(toks[len(pat) :], unseen_syntax)
                if parsed is not None:
                    fs, fr, fo = parsed
                    if "s" in m and m["s"] != fs:
                        return None
                    return fs, fr, fo, m.get("old")
    return None


def _parse_question(q_row: np.ndarray, unseen_syntax: bool) -> Tuple[int, Tuple[int, ...]]:
    toks = [int(x) for x in q_row if int(x) != S3_PAD_ID]
    assert toks[-1] == S3_W2I["?"], "Question must end with '?'"
    prefixes = UNSEEN_Q_PREFIXES if unseen_syntax else TRAIN_Q_PREFIXES
    prefix_words = None
    for p in prefixes:
        pw = [S3_W2I[w] for w in p.split()]
        if toks[: len(pw)] == pw:
            prefix_words = pw
            break
    assert prefix_words is not None, f"Question prefix not recognized: {toks[:4]}"
    subj_tok = toks[-2]
    assert S3_ENT_OFFSET <= subj_tok < S3_VOCAB_SIZE, f"Invalid question subject token {subj_tok}"
    subj = subj_tok - S3_ENT_OFFSET
    mid_words = [S3_WORDS[t] for t in toks[len(prefix_words) : -2]]
    assert mid_words[-1] == "of", f"Malformed question ending: {mid_words}"
    chain = " ".join(mid_words[:-1]).split(" of the ")
    rels_rtl = []
    for seg in chain:
        key = tuple(seg.split())
        assert key in _PHRASE_TO_REL, f"Unknown relation phrase {key}"
        rels_rtl.append(_PHRASE_TO_REL[key])
    return subj, tuple(reversed(rels_rtl))


def verify_s3_integrity(batch: ProseEpisodeBatch, split_name: str | None = None) -> None:
    if split_name is not None:
        spec = S3_SPLIT_SPECS[split_name]
        unseen = bool(spec["unseen"])
        unseen_syntax = bool(spec["unseen_syntax"])
        include_3hop = bool(spec["include_3hop"])
        expected_l = int(spec["l_stream"])
    else:
        unseen = False
        unseen_syntax = False
        include_3hop = batch.query_tokens.shape[1] == 13
        expected_l = batch.stream_tokens.shape[1]

    lo = UNSEEN_ENT_START if unseen else SEEN_ENT_START
    hi = UNSEEN_ENT_END if unseen else SEEN_ENT_END
    stream_np = batch.stream_tokens.numpy()
    q_np = batch.query_tokens.numpy()
    tgt_np = batch.targets.numpy()
    stale_np = batch.stale_targets.numpy()
    qt_np = batch.q_types.numpy()
    bnd_np = batch.sent_bounds.numpy()
    dot_id = S3_W2I["."]

    assert stream_np.shape[1] == expected_l
    assert q_np.shape[2] == S3_QUERY_LEN
    expected_counts = {
        Q_TYPE_RET: 3,
        Q_TYPE_UPD: 3,
        Q_TYPE_XHOP: 3,
        Q_TYPE_XHOP_UPD: 1,
        Q_TYPE_OOD_3HOP: 3 if include_3hop else 0,
    }

    for b in range(stream_np.shape[0]):
        row = stream_np[b]
        # Verify sentence boundaries and parse every sentence in stream order.
        non_pad_end = expected_l
        while non_pad_end > 0 and int(row[non_pad_end - 1]) == S3_PAD_ID:
            non_pad_end -= 1
        assert non_pad_end > 0 and int(row[non_pad_end - 1]) == dot_id, "Stream truncated mid-sentence"
        assert not (row[:non_pad_end] == S3_PAD_ID).any(), "Internal PAD token in stream"
        assert not bnd_np[b, 0], "sent_bounds[0] must be False"
        assert not bnd_np[b, non_pad_end:].any(), "sent_bounds True in trailing padding"

        gt: Dict[Tuple[int, int], int] = {}
        history: Dict[Tuple[int, int], List[Tuple[int, str, int]]] = {}
        pos = 0
        sent_idx = 0
        while pos < non_pad_end:
            if pos > 0:
                assert bool(bnd_np[b, pos]), f"Missing sent_bound at pos {pos}"
            end = pos
            while end < non_pad_end and int(row[end]) != dot_id:
                assert end == pos or not bool(bnd_np[b, end]), f"Spurious sent_bound at pos {end}"
                end += 1
            assert end < non_pad_end, "Sentence missing terminating period"
            sent_toks = [int(x) for x in row[pos : end + 1]]

            parsed_f = _parse_fact_sentence(sent_toks, unseen_syntax)
            parsed_u = None if parsed_f is not None else _parse_update_sentence(sent_toks, unseen_syntax)
            if parsed_f is not None:
                s, r, o = parsed_f
                assert lo <= s < hi and lo <= o < hi and s != o
                gt[(s, r)] = o
                history.setdefault((s, r), []).append((sent_idx, "fact", o))
            elif parsed_u is not None:
                s, r, o, old_o = parsed_u
                assert lo <= s < hi and lo <= o < hi and s != o
                if old_o is not None:
                    assert lo <= old_o < hi and old_o != o
                gt[(s, r)] = o
                history.setdefault((s, r), []).append((sent_idx, "upd", o))
            else:
                matched_d = any(_match_pattern(sent_toks, pat) is not None for pat in _DIST_PATS)
                assert matched_d, f"Unrecognized sentence tokens: {sent_toks}"

            pos = end + 1
            sent_idx += 1

        counts = {k: int((qt_np[b] == k).sum()) for k in expected_counts}
        assert counts == expected_counts, f"Query count mismatch: {counts} != {expected_counts}"

        for qi in range(q_np.shape[1]):
            subj, rels = _parse_question(q_np[b, qi], unseen_syntax)
            tgt = int(tgt_np[b, qi])
            stale = int(stale_np[b, qi])
            qt = int(qt_np[b, qi])
            assert lo <= subj < hi and lo <= tgt < hi

            if qt == Q_TYPE_RET:
                assert len(rels) == 1
                h = history[(subj, rels[0])]
                assert len(h) == 1 and h[0][1] == "fact" and gt[(subj, rels[0])] == tgt and stale == -1
            elif qt == Q_TYPE_UPD:
                assert len(rels) == 1
                h = history[(subj, rels[0])]
                assert len(h) == 2 and h[0][1] == "fact" and h[1][1] == "upd"
                assert h[0][2] == stale and h[1][2] == tgt and stale != tgt and gt[(subj, rels[0])] == tgt
            elif qt == Q_TYPE_XHOP:
                assert len(rels) == 2
                h1 = history[(subj, rels[0])]
                assert len(h1) == 1
                m = gt[(subj, rels[0])]
                h2 = history[(m, rels[1])]
                assert len(h2) == 1 and h1[0][0] < h2[0][0] and gt[(m, rels[1])] == tgt and stale == -1
            elif qt == Q_TYPE_XHOP_UPD:
                assert len(rels) == 2
                h1 = history[(subj, rels[0])]
                assert len(h1) == 2 and h1[0][1] == "fact" and h1[1][1] == "upd"
                m_old, m_new = h1[0][2], h1[1][2]
                assert m_old != m_new and gt[(subj, rels[0])] == m_new
                assert gt[(m_old, rels[1])] == stale and gt[(m_new, rels[1])] == tgt and stale != tgt
            elif qt == Q_TYPE_OOD_3HOP:
                assert len(rels) == 3
                h1 = history[(subj, rels[0])]
                m1 = gt[(subj, rels[0])]
                h2 = history[(m1, rels[1])]
                m2 = gt[(m1, rels[1])]
                h3 = history[(m2, rels[2])]
                assert h1[0][0] < h2[0][0] < h3[0][0]
                assert gt[(m2, rels[2])] == tgt and stale == -1


def get_s3_vocab_stats() -> Dict[str, object]:
    train_words: set[str] = set()
    for r in range(S3_N_REL):
        train_words.update(_extract_words(TRAIN_FACT_TEMPLATES[r]))
        train_words.update(_extract_words(REL_Q_PHRASES[r]))
    train_words.update(_extract_words(TRAIN_UPDATE_FRAMES))
    train_words.update(_extract_words(TRAIN_Q_PREFIXES))
    train_words.update(["of", "the"])
    train_words.update(_extract_words(DISTRACTOR_TEMPLATES))

    unseen_words: set[str] = set()
    for r in range(S3_N_REL):
        unseen_words.update(_extract_words(UNSEEN_FACT_TEMPLATES[r]))
    unseen_words.update(_extract_words(UNSEEN_UPDATE_FRAMES))
    unseen_words.update(_extract_words(UNSEEN_Q_PREFIXES))

    oov = sorted(unseen_words - train_words)
    assert not oov, f"OOV words in unseen_syntax: {oov}"
    return {
        "n_words": len(S3_WORDS),
        "ent_offset": S3_ENT_OFFSET,
        "vocab_size": S3_VOCAB_SIZE,
        "train_words": len(train_words),
        "unseen_syntax_words": len(unseen_words),
        "oov_words": oov,
    }


__all__ = [
    "S3_WORDS",
    "S3_W2I",
    "S3_PAD_ID",
    "S3_ENT_OFFSET",
    "S3_VOCAB_SIZE",
    "S3_QUERY_LEN",
    "S3_N_REL",
    "S3_TRAIN_SEED",
    "S3_TRAIN_SPECS",
    "S3_SPLIT_SPECS",
    "S3_EVAL_SPLITS",
    "Q_TYPE_NAMES",
    "Q_TYPE_RET",
    "Q_TYPE_UPD",
    "Q_TYPE_XHOP",
    "Q_TYPE_XHOP_UPD",
    "Q_TYPE_OOD_3HOP",
    "V_ENT",
    "ProseEpisodeBatch",
    "generate_s3_batch",
    "sample_s3_train_pool",
    "get_s3_split",
    "verify_s3_integrity",
    "get_s3_vocab_stats",
]
