"""MultiDay-MemoryWorld benchmark for Stage-1 Continual Brain Architecture Tournament.

Pure integer token IDs with zero task-ID leaks and zero special UPDATE tokens.
All fact writes and overwrites share the exact same [FACT, s, r, o] tag.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

# Special tokens (0..15; 7..15 reserved)
PAD_ID = 0
DAY_START_ID = 1
DAY_END_ID = 2
FACT_ID = 3
Q_1HOP_ID = 4
Q_2HOP_ID = 5
Q_3HOP_ID = 6
N_SPECIAL = 16

# Relations (16..23)
REL_OFFSET = 16
N_REL = 8

# Background filler distractors (24..55)
BG_OFFSET = 24
N_BG = 32

# Entities (56..311)
ENT_OFFSET = 56
V_ENT = 256
VOCAB_SIZE = ENT_OFFSET + V_ENT  # 312

# Disjoint entity pools (entity indices in 0..255)
SEEN_ENT_START = 0
SEEN_ENT_END = 192  # 192 >= 1.5 * d_model (128) for full-rank linear OOD transfer
UNSEEN_ENT_START = 192
UNSEEN_ENT_END = 256  # 64 strictly unseen entities for zero-shot eval

# Consistent day layout across ALL splits and days (no day-density leak)
FACTS_PER_DAY = 13  # Fits worst-case Day 0 on ood_3hop: 3+3+3+1+3 = 13 facts
BG_PER_DAY = 26  # 39 atomic items interleaved -> C(39, 13) > 8e9 orderings/day
L_DAY = 1 + FACTS_PER_DAY * 4 + BG_PER_DAY + 1  # 80 (divisible by 16)
QUERY_LEN = 5

# Active entities sampled per episode: 24 * 8 = 192 distinct (s, r) slots >= 12 * 13 = 156
N_ACTIVE_ENT = 24

# Query counts and types (q_types are for evaluation metrics ONLY)
N_RET = 3
N_UPD = 3
N_XHOP = 3
N_XHOP_UPD = 1
N_OOD_3HOP = 3

Q_TYPE_RET = 0
Q_TYPE_UPD = 1
Q_TYPE_XHOP = 2
Q_TYPE_XHOP_UPD = 3
Q_TYPE_OOD_3HOP = 4

Q_TYPE_NAMES: Dict[int, str] = {
    Q_TYPE_RET: "Ret",
    Q_TYPE_UPD: "Upd",
    Q_TYPE_XHOP: "XHop",
    Q_TYPE_XHOP_UPD: "XHop_Upd",
    Q_TYPE_OOD_3HOP: "OOD_3Hop",
}

TRAIN_SEED = 1001
SPLIT_SPECS: Dict[str, Dict[str, object]] = {
    "val_id": {"n_episodes": 1000, "seed": 2001, "n_days": 4, "unseen": False, "include_3hop": False},
    "ood_horizon": {"n_episodes": 500, "seed": 3001, "n_days": 12, "unseen": False, "include_3hop": False},
    "ood_unseen_ent": {"n_episodes": 500, "seed": 4001, "n_days": 4, "unseen": True, "include_3hop": False},
    "ood_3hop": {"n_episodes": 500, "seed": 5001, "n_days": 6, "unseen": False, "include_3hop": True},
}


@dataclass(frozen=True)
class EpisodeBatch:
    day_tokens: torch.Tensor     # [B, D, L_DAY], int64 token IDs
    query_tokens: torch.Tensor   # [B, Q, 5], int64 token IDs
    targets: torch.Tensor        # [B, Q], int64 entity index 0..255
    stale_targets: torch.Tensor  # [B, Q], int64 entity index 0..255 or -1
    q_types: torch.Tensor        # [B, Q], int64 0..4 (METRICS ONLY)

    def to(self, device: torch.device | str) -> "EpisodeBatch":
        return EpisodeBatch(
            day_tokens=self.day_tokens.to(device, non_blocking=True),
            query_tokens=self.query_tokens.to(device, non_blocking=True),
            targets=self.targets.to(device, non_blocking=True),
            stale_targets=self.stale_targets.to(device, non_blocking=True),
            q_types=self.q_types.to(device, non_blocking=True),
        )


_ALL_REL = np.arange(N_REL, dtype=np.int64)


def _generate_episode_into(
    day_out: np.ndarray,
    q_out: np.ndarray,
    tgt_out: np.ndarray,
    stale_out: np.ndarray,
    qtype_out: np.ndarray,
    rng: np.random.Generator,
    n_days: int,
    unseen: bool,
    include_3hop: bool,
) -> None:
    """Populate a single collision-free MultiDay-MemoryWorld episode in place."""
    if n_days < 3:
        raise ValueError(f"n_days must be >= 3, got {n_days}")
    if include_3hop and n_days < 5:
        raise ValueError(f"include_3hop requires n_days >= 5, got {n_days}")

    pool_start = UNSEEN_ENT_START if unseen else SEEN_ENT_START
    pool_end = UNSEEN_ENT_END if unseen else SEEN_ENT_END
    pool = rng.choice(pool_end - pool_start, size=N_ACTIVE_ENT, replace=False) + pool_start

    # Track facts placed per day and protected (s, r) keys so distractors never corrupt queries.
    day_facts: list[list[Tuple[int, int, int]]] = [[] for _ in range(n_days)]
    protected_keys: set[Tuple[int, int]] = set()
    ground_truth: Dict[Tuple[int, int], int] = {}

    queries: list[Tuple[list[int], int, int, int]] = []

    def pick_free_key(subj: int) -> int:
        perm = rng.permutation(N_REL)
        for r in perm:
            ri = int(r)
            if (subj, ri) not in protected_keys:
                return ri
        raise RuntimeError(f"Exhausted free relations for subject {subj}")

    def pick_distinct_ent(exclude: set[int]) -> int:
        for idx in rng.permutation(N_ACTIVE_ENT):
            e = int(pool[idx])
            if e not in exclude:
                return e
        raise RuntimeError("Exhausted distinct entities in active pool")

    # 1. Ret (3 queries): Day 0 facts, never overwritten.
    ret_subjs = [int(x) for x in rng.choice(pool, size=N_RET, replace=False)]
    for s in ret_subjs:
        r = pick_free_key(s)
        o = pick_distinct_ent({s})
        protected_keys.add((s, r))
        day_facts[0].append((s, r, o))
        ground_truth[(s, r)] = o
        q = [Q_1HOP_ID, ENT_OFFSET + s, REL_OFFSET + r, PAD_ID, PAD_ID]
        queries.append((q, o, -1, Q_TYPE_RET))

    # 2. Upd (3 queries + stale_target): old on Day 0, 2 overwritten on 1..D-2, 1 on D-1.
    upd_days = [
        int(rng.integers(1, n_days - 1)),  # 1..D-2 (evicted from Day D-1 window)
        int(rng.integers(1, n_days - 1)),
        n_days - 1,                        # Day D-1 conflict with LTM
    ]
    for d_upd in upd_days:
        s = int(pool[rng.integers(0, N_ACTIVE_ENT)])
        r = pick_free_key(s)
        old_o = pick_distinct_ent({s})
        new_o = pick_distinct_ent({s, old_o})
        protected_keys.add((s, r))
        day_facts[0].append((s, r, old_o))
        day_facts[d_upd].append((s, r, new_o))
        ground_truth[(s, r)] = new_o
        q = [Q_1HOP_ID, ENT_OFFSET + s, REL_OFFSET + r, PAD_ID, PAD_ID]
        queries.append((q, new_o, old_o, Q_TYPE_UPD))

    # 3. XHop (3 queries): (a, r1)->m on Day 0, (m, r2)->c on D-2 (2 chains) or D-1 (1 chain).
    xhop_d2s = [n_days - 2, n_days - 2, n_days - 1]
    for d2 in xhop_d2s:
        a = int(pool[rng.integers(0, N_ACTIVE_ENT)])
        r1 = pick_free_key(a)
        m = pick_distinct_ent({a})
        r2 = pick_free_key(m)
        c = pick_distinct_ent({a, m})
        protected_keys.add((a, r1))
        protected_keys.add((m, r2))
        day_facts[0].append((a, r1, m))
        day_facts[d2].append((m, r2, c))
        ground_truth[(a, r1)] = m
        ground_truth[(m, r2)] = c
        q = [Q_2HOP_ID, ENT_OFFSET + a, REL_OFFSET + r1, REL_OFFSET + r2, PAD_ID]
        queries.append((q, c, -1, Q_TYPE_XHOP))

    # 4. XHop_Upd (1 query): (a, r1)->m_old on Day 0, ->m_new on Day 1,
    #    (m_old, r2)->c_old and (m_new, r2)->c_new on Day 2 (D=3) or D-2 (D>=4).
    d2_upd = 2 if n_days == 3 else n_days - 2
    a = int(pool[rng.integers(0, N_ACTIVE_ENT)])
    r1 = pick_free_key(a)
    m_old = pick_distinct_ent({a})
    m_new = pick_distinct_ent({a, m_old})
    # Pick a single r2 free for BOTH m_old and m_new so both hop-2 branches share r2 cleanly.
    r2 = -1
    for rc in rng.permutation(N_REL):
        ri = int(rc)
        if (m_old, ri) not in protected_keys and (m_new, ri) not in protected_keys:
            r2 = ri
            break
    if r2 < 0:
        raise RuntimeError("Could not allocate shared r2 for XHop_Upd")
    c_old = pick_distinct_ent({a, m_old, m_new})
    c_new = pick_distinct_ent({a, m_old, m_new, c_old})
    protected_keys.add((a, r1))
    protected_keys.add((m_old, r2))
    protected_keys.add((m_new, r2))
    day_facts[0].append((a, r1, m_old))
    day_facts[1].append((a, r1, m_new))
    day_facts[d2_upd].append((m_old, r2, c_old))
    day_facts[d2_upd].append((m_new, r2, c_new))
    ground_truth[(a, r1)] = m_new
    ground_truth[(m_old, r2)] = c_old
    ground_truth[(m_new, r2)] = c_new
    q = [Q_2HOP_ID, ENT_OFFSET + a, REL_OFFSET + r1, REL_OFFSET + r2, PAD_ID]
    queries.append((q, c_new, c_old, Q_TYPE_XHOP_UPD))

    # 5. OOD_3Hop (3 queries on ood_3hop only): hops placed on Days 0, 2, 4.
    if include_3hop:
        for _ in range(N_OOD_3HOP):
            a3 = int(pool[rng.integers(0, N_ACTIVE_ENT)])
            r1_3 = pick_free_key(a3)
            m1 = pick_distinct_ent({a3})
            r2_3 = pick_free_key(m1)
            m2 = pick_distinct_ent({a3, m1})
            r3_3 = pick_free_key(m2)
            c3 = pick_distinct_ent({a3, m1, m2})
            protected_keys.add((a3, r1_3))
            protected_keys.add((m1, r2_3))
            protected_keys.add((m2, r3_3))
            day_facts[0].append((a3, r1_3, m1))
            day_facts[2].append((m1, r2_3, m2))
            day_facts[4].append((m2, r3_3, c3))
            ground_truth[(a3, r1_3)] = m1
            ground_truth[(m1, r2_3)] = m2
            ground_truth[(m2, r3_3)] = c3
            q = [Q_3HOP_ID, ENT_OFFSET + a3, REL_OFFSET + r1_3, REL_OFFSET + r2_3, REL_OFFSET + r3_3]
            queries.append((q, c3, -1, Q_TYPE_OOD_3HOP))

    # Fill every day up to exactly FACTS_PER_DAY using unique non-protected (s, r) distractors.
    free_keys = [
        (int(s), int(r))
        for s in pool
        for r in _ALL_REL
        if (int(s), int(r)) not in protected_keys
    ]
    total_needed = sum(FACTS_PER_DAY - len(df) for df in day_facts)
    if any(len(df) > FACTS_PER_DAY for df in day_facts):
        counts = [len(df) for df in day_facts]
        raise RuntimeError(f"Required facts exceed FACTS_PER_DAY={FACTS_PER_DAY}: {counts}")
    if total_needed > len(free_keys):
        raise RuntimeError(
            f"Need {total_needed} distractor keys but only {len(free_keys)} free keys exist"
        )

    free_order = rng.permutation(len(free_keys))
    cursor = 0
    for d in range(n_days):
        n_fill = FACTS_PER_DAY - len(day_facts[d])
        for _ in range(n_fill):
            ds, dr = free_keys[int(free_order[cursor])]
            cursor += 1
            do = pick_distinct_ent({ds})
            day_facts[d].append((ds, dr, do))
            ground_truth[(ds, dr)] = do

    # Serialize each day: [DAY_START, ...13 atomic facts + 26 BG tokens randomly interleaved..., DAY_END]
    n_items = FACTS_PER_DAY + BG_PER_DAY  # 39
    for d in range(n_days):
        facts_d = day_facts[d]
        fact_order = rng.permutation(FACTS_PER_DAY)
        fact_slots = np.zeros(n_items, dtype=np.bool_)
        fact_slots[rng.choice(n_items, size=FACTS_PER_DAY, replace=False)] = True
        bg_vals = rng.integers(BG_OFFSET, BG_OFFSET + N_BG, size=BG_PER_DAY, dtype=np.int64)

        row = day_out[d]
        row[0] = DAY_START_ID
        pos = 1
        fi = 0
        bi = 0
        for is_fact in fact_slots:
            if is_fact:
                fs, fr, fo = facts_d[int(fact_order[fi])]
                fi += 1
                row[pos] = FACT_ID
                row[pos + 1] = ENT_OFFSET + fs
                row[pos + 2] = REL_OFFSET + fr
                row[pos + 3] = ENT_OFFSET + fo
                pos += 4
            else:
                row[pos] = bg_vals[bi]
                bi += 1
                pos += 1
        row[pos] = DAY_END_ID
        assert pos == L_DAY - 1

    # Shuffle query order per episode so models cannot rely on fixed query-slot indices.
    q_perm = rng.permutation(len(queries))
    for qi, orig_idx in enumerate(q_perm):
        q_tok, tgt, stale, qtype = queries[int(orig_idx)]
        q_out[qi] = q_tok
        tgt_out[qi] = tgt
        stale_out[qi] = stale
        qtype_out[qi] = qtype


def generate_batch(
    batch_size: int,
    n_days: int,
    rng: np.random.Generator,
    *,
    unseen: bool = False,
    include_3hop: bool = False,
) -> EpisodeBatch:
    """Generate a batch of episodes with identical n_days."""
    n_q = N_RET + N_UPD + N_XHOP + N_XHOP_UPD + (N_OOD_3HOP if include_3hop else 0)
    day_arr = np.empty((batch_size, n_days, L_DAY), dtype=np.int64)
    q_arr = np.empty((batch_size, n_q, QUERY_LEN), dtype=np.int64)
    tgt_arr = np.empty((batch_size, n_q), dtype=np.int64)
    stale_arr = np.empty((batch_size, n_q), dtype=np.int64)
    qtype_arr = np.empty((batch_size, n_q), dtype=np.int64)

    for b in range(batch_size):
        _generate_episode_into(
            day_arr[b], q_arr[b], tgt_arr[b], stale_arr[b], qtype_arr[b],
            rng, n_days, unseen, include_3hop,
        )

    return EpisodeBatch(
        day_tokens=torch.from_numpy(day_arr),
        query_tokens=torch.from_numpy(q_arr),
        targets=torch.from_numpy(tgt_arr),
        stale_targets=torch.from_numpy(stale_arr),
        q_types=torch.from_numpy(qtype_arr),
    )


def sample_train_batch(batch_size: int, rng: np.random.Generator) -> EpisodeBatch:
    """Online training batch: D sampled uniformly from {3, 4, 5}, constant within batch."""
    n_days = int(rng.integers(3, 6))
    return generate_batch(batch_size, n_days, rng, unseen=False, include_3hop=False)


_FIXED_SPLIT_CACHE: Dict[str, EpisodeBatch] = {}


def get_fixed_split(split_name: str, *, use_cache: bool = True) -> EpisodeBatch:
    """Return a deterministic fixed evaluation split."""
    if split_name not in SPLIT_SPECS:
        raise ValueError(f"Unknown split {split_name!r}; expected one of {tuple(SPLIT_SPECS)}")
    if use_cache and split_name in _FIXED_SPLIT_CACHE:
        return _FIXED_SPLIT_CACHE[split_name]

    spec = SPLIT_SPECS[split_name]
    rng = np.random.default_rng(int(spec["seed"]))
    batch = generate_batch(
        int(spec["n_episodes"]),
        int(spec["n_days"]),
        rng,
        unseen=bool(spec["unseen"]),
        include_3hop=bool(spec["include_3hop"]),
    )
    if use_cache:
        _FIXED_SPLIT_CACHE[split_name] = batch
    return batch


def verify_episode_integrity(batch: EpisodeBatch, *, unseen: bool, include_3hop: bool) -> None:
    """Re-parse serialized tokens to assert zero collisions and exact ground-truth alignment."""
    day_np = batch.day_tokens.numpy()
    q_np = batch.query_tokens.numpy()
    tgt_np = batch.targets.numpy()
    stale_np = batch.stale_targets.numpy()
    qt_np = batch.q_types.numpy()

    lo = UNSEEN_ENT_START if unseen else SEEN_ENT_START
    hi = UNSEEN_ENT_END if unseen else SEEN_ENT_END
    expected_counts = {
        Q_TYPE_RET: N_RET,
        Q_TYPE_UPD: N_UPD,
        Q_TYPE_XHOP: N_XHOP,
        Q_TYPE_XHOP_UPD: N_XHOP_UPD,
        Q_TYPE_OOD_3HOP: N_OOD_3HOP if include_3hop else 0,
    }

    bsz, n_days, l_day = day_np.shape
    assert l_day == L_DAY, f"Expected L_DAY={L_DAY}, got {l_day}"

    for b in range(bsz):
        gt: Dict[Tuple[int, int], int] = {}
        history: Dict[Tuple[int, int], list[Tuple[int, int]]] = {}
        for d in range(n_days):
            row = day_np[b, d]
            assert row[0] == DAY_START_ID and row[-1] == DAY_END_ID
            pos = 1
            n_facts = 0
            n_bg = 0
            while pos < l_day - 1:
                tok = int(row[pos])
                if tok == FACT_ID:
                    s_tok, r_tok, o_tok = int(row[pos + 1]), int(row[pos + 2]), int(row[pos + 3])
                    s = s_tok - ENT_OFFSET
                    r = r_tok - REL_OFFSET
                    o = o_tok - ENT_OFFSET
                    assert lo <= s < hi and lo <= o < hi, f"Entity out of split pool: s={s}, o={o}"
                    assert 0 <= r < N_REL, f"Relation out of range: r={r}"
                    gt[(s, r)] = o
                    history.setdefault((s, r), []).append((d, o))
                    n_facts += 1
                    pos += 4
                else:
                    assert BG_OFFSET <= tok < BG_OFFSET + N_BG, f"Unexpected token {tok} at pos {pos}"
                    n_bg += 1
                    pos += 1
            assert n_facts == FACTS_PER_DAY and n_bg == BG_PER_DAY

        # Verify query counts and exact ground truth answers
        counts = {k: int((qt_np[b] == k).sum()) for k in expected_counts}
        assert counts == expected_counts, f"Query count mismatch: {counts} != {expected_counts}"

        for qi in range(q_np.shape[1]):
            q = q_np[b, qi]
            tag = int(q[0])
            tgt = int(tgt_np[b, qi])
            stale = int(stale_np[b, qi])
            qt = int(qt_np[b, qi])
            if qt == Q_TYPE_RET:
                assert tag == Q_1HOP_ID and q[3] == PAD_ID and q[4] == PAD_ID
                s, r = int(q[1]) - ENT_OFFSET, int(q[2]) - REL_OFFSET
                assert len(history[(s, r)]) == 1 and history[(s, r)][0][0] == 0
                assert gt[(s, r)] == tgt and stale == -1
            elif qt == Q_TYPE_UPD:
                assert tag == Q_1HOP_ID and q[3] == PAD_ID and q[4] == PAD_ID
                s, r = int(q[1]) - ENT_OFFSET, int(q[2]) - REL_OFFSET
                assert len(history[(s, r)]) == 2 and history[(s, r)][0][0] == 0
                assert history[(s, r)][0][1] == stale and history[(s, r)][1][1] == tgt
                assert stale != tgt and gt[(s, r)] == tgt
            elif qt == Q_TYPE_XHOP:
                assert tag == Q_2HOP_ID and q[4] == PAD_ID
                a, r1, r2 = int(q[1]) - ENT_OFFSET, int(q[2]) - REL_OFFSET, int(q[3]) - REL_OFFSET
                assert len(history[(a, r1)]) == 1 and history[(a, r1)][0][0] == 0
                m = gt[(a, r1)]
                assert len(history[(m, r2)]) == 1 and history[(m, r2)][0][0] > 0
                assert gt[(m, r2)] == tgt and stale == -1
            elif qt == Q_TYPE_XHOP_UPD:
                assert tag == Q_2HOP_ID and q[4] == PAD_ID
                a, r1, r2 = int(q[1]) - ENT_OFFSET, int(q[2]) - REL_OFFSET, int(q[3]) - REL_OFFSET
                assert len(history[(a, r1)]) == 2
                assert history[(a, r1)][0][0] == 0 and history[(a, r1)][1][0] == 1
                m_old, m_new = history[(a, r1)][0][1], history[(a, r1)][1][1]
                assert m_old != m_new and stale != tgt
                assert gt[(m_old, r2)] == stale and gt[(m_new, r2)] == tgt
            elif qt == Q_TYPE_OOD_3HOP:
                assert tag == Q_3HOP_ID
                a = int(q[1]) - ENT_OFFSET
                r1, r2, r3 = int(q[2]) - REL_OFFSET, int(q[3]) - REL_OFFSET, int(q[4]) - REL_OFFSET
                assert history[(a, r1)][0][0] == 0
                m1 = gt[(a, r1)]
                assert history[(m1, r2)][0][0] == 2
                m2 = gt[(m1, r2)]
                assert history[(m2, r3)][0][0] == 4
                assert gt[(m2, r3)] == tgt and stale == -1
            else:
                raise AssertionError(f"Unknown q_type {qt}")
