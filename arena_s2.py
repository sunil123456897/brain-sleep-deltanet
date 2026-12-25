"""Stage-2 benchmark extensions: Stage-2A torture splits + Stage-2B MultiDay-VarGap.

All Stage-1 splits and constants are preserved untouched via arena.py.
Pure integer token IDs with zero task-ID or UPDATE token leaks.

Notes on torture splits (L_DAY=80, FACTS_PER_DAY=13, BG_PER_DAY=26):
  - ood_supercap_24 (D=24, 312 facts/ep > d_k=256, N_ACTIVE_ENT=48 seen 0..191):
      3 Ret (Day 0), 3 Upd (Day 0 -> 2 on 1..22, 1 on 23), 3 XHop (Day 0 -> 22/23),
      1 XHop_Upd (Day 0 -> 1, hop-2 branches on Day 22).
  - ood_multi_upd (D=10, N_ACTIVE_ENT=24 seen 0..191):
      Each of 3 Upd keys is overwritten 3 times (4 distinct writes total):
      2 keys on Days 0 -> 3 -> 6 -> 8, 1 key on Days 0 -> 3 -> 6 -> 9.
      `targets` stores the FINAL value (Day 8/9); `stale_targets` stores the Day-0 original value.
  - ood_3hop_d12 (D=12, N_ACTIVE_ENT=24 seen 0..191, Q=13):
      Same core 10 queries plus 3 OOD_3Hop chains spanning Days 0 -> 5 -> 10.

Notes on Stage-2B MultiDay-VarGap (L_DAY_VARGAP=112, FACTS_PER_DAY_VARGAP=10):
  - Each fact inserts 0..2 random BG tokens independently in each of its 3 internal gaps:
      [FACT, <0..2 BG>, s, <0..2 BG>, r, <0..2 BG>, o]  (total span 4..10 tokens).
  - Remaining BG tokens interleave randomly outside facts to hit exact L_DAY_VARGAP=112.
  - For vargap_ood_3hop (D=6), 3-hop chains span Days 1 -> 3 -> 5 so Day 0 stays <= 10 facts.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from arena import (
    BG_OFFSET,
    BG_PER_DAY,
    DAY_END_ID,
    DAY_START_ID,
    ENT_OFFSET,
    EpisodeBatch,
    FACTS_PER_DAY,
    FACT_ID,
    L_DAY,
    N_ACTIVE_ENT,
    N_BG,
    N_OOD_3HOP,
    N_REL,
    N_RET,
    N_UPD,
    N_XHOP,
    N_XHOP_UPD,
    PAD_ID,
    QUERY_LEN,
    Q_1HOP_ID,
    Q_2HOP_ID,
    Q_3HOP_ID,
    Q_TYPE_NAMES,
    Q_TYPE_OOD_3HOP,
    Q_TYPE_RET,
    Q_TYPE_UPD,
    Q_TYPE_XHOP,
    Q_TYPE_XHOP_UPD,
    REL_OFFSET,
    SEEN_ENT_END,
    SEEN_ENT_START,
    SPLIT_SPECS as S1_SPLIT_SPECS,
    TRAIN_SEED,
    UNSEEN_ENT_END,
    UNSEEN_ENT_START,
    VOCAB_SIZE,
    V_ENT,
    get_fixed_split,
    verify_episode_integrity,
)

L_DAY_VARGAP = 112
FACTS_PER_DAY_VARGAP = 10
VARGAP_MAX_GAP = 2
N_ACTIVE_ENT_SUPERCAP = 48

_ALL_REL = np.arange(N_REL, dtype=np.int64)

S2_TORTURE_SPECS: Dict[str, Dict[str, object]] = {
    "ood_supercap_24": {
        "n_episodes": 300, "seed": 6001, "n_days": 24, "n_active": N_ACTIVE_ENT_SUPERCAP,
        "unseen": False, "include_3hop": False, "multi_upd": False, "hop3_days": None,
    },
    "ood_multi_upd": {
        "n_episodes": 300, "seed": 7001, "n_days": 10, "n_active": N_ACTIVE_ENT,
        "unseen": False, "include_3hop": False, "multi_upd": True, "hop3_days": None,
    },
    "ood_3hop_d12": {
        "n_episodes": 300, "seed": 8001, "n_days": 12, "n_active": N_ACTIVE_ENT,
        "unseen": False, "include_3hop": True, "multi_upd": False, "hop3_days": (0, 5, 10),
    },
}

VARGAP_SPLIT_SPECS: Dict[str, Dict[str, object]] = {
    "vargap_val_id": {"n_episodes": 500, "seed": 9001, "n_days": 4, "unseen": False, "include_3hop": False},
    "vargap_ood_horizon": {"n_episodes": 300, "seed": 9002, "n_days": 12, "unseen": False, "include_3hop": False},
    "vargap_ood_unseen_ent": {"n_episodes": 300, "seed": 9003, "n_days": 4, "unseen": True, "include_3hop": False},
    "vargap_ood_3hop": {"n_episodes": 300, "seed": 9004, "n_days": 6, "unseen": False, "include_3hop": True},
}

S2_STANDARD_EVAL_SPLITS = (
    "val_id",
    "ood_horizon",
    "ood_supercap_24",
    "ood_multi_upd",
    "ood_unseen_ent",
    "ood_3hop",
    "ood_3hop_d12",
)
S2_VARGAP_EVAL_SPLITS = (
    "vargap_val_id",
    "vargap_ood_horizon",
    "vargap_ood_unseen_ent",
    "vargap_ood_3hop",
)


def _build_episode_facts_and_queries(
    rng: np.random.Generator,
    n_days: int,
    *,
    facts_per_day: int,
    n_active: int,
    unseen: bool,
    include_3hop: bool,
    multi_upd: bool,
    hop3_days: Tuple[int, int, int] | None,
) -> Tuple[list[list[Tuple[int, int, int]]], list[Tuple[list[int], int, int, int]]]:
    pool_start = UNSEEN_ENT_START if unseen else SEEN_ENT_START
    pool_end = UNSEEN_ENT_END if unseen else SEEN_ENT_END
    pool = rng.choice(pool_end - pool_start, size=n_active, replace=False) + pool_start

    day_facts: list[list[Tuple[int, int, int]]] = [[] for _ in range(n_days)]
    protected_keys: set[Tuple[int, int]] = set()
    queries: list[Tuple[list[int], int, int, int]] = []

    def pick_free_key(subj: int) -> int:
        for r in rng.permutation(N_REL):
            ri = int(r)
            if (subj, ri) not in protected_keys:
                return ri
        raise RuntimeError(f"Exhausted free relations for subject {subj}")

    def pick_distinct_ent(exclude: set[int]) -> int:
        for idx in rng.permutation(n_active):
            e = int(pool[idx])
            if e not in exclude:
                return e
        raise RuntimeError("Exhausted distinct entities in active pool")

    # 1. Ret (3): Day 0 facts, never overwritten.
    ret_subjs = [int(x) for x in rng.choice(pool, size=N_RET, replace=False)]
    for s in ret_subjs:
        r = pick_free_key(s)
        o = pick_distinct_ent({s})
        protected_keys.add((s, r))
        day_facts[0].append((s, r, o))
        queries.append(([Q_1HOP_ID, ENT_OFFSET + s, REL_OFFSET + r, PAD_ID, PAD_ID], o, -1, Q_TYPE_RET))

    # 2. Upd (3): single overwrite (standard/vargap) or 3 overwrites (ood_multi_upd).
    if multi_upd:
        if n_days != 10:
            raise ValueError(f"multi_upd expects n_days=10, got {n_days}")
        schedules = [(0, 3, 6, 8), (0, 3, 6, 8), (0, 3, 6, 9)]
        for sched in schedules:
            s = int(pool[rng.integers(0, n_active)])
            r = pick_free_key(s)
            vals: list[int] = []
            excl = {s}
            for _ in sched:
                val = pick_distinct_ent(excl)
                vals.append(val)
                excl.add(val)
            protected_keys.add((s, r))
            for d_w, v_w in zip(sched, vals):
                day_facts[d_w].append((s, r, v_w))
            queries.append(
                ([Q_1HOP_ID, ENT_OFFSET + s, REL_OFFSET + r, PAD_ID, PAD_ID], vals[-1], vals[0], Q_TYPE_UPD)
            )
    else:
        upd_days = [
            int(rng.integers(1, n_days - 1)),
            int(rng.integers(1, n_days - 1)),
            n_days - 1,
        ]
        for d_upd in upd_days:
            s = int(pool[rng.integers(0, n_active)])
            r = pick_free_key(s)
            old_o = pick_distinct_ent({s})
            new_o = pick_distinct_ent({s, old_o})
            protected_keys.add((s, r))
            day_facts[0].append((s, r, old_o))
            day_facts[d_upd].append((s, r, new_o))
            queries.append(
                ([Q_1HOP_ID, ENT_OFFSET + s, REL_OFFSET + r, PAD_ID, PAD_ID], new_o, old_o, Q_TYPE_UPD)
            )

    # 3. XHop (3): (a, r1)->m on Day 0, (m, r2)->c on D-2 (2 chains) or D-1 (1 chain).
    for d2 in (n_days - 2, n_days - 2, n_days - 1):
        a = int(pool[rng.integers(0, n_active)])
        r1 = pick_free_key(a)
        m = pick_distinct_ent({a})
        r2 = pick_free_key(m)
        c = pick_distinct_ent({a, m})
        protected_keys.add((a, r1))
        protected_keys.add((m, r2))
        day_facts[0].append((a, r1, m))
        day_facts[d2].append((m, r2, c))
        queries.append(
            ([Q_2HOP_ID, ENT_OFFSET + a, REL_OFFSET + r1, REL_OFFSET + r2, PAD_ID], c, -1, Q_TYPE_XHOP)
        )

    # 4. XHop_Upd (1): Day 0 -> m_old, Day 1 -> m_new, hop-2 branches on Day 2 (D=3) or D-2.
    d2_upd = 2 if n_days == 3 else n_days - 2
    a = int(pool[rng.integers(0, n_active)])
    r1 = pick_free_key(a)
    m_old = pick_distinct_ent({a})
    m_new = pick_distinct_ent({a, m_old})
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
    queries.append(
        ([Q_2HOP_ID, ENT_OFFSET + a, REL_OFFSET + r1, REL_OFFSET + r2, PAD_ID], c_new, c_old, Q_TYPE_XHOP_UPD)
    )

    # 5. OOD_3Hop (3) on configured hop days.
    if include_3hop:
        if hop3_days is None:
            raise ValueError("hop3_days required when include_3hop=True")
        h1, h2, h3 = hop3_days
        for _ in range(N_OOD_3HOP):
            a3 = int(pool[rng.integers(0, n_active)])
            r1_3 = pick_free_key(a3)
            m1 = pick_distinct_ent({a3})
            r2_3 = pick_free_key(m1)
            m2 = pick_distinct_ent({a3, m1})
            r3_3 = pick_free_key(m2)
            c3 = pick_distinct_ent({a3, m1, m2})
            protected_keys.add((a3, r1_3))
            protected_keys.add((m1, r2_3))
            protected_keys.add((m2, r3_3))
            day_facts[h1].append((a3, r1_3, m1))
            day_facts[h2].append((m1, r2_3, m2))
            day_facts[h3].append((m2, r3_3, c3))
            queries.append(
                (
                    [Q_3HOP_ID, ENT_OFFSET + a3, REL_OFFSET + r1_3, REL_OFFSET + r2_3, REL_OFFSET + r3_3],
                    c3,
                    -1,
                    Q_TYPE_OOD_3HOP,
                )
            )

    if any(len(df) > facts_per_day for df in day_facts):
        raise RuntimeError(
            f"Required facts exceed facts_per_day={facts_per_day}: {[len(df) for df in day_facts]}"
        )

    free_keys = [
        (int(s), int(r))
        for s in pool
        for r in _ALL_REL
        if (int(s), int(r)) not in protected_keys
    ]
    total_needed = sum(facts_per_day - len(df) for df in day_facts)
    if total_needed > len(free_keys):
        raise RuntimeError(
            f"Need {total_needed} distractor keys but only {len(free_keys)} free keys exist"
        )

    free_order = rng.permutation(len(free_keys))
    cursor = 0
    for d in range(n_days):
        n_fill = facts_per_day - len(day_facts[d])
        for _ in range(n_fill):
            ds, dr = free_keys[int(free_order[cursor])]
            cursor += 1
            do = pick_distinct_ent({ds})
            day_facts[d].append((ds, dr, do))

    return day_facts, queries


def _serialize_standard_day(row: np.ndarray, facts_d: list[Tuple[int, int, int]], rng: np.random.Generator) -> None:
    n_items = FACTS_PER_DAY + BG_PER_DAY
    fact_order = rng.permutation(FACTS_PER_DAY)
    fact_slots = np.zeros(n_items, dtype=np.bool_)
    fact_slots[rng.choice(n_items, size=FACTS_PER_DAY, replace=False)] = True
    bg_vals = rng.integers(BG_OFFSET, BG_OFFSET + N_BG, size=BG_PER_DAY, dtype=np.int64)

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


def _serialize_vargap_day(row: np.ndarray, facts_d: list[Tuple[int, int, int]], rng: np.random.Generator) -> None:
    fact_order = rng.permutation(FACTS_PER_DAY_VARGAP)
    units: list[list[int]] = []
    used_tokens = 0
    for fi in fact_order:
        fs, fr, fo = facts_d[int(fi)]
        g1, g2, g3 = [int(g) for g in rng.integers(0, VARGAP_MAX_GAP + 1, size=3)]
        unit = [FACT_ID]
        if g1:
            unit.extend(int(x) for x in rng.integers(BG_OFFSET, BG_OFFSET + N_BG, size=g1))
        unit.append(ENT_OFFSET + fs)
        if g2:
            unit.extend(int(x) for x in rng.integers(BG_OFFSET, BG_OFFSET + N_BG, size=g2))
        unit.append(REL_OFFSET + fr)
        if g3:
            unit.extend(int(x) for x in rng.integers(BG_OFFSET, BG_OFFSET + N_BG, size=g3))
        unit.append(ENT_OFFSET + fo)
        units.append(unit)
        used_tokens += len(unit)

    inner_len = L_DAY_VARGAP - 2
    n_outer_bg = inner_len - used_tokens
    if n_outer_bg < 0:
        raise RuntimeError(f"VarGap overflow: used_tokens={used_tokens} > inner_len={inner_len}")

    n_items = FACTS_PER_DAY_VARGAP + n_outer_bg
    fact_slots = np.zeros(n_items, dtype=np.bool_)
    fact_slots[rng.choice(n_items, size=FACTS_PER_DAY_VARGAP, replace=False)] = True
    outer_bg = rng.integers(BG_OFFSET, BG_OFFSET + N_BG, size=n_outer_bg, dtype=np.int64)

    row[0] = DAY_START_ID
    pos = 1
    ui = 0
    bi = 0
    for is_fact in fact_slots:
        if is_fact:
            unit = units[ui]
            ui += 1
            for tok in unit:
                row[pos] = tok
                pos += 1
        else:
            row[pos] = outer_bg[bi]
            bi += 1
            pos += 1
    row[pos] = DAY_END_ID
    assert pos == L_DAY_VARGAP - 1


def _generate_s2_batch(
    batch_size: int,
    n_days: int,
    rng: np.random.Generator,
    *,
    vargap: bool,
    n_active: int,
    unseen: bool,
    include_3hop: bool,
    multi_upd: bool = False,
    hop3_days: Tuple[int, int, int] | None = None,
) -> EpisodeBatch:
    l_day = L_DAY_VARGAP if vargap else L_DAY
    facts_per_day = FACTS_PER_DAY_VARGAP if vargap else FACTS_PER_DAY
    n_q = N_RET + N_UPD + N_XHOP + N_XHOP_UPD + (N_OOD_3HOP if include_3hop else 0)

    day_arr = np.empty((batch_size, n_days, l_day), dtype=np.int64)
    q_arr = np.empty((batch_size, n_q, QUERY_LEN), dtype=np.int64)
    tgt_arr = np.empty((batch_size, n_q), dtype=np.int64)
    stale_arr = np.empty((batch_size, n_q), dtype=np.int64)
    qtype_arr = np.empty((batch_size, n_q), dtype=np.int64)

    for b in range(batch_size):
        day_facts, queries = _build_episode_facts_and_queries(
            rng,
            n_days,
            facts_per_day=facts_per_day,
            n_active=n_active,
            unseen=unseen,
            include_3hop=include_3hop,
            multi_upd=multi_upd,
            hop3_days=hop3_days,
        )
        for d in range(n_days):
            if vargap:
                _serialize_vargap_day(day_arr[b, d], day_facts[d], rng)
            else:
                _serialize_standard_day(day_arr[b, d], day_facts[d], rng)

        q_perm = rng.permutation(len(queries))
        for qi, orig_idx in enumerate(q_perm):
            q_tok, tgt, stale, qtype = queries[int(orig_idx)]
            q_arr[b, qi] = q_tok
            tgt_arr[b, qi] = tgt
            stale_arr[b, qi] = stale
            qtype_arr[b, qi] = qtype

    return EpisodeBatch(
        day_tokens=torch.from_numpy(day_arr),
        query_tokens=torch.from_numpy(q_arr),
        targets=torch.from_numpy(tgt_arr),
        stale_targets=torch.from_numpy(stale_arr),
        q_types=torch.from_numpy(qtype_arr),
    )


def sample_vargap_train_pool(n_per_d: int, seed: int = TRAIN_SEED) -> Dict[int, EpisodeBatch]:
    """Pre-generate deterministic VarGap train pools for D in {3, 4, 5}."""
    rng = np.random.default_rng(seed)
    return {
        d: _generate_s2_batch(
            n_per_d,
            d,
            rng,
            vargap=True,
            n_active=N_ACTIVE_ENT,
            unseen=False,
            include_3hop=False,
        )
        for d in (3, 4, 5)
    }


_S2_SPLIT_CACHE: Dict[str, EpisodeBatch] = {}


def get_s2_split(split_name: str, *, use_cache: bool = True) -> EpisodeBatch:
    """Return any Stage-1, Stage-2A torture, or Stage-2B VarGap deterministic split."""
    if split_name in S1_SPLIT_SPECS:
        return get_fixed_split(split_name, use_cache=use_cache)
    if use_cache and split_name in _S2_SPLIT_CACHE:
        return _S2_SPLIT_CACHE[split_name]

    if split_name in S2_TORTURE_SPECS:
        spec = S2_TORTURE_SPECS[split_name]
        rng = np.random.default_rng(int(spec["seed"]))
        batch = _generate_s2_batch(
            int(spec["n_episodes"]),
            int(spec["n_days"]),
            rng,
            vargap=False,
            n_active=int(spec["n_active"]),
            unseen=bool(spec["unseen"]),
            include_3hop=bool(spec["include_3hop"]),
            multi_upd=bool(spec["multi_upd"]),
            hop3_days=spec["hop3_days"],  # type: ignore[arg-type]
        )
    elif split_name in VARGAP_SPLIT_SPECS:
        spec = VARGAP_SPLIT_SPECS[split_name]
        rng = np.random.default_rng(int(spec["seed"]))
        batch = _generate_s2_batch(
            int(spec["n_episodes"]),
            int(spec["n_days"]),
            rng,
            vargap=True,
            n_active=N_ACTIVE_ENT,
            unseen=bool(spec["unseen"]),
            include_3hop=bool(spec["include_3hop"]),
            hop3_days=(1, 3, 5) if bool(spec["include_3hop"]) else None,
        )
    else:
        valid = tuple(S1_SPLIT_SPECS) + tuple(S2_TORTURE_SPECS) + tuple(VARGAP_SPLIT_SPECS)
        raise ValueError(f"Unknown Stage-2 split {split_name!r}; expected one of {valid}")

    if use_cache:
        _S2_SPLIT_CACHE[split_name] = batch
    return batch


def _parse_and_verify_batch(
    batch: EpisodeBatch,
    *,
    vargap: bool,
    unseen: bool,
    include_3hop: bool,
    multi_upd: bool,
    hop3_days: Tuple[int, int, int] | None,
) -> None:
    day_np = batch.day_tokens.numpy()
    q_np = batch.query_tokens.numpy()
    tgt_np = batch.targets.numpy()
    stale_np = batch.stale_targets.numpy()
    qt_np = batch.q_types.numpy()

    lo = UNSEEN_ENT_START if unseen else SEEN_ENT_START
    hi = UNSEEN_ENT_END if unseen else SEEN_ENT_END
    expected_l_day = L_DAY_VARGAP if vargap else L_DAY
    expected_fpd = FACTS_PER_DAY_VARGAP if vargap else FACTS_PER_DAY
    expected_counts = {
        Q_TYPE_RET: N_RET,
        Q_TYPE_UPD: N_UPD,
        Q_TYPE_XHOP: N_XHOP,
        Q_TYPE_XHOP_UPD: N_XHOP_UPD,
        Q_TYPE_OOD_3HOP: N_OOD_3HOP if include_3hop else 0,
    }

    bsz, n_days, l_day = day_np.shape
    assert l_day == expected_l_day, f"Expected l_day={expected_l_day}, got {l_day}"

    for b in range(bsz):
        gt: Dict[Tuple[int, int], int] = {}
        history: Dict[Tuple[int, int], list[Tuple[int, int]]] = {}
        for d in range(n_days):
            row = day_np[b, d]
            assert row[0] == DAY_START_ID and row[-1] == DAY_END_ID
            pos = 1
            n_facts = 0
            while pos < l_day - 1:
                tok = int(row[pos])
                if tok == FACT_ID:
                    pos += 1
                    extracted: list[int] = []
                    for _ in range(3):
                        gap = 0
                        while pos < l_day - 1 and BG_OFFSET <= int(row[pos]) < BG_OFFSET + N_BG:
                            gap += 1
                            pos += 1
                        if vargap:
                            assert gap <= VARGAP_MAX_GAP, f"Gap {gap} > {VARGAP_MAX_GAP}"
                        else:
                            assert gap == 0, f"Unexpected internal gap {gap} in standard split"
                        assert pos < l_day - 1, "Truncated FACT tuple"
                        extracted.append(int(row[pos]))
                        pos += 1
                    s_tok, r_tok, o_tok = extracted
                    s, r, o = s_tok - ENT_OFFSET, r_tok - REL_OFFSET, o_tok - ENT_OFFSET
                    assert lo <= s < hi and lo <= o < hi, f"Entity out of pool: s={s}, o={o}"
                    assert 0 <= r < N_REL, f"Relation out of range: r={r}"
                    assert s != o, f"Self-loop fact ({s}, {r}, {o})"
                    gt[(s, r)] = o
                    history.setdefault((s, r), []).append((d, o))
                    n_facts += 1
                else:
                    assert BG_OFFSET <= tok < BG_OFFSET + N_BG, f"Unexpected token {tok} at pos {pos}"
                    pos += 1
            assert n_facts == expected_fpd, f"Expected {expected_fpd} facts, got {n_facts}"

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
                hist = history[(s, r)]
                if multi_upd:
                    assert len(hist) == 4, f"Expected 4 writes for multi_upd, got {len(hist)}"
                    days = [x[0] for x in hist]
                    vals = [x[1] for x in hist]
                    assert days in ([0, 3, 6, 8], [0, 3, 6, 9]), f"Bad multi_upd days {days}"
                    assert len(set(vals)) == 4, f"Non-distinct multi_upd values {vals}"
                    assert stale == vals[0] and tgt == vals[-1] and gt[(s, r)] == tgt
                else:
                    assert len(hist) == 2 and hist[0][0] == 0 and hist[1][0] > 0
                    assert hist[0][1] == stale and hist[1][1] == tgt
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
                assert tag == Q_3HOP_ID and hop3_days is not None
                a = int(q[1]) - ENT_OFFSET
                r1, r2, r3 = int(q[2]) - REL_OFFSET, int(q[3]) - REL_OFFSET, int(q[4]) - REL_OFFSET
                assert history[(a, r1)][0][0] == hop3_days[0]
                m1 = gt[(a, r1)]
                assert history[(m1, r2)][0][0] == hop3_days[1]
                m2 = gt[(m1, r2)]
                assert history[(m2, r3)][0][0] == hop3_days[2]
                assert gt[(m2, r3)] == tgt and stale == -1
            else:
                raise AssertionError(f"Unknown q_type {qt}")


def verify_vargap_integrity(batch: EpisodeBatch, *, unseen: bool, include_3hop: bool) -> None:
    _parse_and_verify_batch(
        batch,
        vargap=True,
        unseen=unseen,
        include_3hop=include_3hop,
        multi_upd=False,
        hop3_days=(1, 3, 5) if include_3hop else None,
    )


def verify_s2_integrity(batch: EpisodeBatch, split_name: str) -> None:
    if split_name in S1_SPLIT_SPECS:
        spec = S1_SPLIT_SPECS[split_name]
        verify_episode_integrity(
            batch, unseen=bool(spec["unseen"]), include_3hop=bool(spec["include_3hop"])
        )
    elif split_name in S2_TORTURE_SPECS:
        spec = S2_TORTURE_SPECS[split_name]
        _parse_and_verify_batch(
            batch,
            vargap=False,
            unseen=bool(spec["unseen"]),
            include_3hop=bool(spec["include_3hop"]),
            multi_upd=bool(spec["multi_upd"]),
            hop3_days=spec["hop3_days"],  # type: ignore[arg-type]
        )
    elif split_name in VARGAP_SPLIT_SPECS:
        spec = VARGAP_SPLIT_SPECS[split_name]
        verify_vargap_integrity(
            batch, unseen=bool(spec["unseen"]), include_3hop=bool(spec["include_3hop"])
        )
    else:
        raise ValueError(f"Unknown split {split_name!r}")


__all__ = [
    "L_DAY",
    "FACTS_PER_DAY",
    "BG_PER_DAY",
    "L_DAY_VARGAP",
    "FACTS_PER_DAY_VARGAP",
    "VARGAP_MAX_GAP",
    "N_ACTIVE_ENT",
    "N_ACTIVE_ENT_SUPERCAP",
    "VOCAB_SIZE",
    "V_ENT",
    "ENT_OFFSET",
    "REL_OFFSET",
    "BG_OFFSET",
    "N_REL",
    "N_BG",
    "PAD_ID",
    "DAY_START_ID",
    "DAY_END_ID",
    "FACT_ID",
    "Q_1HOP_ID",
    "Q_2HOP_ID",
    "Q_3HOP_ID",
    "QUERY_LEN",
    "Q_TYPE_NAMES",
    "TRAIN_SEED",
    "EpisodeBatch",
    "S2_TORTURE_SPECS",
    "VARGAP_SPLIT_SPECS",
    "S2_STANDARD_EVAL_SPLITS",
    "S2_VARGAP_EVAL_SPLITS",
    "sample_vargap_train_pool",
    "get_s2_split",
    "verify_s2_integrity",
    "verify_vargap_integrity",
]
