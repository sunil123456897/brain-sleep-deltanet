"""Stage-6 real-prose continual autoregressive LM benchmark (FineWeb-Edu + LAMBADA).

Builds and caches a 4,096-token ByteLevel BPE tokenizer trained strictly on FineWeb-Edu
row groups 0..5, strictly disjoint document pools, disjoint open-vocab entity/attribute
pools, and in-prose continual recall/update needles placed >= 128 tokens before queries.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

S6_PAD_ID = 0
S6_BOS_ID = 1
S6_EOS_ID = 2
S6_UNK_ID = 3
S6_VOCAB_SIZE = 4096

S6_DATA_DIR = Path(__file__).resolve().parent / "data_s6"
S6_TOKENIZER_PATH = S6_DATA_DIR / "bpe_4096.json"
S6_CORPUS_CACHE_PATH = S6_DATA_DIR / "s6_corpus_cache.pt"
_CACHE_SCHEMA_VERSION = "s6_v1"

S6_MIN_NEEDLE_GAP = 128

# Disjoint open-vocab person name pools (zero shared first OR last names between train and eval).
_TRAIN_FIRST_NAMES: Tuple[str, ...] = (
    "Aaron", "Abigail", "Arthur", "Beatrice", "Benjamin", "Clara",
    "Daniel", "Diana", "Edward", "Eleanor", "Felix", "Gabriel",
    "Hannah", "Isaac", "Julia", "Kenneth", "Laura", "Martin",
    "Nadia", "Oliver", "Priya", "Samuel", "Tessa", "Victor",
)
_TRAIN_LAST_NAMES: Tuple[str, ...] = (
    "Bennett", "Carter", "Dawson", "Edwards", "Foster", "Graham",
    "Harper", "Irving", "Keller", "Lawson", "Mercer", "Nolan",
)
TRAIN_NAMES: Tuple[str, ...] = tuple(
    f"{f} {l}" for f in _TRAIN_FIRST_NAMES for l in _TRAIN_LAST_NAMES
)  # 288

_EVAL_FIRST_NAMES: Tuple[str, ...] = (
    "Aria", "Bram", "Celine", "Devon", "Esmond", "Farah", "Gideon", "Helena",
)
_EVAL_LAST_NAMES: Tuple[str, ...] = (
    "Thorne", "Veld", "Okafor", "Kestrel", "Hale", "Solis",
)
EVAL_NAMES: Tuple[str, ...] = tuple(
    f"{f} {l}" for f in _EVAL_FIRST_NAMES for l in _EVAL_LAST_NAMES
)  # 48

TRAIN_CITIES: Tuple[str, ...] = (
    "London", "Paris", "Berlin", "Madrid", "Rome", "Vienna", "Prague", "Warsaw",
    "Budapest", "Lisbon", "Dublin", "Oslo", "Stockholm", "Helsinki", "Copenhagen", "Brussels",
    "Amsterdam", "Zurich", "Geneva", "Munich", "Hamburg", "Frankfurt", "Cologne", "Milan",
    "Naples", "Turin", "Florence", "Venice", "Barcelona", "Valencia", "Seville", "Bilbao",
    "Lyon", "Marseille", "Toulouse", "Bordeaux", "Nice", "Athens", "Sofia", "Bucharest",
    "Zagreb", "Ljubljana", "Bratislava", "Tallinn", "Riga", "Vilnius", "Tokyo", "Osaka",
    "Kyoto", "Nagoya", "Sapporo", "Seoul", "Busan", "Beijing", "Shanghai", "Shenzhen",
    "Guangzhou", "Chengdu", "Hangzhou", "Wuhan", "Taipei", "Singapore", "Bangkok", "Hanoi",
    "Jakarta", "Manila", "Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata", "Pune",
    "Karachi", "Lahore", "Dhaka", "Colombo", "Kathmandu", "Cairo", "Lagos", "Nairobi",
    "Accra", "Dakar", "Casablanca", "Tunis", "Algiers", "Johannesburg", "Pretoria", "Durban",
    "Toronto", "Montreal", "Vancouver", "Calgary", "Ottawa", "Edmonton", "Winnipeg", "Quebec",
    "Boston", "Chicago", "Seattle", "Denver", "Austin", "Dallas", "Houston", "Phoenix",
    "Atlanta", "Miami", "Detroit", "Portland", "Orlando", "Tampa", "Raleigh", "Memphis",
    "Nashville", "Cleveland", "Pittsburgh", "Buffalo", "Omaha", "Tucson", "Fresno", "Mesa",
    "Mexico", "Bogota", "Lima", "Santiago", "Quito", "Caracas", "Montevideo", "Asuncion",
    "Sydney", "Melbourne", "Brisbane", "Perth", "Adelaide", "Auckland", "Wellington", "Doha",
    "Dubai", "Muscat", "Amman", "Ankara",
)  # 140

EVAL_CITIES: Tuple[str, ...] = (
    "Bergen", "Fukuoka", "Porto", "Krakow", "Basel", "Tbilisi", "Bruges", "Odense",
    "Bologna", "Gothenburg", "Reykjavik", "Valletta", "Sarajevo", "Skopje", "Nicosia", "Yerevan",
)  # 16

TRAIN_JOBS: Tuple[str, ...] = (
    "teacher", "doctor", "nurse", "engineer", "architect", "lawyer", "judge", "chemist",
    "physicist", "farmer", "baker", "butcher", "carpenter", "plumber", "mechanic", "pilot",
    "sailor", "soldier", "officer", "clerk", "banker", "broker", "auditor", "editor",
    "writer", "author", "poet", "painter", "sculptor", "actor", "singer", "dancer",
    "coach", "driver", "guard", "porter", "barber", "tailor", "cobbler", "weaver",
    "potter", "miller", "miner", "welder", "mason", "roofer", "glazier", "logger",
    "rancher", "fisher", "hunter", "warden", "ranger", "surveyor", "planner", "analyst",
    "chemist", "dentist", "surgeon", "midwife", "trainer", "curator", "librarian", "printer",
    "binder", "engraver", "jeweler", "florist", "grocer", "butler", "waiter", "steward",
    "cashier", "teller", "broker", "trader", "dealer", "buyer", "seller", "agent",
    "brokerage", "designer", "founder", "director", "manager", "foreman", "plumber", "electrician",
    "machinist", "composer", "pianist", "drummer", "chemist", "botanist", "geologist", "astronomer",
)  # Deduplicated below to 96 unique jobs

# Ensure strictly unique 96 train jobs.
_UNIQUE_TRAIN_JOBS = (
    "teacher", "doctor", "nurse", "engineer", "architect", "lawyer", "judge", "chemist",
    "physicist", "farmer", "baker", "butcher", "carpenter", "plumber", "mechanic", "pilot",
    "sailor", "soldier", "officer", "clerk", "banker", "broker", "auditor", "editor",
    "writer", "author", "poet", "painter", "sculptor", "actor", "singer", "dancer",
    "coach", "driver", "guard", "porter", "barber", "tailor", "cobbler", "weaver",
    "potter", "miller", "miner", "welder", "mason", "roofer", "glazier", "logger",
    "rancher", "fisher", "hunter", "warden", "ranger", "surveyor", "planner", "analyst",
    "dentist", "surgeon", "midwife", "trainer", "curator", "librarian", "printer", "binder",
    "engraver", "jeweler", "florist", "grocer", "butler", "waiter", "steward", "cashier",
    "teller", "trader", "dealer", "buyer", "seller", "agent", "designer", "founder",
    "director", "manager", "foreman", "electrician", "machinist", "composer", "pianist", "drummer",
    "botanist", "geologist", "astronomer", "historian", "translator", "reporter", "pharmacist", "mechanic",
)
TRAIN_JOBS = tuple(dict.fromkeys(list(_UNIQUE_TRAIN_JOBS) + ["novelist"]))
assert len(TRAIN_JOBS) == 96, f"Expected 96 unique train jobs, got {len(TRAIN_JOBS)}"

EVAL_JOBS: Tuple[str, ...] = (
    "virologist", "cartographer", "metallurgist", "biologist", "ecologist", "geneticist",
    "optician", "archivist", "mineralogist", "paleontologist", "immunologist", "toxicologist",
)  # 12

S6_EVAL_SPLITS: Tuple[str, ...] = (
    "val_fineweb_512",
    "ood_fineweb_2048",
    "ood_fineweb_4096",
    "ood_lambada_512",
    "needle_id_512",
    "needle_unseen_512",
    "needle_unseen_1536",
    "needle_unseen_2560",
)

DOC_GROUP_RANGES: Dict[str, Tuple[Any, Any]] = {
    "tokenizer": (0, 5),
    "train": (0, 24),
    "val_fineweb_512": (700, 700),
    "long_docs_2048": (710, 717),
    "long_docs_4096": (718, 725),
    "lambada": ("en/test", "en/test"),
}


@dataclass
class S6Corpus:
    tokenizer: Tokenizer
    train_docs: List[List[int]]
    val_docs_512: List[List[int]]
    long_docs_2048: List[List[int]]
    long_docs_4096: List[List[int]]
    lambada_docs: List[List[int]]
    doc_group_ranges: Dict[str, Tuple[Any, Any]]


@dataclass(frozen=True)
class LMNeedleQuery:
    batch_idx: int
    pos0: int
    ans_ids: Tuple[int, ...]
    stale_ids: Tuple[int, ...] | None
    is_upd: bool
    min_gap: int = 0


@dataclass(frozen=True)
class S6Batch:
    inputs: torch.Tensor          # [B, L] int64
    targets: torch.Tensor         # [B, L] int64
    queries: Tuple[LMNeedleQuery, ...]
    punct_bounds: torch.Tensor    # [B, L] bool (True right after '.', '!', '?', '\n')

    def to(self, device: torch.device | str) -> "S6Batch":
        return S6Batch(
            inputs=self.inputs.to(device, non_blocking=True),
            targets=self.targets.to(device, non_blocking=True),
            queries=self.queries,
            punct_bounds=self.punct_bounds.to(device, non_blocking=True),
        )


def _assert_disjoint_pools() -> None:
    if set(n.lower() for n in TRAIN_NAMES) & set(n.lower() for n in EVAL_NAMES):
        raise AssertionError("TRAIN_NAMES and EVAL_NAMES overlap")
    if set(n.lower() for n in _TRAIN_FIRST_NAMES) & set(n.lower() for n in _EVAL_FIRST_NAMES):
        raise AssertionError("Train and eval first names overlap")
    if set(n.lower() for n in _TRAIN_LAST_NAMES) & set(n.lower() for n in _EVAL_LAST_NAMES):
        raise AssertionError("Train and eval last names overlap")
    if set(c.lower() for c in TRAIN_CITIES) & set(c.lower() for c in EVAL_CITIES):
        raise AssertionError("TRAIN_CITIES and EVAL_CITIES overlap")
    if set(j.lower() for j in TRAIN_JOBS) & set(j.lower() for j in EVAL_JOBS):
        raise AssertionError("TRAIN_JOBS and EVAL_JOBS overlap")


def _locate_parquets() -> Tuple[Path, Path]:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    fw = sorted(glob.glob(str(hub / "datasets--HuggingFaceFW--fineweb-edu/snapshots/*/sample/10BT/*.parquet")))
    lb = sorted(glob.glob(str(hub / "datasets--EleutherAI--lambada_openai/snapshots/*/en/test/*.parquet")))
    if not fw:
        raise FileNotFoundError(f"FineWeb-Edu parquet not found under {hub}")
    if not lb:
        raise FileNotFoundError(f"LAMBADA OpenAI parquet not found under {hub}")
    return Path(fw[0]), Path(lb[0])


def _read_row_group_texts(pf: pq.ParquetFile, start_rg: int, end_rg: int, *, min_chars: int = 0) -> List[str]:
    texts: List[str] = []
    for rg in range(start_rg, end_rg + 1):
        col = pf.read_row_group(rg, columns=["text"])["text"]
        for val in col.to_pylist():
            if val and len(val) >= min_chars:
                texts.append(val)
    return texts


def load_or_build_s6_tokenizer(*, force_rebuild: bool = False) -> Tokenizer:
    """Load cached 4096-vocab ByteLevel BPE tokenizer, or train strictly on fineweb rg 0..5."""
    if S6_TOKENIZER_PATH.exists() and not force_rebuild:
        tok = Tokenizer.from_file(str(S6_TOKENIZER_PATH))
        if (
            tok.get_vocab_size() == S6_VOCAB_SIZE
            and tok.token_to_id("<pad>") == S6_PAD_ID
            and tok.token_to_id("<bos>") == S6_BOS_ID
            and tok.token_to_id("<eos>") == S6_EOS_ID
            and tok.token_to_id("<unk>") == S6_UNK_ID
        ):
            return tok

    fw_path, _ = _locate_parquets()
    pf = pq.ParquetFile(fw_path)
    train_texts = _read_row_group_texts(pf, 0, 5, min_chars=200)

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=S6_VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(train_texts, trainer=trainer)

    assert tok.get_vocab_size() == S6_VOCAB_SIZE
    assert tok.token_to_id("<pad>") == S6_PAD_ID
    assert tok.token_to_id("<bos>") == S6_BOS_ID
    assert tok.token_to_id("<eos>") == S6_EOS_ID
    assert tok.token_to_id("<unk>") == S6_UNK_ID

    S6_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = S6_TOKENIZER_PATH.with_suffix(".json.tmp")
    tok.save(str(tmp_path))
    tmp_path.replace(S6_TOKENIZER_PATH)
    return tok


def _encode_filtered_docs(
    tok: Tokenizer,
    texts: Sequence[str],
    *,
    min_tokens: int,
    max_docs: int,
    batch_size: int = 512,
) -> List[List[int]]:
    kept: List[List[int]] = []
    for start in range(0, len(texts), batch_size):
        if len(kept) >= max_docs:
            break
        chunk = list(texts[start : start + batch_size])
        encs = tok.encode_batch(chunk)
        for enc in encs:
            ids = enc.ids
            if len(ids) >= min_tokens:
                kept.append(ids)
                if len(kept) >= max_docs:
                    break
    return kept


def _build_lambada_streams(tok: Tokenizer, lb_path: Path, *, n_streams: int = 32, stream_len: int = 513) -> List[List[int]]:
    pl = pq.ParquetFile(lb_path)
    passages: List[str] = []
    for rg in range(pl.num_row_groups):
        for val in pl.read_row_group(rg, columns=["text"])["text"].to_pylist():
            if val:
                passages.append(val)

    sep_ids = tok.encode("\n\n").ids
    flat: List[int] = []
    needed = n_streams * stream_len
    for start in range(0, len(passages), 128):
        encs = tok.encode_batch(passages[start : start + 128])
        for enc in encs:
            if flat:
                flat.extend(sep_ids)
            flat.extend(enc.ids)
            if len(flat) >= needed:
                break
        if len(flat) >= needed:
            break

    if len(flat) < needed:
        raise RuntimeError(f"LAMBADA too short: got {len(flat)} tokens, need {needed}")
    return [flat[i * stream_len : (i + 1) * stream_len] for i in range(n_streams)]


def load_s6_corpus(*, force_rebuild: bool = False) -> S6Corpus:
    """Load or build strictly disjoint FineWeb-Edu and LAMBADA token pools."""
    _assert_disjoint_pools()
    tok = load_or_build_s6_tokenizer(force_rebuild=force_rebuild)

    if S6_CORPUS_CACHE_PATH.exists() and not force_rebuild:
        cached = torch.load(S6_CORPUS_CACHE_PATH, map_location="cpu", weights_only=False)
        if cached.get("version") == _CACHE_SCHEMA_VERSION and cached.get("vocab_size") == S6_VOCAB_SIZE:
            return S6Corpus(
                tokenizer=tok,
                train_docs=cached["train_docs"],
                val_docs_512=cached["val_docs_512"],
                long_docs_2048=cached["long_docs_2048"],
                long_docs_4096=cached["long_docs_4096"],
                lambada_docs=cached["lambada_docs"],
                doc_group_ranges=cached["doc_group_ranges"],
            )

    fw_path, lb_path = _locate_parquets()
    pf = pq.ParquetFile(fw_path)

    train_texts = _read_row_group_texts(pf, 0, 24, min_chars=1800)
    val_texts = _read_row_group_texts(pf, 700, 700, min_chars=2000)
    long2048_texts = _read_row_group_texts(pf, 710, 717, min_chars=9000)
    long4096_texts = _read_row_group_texts(pf, 718, 725, min_chars=18000)

    train_docs = _encode_filtered_docs(tok, train_texts[:10000], min_tokens=520, max_docs=10000)
    val_docs_512 = _encode_filtered_docs(tok, val_texts, min_tokens=520, max_docs=160)
    long_docs_2048 = _encode_filtered_docs(tok, long2048_texts, min_tokens=2050, max_docs=48)
    long_docs_4096 = _encode_filtered_docs(tok, long4096_texts, min_tokens=4100, max_docs=24)
    lambada_docs = _build_lambada_streams(tok, lb_path, n_streams=32, stream_len=513)

    if len(train_docs) < 1000 or len(val_docs_512) < 64 or len(long_docs_2048) < 24 or len(long_docs_4096) < 12:
        raise RuntimeError(
            f"Insufficient docs: train={len(train_docs)}, val={len(val_docs_512)}, "
            f"l2048={len(long_docs_2048)}, l4096={len(long_docs_4096)}"
        )

    payload = {
        "version": _CACHE_SCHEMA_VERSION,
        "vocab_size": S6_VOCAB_SIZE,
        "train_docs": train_docs,
        "val_docs_512": val_docs_512,
        "long_docs_2048": long_docs_2048,
        "long_docs_4096": long_docs_4096,
        "lambada_docs": lambada_docs,
        "doc_group_ranges": dict(DOC_GROUP_RANGES),
    }
    S6_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = S6_CORPUS_CACHE_PATH.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(S6_CORPUS_CACHE_PATH)

    return S6Corpus(
        tokenizer=tok,
        train_docs=train_docs,
        val_docs_512=val_docs_512,
        long_docs_2048=long_docs_2048,
        long_docs_4096=long_docs_4096,
        lambada_docs=lambada_docs,
        doc_group_ranges=dict(DOC_GROUP_RANGES),
    )


_PUNCT_TABLE_CACHE: Dict[int, torch.Tensor] = {}


def _get_punct_table(tok: Tokenizer) -> torch.Tensor:
    key = id(tok)
    if key in _PUNCT_TABLE_CACHE:
        return _PUNCT_TABLE_CACHE[key]
    flags = torch.zeros(S6_VOCAB_SIZE, dtype=torch.bool)
    for tid in range(S6_VOCAB_SIZE):
        if tid in (S6_PAD_ID, S6_BOS_ID, S6_EOS_ID, S6_UNK_ID):
            continue
        text = tok.decode([tid])
        if text.endswith((".", "!", "?", "\n")):
            flags[tid] = True
    _PUNCT_TABLE_CACHE[key] = flags
    return flags


def compute_punct_bounds(inputs: torch.Tensor, tok: Tokenizer) -> torch.Tensor:
    """Boolean [B, L] marking positions immediately AFTER '.', '!', '?', or '\\n' tokens."""
    table = _get_punct_table(tok)
    bounds = torch.zeros_like(inputs, dtype=torch.bool)
    if inputs.shape[1] > 1:
        bounds[:, 1:] = table[inputs[:, :-1]]
    return bounds


def _pool_for_name(pool: str) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    if pool == "train":
        return TRAIN_NAMES, TRAIN_CITIES, TRAIN_JOBS
    if pool == "eval":
        return EVAL_NAMES, EVAL_CITIES, EVAL_JOBS
    raise ValueError(f"Unknown entity pool {pool!r}; expected 'train' or 'eval'")


def _slice_doc_tokens(doc: List[int], need_len: int, rng: np.random.Generator, *, deterministic: bool = False) -> List[int]:
    if len(doc) < need_len:
        raise ValueError(f"Document length {len(doc)} < needed {need_len}")
    if deterministic or len(doc) == need_len:
        return list(doc[:need_len])
    start = int(rng.integers(0, len(doc) - need_len + 1))
    return list(doc[start : start + need_len])


def _insert_needle_stream(
    prose_tokens: List[int],
    tok: Tokenizer,
    rng: np.random.Generator,
    *,
    batch_idx: int,
    seq_len: int,
    n_facts: int,
    n_upd: int,
    pool: str,
) -> Tuple[List[int], List[LMNeedleQuery]]:
    """Weave Note/Update/Recall needles into real prose with >= 128-token gap before queries."""
    chunk_len = seq_len + 1
    names_pool, cities_pool, jobs_pool = _pool_for_name(pool)
    if n_facts > len(names_pool):
        raise ValueError(f"n_facts={n_facts} exceeds pool size {len(names_pool)}")
    if n_upd > n_facts:
        raise ValueError(f"n_upd={n_upd} exceeds n_facts={n_facts}")

    enc = lambda s: tok.encode(s).ids
    dot_ids = enc(".")

    chosen_names = [names_pool[int(i)] for i in rng.choice(len(names_pool), size=n_facts, replace=False)]
    upd_indices = set(int(i) for i in rng.choice(n_facts, size=n_upd, replace=False))

    fact_records: List[Dict[str, Any]] = []
    for i, nm in enumerate(chosen_names):
        is_city = bool(rng.integers(0, 2) == 0)
        attr_pool = cities_pool if is_city else jobs_pool
        verb = "lives in" if is_city else "works as a"
        old_idx = int(rng.integers(0, len(attr_pool)))
        old_val = attr_pool[old_idx]

        note_ids = enc(f" Note: {nm} {verb} {old_val}.")
        upd_ids: List[int] | None = None
        cur_val = old_val
        stale_val: str | None = None
        if i in upd_indices:
            new_idx = int(rng.integers(0, len(attr_pool) - 1))
            if new_idx >= old_idx:
                new_idx += 1
            cur_val = attr_pool[new_idx]
            stale_val = old_val
            upd_ids = enc(f" Update: {nm} {verb} {cur_val}.")

        rec_prefix = enc(f" Recall: {nm} {verb}")
        ans_ids = tuple(enc(f" {cur_val}"))
        stale_ids = tuple(enc(f" {stale_val}")) if stale_val is not None else None
        rec_ids = rec_prefix + list(ans_ids) + dot_ids
        fact_records.append(
            {
                "note_ids": note_ids,
                "upd_ids": upd_ids,
                "rec_prefix": rec_prefix,
                "ans_ids": ans_ids,
                "stale_ids": stale_ids,
                "rec_ids": rec_ids,
                "is_upd": stale_val is not None,
            }
        )

    # Shuffle recall order so models cannot exploit fixed fact->recall slot ordering.
    rec_order = [int(i) for i in rng.permutation(n_facts)]
    upd_order = [i for i in rng.permutation(n_facts) if fact_records[int(i)]["is_upd"]]
    note_order = [int(i) for i in rng.permutation(n_facts)]

    notes_len = sum(len(fact_records[i]["note_ids"]) for i in note_order)
    upds_len = sum(len(fact_records[i]["upd_ids"]) for i in upd_order)
    recs_len = sum(len(fact_records[i]["rec_ids"]) for i in rec_order)

    # Reserve exact room for tail recalls + >= 128-token prose dead zone before q_start.
    q_margin = int(rng.integers(2, 6)) if chunk_len - recs_len > S6_MIN_NEEDLE_GAP + notes_len + upds_len + 12 else 0
    q_start = chunk_len - recs_len - q_margin
    write_limit = q_start - S6_MIN_NEEDLE_GAP
    spare_writes = write_limit - (notes_len + upds_len)
    if spare_writes < 0:
        raise RuntimeError(
            f"seq_len={seq_len} too short for n_facts={n_facts}, n_upd={n_upd} "
            f"(notes={notes_len}, upds={upds_len}, recs={recs_len}, gap={S6_MIN_NEEDLE_GAP})"
        )

    # Partition prose across early notes (first half of spare budget) and mid updates (second half).
    early_spare = spare_writes // 2
    mid_spare = spare_writes - early_spare

    early_gaps = _distribute_gaps(early_spare, n_facts + 1, rng)
    mid_gaps = _distribute_gaps(mid_spare, max(len(upd_order), 1), rng)
    gap_prose = list(prose_tokens)
    p_cur = 0

    def take_prose(n: int) -> List[int]:
        nonlocal p_cur
        if n <= 0:
            return []
        if p_cur + n > len(gap_prose):
            p_cur = 0
        out = gap_prose[p_cur : p_cur + n]
        p_cur += n
        return out

    stream: List[int] = []
    # Early facts
    for idx_pos, fi in enumerate(note_order):
        stream.extend(take_prose(early_gaps[idx_pos]))
        stream.extend(fact_records[fi]["note_ids"])
    stream.extend(take_prose(early_gaps[n_facts]))

    # Track the latest write-end index for each fact to verify gap >= 128 precisely.
    last_write_end: Dict[int, int] = {}
    cursor_scan = 0
    for idx_pos, fi in enumerate(note_order):
        cursor_scan += early_gaps[idx_pos] + len(fact_records[fi]["note_ids"])
        last_write_end[fi] = cursor_scan

    # Mid updates
    for idx_pos, fi in enumerate(upd_order):
        gap_n = mid_gaps[idx_pos]
        stream.extend(take_prose(gap_n))
        stream.extend(fact_records[fi]["upd_ids"])
        last_write_end[fi] = len(stream)
    if not upd_order:
        stream.extend(take_prose(mid_gaps[0]))

    assert len(stream) <= write_limit, f"write end {len(stream)} > write_limit {write_limit}"

    # Dead zone: pure FineWeb prose separating EVERY fact/update from ALL recall queries.
    dead_len = q_start - len(stream)
    assert dead_len >= S6_MIN_NEEDLE_GAP
    stream.extend(take_prose(dead_len))

    # Tail recall queries
    queries: List[LMNeedleQuery] = []
    for fi in rec_order:
        rec = fact_records[fi]
        r_start = len(stream)
        stream.extend(rec["rec_ids"])
        pos0 = r_start + len(rec["rec_prefix"]) - 1
        min_gap = r_start - last_write_end[fi]
        assert min_gap >= S6_MIN_NEEDLE_GAP, f"min_gap={min_gap} < {S6_MIN_NEEDLE_GAP}"
        queries.append(
            LMNeedleQuery(
                batch_idx=batch_idx,
                pos0=pos0,
                ans_ids=rec["ans_ids"],
                stale_ids=rec["stale_ids"],
                is_upd=rec["is_upd"],
                min_gap=min_gap,
            )
        )

    if len(stream) < chunk_len:
        stream.extend(take_prose(chunk_len - len(stream)))
    assert len(stream) == chunk_len
    return stream, queries


def _distribute_gaps(total: int, n_slots: int, rng: np.random.Generator) -> List[int]:
    if n_slots <= 0:
        return []
    if total <= 0:
        return [0] * n_slots
    cuts = np.sort(rng.integers(0, total + 1, size=n_slots - 1))
    out: List[int] = []
    prev = 0
    for c in cuts:
        out.append(int(c) - prev)
        prev = int(c)
    out.append(total - prev)
    return out


def _build_batch_from_docs(
    corpus: S6Corpus,
    docs: Sequence[List[int]],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    *,
    needle_frac: float,
    n_facts: int,
    n_upd: int,
    pool: str,
    deterministic_order: bool,
) -> S6Batch:
    chunk_len = seq_len + 1
    rows = np.empty((batch_size, chunk_len), dtype=np.int64)
    queries: List[LMNeedleQuery] = []

    for b in range(batch_size):
        doc_idx = (b % len(docs)) if deterministic_order else int(rng.integers(0, len(docs)))
        prose = _slice_doc_tokens(docs[doc_idx], chunk_len, rng, deterministic=deterministic_order)
        use_needles = (needle_frac >= 1.0) or (needle_frac > 0.0 and float(rng.random()) < needle_frac)
        if use_needles:
            seq, qs = _insert_needle_stream(
                prose,
                corpus.tokenizer,
                rng,
                batch_idx=b,
                seq_len=seq_len,
                n_facts=n_facts,
                n_upd=n_upd,
                pool=pool,
            )
            rows[b] = seq
            queries.extend(qs)
        else:
            rows[b] = prose

    arr = torch.from_numpy(rows)
    inputs = arr[:, :-1].contiguous()
    targets = arr[:, 1:].contiguous()
    punct_bounds = compute_punct_bounds(inputs, corpus.tokenizer)
    return S6Batch(inputs=inputs, targets=targets, queries=tuple(queries), punct_bounds=punct_bounds)


def sample_s6_train_batch(
    corpus: S6Corpus,
    batch_size: int,
    seq_len: int = 512,
    rng: np.random.Generator | None = None,
    *,
    needle_frac: float = 0.50,
    n_facts: int = 6,
    n_upd: int = 2,
    pool: str = "train",
) -> S6Batch:
    """Sample a training batch from FineWeb-Edu train_docs (rg 0..24) with optional needles."""
    if rng is None:
        rng = np.random.default_rng(1001)
    return _build_batch_from_docs(
        corpus,
        corpus.train_docs,
        batch_size,
        seq_len,
        rng,
        needle_frac=needle_frac,
        n_facts=n_facts,
        n_upd=n_upd,
        pool=pool,
        deterministic_order=False,
    )


_EVAL_SPLIT_CACHE: Dict[int, Dict[str, S6Batch]] = {}


def get_s6_eval_splits(corpus: S6Corpus, *, use_cache: bool = True) -> Dict[str, S6Batch]:
    """Return the 8 deterministic fixed Stage-6 evaluation splits."""
    key = id(corpus)
    if use_cache and key in _EVAL_SPLIT_CACHE:
        return _EVAL_SPLIT_CACHE[key]

    splits: Dict[str, S6Batch] = {}
    splits["val_fineweb_512"] = _build_batch_from_docs(
        corpus, corpus.val_docs_512, 64, 512, np.random.default_rng(20001),
        needle_frac=0.0, n_facts=0, n_upd=0, pool="eval", deterministic_order=True,
    )
    splits["ood_fineweb_2048"] = _build_batch_from_docs(
        corpus, corpus.long_docs_2048, 24, 2048, np.random.default_rng(20002),
        needle_frac=0.0, n_facts=0, n_upd=0, pool="eval", deterministic_order=True,
    )
    splits["ood_fineweb_4096"] = _build_batch_from_docs(
        corpus, corpus.long_docs_4096, 12, 4096, np.random.default_rng(20003),
        needle_frac=0.0, n_facts=0, n_upd=0, pool="eval", deterministic_order=True,
    )
    splits["ood_lambada_512"] = _build_batch_from_docs(
        corpus, corpus.lambada_docs, 32, 512, np.random.default_rng(20004),
        needle_frac=0.0, n_facts=0, n_upd=0, pool="eval", deterministic_order=True,
    )
    splits["needle_id_512"] = _build_batch_from_docs(
        corpus, corpus.val_docs_512, 48, 512, np.random.default_rng(20005),
        needle_frac=1.0, n_facts=6, n_upd=2, pool="train", deterministic_order=True,
    )
    splits["needle_unseen_512"] = _build_batch_from_docs(
        corpus, corpus.val_docs_512, 48, 512, np.random.default_rng(20006),
        needle_frac=1.0, n_facts=6, n_upd=2, pool="eval", deterministic_order=True,
    )
    splits["needle_unseen_1536"] = _build_batch_from_docs(
        corpus, corpus.long_docs_2048, 24, 1536, np.random.default_rng(20007),
        needle_frac=1.0, n_facts=8, n_upd=2, pool="eval", deterministic_order=True,
    )
    splits["needle_unseen_2560"] = _build_batch_from_docs(
        corpus, corpus.long_docs_4096, 16, 2560, np.random.default_rng(20008),
        needle_frac=1.0, n_facts=12, n_upd=3, pool="eval", deterministic_order=True,
    )
    if use_cache:
        _EVAL_SPLIT_CACHE[key] = splits
    return splits


@torch.no_grad()
def evaluate_s6_split(
    model: torch.nn.Module,
    batch: S6Batch,
    device: torch.device,
    *,
    batch_size: int = 16,
    sleep_steps: int = 2,
    late_offset: int = 0,
    collect_hnet: bool = False,
) -> Dict[str, Any]:
    """Evaluate LM perplexity, needle recall/update metrics, and optional H-Net telemetry."""
    model.eval()
    n_total, seq_len = batch.inputs.shape
    nll_sum = 0.0
    tok_count = 0
    late_nll_sum = 0.0
    late_tok_count = 0

    ret_em = 0
    ret_tot = 0
    ret_nll_sum = 0.0
    ret_nll_tok = 0
    ret_top5 = 0

    upd_em = 0
    upd_tot = 0
    upd_nll_sum = 0.0
    upd_nll_tok = 0
    upd_top5 = 0
    stale_em = 0
    upd_beats_stale = 0
    upd_beats_tot = 0

    pb_sum = 0.0
    pb_cnt = 0
    pin_sum = 0.0
    pin_cnt = 0

    # Group queries by batch index for fast chunk slicing.
    q_by_b: Dict[int, List[LMNeedleQuery]] = {}
    for q in batch.queries:
        q_by_b.setdefault(q.batch_idx, []).append(q)

    use_amp = device.type == "cuda"
    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        inp = batch.inputs[start:end].to(device, non_blocking=True)
        tgt = batch.targets[start:end].to(device, non_blocking=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_probs, _, _, info = model.forward_lm(inp, sleep_steps=sleep_steps)
        else:
            log_probs, _, _, info = model.forward_lm(inp, sleep_steps=sleep_steps)

        lp = log_probs.float()
        if not torch.isfinite(lp).all():
            raise RuntimeError(f"Non-finite log_probs during S6 eval for {getattr(model, 'name', model)}")

        valid = tgt != S6_PAD_ID
        nll_tok = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        nll_sum += float(nll_tok[valid].sum().item())
        tok_count += int(valid.sum().item())

        if 0 < late_offset < seq_len:
            l_valid = valid[:, late_offset:]
            late_nll_sum += float(nll_tok[:, late_offset:][l_valid].sum().item())
            late_tok_count += int(l_valid.sum().item())

        if collect_hnet and getattr(model, "supports_hnet_probe", False) and info.get("hnet_probs") is not None:
            hp = info["hnet_probs"].float()[:, 1:]
            pb = batch.punct_bounds[start:end].to(device)[:, 1:]
            nb = ~pb
            if pb.any():
                pb_sum += float(hp[pb].sum().item())
                pb_cnt += int(pb.sum().item())
            if nb.any():
                pin_sum += float(hp[nb].sum().item())
                pin_cnt += int(nb.sum().item())

        for b_global in range(start, end):
            qs = q_by_b.get(b_global)
            if not qs:
                continue
            b_local = b_global - start
            lp_row = lp[b_local]
            preds_row = lp_row.argmax(dim=-1)
            for q in qs:
                ans = q.ans_ids
                ans_len = len(ans)
                em = all(int(preds_row[q.pos0 + j].item()) == ans[j] for j in range(ans_len))
                q_nll = sum(-float(lp_row[q.pos0 + j, ans[j]].item()) for j in range(ans_len))
                top5_ids = torch.topk(lp_row[q.pos0], k=5).indices.tolist()
                in_top5 = int(ans[0] in top5_ids)
                if q.is_upd:
                    upd_tot += 1
                    upd_em += int(em)
                    upd_nll_sum += q_nll
                    upd_nll_tok += ans_len
                    upd_top5 += in_top5
                    if q.stale_ids is not None:
                        st = q.stale_ids
                        if q.pos0 + len(st) <= seq_len:
                            st_em = all(int(preds_row[q.pos0 + j].item()) == st[j] for j in range(len(st)))
                            stale_em += int(st_em)
                        # First diverging subword index j*
                        j_star = None
                        for j in range(min(len(ans), len(st))):
                            if ans[j] != st[j]:
                                j_star = j
                                break
                        if j_star is not None and q.pos0 + j_star < seq_len:
                            upd_beats_tot += 1
                            if float(lp_row[q.pos0 + j_star, ans[j_star]].item()) > float(
                                lp_row[q.pos0 + j_star, st[j_star]].item()
                            ):
                                upd_beats_stale += 1
                else:
                    ret_tot += 1
                    ret_em += int(em)
                    ret_nll_sum += q_nll
                    ret_nll_tok += ans_len
                    ret_top5 += in_top5

    nll = nll_sum / max(tok_count, 1)
    out: Dict[str, Any] = {
        "nll": nll,
        "ppl": math.exp(min(nll, 20.0)),
        "late_ppl": math.exp(min(late_nll_sum / max(late_tok_count, 1), 20.0)) if late_tok_count > 0 else None,
        "tokens": tok_count,
    }
    if ret_tot > 0 or upd_tot > 0:
        out.update(
            {
                "Ret_EM": (ret_em / ret_tot) if ret_tot > 0 else None,
                "Upd_EM": (upd_em / upd_tot) if upd_tot > 0 else None,
                "stale_EM": (stale_em / upd_tot) if upd_tot > 0 else None,
                "Ret_NLL": (ret_nll_sum / max(ret_nll_tok, 1)) if ret_nll_tok > 0 else None,
                "Upd_NLL": (upd_nll_sum / max(upd_nll_tok, 1)) if upd_nll_tok > 0 else None,
                "Ret_Top5": (ret_top5 / ret_tot) if ret_tot > 0 else None,
                "Upd_Top5": (upd_top5 / upd_tot) if upd_tot > 0 else None,
                "Upd_Beats_Stale": (upd_beats_stale / upd_beats_tot) if upd_beats_tot > 0 else None,
                "n_ret": ret_tot,
                "n_upd": upd_tot,
            }
        )
    if collect_hnet and (pb_cnt > 0 or pin_cnt > 0):
        p_b = pb_sum / max(pb_cnt, 1)
        p_in = pin_sum / max(pin_cnt, 1)
        out["hnet_p_bound"] = p_b
        out["hnet_p_in"] = p_in
        out["hnet_sep_ratio"] = p_b / max(p_in, 1e-8)
    return out


def verify_s6_integrity(corpus: S6Corpus, splits: Dict[str, S6Batch]) -> None:
    """Assert disjoint doc groups, disjoint entity pools, vocab integrity, and needle gap >= 128."""
    _assert_disjoint_pools()
    tok = corpus.tokenizer
    assert tok.get_vocab_size() == S6_VOCAB_SIZE
    assert tok.token_to_id("<pad>") == S6_PAD_ID
    assert tok.token_to_id("<bos>") == S6_BOS_ID
    assert tok.token_to_id("<eos>") == S6_EOS_ID
    assert tok.token_to_id("<unk>") == S6_UNK_ID

    # Assert strictly disjoint FineWeb row-group ranges across train/val/long pools.
    fw_ranges = [
        corpus.doc_group_ranges["train"],
        corpus.doc_group_ranges["val_fineweb_512"],
        corpus.doc_group_ranges["long_docs_2048"],
        corpus.doc_group_ranges["long_docs_4096"],
    ]
    for i in range(len(fw_ranges)):
        for j in range(i + 1, len(fw_ranges)):
            a0, a1 = fw_ranges[i]
            b0, b1 = fw_ranges[j]
            assert a1 < b0 or b1 < a0, f"Overlapping FineWeb row groups: {fw_ranges[i]} vs {fw_ranges[j]}"

    for name in S6_EVAL_SPLITS:
        assert name in splits, f"Missing split {name}"
        sp = splits[name]
        assert sp.inputs.shape == sp.targets.shape == sp.punct_bounds.shape
        assert sp.inputs.dtype == torch.int64 and sp.targets.dtype == torch.int64
        assert int(sp.inputs.min().item()) >= 0 and int(sp.inputs.max().item()) < S6_VOCAB_SIZE
        assert int(sp.targets.min().item()) >= 0 and int(sp.targets.max().item()) < S6_VOCAB_SIZE
        assert not bool(sp.punct_bounds[:, 0].any().item()), f"{name} punct_bounds[:, 0] must be False"
        if name.startswith("needle_"):
            assert len(sp.queries) > 0, f"{name} has zero queries"
            seq_len = sp.targets.shape[1]
            for q in sp.queries:
                assert q.min_gap >= S6_MIN_NEEDLE_GAP, f"{name} gap {q.min_gap} < {S6_MIN_NEEDLE_GAP}"
                assert 0 <= q.pos0 and q.pos0 + len(q.ans_ids) <= seq_len
                actual = tuple(int(x) for x in sp.targets[q.batch_idx, q.pos0 : q.pos0 + len(q.ans_ids)].tolist())
                assert actual == q.ans_ids, f"{name} target mismatch: {actual} != {q.ans_ids}"
                if q.is_upd:
                    assert q.stale_ids is not None and q.stale_ids != q.ans_ids
        else:
            assert len(sp.queries) == 0, f"Pure prose split {name} should have no queries"


__all__ = [
    "S6_PAD_ID",
    "S6_BOS_ID",
    "S6_EOS_ID",
    "S6_UNK_ID",
    "S6_VOCAB_SIZE",
    "S6_DATA_DIR",
    "S6_TOKENIZER_PATH",
    "S6_CORPUS_CACHE_PATH",
    "S6_MIN_NEEDLE_GAP",
    "S6_EVAL_SPLITS",
    "DOC_GROUP_RANGES",
    "TRAIN_NAMES",
    "EVAL_NAMES",
    "TRAIN_CITIES",
    "EVAL_CITIES",
    "TRAIN_JOBS",
    "EVAL_JOBS",
    "S6Corpus",
    "LMNeedleQuery",
    "S6Batch",
    "load_or_build_s6_tokenizer",
    "load_s6_corpus",
    "compute_punct_bounds",
    "sample_s6_train_batch",
    "get_s6_eval_splits",
    "evaluate_s6_split",
    "verify_s6_integrity",
]
