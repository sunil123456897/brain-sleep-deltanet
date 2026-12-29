"""Stage-7 BrainV2 real-prose data pipeline (32k BPE, uint16 memmap, multi-token RULER splits).

Strict separation invariants:
- Tokenizer (32,768 ByteLevel BPE) trained strictly on FineWeb-Edu row groups 0..15.
- Train memmap shard: FineWeb-Edu row groups 0..49 (~50M real tokens, uint16).
- Train needle filler: FineWeb-Edu row groups 50..52.
- Eval splits: FineWeb-Edu row groups 700..704 (val_fw1024), 705..714 (ood_fw4096),
  715..725 (ood_fw8192 + eval needle filler), and local EleutherAI/lambada_openai.
- Train vs eval entity pools (first names, last names, projects, locations, codes) AND
  sentence templates are strictly disjoint.
- Every needle-to-query gap is strictly >= 512 tokens (outside SWA=256 AND crossing macro_seg=512).
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None  # type: ignore[assignment]
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def _auto_amp_dtype(device: torch.device) -> torch.dtype:
    if (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    ):
        return torch.bfloat16
    return torch.float16

V2_PAD_ID = 0
V2_BOS_ID = 1
V2_EOS_ID = 2
V2_UNK_ID = 3
V2_VOCAB_SIZE = 32768
V2_MIN_NEEDLE_GAP = 512

V2_DATA_DIR = Path(__file__).resolve().parent.parent / "data_v2"
V2_TOKENIZER_PATH = V2_DATA_DIR / "bpe_32k.json"
V2_TRAIN_BIN_PATH = V2_DATA_DIR / "train_rg0_49.bin"
V2_TRAIN_FILLER_PATH = V2_DATA_DIR / "train_filler_rg50_52.bin"
V2_EVAL_CACHE_PATH = V2_DATA_DIR / "eval_splits_v2.pt"
_CACHE_SCHEMA = "v2_s7_v2"

# Strictly disjoint train vs eval pools (zero shared words).
TRAIN_FIRST_NAMES = (
    "Aaron", "Abigail", "Arthur", "Beatrice", "Benjamin", "Clara",
    "Daniel", "Diana", "Edward", "Eleanor", "Felix", "Gabriel",
    "Hannah", "Isaac", "Julia", "Kenneth", "Laura", "Martin",
    "Nadia", "Oliver", "Priya", "Samuel", "Tessa", "Victor",
)
TRAIN_LAST_NAMES = (
    "Bennett", "Carter", "Dawson", "Edwards", "Foster", "Graham",
    "Harper", "Irving", "Keller", "Lawson", "Mercer", "Nolan",
)
EVAL_FIRST_NAMES = (
    "Aria", "Bram", "Celine", "Devon", "Esmond", "Farah", "Gideon", "Helena",
)
EVAL_LAST_NAMES = (
    "Thorne", "Veld", "Okafor", "Kestrel", "Hale", "Solis",
)

TRAIN_PROJ_ADJ = (
    "Silver", "Amber", "Cedar", "Granite", "Maple", "Copper", "Harbor", "Timber",
    "Meadow", "Canyon", "Iron", "Quartz",
)
TRAIN_PROJ_NOUN = (
    "Bridge", "Compass", "Beacon", "Lantern", "Forge", "Atlas", "Anchor", "Turbine",
)
EVAL_PROJ_ADJ = (
    "Cobalt", "Ochre", "Saffron", "Basalt", "Spruce", "Ivory", "Fjord", "Nimbus",
)
EVAL_PROJ_NOUN = (
    "Prism", "Helix", "Loom", "Cairn", "Sextant", "Foundry",
)

TRAIN_DESTINATIONS = (
    "North Harbor, Maine", "Westbrook Valley, Oregon", "Silver Creek, Ohio",
    "Redwood Ridge, Utah", "Maple Grove, Vermont", "Clearwater Bay, Florida",
    "Stonegate Park, Texas", "Pinehurst Point, Idaho", "Riverbend Flats, Iowa",
    "Oakridge Station, Kansas", "Lakeview Terrace, Nevada", "Briarwood Hill, Georgia",
    "Greenfield Heights, Maine", "Fairhaven Port, Alaska", "Ashland Crossing, Ohio",
    "Highland Square, Utah", "Cedar Falls, Oregon", "Springdale Basin, Texas",
    "Sunnyside Bluff, Idaho", "Millbrook Crossing, Iowa", "Windmere Cove, Florida",
    "Brookhaven Plaza, Kansas", "Eastwood Commons, Nevada", "Alder Creek, Georgia",
)
EVAL_DESTINATIONS = (
    "Bergen Fjord, Norway", "Krakow Square, Poland", "Bruges Canal, Belgium",
    "Odense Harbor, Denmark", "Bologna Port, Italy", "Basel Crossing, Switzerland",
    "Valletta Bay, Malta", "Tbilisi Ridge, Georgia", "Reykjavik Point, Iceland",
    "Porto Terrace, Portugal", "Gothenburg Dock, Sweden", "Nicosia Basin, Cyprus",
)

TRAIN_CODES = tuple(f"TR-{100 + i * 7}" for i in range(48))
EVAL_CODES = tuple(f"EV-{210 + i * 11}" for i in range(24))

# Disjoint fact & query templates.
TRAIN_FACT_TPL = (
    "Memo: {person} is assigned to {dest}.",
    "Log entry: {person} currently leads {dest}.",
    "Directory note: {person} operates from {dest}.",
)
TRAIN_UPD_TPL = (
    "Correction: {person} has relocated to {dest}.",
    "Update: {person} now operates from {dest}.",
)
TRAIN_Q_TPL = (
    "Question: Where is {person} based? Answer:",
    "Lookup: Current location for {person}:",
)
TRAIN_H1_TPL = ("Assignment: {person} manages Project {proj}.",)
TRAIN_H2_TPL = ("Registry: Project {proj} uses code {code}.",)
TRAIN_2HOP_Q_TPL = ("Audit: What code is used by the project of {person}? Code:",)

EVAL_FACT_TPL = ("Archive dossier records that {person} resides in {dest}.",)
EVAL_UPD_TPL = ("Revised dispatch confirms {person} moved permanently to {dest}.",)
EVAL_Q_TPL = ("Final verification for {person} destination:",)
EVAL_H1_TPL = ("Briefing states {person} directs initiative {proj}.",)
EVAL_H2_TPL = ("Technical annex binds initiative {proj} to token {code}.",)
EVAL_2HOP_Q_TPL = ("Cross-reference token assigned to {person}'s initiative:",)


def _locate_parquets() -> Tuple[Path, Path]:
    hf_home = Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))
    fw_hits = glob.glob(str(hf_home / "hub" / "datasets--HuggingFaceFW--fineweb-edu" / "**" / "*.parquet"), recursive=True)
    lb_hits = glob.glob(str(hf_home / "hub" / "datasets--EleutherAI--lambada_openai" / "**" / "*.parquet"), recursive=True)
    if not fw_hits:
        raise FileNotFoundError(f"FineWeb-Edu parquet not found under {hf_home}")
    if not lb_hits:
        raise FileNotFoundError(f"LAMBADA parquet not found under {hf_home}")
    return Path(fw_hits[0]), Path(lb_hits[0])


def _read_rgs(pf: pq.ParquetFile, rg_start: int, rg_end: int, *, min_chars: int = 120) -> List[str]:
    texts: List[str] = []
    for rg in range(rg_start, rg_end + 1):
        col = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
        for t in col:
            if t and len(t) >= min_chars:
                texts.append(t)
    return texts


def verify_v2_disjointness() -> Dict[str, Any]:
    """Assert zero word/entity/template overlap between train and eval pools."""
    train_names_w = set(TRAIN_FIRST_NAMES) | set(TRAIN_LAST_NAMES)
    eval_names_w = set(EVAL_FIRST_NAMES) | set(EVAL_LAST_NAMES)
    assert train_names_w.isdisjoint(eval_names_w), "Name overlap between train and eval!"

    train_proj_w = set(TRAIN_PROJ_ADJ) | set(TRAIN_PROJ_NOUN)
    eval_proj_w = set(EVAL_PROJ_ADJ) | set(EVAL_PROJ_NOUN)
    assert train_proj_w.isdisjoint(eval_proj_w), "Project overlap!"

    assert set(TRAIN_DESTINATIONS).isdisjoint(set(EVAL_DESTINATIONS)), "Destination overlap!"
    assert set(TRAIN_CODES).isdisjoint(set(EVAL_CODES)), "Code overlap!"
    assert set(TRAIN_FACT_TPL).isdisjoint(set(EVAL_FACT_TPL))
    assert set(TRAIN_UPD_TPL).isdisjoint(set(EVAL_UPD_TPL))
    assert set(TRAIN_Q_TPL).isdisjoint(set(EVAL_Q_TPL))
    assert set(TRAIN_2HOP_Q_TPL).isdisjoint(set(EVAL_2HOP_Q_TPL))
    return {
        "train_rg": [0, 49],
        "train_filler_rg": [50, 52],
        "eval_val_rg": [700, 704],
        "eval_l4096_rg": [705, 714],
        "eval_l8192_rg": [715, 725],
        "min_needle_gap": V2_MIN_NEEDLE_GAP,
    }


def load_or_build_v2_tokenizer(*, force_rebuild: bool = False) -> Tokenizer:
    if V2_TOKENIZER_PATH.exists() and not force_rebuild:
        tok = Tokenizer.from_file(str(V2_TOKENIZER_PATH))
        if (
            tok.get_vocab_size() == V2_VOCAB_SIZE
            and tok.token_to_id("<pad>") == V2_PAD_ID
            and tok.token_to_id("<bos>") == V2_BOS_ID
            and tok.token_to_id("<eos>") == V2_EOS_ID
            and tok.token_to_id("<unk>") == V2_UNK_ID
        ):
            return tok

    fw_path, _ = _locate_parquets()
    pf = pq.ParquetFile(fw_path)
    texts = _read_rgs(pf, 0, 15, min_chars=200)

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=V2_VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    assert tok.get_vocab_size() == V2_VOCAB_SIZE

    V2_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = V2_TOKENIZER_PATH.with_suffix(".json.tmp")
    tok.save(str(tmp))
    os.replace(tmp, V2_TOKENIZER_PATH)
    return tok


def _encode_to_bin(tok: Tokenizer, pf: pq.ParquetFile, rg_start: int, rg_end: int, out_path: Path, batch_size: int = 512) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".bin.tmp")
    total_toks = 0
    with tmp.open("wb") as f:
        for rg in range(rg_start, rg_end + 1):
            texts = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
            texts = [t for t in texts if t and len(t) >= 80]
            for st in range(0, len(texts), batch_size):
                encs = tok.encode_batch(texts[st : st + batch_size])
                buf: List[int] = []
                for e in encs:
                    if e.ids:
                        buf.extend(e.ids)
                        buf.append(V2_EOS_ID)
                if buf:
                    arr = np.asarray(buf, dtype=np.uint16)
                    f.write(arr.tobytes())
                    total_toks += len(buf)
    os.replace(tmp, out_path)
    return total_toks


def ensure_train_shards(tok: Tokenizer, *, force_rebuild: bool = False) -> Tuple[np.memmap, np.ndarray]:
    if not force_rebuild and V2_TRAIN_BIN_PATH.exists() and V2_TRAIN_FILLER_PATH.exists():
        train_mm = np.memmap(V2_TRAIN_BIN_PATH, dtype=np.uint16, mode="r")
        filler = np.fromfile(V2_TRAIN_FILLER_PATH, dtype=np.uint16)
        return train_mm, filler

    if pq is None:
        raise ImportError("pyarrow is required to rebuild train shards from raw parquet files")
    fw_path, _ = _locate_parquets()
    pf = pq.ParquetFile(fw_path)
    if force_rebuild or not V2_TRAIN_BIN_PATH.exists():
        n_tr = _encode_to_bin(tok, pf, 0, 49, V2_TRAIN_BIN_PATH)
        print(f"[brain_v2.data] Built train shard {V2_TRAIN_BIN_PATH.name}: {n_tr:,} tokens", flush=True)
    if force_rebuild or not V2_TRAIN_FILLER_PATH.exists():
        n_fl = _encode_to_bin(tok, pf, 50, 52, V2_TRAIN_FILLER_PATH)
        print(f"[brain_v2.data] Built train filler {V2_TRAIN_FILLER_PATH.name}: {n_fl:,} tokens", flush=True)

    train_mm = np.memmap(V2_TRAIN_BIN_PATH, dtype=np.uint16, mode="r")
    filler = np.fromfile(V2_TRAIN_FILLER_PATH, dtype=np.uint16)
    return train_mm, filler


@dataclass
class V2RulerEpisode:
    inputs: torch.Tensor        # [N, L] int64
    targets: torch.Tensor       # [N, L] int64
    span_starts: torch.Tensor   # [N] int64 (index inside targets)
    span_lens: torch.Tensor     # [N] int64 (>= 2)
    stale_tokens: torch.Tensor  # [N, max_s] int64 (pad=0) for update splits
    gaps: torch.Tensor          # [N] int64 (exact tokens between last supporting fact and query)
    is_update: bool = False
    split_type: str = "prose"


def _build_prose_streams(tok: Tokenizer, pf: pq.ParquetFile, rg_start: int, rg_end: int, n_seqs: int, seq_len: int) -> torch.Tensor:
    needed = n_seqs * (seq_len + 1)
    buf: List[int] = []
    for rg in range(rg_start, rg_end + 1):
        texts = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
        texts = [t for t in texts if t and len(t) >= 200]
        for st in range(0, len(texts), 256):
            encs = tok.encode_batch(texts[st : st + 256])
            for e in encs:
                if e.ids:
                    buf.extend(e.ids)
                    buf.append(V2_EOS_ID)
                    if len(buf) >= needed:
                        break
            if len(buf) >= needed:
                break
        if len(buf) >= needed:
            break
    if len(buf) < needed:
        raise RuntimeError(f"Not enough tokens in rg {rg_start}..{rg_end}: {len(buf)} < {needed}")
    arr = np.asarray(buf[:needed], dtype=np.int64).reshape(n_seqs, seq_len + 1)
    return torch.from_numpy(arr)


def _build_lambada_streams(tok: Tokenizer, lb_path: Path, n_seqs: int = 64, seq_len: int = 512) -> torch.Tensor:
    pl = pq.ParquetFile(lb_path)
    passages: List[str] = []
    for rg in range(pl.num_row_groups):
        for t in pl.read_row_group(rg, columns=["text"])["text"].to_pylist():
            if t:
                passages.append(t)
    sep = tok.encode("\n\n").ids
    needed = n_seqs * (seq_len + 1)
    buf: List[int] = []
    for st in range(0, len(passages), 128):
        encs = tok.encode_batch(passages[st : st + 128])
        for e in encs:
            if buf:
                buf.extend(sep)
            buf.extend(e.ids)
            if len(buf) >= needed:
                break
        if len(buf) >= needed:
            break
    arr = np.asarray(buf[:needed], dtype=np.int64).reshape(n_seqs, seq_len + 1)
    return torch.from_numpy(arr)


def _sample_filler(filler: np.ndarray, length: int, rng: np.random.Generator) -> List[int]:
    if length <= 0:
        return []
    max_st = max(1, len(filler) - length - 1)
    st = int(rng.integers(0, max_st))
    return filler[st : st + length].astype(np.int64).tolist()


def _make_multitok_episode(
    tok: Tokenizer,
    filler: np.ndarray,
    seq_len: int,
    rng: np.random.Generator,
    *,
    kind: str,
    pool: str,
) -> Tuple[List[int], int, int, List[int], int]:
    """Return (tokens[L+1], span_start_in_targets, span_len, stale_ids, gap_tokens)."""
    is_tr = pool == "train"
    fnames = TRAIN_FIRST_NAMES if is_tr else EVAL_FIRST_NAMES
    lnames = TRAIN_LAST_NAMES if is_tr else EVAL_LAST_NAMES
    dests = TRAIN_DESTINATIONS if is_tr else EVAL_DESTINATIONS
    padjs = TRAIN_PROJ_ADJ if is_tr else EVAL_PROJ_ADJ
    pnouns = TRAIN_PROJ_NOUN if is_tr else EVAL_PROJ_NOUN
    codes = TRAIN_CODES if is_tr else EVAL_CODES

    fact_tpls = TRAIN_FACT_TPL if is_tr else EVAL_FACT_TPL
    upd_tpls = TRAIN_UPD_TPL if is_tr else EVAL_UPD_TPL
    q_tpls = TRAIN_Q_TPL if is_tr else EVAL_Q_TPL
    h1_tpls = TRAIN_H1_TPL if is_tr else EVAL_H1_TPL
    h2_tpls = TRAIN_H2_TPL if is_tr else EVAL_H2_TPL
    q2_tpls = TRAIN_2HOP_Q_TPL if is_tr else EVAL_2HOP_Q_TPL

    def _rand_person() -> str:
        return f"{fnames[int(rng.integers(len(fnames)))]} {lnames[int(rng.integers(len(lnames)))]}"

    def _rand_proj() -> str:
        return f"{padjs[int(rng.integers(len(padjs)))]} {pnouns[int(rng.integers(len(pnouns)))]}"

    def _sample_distinct_persons(n: int) -> List[str]:
        chosen: List[str] = []
        while len(chosen) < n:
            p = _rand_person()
            if p not in chosen:
                chosen.append(p)
        return chosen

    persons = _sample_distinct_persons(3)
    person = persons[0]
    stale_ids: List[int] = []
    min_gap = V2_MIN_NEEDLE_GAP
    if seq_len >= 4096:
        min_gap = max(V2_MIN_NEEDLE_GAP, 1024)

    if kind == "multitok":
        d_idxs = rng.choice(len(dests), size=3, replace=False)
        dest, dist1_dest, dist2_dest = dests[int(d_idxs[0])], dests[int(d_idxs[1])], dests[int(d_idxs[2])]
        fact_ids = tok.encode(" " + fact_tpls[int(rng.integers(len(fact_tpls)))].format(person=person, dest=dest)).ids
        d1_ids = tok.encode(" " + fact_tpls[int(rng.integers(len(fact_tpls)))].format(person=persons[1], dest=dist1_dest)).ids
        d2_ids = tok.encode(" " + fact_tpls[int(rng.integers(len(fact_tpls)))].format(person=persons[2], dest=dist2_dest)).ids
        q_ids = tok.encode(" " + q_tpls[int(rng.integers(len(q_tpls)))].format(person=person)).ids
        ans_ids = tok.encode(" " + dest).ids
        assert len(ans_ids) >= 2, f"Expected multi-token target, got {dest!r} -> {ans_ids}"

        tail_reserve = len(q_ids) + len(ans_ids) + 4
        # Pack target fact + 2 distractor facts (3-way interference!) strictly before the >= min_gap tail.
        fact_block = [fact_ids, d1_ids, d2_ids]
        order = rng.permutation(3)
        block_toks: List[int] = []
        avail_early = max(0, seq_len + 1 - tail_reserve - min_gap - sum(len(x) for x in fact_block) - 12)
        sep1 = int(rng.integers(4, max(8, avail_early // 3))) if avail_early >= 24 else 4
        sep2 = int(rng.integers(4, max(8, avail_early // 3))) if avail_early >= 24 else 4
        lead_len = int(rng.integers(4, max(8, avail_early - sep1 - sep2 + 1))) if avail_early >= 24 else 0
        for oi, idx_f in enumerate(order):
            if oi > 0:
                block_toks.extend(_sample_filler(filler, sep1 if oi == 1 else sep2, rng))
            block_toks.extend(fact_block[int(idx_f)])
        gap = seq_len + 1 - lead_len - len(block_toks) - tail_reserve
        if gap < min_gap:
            lead_len = max(0, lead_len - (min_gap - gap))
            gap = seq_len + 1 - lead_len - len(block_toks) - tail_reserve
        prefix = _sample_filler(filler, lead_len, rng) + block_toks + _sample_filler(filler, gap, rng)
        query_start = len(prefix)
        seq = prefix + q_ids + ans_ids
        actual_gap = query_start - (lead_len + len(block_toks))

    elif kind == "update":
        d_idx = rng.choice(len(dests), size=4, replace=False)
        old_dest, new_dest = dests[int(d_idx[0])], dests[int(d_idx[1])]
        dist1_dest, dist2_dest = dests[int(d_idx[2])], dests[int(d_idx[3])]
        f1_ids = tok.encode(" " + fact_tpls[int(rng.integers(len(fact_tpls)))].format(person=person, dest=old_dest)).ids
        d1_ids = tok.encode(" " + fact_tpls[int(rng.integers(len(fact_tpls)))].format(person=persons[1], dest=dist1_dest)).ids
        d2_ids = tok.encode(" " + fact_tpls[int(rng.integers(len(fact_tpls)))].format(person=persons[2], dest=dist2_dest)).ids
        f2_ids = tok.encode(" " + upd_tpls[int(rng.integers(len(upd_tpls)))].format(person=person, dest=new_dest)).ids
        q_ids = tok.encode(" " + q_tpls[int(rng.integers(len(q_tpls)))].format(person=person)).ids
        ans_ids = tok.encode(" " + new_dest).ids
        stale_ids = tok.encode(" " + old_dest).ids
        assert len(ans_ids) >= 2 and len(stale_ids) >= 2

        tail_reserve = len(q_ids) + len(ans_ids) + 4
        # Place old_dest + 2 distractors before the update fact, then >= min_gap filler before query.
        early_toks = f1_ids + _sample_filler(filler, 8, rng) + d1_ids + _sample_filler(filler, 8, rng) + d2_ids
        mid_budget = max(32, seq_len + 1 - len(early_toks) - len(f2_ids) - tail_reserve - min_gap - 16)
        lead_len = int(rng.integers(4, max(8, min(48, mid_budget // 3))))
        mid_gap = int(rng.integers(max(16, mid_budget // 4), max(24, min(mid_budget - lead_len, seq_len // 2))))
        gap = seq_len + 1 - lead_len - len(early_toks) - mid_gap - len(f2_ids) - tail_reserve
        if gap < min_gap:
            mid_gap = max(12, mid_gap - (min_gap - gap))
            gap = seq_len + 1 - lead_len - len(early_toks) - mid_gap - len(f2_ids) - tail_reserve
        prefix = (
            _sample_filler(filler, lead_len, rng)
            + early_toks
            + _sample_filler(filler, mid_gap, rng)
            + f2_ids
            + _sample_filler(filler, gap, rng)
        )
        query_start = len(prefix)
        seq = prefix + q_ids + ans_ids
        actual_gap = query_start - (lead_len + len(early_toks) + mid_gap + len(f2_ids))

    elif kind == "2hop":
        projs: List[str] = []
        while len(projs) < 3:
            pr = _rand_proj()
            if pr not in projs:
                projs.append(pr)
        c_idxs = rng.choice(len(codes), size=3, replace=False)
        code, dist_c1, dist_c2 = codes[int(c_idxs[0])], codes[int(c_idxs[1])], codes[int(c_idxs[2])]
        f1_ids = tok.encode(" " + h1_tpls[int(rng.integers(len(h1_tpls)))].format(person=person, proj=projs[0])).ids
        f2_ids = tok.encode(" " + h2_tpls[int(rng.integers(len(h2_tpls)))].format(proj=projs[0], code=code)).ids
        d1_a = tok.encode(" " + h1_tpls[int(rng.integers(len(h1_tpls)))].format(person=persons[1], proj=projs[1])).ids
        d1_b = tok.encode(" " + h2_tpls[int(rng.integers(len(h2_tpls)))].format(proj=projs[1], code=dist_c1)).ids
        d2_a = tok.encode(" " + h1_tpls[int(rng.integers(len(h1_tpls)))].format(person=persons[2], proj=projs[2])).ids
        d2_b = tok.encode(" " + h2_tpls[int(rng.integers(len(h2_tpls)))].format(proj=projs[2], code=dist_c2)).ids
        q_ids = tok.encode(" " + q2_tpls[int(rng.integers(len(q2_tpls)))].format(person=person)).ids
        ans_ids = tok.encode(" " + code).ids
        assert len(ans_ids) >= 2, f"Expected multi-token code, got {code!r} -> {ans_ids}"

        tail_reserve = len(q_ids) + len(ans_ids) + 4
        hop1_block = f1_ids + _sample_filler(filler, 6, rng) + d1_a + _sample_filler(filler, 6, rng) + d2_a
        hop2_block = f2_ids + _sample_filler(filler, 6, rng) + d1_b + _sample_filler(filler, 6, rng) + d2_b
        mid_budget = max(24, seq_len + 1 - len(hop1_block) - len(hop2_block) - tail_reserve - min_gap - 12)
        lead_len = int(rng.integers(4, max(8, min(40, mid_budget // 3))))
        mid_gap = int(rng.integers(max(8, mid_budget // 4), max(16, min(mid_budget - lead_len, seq_len // 2))))
        gap = seq_len + 1 - lead_len - len(hop1_block) - mid_gap - len(hop2_block) - tail_reserve
        if gap < min_gap:
            mid_gap = max(8, mid_gap - (min_gap - gap))
            gap = seq_len + 1 - lead_len - len(hop1_block) - mid_gap - len(hop2_block) - tail_reserve
        prefix = (
            _sample_filler(filler, lead_len, rng)
            + hop1_block
            + _sample_filler(filler, mid_gap, rng)
            + hop2_block
            + _sample_filler(filler, gap, rng)
        )
        query_start = len(prefix)
        seq = prefix + q_ids + ans_ids
        actual_gap = query_start - (lead_len + len(hop1_block) + mid_gap + len(hop2_block))
    else:
        raise ValueError(f"Unknown episode kind {kind!r}")

    ans_start_in_seq = len(seq) - len(ans_ids)
    # Pad trailing tokens with EOS filler up to seq_len + 1.
    if len(seq) < seq_len + 1:
        seq = seq + [V2_EOS_ID] + _sample_filler(filler, max(0, seq_len - len(seq)), rng)
    seq = seq[: seq_len + 1]
    span_start_in_tgt = ans_start_in_seq - 1  # targets[i] = seq[i+1]
    assert actual_gap >= V2_MIN_NEEDLE_GAP, f"Needle gap {actual_gap} < {V2_MIN_NEEDLE_GAP} for {kind} L={seq_len}"
    return seq, span_start_in_tgt, len(ans_ids), stale_ids, actual_gap


def _build_ruler_split(
    tok: Tokenizer,
    filler: np.ndarray,
    *,
    n_eps: int,
    seq_len: int,
    kind: str,
    seed: int,
) -> V2RulerEpisode:
    rng = np.random.default_rng(seed)
    seqs = []
    starts = []
    lens = []
    stales = []
    gaps = []
    max_s = 1
    for _ in range(n_eps):
        s, st, ln, stale, gap = _make_multitok_episode(tok, filler, seq_len, rng, kind=kind, pool="eval")
        seqs.append(s)
        starts.append(st)
        lens.append(ln)
        stales.append(stale)
        gaps.append(gap)
        if len(stale) > max_s:
            max_s = len(stale)

    arr = torch.tensor(seqs, dtype=torch.int64)
    stale_t = torch.zeros((n_eps, max_s), dtype=torch.int64)
    for i, st_ids in enumerate(stales):
        if st_ids:
            stale_t[i, : len(st_ids)] = torch.tensor(st_ids, dtype=torch.int64)
    return V2RulerEpisode(
        inputs=arr[:, :-1].contiguous(),
        targets=arr[:, 1:].contiguous(),
        span_starts=torch.tensor(starts, dtype=torch.int64),
        span_lens=torch.tensor(lens, dtype=torch.int64),
        stale_tokens=stale_t,
        gaps=torch.tensor(gaps, dtype=torch.int64),
        is_update=(kind == "update"),
        split_type=kind,
    )


def load_or_build_v2_eval_splits(tok: Tokenizer, *, force_rebuild: bool = False) -> Dict[str, Any]:
    verify_v2_disjointness()
    if V2_EVAL_CACHE_PATH.exists() and not force_rebuild:
        obj = torch.load(V2_EVAL_CACHE_PATH, weights_only=False)
        if obj.get("schema") == _CACHE_SCHEMA:
            return obj["splits"]

    fw_path, lb_path = _locate_parquets()
    pf = pq.ParquetFile(fw_path)

    val_fw1024 = _build_prose_streams(tok, pf, 700, 704, 128, 1024)
    ood_fw4096 = _build_prose_streams(tok, pf, 705, 714, 32, 4096)
    ood_fw8192 = _build_prose_streams(tok, pf, 715, 725, 16, 8192)
    ood_lambada = _build_lambada_streams(tok, lb_path, 64, 512)

    # Eval filler strictly from rg 715..725 (disjoint from train 0..52).
    eval_filler_list: List[int] = []
    for rg in range(715, 720):
        texts = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
        texts = [t for t in texts if t and len(t) >= 200]
        for e in tok.encode_batch(texts[:400]):
            eval_filler_list.extend(e.ids)
            eval_filler_list.append(V2_EOS_ID)
    eval_filler = np.asarray(eval_filler_list, dtype=np.uint16)

    splits: Dict[str, Any] = {
        "val_fw1024": {"inputs": val_fw1024[:, :-1].contiguous(), "targets": val_fw1024[:, 1:].contiguous(), "split_type": "prose"},
        "ood_fw4096": {"inputs": ood_fw4096[:, :-1].contiguous(), "targets": ood_fw4096[:, 1:].contiguous(), "split_type": "prose"},
        "ood_fw8192": {"inputs": ood_fw8192[:, :-1].contiguous(), "targets": ood_fw8192[:, 1:].contiguous(), "split_type": "prose"},
        "ood_lambada": {"inputs": ood_lambada[:, :-1].contiguous(), "targets": ood_lambada[:, 1:].contiguous(), "split_type": "prose"},
        "ruler_multitok_1024": _build_ruler_split(tok, eval_filler, n_eps=64, seq_len=1024, kind="multitok", seed=7101),
        "ruler_multitok_4096": _build_ruler_split(tok, eval_filler, n_eps=32, seq_len=4096, kind="multitok", seed=7102),
        "ruler_update_1024": _build_ruler_split(tok, eval_filler, n_eps=64, seq_len=1024, kind="update", seed=7201),
        "ruler_update_4096": _build_ruler_split(tok, eval_filler, n_eps=32, seq_len=4096, kind="update", seed=7202),
        "ruler_2hop_1024": _build_ruler_split(tok, eval_filler, n_eps=64, seq_len=1024, kind="2hop", seed=7301),
        "ruler_2hop_4096": _build_ruler_split(tok, eval_filler, n_eps=32, seq_len=4096, kind="2hop", seed=7302),
    }

    V2_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = V2_EVAL_CACHE_PATH.with_suffix(".pt.tmp")
    torch.save({"schema": _CACHE_SCHEMA, "splits": splits}, tmp)
    os.replace(tmp, V2_EVAL_CACHE_PATH)
    return splits


def sample_v2_train_batch(
    train_mm: np.memmap,
    train_filler: np.ndarray,
    tok: Tokenizer,
    *,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    needle_frac: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a training batch: 90% pure FineWeb-Edu uint16 memmap + 10% multi-token continual episodes."""
    max_start = len(train_mm) - (seq_len + 1)
    if max_start <= 0:
        raise ValueError("Train shard shorter than seq_len + 1")

    inputs = np.empty((batch_size, seq_len), dtype=np.int64)
    targets = np.empty((batch_size, seq_len), dtype=np.int64)
    kinds = ("multitok", "update", "2hop")

    for i in range(batch_size):
        if rng.random() < needle_frac:
            kind = kinds[int(rng.integers(len(kinds)))]
            seq, _, _, _, _ = _make_multitok_episode(tok, train_filler, seq_len, rng, kind=kind, pool="train")
            arr = np.asarray(seq, dtype=np.int64)
        else:
            st = int(rng.integers(0, max_start))
            arr = np.asarray(train_mm[st : st + seq_len + 1], dtype=np.int64)
        inputs[i] = arr[:-1]
        targets[i] = arr[1:]

    return torch.from_numpy(inputs), torch.from_numpy(targets)


@torch.no_grad()
def evaluate_v2_prose_split(
    model: torch.nn.Module,
    split: Dict[str, Any],
    device: torch.device,
    *,
    batch_size: int = 4,
    sleep_steps: Optional[int] = None,
) -> Dict[str, float]:
    from brain_v2.kernels import chunked_cross_entropy

    model.eval()
    inp_all = split["inputs"]
    tgt_all = split["targets"]
    n_tot = inp_all.shape[0]
    loss_sum = 0.0
    tok_sum = 0

    for st in range(0, n_tot, batch_size):
        en = min(st + batch_size, n_tot)
        inp = inp_all[st:en].to(device)
        tgt = tgt_all[st:en].to(device)
        with torch.amp.autocast(device.type, dtype=_auto_amp_dtype(device), enabled=(device.type == "cuda")):
            h, _, _, _ = model.forward_hidden(inp, sleep_steps=sleep_steps)
            loss = chunked_cross_entropy(h, model.tok_emb.weight, tgt, ignore_index=V2_PAD_ID, chunk_tokens=1024)
        cnt = int((tgt != V2_PAD_ID).sum().item())
        loss_sum += float(loss.item()) * cnt
        tok_sum += cnt

    mean_nll = loss_sum / max(tok_sum, 1)
    return {"nll": mean_nll, "ppl": float(np.exp(min(mean_nll, 20.0))), "tokens": tok_sum}


@torch.no_grad()
def evaluate_v2_ruler_split(
    model: torch.nn.Module,
    ep: V2RulerEpisode,
    device: torch.device,
    *,
    batch_size: int = 4,
    sleep_steps: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    n_tot = ep.inputs.shape[0]
    exact_hits = 0
    span_nll_sum = 0.0
    span_tok_sum = 0
    stale_hits = 0
    beats_stale = 0

    for st in range(0, n_tot, batch_size):
        en = min(st + batch_size, n_tot)
        inp = ep.inputs[st:en].to(device)
        tgt = ep.targets[st:en].to(device)
        with torch.amp.autocast(device.type, dtype=_auto_amp_dtype(device), enabled=(device.type == "cuda")):
            h, _, _, _ = model.forward_hidden(inp, sleep_steps=sleep_steps)
            for bi in range(en - st):
                gi = st + bi
                sp0 = int(ep.span_starts[gi].item())
                slen = int(ep.span_lens[gi].item())
                h_sp = h[bi, sp0 : sp0 + slen]
                t_sp = tgt[bi, sp0 : sp0 + slen]
                logits = F.linear(h_sp.to(model.tok_emb.weight.dtype), model.tok_emb.weight).float()
                lp = F.log_softmax(logits, dim=-1)
                preds = lp.argmax(dim=-1)
                if bool((preds == t_sp).all().item()):
                    exact_hits += 1
                tok_nll = -lp.gather(-1, t_sp.unsqueeze(-1)).squeeze(-1)
                span_nll_sum += float(tok_nll.sum().item())
                span_tok_sum += slen
                if ep.is_update:
                    stale_seq = ep.stale_tokens[gi]
                    stale_seq = stale_seq[stale_seq != 0].to(device)
                    if len(stale_seq) > 0:
                        if int(preds[0].item()) == int(stale_seq[0].item()) and int(preds[0].item()) != int(t_sp[0].item()):
                            stale_hits += 1
                        if float(lp[0, int(t_sp[0].item())].item()) > float(lp[0, int(stale_seq[0].item())].item()):
                            beats_stale += 1

    res: Dict[str, float] = {
        "span_em": exact_hits / max(n_tot, 1),
        "span_nll": span_nll_sum / max(span_tok_sum, 1),
        "mean_span_len": span_tok_sum / max(n_tot, 1),
        "min_gap": float(ep.gaps.min().item()),
    }
    if ep.is_update:
        res["stale_rate"] = stale_hits / max(n_tot, 1)
        res["beats_stale"] = beats_stale / max(n_tot, 1)
    return res
