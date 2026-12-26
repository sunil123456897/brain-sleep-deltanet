"""Unified contract and shared building blocks for Stage-1 continual brain models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from arena import (
    BG_OFFSET,
    BG_PER_DAY,
    DAY_END_ID,
    DAY_START_ID,
    ENT_OFFSET,
    FACTS_PER_DAY,
    FACT_ID,
    L_DAY,
    N_BG,
    N_REL,
    PAD_ID,
    QUERY_LEN,
    Q_1HOP_ID,
    Q_2HOP_ID,
    Q_3HOP_ID,
    REL_OFFSET,
    VOCAB_SIZE,
    V_ENT,
)

D_MODEL = 128
N_HEADS = 4
ENTITY_CODEBOOK_SEED = 20260401

__all__ = [
    "D_MODEL",
    "N_HEADS",
    "V_ENT",
    "ENT_OFFSET",
    "VOCAB_SIZE",
    "L_DAY",
    "FACTS_PER_DAY",
    "BG_PER_DAY",
    "QUERY_LEN",
    "PAD_ID",
    "DAY_START_ID",
    "DAY_END_ID",
    "FACT_ID",
    "Q_1HOP_ID",
    "Q_2HOP_ID",
    "Q_3HOP_ID",
    "REL_OFFSET",
    "N_REL",
    "BG_OFFSET",
    "N_BG",
    "SharedTokenEmbedder",
    "TiedEntityHead",
    "RMSNorm",
    "RotaryEmbedding",
    "apply_rotary_pos_emb",
    "SwiGLU",
    "MultiHeadSelfAttention",
    "MultiHeadCrossAttention",
    "TransformerBlock",
    "CrossAttnBlock",
    "LocalContextStem",
    "NeuralTupleBindStem",
    "BochnerFHRRBinder",
    "BaseBrainModel",
    "ProseTokenEmbedder",
    "HNetBoundaryRouter",
    "ChunkBidirectionalProseBinder",
    "PointerWalkQuestionReader",
    "HopfieldLateralScanReader",
    "BaseProseBrainModel",
    "measure_state_bytes",
    "count_trainable_params",
]


class SharedTokenEmbedder(nn.Module):
    """Shared token embedder with trainable special/rel/BG table and frozen entity codebook.

    Entities 0..255 (token IDs 56..311) use a fixed seeded unit-norm Gaussian codebook so
    unseen entities 192..255 stay strictly zero-shot aligned with seen entities 0..191.
    """

    def __init__(self, d_model: int = D_MODEL, seed: int = ENTITY_CODEBOOK_SEED) -> None:
        super().__init__()
        self.d_model = d_model
        self.special_embed = nn.Embedding(ENT_OFFSET, d_model, padding_idx=PAD_ID)
        nn.init.normal_(self.special_embed.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.special_embed.weight[PAD_ID].zero_()

        gen = torch.Generator(device="cpu").manual_seed(seed)
        codebook = torch.randn(V_ENT, d_model, generator=gen, dtype=torch.float32)
        codebook = F.normalize(codebook, dim=-1)
        self.register_buffer("ent_codebook", codebook)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        is_ent = token_ids >= ENT_OFFSET
        spec_ids = token_ids.clamp(0, ENT_OFFSET - 1)
        ent_ids = (token_ids - ENT_OFFSET).clamp(0, V_ENT - 1)
        spec_emb = self.special_embed(spec_ids)
        ent_emb = F.embedding(ent_ids, self.ent_codebook).to(dtype=spec_emb.dtype)
        return torch.where(is_ent.unsqueeze(-1), ent_emb, spec_emb)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(token_ids)


class TiedEntityHead(nn.Module):
    """Cosine-similarity output head tied directly to the frozen entity codebook."""

    def __init__(self, embedder: SharedTokenEmbedder, init_scale: float = 16.0) -> None:
        super().__init__()
        self.embedder = embedder
        self.out_proj = nn.Linear(embedder.d_model, embedder.d_model, bias=False)
        nn.init.eye_(self.out_proj.weight)
        self.logit_scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Cosine similarity in FP32 prevents BF16 rounding collapse across 256 unit vectors.
        proj = F.normalize(self.out_proj(h).float(), dim=-1)
        cb = F.normalize(self.embedder.ent_codebook.float(), dim=-1)
        scale = self.logit_scale.float().clamp(1.0, 64.0)
        return (proj @ cb.t()) * scale


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, L, head_dim]; cos, sin: [1, 1, L, head_dim]
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE head dim must be even, got {dim}")
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_cached = 0
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)
        self._max_cached = seq_len

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._max_cached or self.cos_cached.device != device:
            self._build_cache(max(seq_len, self._max_cached, 256), device=device)
        return (
            self.cos_cached[:, :, :seq_len, :].to(dtype=dtype),
            self.sin_cached[:, :, :seq_len, :].to(dtype=dtype),
        )


class SwiGLU(nn.Module):
    def __init__(
        self, dim: int, hidden_dim: int | None = None, mlp_ratio: float = 4.0, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if hidden_dim is None:
            raw = int(dim * mlp_ratio * 2.0 / 3.0)
            hidden_dim = max(16, ((raw + 15) // 16) * 16)
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int = D_MODEL,
        n_heads: int = N_HEADS,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim {dim} not divisible by n_heads {n_heads}")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_rope: bool = True,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if use_rope:
            cos, sin = self.rope(seq_len, x.device, q.dtype)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=is_causal
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
        return self.out_proj(y)


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, dim: int = D_MODEL, n_heads: int = N_HEADS, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim {dim} not divisible by n_heads {n_heads}")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = q_in.shape
        kv_len = kv_in.shape[1]
        q = self.q_proj(q_in).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(bsz, kv_len, 2, self.n_heads, self.head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        y = y.transpose(1, 2).contiguous().view(bsz, q_len, self.dim)
        return self.out_proj(y)


class TransformerBlock(nn.Module):
    """Pre-LN RoPE Transformer block with SwiGLU FFN."""

    def __init__(
        self,
        dim: int = D_MODEL,
        n_heads: int = N_HEADS,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, n_heads, dropout=dropout, max_seq_len=max_seq_len)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_rope: bool = True,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm1(x), use_rope=use_rope, attn_mask=attn_mask, is_causal=is_causal
        )
        x = x + self.ffn(self.norm2(x))
        return x


class CrossAttnBlock(nn.Module):
    """Pre-LN query-decoder block: self-attn + cross-attn + SwiGLU FFN."""

    def __init__(
        self,
        dim: int = D_MODEL,
        n_heads: int = N_HEADS,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_q = RMSNorm(dim)
        self.self_attn = MultiHeadSelfAttention(dim, n_heads, dropout=dropout)
        self.norm_c = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.cross_attn = MultiHeadCrossAttention(dim, n_heads, dropout=dropout)
        self.norm_f = RMSNorm(dim)
        self.ffn = SwiGLU(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,
        context: torch.Tensor,
        *,
        cross_mask: torch.Tensor | None = None,
        self_rope: bool = False,
    ) -> torch.Tensor:
        q = q + self.self_attn(self.norm_q(q), use_rope=self_rope)
        q = q + self.cross_attn(self.norm_c(q), self.norm_kv(context), attn_mask=cross_mask)
        q = q + self.ffn(self.norm_f(q))
        return q


class LocalContextStem(nn.Module):
    """Causal residual Conv1d stem binding local [FACT, s, r, o] token tuples."""

    def __init__(self, d_model: int = D_MODEL, kernel_size: int = 4) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=0)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))
        return x + self.conv(padded).transpose(1, 2)


class NeuralTupleBindStem(nn.Module):
    """Pure-neural local causal tuple binder extracting codebook-aligned (u, r, v, sal, h).

    Zero hardcoded token-index offsets or FACT_ID syntax parsing. Attention values read raw
    token embeddings directly so extracted (u, r, v) remain zero-shot aligned to ent_codebook.
    """

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        max_window: int = 12,
    ) -> None:
        super().__init__()
        if max_window < 1:
            raise ValueError(f"max_window must be >= 1, got {max_window}")
        self.d_model = d_model
        self.max_window = max_window
        self.stem = LocalContextStem(d_model, kernel_size=4)
        self.enc = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=3.0, max_seq_len=256) for _ in range(2)]
        )
        self.norm = RMSNorm(d_model)
        self.q_urv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.k_tok = nn.Linear(d_model, d_model, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(3, max_window))
        self.sal_net = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self, emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = emb.shape
        h = self.stem(emb)
        for blk in self.enc:
            h = blk(h, is_causal=True)
        h = self.norm(h)

        with torch.amp.autocast(emb.device.type, enabled=False):
            h_f = h.float()
            emb_f = emb.float()
            q = self.q_urv(h_f).view(bsz, seq_len, 3, self.d_model).permute(0, 2, 1, 3)
            k = self.k_tok(h_f)
            scores = torch.einsum("brld,bmd->brlm", q, k) * (self.d_model ** -0.5)

            pos = torch.arange(seq_len, device=emb.device)
            diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # i - j
            valid = (diff >= 0) & (diff < self.max_window)
            diff_clamped = diff.clamp(0, self.max_window - 1)
            bias = self.rel_bias.float()[:, diff_clamped].unsqueeze(0)
            scores = (scores + bias).masked_fill(~valid.unsqueeze(0).unsqueeze(0), -1e4)

            attn = F.softmax(scores, dim=-1)
            urv = torch.matmul(attn, emb_f.unsqueeze(1))
            u, r, v = urv.unbind(dim=1)
            sal = torch.sigmoid(self.sal_net(h_f).squeeze(-1))

        return u, r, v, sal, h


class BochnerFHRRBinder(nn.Module):
    """Frozen random Fourier phase binder mapping (u, r) to unit-norm FP32 FHRR keys."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        d_k: int = 256,
        sigma: float = 1.5,
        seed: int = 20260901,
    ) -> None:
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError(f"d_k must be even, got {d_k}")
        self.d_model = d_model
        self.d_k = d_k
        self.half_k = d_k // 2
        self.scale = 1.0 / math.sqrt(self.half_k)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        omega_u = torch.randn(d_model, self.half_k, generator=gen, dtype=torch.float32) * sigma
        omega_r = torch.randn(d_model, self.half_k, generator=gen, dtype=torch.float32) * sigma
        self.register_buffer("omega_u", omega_u)
        self.register_buffer("omega_r", omega_r)

    def bind(self, u: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(u.device.type, enabled=False):
            u_n = F.normalize(u.float(), dim=-1)
            r_n = F.normalize(r.float(), dim=-1)
            ang = u_n @ self.omega_u.float() + r_n @ self.omega_r.float()
            return torch.cat((ang.cos(), ang.sin()), dim=-1) * self.scale

    def phase_ent(self, u: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(u.device.type, enabled=False):
            ang = F.normalize(u.float(), dim=-1) @ self.omega_u.float()
            return torch.cat((ang.cos(), ang.sin()), dim=-1) * self.scale

    def phase_rel(self, r: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(r.device.type, enabled=False):
            ang = F.normalize(r.float(), dim=-1) @ self.omega_r.float()
            return torch.cat((ang.cos(), ang.sin()), dim=-1) * self.scale


class BaseBrainModel(nn.Module, ABC):
    """Unified streaming episode contract for all Stage-1 continual brain models."""

    name: str = "base"
    uses_full_context: bool = False
    supports_sleep_scaling: bool = False

    @abstractmethod
    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        """Allocate initial per-episode memory state."""

    @abstractmethod
    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: Any,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[Any, Dict[str, torch.Tensor]]:
        """Consume one day chunk [B, L_DAY] and return updated (mem_state, aux_dict)."""

    @abstractmethod
    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Answer batch of queries [B, Q, 5] returning logits [B, Q, 256]."""

    def forward_episode(
        self,
        day_tokens: torch.Tensor,
        query_tokens: torch.Tensor,
        sleep_steps: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        bsz, n_days, _ = day_tokens.shape
        mem_state = self.init_memory(bsz, day_tokens.device)
        total_aux = day_tokens.new_zeros((), dtype=torch.float32)

        for d in range(n_days):
            mem_state, aux = self.process_day(
                day_tokens[:, d], mem_state, day_idx=d, sleep_steps=sleep_steps
            )
            if aux and "aux_loss" in aux and aux["aux_loss"] is not None:
                total_aux = total_aux + aux["aux_loss"].float()

        logits = self.answer_queries(query_tokens, mem_state, day_tokens[:, -1])
        return logits, total_aux, mem_state


def measure_state_bytes(mem_state: Any) -> int:
    """Recursively sum unique tensor bytes inside mem_state, deduplicating by data_ptr."""
    seen_ptrs: set[Tuple[int, str]] = set()
    seen_objs: set[int] = set()

    def _walk(obj: Any) -> int:
        if obj is None or isinstance(obj, (int, float, bool, str, bytes)):
            return 0
        if isinstance(obj, torch.Tensor):
            if obj.numel() == 0:
                return 0
            key = (obj.data_ptr(), str(obj.device))
            if key in seen_ptrs:
                return 0
            seen_ptrs.add(key)
            return int(obj.numel() * obj.element_size())

        obj_id = id(obj)
        if obj_id in seen_objs:
            return 0
        seen_objs.add(obj_id)

        if isinstance(obj, Mapping):
            return sum(_walk(v) for v in obj.values())
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return sum(_walk(getattr(obj, f.name)) for f in dataclasses.fields(obj))
        if isinstance(obj, Sequence):
            return sum(_walk(v) for v in obj)
        if isinstance(obj, set):
            return sum(_walk(v) for v in obj)
        return 0

    return _walk(mem_state)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Stage-3 ContinualProseWorld shared blocks (strictly additive)
# ---------------------------------------------------------------------------


class ProseTokenEmbedder(nn.Module):
    """Natural-prose token embedder with frozen entity codebook (TiedEntityHead-compatible)."""

    def __init__(
        self,
        vocab_words: int,
        d_model: int = D_MODEL,
        pad_id: int = 0,
        seed: int = ENTITY_CODEBOOK_SEED,
    ) -> None:
        super().__init__()
        self.vocab_words = vocab_words
        self.d_model = d_model
        self.pad_id = pad_id
        self.word_embed = nn.Embedding(vocab_words, d_model, padding_idx=pad_id)
        nn.init.normal_(self.word_embed.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.word_embed.weight[pad_id].zero_()

        gen = torch.Generator(device="cpu").manual_seed(seed)
        codebook = torch.randn(V_ENT, d_model, generator=gen, dtype=torch.float32)
        codebook = F.normalize(codebook, dim=-1)
        self.register_buffer("ent_codebook", codebook)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        is_ent = token_ids >= self.vocab_words
        word_ids = token_ids.clamp(0, self.vocab_words - 1)
        ent_ids = (token_ids - self.vocab_words).clamp(0, V_ENT - 1)
        word_emb = self.word_embed(word_ids)
        ent_emb = F.embedding(ent_ids, self.ent_codebook).to(dtype=word_emb.dtype)
        return torch.where(is_ent.unsqueeze(-1), ent_emb, word_emb)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(token_ids)


class HNetBoundaryRouter(nn.Module):
    """Unsupervised dynamic boundary router with soft-start cumulative attention barrier."""

    def __init__(self, d_model: int = D_MODEL, target_chunk: float = 10.0) -> None:
        super().__init__()
        if target_chunk <= 1.0:
            raise ValueError(f"target_chunk must be > 1.0, got {target_chunk}")
        self.d_model = d_model
        self.target_chunk = float(target_chunk)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=0)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv.bias)
        self.norm = RMSNorm(d_model)
        # Independently initialized q_proj and k_proj avoid cosine-1 collapse at Step 0.
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.alpha = nn.Parameter(torch.tensor(-3.0, dtype=torch.float32))

    def forward(
        self,
        emb: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = emb.shape
        with torch.amp.autocast(emb.device.type, enabled=False):
            emb_f = emb.float()
            padded = F.pad(emb_f.transpose(1, 2), (3, 0))
            h_f = self.norm(self.conv(padded).transpose(1, 2))
            q = F.normalize(self.q_proj(h_f), dim=-1, eps=1e-6)
            k = F.normalize(self.k_proj(h_f), dim=-1, eps=1e-6)

            if seq_len > 1:
                p_rest = 0.5 * (1.0 - (q[:, 1:] * k[:, :-1]).sum(dim=-1))
                if pad_mask is not None:
                    # Zero pad->non-pad and pad->pad transitions to avoid RMSNorm/normalize(0) grad spikes.
                    pad_pair = pad_mask[:, 1:] | pad_mask[:, :-1]
                    p_rest = p_rest.masked_fill(pad_pair, 0.0)
                p_b = torch.cat((h_f.new_zeros((bsz, 1)), p_rest), dim=1)
            else:
                p_b = h_f.new_zeros((bsz, seq_len))

            if pad_mask is not None:
                p_b = p_b.masked_fill(pad_mask, 0.0)

            c = p_b.cumsum(dim=-1)
            barrier = (c.unsqueeze(2) - c.unsqueeze(1)).abs() * F.softplus(self.alpha.float())

            n_t = self.target_chunk
            if pad_mask is not None:
                valid = (~pad_mask).float()
                denom = valid.sum().clamp_min(1.0)
                g = (p_b * valid).sum() / denom
                f = ((p_b > 0.5).float() * valid).sum() / denom
            else:
                g = p_b.mean()
                f = (p_b > 0.5).float().mean()
            ratio_loss = (n_t / (n_t - 1.0)) * ((n_t - 1.0) * f * g + (1.0 - f) * (1.0 - g))

        return p_b, barrier, ratio_loss


class ChunkBidirectionalProseBinder(nn.Module):
    """Bidirectional windowed prose binder extracting raw-aligned (u, v), continuous r, and salience."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        max_window: int = 14,
    ) -> None:
        super().__init__()
        if max_window < 1:
            raise ValueError(f"max_window must be >= 1, got {max_window}")
        self.d_model = d_model
        self.max_window = max_window
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv.bias)
        self.enc = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=2.5, max_seq_len=256) for _ in range(2)]
        )
        self.norm = RMSNorm(d_model)
        self.q_uv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.k_tok = nn.Linear(d_model, d_model, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(2, 2 * max_window + 1))
        self.rel_head = nn.Linear(d_model, d_model, bias=False)
        self.sal_net = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        emb: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        barrier: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = emb.shape
        with torch.amp.autocast(emb.device.type, enabled=False):
            emb_f = emb.float()
            h_f = emb_f + self.conv(emb_f.transpose(1, 2)).transpose(1, 2)

            pos = torch.arange(seq_len, device=emb.device)
            rel = pos.unsqueeze(1) - pos.unsqueeze(0)  # i - j
            valid_win = rel.abs() <= self.max_window

            enc_mask = torch.zeros((bsz, 1, seq_len, seq_len), device=emb.device, dtype=torch.float32)
            if barrier is not None:
                enc_mask = enc_mask - barrier.float().unsqueeze(1)
            enc_mask = enc_mask.masked_fill(~valid_win[None, None], -1e4)
            if pad_mask is not None:
                enc_mask = enc_mask.masked_fill(pad_mask[:, None, None, :], -1e4)

            for blk in self.enc:
                h_f = blk(h_f, attn_mask=enc_mask)
            h_f = self.norm(h_f)

            q = self.q_uv(h_f).view(bsz, seq_len, 2, self.d_model).permute(0, 2, 1, 3)
            k = self.k_tok(h_f)
            scores = torch.einsum("brwd,bmd->brwm", q, k) * (self.d_model ** -0.5)
            rel_idx = (rel + self.max_window).clamp(0, 2 * self.max_window)
            scores = scores + self.rel_bias.float()[:, rel_idx].unsqueeze(0)
            if barrier is not None:
                scores = scores - barrier.float().unsqueeze(1)
            scores = scores.masked_fill(~valid_win[None, None], -1e4)
            if pad_mask is not None:
                scores = scores.masked_fill(pad_mask[:, None, None, :], -1e4)

            attn = F.softmax(scores, dim=-1)
            uv = torch.matmul(attn, emb_f.unsqueeze(1))
            u, v = uv.unbind(dim=1)
            r = F.normalize(self.rel_head(h_f), dim=-1, eps=1e-6)
            sal = torch.sigmoid(self.sal_net(h_f).squeeze(-1))
            if pad_mask is not None:
                sal = sal.masked_fill(pad_mask, 0.0)

        return u, r, v, sal, h_f


class PointerWalkQuestionReader(nn.Module):
    """Step-count-blind right-to-left pointer walk over English compositional questions."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        max_step: int = 6,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if max_step < 1:
            raise ValueError(f"max_step must be >= 1, got {max_step}")
        self.d_model = d_model
        self.max_step = max_step
        self.pad_id = pad_id
        self.enc = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=2.5, max_seq_len=64) for _ in range(2)]
        )
        self.norm = RMSNorm(d_model)
        self.subj_head = nn.Linear(d_model, 1)
        self.rel_score = nn.Linear(d_model, 1)
        self.rel_vec = nn.Linear(d_model, d_model, bias=False)

        init_bias = torch.tensor([-0.5, 0.5, 0.8, 0.4, 0.0, -0.5], dtype=torch.float32)
        if max_step == len(init_bias):
            lb = init_bias
        elif max_step < len(init_bias):
            lb = init_bias[:max_step].clone()
        else:
            lb = torch.cat((init_bias, torch.full((max_step - len(init_bias),), -0.5)))
        self.left_bias = nn.Parameter(lb)
        self.stop_bias = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

    def forward(
        self,
        query_tokens: torch.Tensor,
        embedder: ProseTokenEmbedder,
        mem_read_fn,
        *,
        max_hops: int = 3,
    ) -> torch.Tensor:
        bsz, n_q, q_len = query_tokens.shape
        n_flat = bsz * n_q
        qt = query_tokens.reshape(n_flat, q_len)
        pad_mask = qt == self.pad_id
        emb = embedder(qt)

        with torch.amp.autocast(query_tokens.device.type, enabled=False):
            emb_f = emb.float()
            enc_mask = torch.zeros((n_flat, 1, 1, q_len), device=emb.device, dtype=torch.float32)
            enc_mask = enc_mask.masked_fill(pad_mask[:, None, None, :], -1e4)

            h = emb_f
            for blk in self.enc:
                h = blk(h, attn_mask=enc_mask)
            h = self.norm(h)

            subj_logits = self.subj_head(h).squeeze(-1).masked_fill(pad_mask, -1e4)
            ptr = F.softmax(subj_logits, dim=-1)  # [B*Q, L]
            u = torch.matmul(ptr.unsqueeze(1), emb_f).squeeze(1)  # [B*Q, d]

            r_sc = self.rel_score(h).squeeze(-1) * 2.0  # [B*Q, L]
            pos = torch.arange(q_len, device=emb.device)
            dist = pos.unsqueeze(1) - pos.unsqueeze(0)  # i - j
            valid_left = (dist >= 1) & (dist <= self.max_step)
            lb = self.left_bias.float()[(dist - 1).clamp(0, self.max_step - 1)]

            cand_logits = r_sc.unsqueeze(1) + lb.unsqueeze(0)
            cand_logits = cand_logits.masked_fill(~valid_left.unsqueeze(0), -1e4)
            cand_logits = cand_logits.masked_fill(pad_mask.unsqueeze(1), -1e4)
            stop_logits = self.stop_bias.float().expand(n_flat, q_len, 1)
            p_next = F.softmax(torch.cat((cand_logits, stop_logits), dim=-1), dim=-1)  # [B*Q, L, L+1]

            r_all = F.normalize(self.rel_vec(h), dim=-1, eps=1e-6)  # [B*Q, L, d]

            for _ in range(max_hops):
                dist_next = torch.bmm(ptr.unsqueeze(1), p_next).squeeze(1)
                next_ptr = dist_next[:, :q_len]
                p_stop = dist_next[:, q_len : q_len + 1]
                p_hop = next_ptr.sum(dim=-1, keepdim=True)
                r_hop_raw = torch.bmm(next_ptr.unsqueeze(1), r_all).squeeze(1)
                r_hop = F.normalize(r_hop_raw, dim=-1, eps=1e-6)

                v_hat = mem_read_fn(
                    u.view(bsz, n_q, self.d_model),
                    r_hop.view(bsz, n_q, self.d_model),
                ).float().reshape(n_flat, self.d_model)
                u = p_hop * v_hat + p_stop * u
                ptr = next_ptr + p_stop * ptr

        return u.view(bsz, n_q, self.d_model)


class HopfieldLateralScanReader(nn.Module):
    """Strictly 3-token-local lateral-inhibition scan reader with Hopfield cleanup."""

    def __init__(
        self,
        vocab_words: int,
        d_model: int = D_MODEL,
        pad_id: int = 0,
        use_cleanup: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_words = vocab_words
        self.d_model = d_model
        self.pad_id = pad_id
        self.use_cleanup = bool(use_cleanup)

        # Center-dominant decoupled 3-tap relation embeddings (no stream word_embed interference).
        self.rel_emb_c = nn.Embedding(vocab_words, d_model, padding_idx=pad_id)
        self.rel_emb_l = nn.Embedding(vocab_words, d_model, padding_idx=pad_id)
        self.rel_emb_r = nn.Embedding(vocab_words, d_model, padding_idx=pad_id)
        base_std = d_model ** -0.5
        nn.init.normal_(self.rel_emb_c.weight, mean=0.0, std=base_std)
        nn.init.normal_(self.rel_emb_l.weight, mean=0.0, std=0.35 * base_std)
        nn.init.normal_(self.rel_emb_r.weight, mean=0.0, std=0.35 * base_std)
        with torch.no_grad():
            self.rel_emb_c.weight[pad_id].zero_()
            self.rel_emb_l.weight[pad_id].zero_()
            self.rel_emb_r.weight[pad_id].zero_()

        # Strictly 3-token-local detector stem (applied to detached embeddings).
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv.bias)
        self.norm1 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_ratio=2.0)
        self.norm2 = RMSNorm(d_model)
        self.rel_gate = nn.Linear(d_model, 1)
        # Small non-zero weight avoids exact-zero Step-0 grads on conv/norm/ffn; -0.35 bias keeps raw_s < 0.
        nn.init.normal_(self.rel_gate.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.rel_gate.bias, -0.35)

        self.cb_subj_gain = nn.Parameter(torch.tensor(12.0, dtype=torch.float32))
        self.slot_tau = nn.Parameter(torch.tensor(0.30, dtype=torch.float32))
        self.active_temp = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
        if self.use_cleanup:
            self.hopfield_beta = nn.Parameter(torch.tensor(16.0, dtype=torch.float32))
            self.hopfield_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward_local_features(self, emb_f: torch.Tensor) -> torch.Tensor:
        x = emb_f + self.conv(emb_f.transpose(1, 2)).transpose(1, 2)
        x = x + self.ffn(self.norm1(x))
        return self.norm2(x)

    def compute_relation_vectors(self, qt: torch.Tensor) -> torch.Tensor:
        w = torch.where(qt >= self.vocab_words, torch.full_like(qt, self.pad_id), qt)
        w_l = F.pad(w[:, :-1], (1, 0), value=self.pad_id)
        w_r = F.pad(w[:, 1:], (0, 1), value=self.pad_id)
        r_vec = (
            self.rel_emb_c(w).float()
            + self.rel_emb_l(w_l).float()
            + self.rel_emb_r(w_r).float()
        )
        return F.normalize(r_vec, dim=-1, eps=1e-6)

    def forward(
        self,
        query_tokens: torch.Tensor,
        embedder: ProseTokenEmbedder,
        mem_read_fn,
        *,
        max_hops: int = 3,
        cleanup_mode: str = "learned",
    ) -> torch.Tensor:
        if cleanup_mode not in ("learned", "off", "beta32"):
            raise ValueError(
                f"Invalid cleanup_mode {cleanup_mode!r}; expected 'learned', 'off', or 'beta32'"
            )

        bsz, n_q, q_len = query_tokens.shape
        n_flat = bsz * n_q
        qt = query_tokens.reshape(n_flat, q_len)
        pad_mask = qt == self.pad_id
        emb = embedder(qt)

        with torch.amp.autocast(query_tokens.device.type, enabled=False):
            emb_f = emb.float()
            cb = F.normalize(embedder.ent_codebook.float(), dim=-1)
            cb_e = (F.normalize(emb_f.detach(), dim=-1, eps=1e-6) @ cb.t()).max(dim=-1).values
            gain = F.softplus(self.cb_subj_gain.float()).clamp(4.0, 24.0)
            ptr0 = F.softmax((gain * cb_e).masked_fill(pad_mask, -1e4), dim=-1)
            u = torch.matmul(ptr0.unsqueeze(1), emb_f).squeeze(1)

            left_of_subj = ptr0.detach().cumsum(dim=1) < 0.5
            valid_tok = (~pad_mask) & left_of_subj

            h_f = self.forward_local_features(emb_f.detach())
            raw_s = self.rel_gate(h_f).squeeze(-1) * 2.0

            # Neutral-0.0-padded 5-token cortical lateral inhibition (radius=2 WTA).
            s_comp = raw_s.masked_fill(~valid_tok, 0.0)
            s_pad = F.pad(s_comp, (2, 2), value=0.0)
            s_win = torch.stack(
                (
                    s_pad[:, 0:q_len],
                    s_pad[:, 1 : q_len + 1],
                    s_pad[:, 2 : q_len + 2],
                    s_pad[:, 3 : q_len + 3],
                    s_pad[:, 4 : q_len + 4],
                ),
                dim=-1,
            )
            local_win = F.softmax(s_win * 2.0, dim=-1)[..., 2]
            p_rel = torch.sigmoid(raw_s) * local_win * valid_tok.float()

            r_all = self.compute_relation_vectors(qt)
            p_rev = p_rel.flip(dims=[1])
            c_right = (p_rev.cumsum(dim=1) - p_rev).flip(dims=[1])
            total_rel = p_rel.sum(dim=1, keepdim=True)
            tau = self.slot_tau.float().clamp(0.15, 0.65)
            temp = self.active_temp.float().clamp(2.0, 16.0)

            for hop_idx in range(max_hops):
                slot_w = p_rel * torch.exp(-0.5 * ((c_right - float(hop_idx)) / tau).pow(2))
                w_norm = slot_w / slot_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
                r_hop = F.normalize(
                    torch.bmm(w_norm.unsqueeze(1), r_all).squeeze(1), dim=-1, eps=1e-6
                )
                active = (
                    total_rel.new_ones((n_flat, 1))
                    if hop_idx == 0
                    else torch.sigmoid(temp * (total_rel - (float(hop_idx) + 0.5)))
                )

                if hop_idx >= 1 and self.use_cleanup and cleanup_mode != "off":
                    sim = F.normalize(u, dim=-1, eps=1e-6) @ cb.t()
                    if cleanup_mode == "beta32":
                        u_read = F.softmax(sim * 32.0, dim=-1) @ cb
                    else:
                        max_sim = sim.max(dim=-1, keepdim=True).values
                        beta = self.hopfield_beta.float().clamp(2.0, 48.0)
                        v_snap = F.softmax(sim * beta, dim=-1) @ cb
                        conf_gate = torch.sigmoid(10.0 * (max_sim - 0.40))
                        g = torch.sigmoid(self.hopfield_gate.float()) * conf_gate
                        u_read = (1.0 - g) * u + g * v_snap
                else:
                    u_read = u

                v_hat = mem_read_fn(
                    u_read.view(bsz, n_q, self.d_model),
                    r_hop.view(bsz, n_q, self.d_model),
                ).float().reshape(n_flat, self.d_model)
                u = active * v_hat + (1.0 - active) * u

        return u.view(bsz, n_q, self.d_model)


class BaseProseBrainModel(nn.Module, ABC):
    """Unified streaming segment contract for Stage-3 ContinualProseWorld models."""

    name: str = "base_prose"
    uses_full_context: bool = False
    supports_sleep_scaling: bool = False
    supports_hnet_probe: bool = False
    chunk_stride: int = 128

    @abstractmethod
    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        """Allocate initial per-episode memory state."""

    @abstractmethod
    def process_segment(
        self,
        seg_tokens: torch.Tensor,
        mem_state: Any,
        *,
        seg_idx: int,
        is_last: bool,
        sleep_steps: int = 2,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Consume one prose segment [B, W] and return (mem_state, aux_dict)."""

    @abstractmethod
    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_seg_tokens: torch.Tensor,
        *,
        max_hops: int = 3,
    ) -> torch.Tensor:
        """Answer natural-English queries [B, Q, 24] returning logits [B, Q, 256]."""

    def forward_stream(
        self,
        stream_tokens: torch.Tensor,
        query_tokens: torch.Tensor,
        *,
        sleep_steps: int = 2,
        max_hops: int = 3,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any, Dict[str, Any]]:
        bsz, total_len = stream_tokens.shape
        mem_state = self.init_memory(bsz, stream_tokens.device)
        total_aux = stream_tokens.new_zeros((), dtype=torch.float32)
        hnet_chunks: list[torch.Tensor] = []

        stride = int(self.chunk_stride)
        last_seg = stream_tokens
        seg_idx = 0
        for start in range(0, total_len, stride):
            end = min(start + stride, total_len)
            seg = stream_tokens[:, start:end]
            last_seg = seg
            mem_state, aux = self.process_segment(
                seg,
                mem_state,
                seg_idx=seg_idx,
                is_last=(end >= total_len),
                sleep_steps=sleep_steps,
            )
            if aux:
                if aux.get("aux_loss") is not None:
                    total_aux = total_aux + aux["aux_loss"].float()
                if aux.get("hnet_probs") is not None:
                    hnet_chunks.append(aux["hnet_probs"].float())
            seg_idx += 1

        logits = self.answer_queries(query_tokens, mem_state, last_seg, max_hops=max_hops)
        info: Dict[str, Any] = {}
        if hnet_chunks:
            info["hnet_probs"] = torch.cat(hnet_chunks, dim=1)
        return logits, total_aux, mem_state, info


# ---------------------------------------------------------------------------
# Stage-5 Syntax-Invariant Prose Binder & Decoupled Lateral-Scan Reader V2
# ---------------------------------------------------------------------------


class DirectionalEntityALiBiBlock(nn.Module):
    """Distance-generalizing attention block biased by token & intervening-entity ALiBi slopes."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        mlp_ratio: float = 2.5,
        use_barrier: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_barrier = bool(use_barrier)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_ratio=mlp_ratio)

        init_tok = torch.tensor([0.05, 0.15, 0.05, 0.15], dtype=torch.float32)[:n_heads]
        self.tok_slope_l = nn.Parameter(torch.log(torch.expm1(init_tok.clone())))
        self.tok_slope_r = nn.Parameter(torch.log(torch.expm1(init_tok.clone())))

        init_ent = torch.tensor([1.2, 0.4, 1.2, 0.4], dtype=torch.float32)[:n_heads]
        self.ent_slope_l = nn.Parameter(torch.log(torch.expm1(init_ent.clone())))
        self.ent_slope_r = nn.Parameter(torch.log(torch.expm1(init_ent.clone())))

        self.dir_bias = nn.Parameter(
            torch.tensor([0.5, 0.2, -0.5, -0.2], dtype=torch.float32)[:n_heads]
        )
        if self.use_barrier:
            self.head_bar_logit = nn.Parameter(
                torch.tensor([-1.0, 0.5, -1.0, 0.5], dtype=torch.float32)[:n_heads]
            )
        else:
            self.head_bar_logit = None

    def forward(
        self,
        x: torch.Tensor,
        *,
        tok_dist_l: torch.Tensor,
        tok_dist_r: torch.Tensor,
        ent_dist_l: torch.Tensor,
        ent_dist_r: torch.Tensor,
        valid_mask: torch.Tensor,
        barrier: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(x.device.type, enabled=False):
            x_f = x.float()
            bsz, seq_len, _ = x_f.shape
            h = self.norm1(x_f)
            qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

            sl_l = F.softplus(self.tok_slope_l.float()).clamp(0.01, 0.35).view(1, self.n_heads, 1, 1)
            sl_r = F.softplus(self.tok_slope_r.float()).clamp(0.01, 0.35).view(1, self.n_heads, 1, 1)
            el_l = F.softplus(self.ent_slope_l.float()).clamp(0.05, 5.0).view(1, self.n_heads, 1, 1)
            el_r = F.softplus(self.ent_slope_r.float()).clamp(0.05, 5.0).view(1, self.n_heads, 1, 1)
            db = self.dir_bias.float().view(1, self.n_heads, 1, 1)

            tok_l_f = tok_dist_l.float()
            tok_r_f = tok_dist_r.float()
            ent_l_f = ent_dist_l.float()
            ent_r_f = ent_dist_r.float()

            scores = (
                torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
                - sl_l * tok_l_f
                - sl_r * tok_r_f
                - el_l * ent_l_f
                - el_r * ent_r_f
                + db * ((tok_l_f > 0).float() - (tok_r_f > 0).float())
            )
            if self.use_barrier and barrier is not None:
                b_w = torch.sigmoid(self.head_bar_logit.float()).view(1, self.n_heads, 1, 1)
                scores = scores - b_w * barrier.float().unsqueeze(1)

            scores = scores.masked_fill(~valid_mask, -1e4)
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            x_f = x_f + self.out_proj(out)
            x_f = x_f + self.mlp(self.norm2(x_f))
        return x_f


class SyntaxInvariantProseBinder(nn.Module):
    """Syntax-invariant prose binder using directional entity-count ALiBi and manifold gating."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        max_window: int = 16,
        bar_cap: float = 2.5,
        bar_drop: float = 0.25,
        use_barrier: bool = True,
    ) -> None:
        super().__init__()
        if max_window < 1:
            raise ValueError(f"max_window must be >= 1, got {max_window}")
        self.d_model = d_model
        self.max_window = max_window
        self.bar_cap = float(bar_cap)
        self.bar_drop = float(bar_drop)
        self.use_barrier = bool(use_barrier)

        self.enc = nn.ModuleList(
            [
                DirectionalEntityALiBiBlock(d_model, n_heads, mlp_ratio=2.5, use_barrier=self.use_barrier)
                for _ in range(2)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.q_uv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.k_tok = nn.Linear(d_model, d_model, bias=False)
        self.uv_dir_head = nn.Linear(d_model, 2)
        nn.init.normal_(self.uv_dir_head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.uv_dir_head.bias.copy_(torch.tensor([0.2, -0.2], dtype=torch.float32))

        init_uv_tok = torch.tensor([0.05, 0.05], dtype=torch.float32)
        self.uv_tok_l = nn.Parameter(torch.log(torch.expm1(init_uv_tok.clone())))
        self.uv_tok_r = nn.Parameter(torch.log(torch.expm1(init_uv_tok.clone())))

        init_uv_ent = torch.tensor([1.5, 1.5], dtype=torch.float32)
        self.uv_ent_l = nn.Parameter(torch.log(torch.expm1(init_uv_ent.clone())))
        self.uv_ent_r = nn.Parameter(torch.log(torch.expm1(init_uv_ent.clone())))

        if self.use_barrier:
            self.uv_bar_logit = nn.Parameter(torch.tensor([-0.5, -0.5], dtype=torch.float32))
        else:
            self.uv_bar_logit = None

        self.rel_head = nn.Linear(d_model, d_model, bias=False)
        self.sal_net = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        emb: torch.Tensor,
        ent_codebook: torch.Tensor,
        *,
        pad_mask: torch.Tensor | None = None,
        barrier: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = emb.shape
        with torch.amp.autocast(emb.device.type, enabled=False):
            emb_f = emb.float()
            cb = F.normalize(ent_codebook.float(), dim=-1)
            cb_e = (F.normalize(emb_f.detach(), dim=-1, eps=1e-6) @ cb.t()).max(dim=-1).values
            is_ent = torch.sigmoid(12.0 * (cb_e - 0.65))
            if pad_mask is not None:
                is_ent = is_ent.masked_fill(pad_mask, 0.0)

            pos = torch.arange(seq_len, device=emb.device, dtype=torch.float32)
            rel = pos.unsqueeze(1) - pos.unsqueeze(0)  # i - j
            tok_l = rel.clamp_min(0.0)[None, None]
            tok_r = (-rel).clamp_min(0.0)[None, None]

            e_cum = is_ent.cumsum(dim=1)
            ent_l = (
                (e_cum.unsqueeze(2) - is_ent.unsqueeze(2) - e_cum.unsqueeze(1)).clamp_min(0.0)
                * (rel > 0).float().unsqueeze(0)
            ).unsqueeze(1)
            ent_r = (
                (e_cum.unsqueeze(1) - is_ent.unsqueeze(1) - e_cum.unsqueeze(2)).clamp_min(0.0)
                * (rel < 0).float().unsqueeze(0)
            ).unsqueeze(1)

            valid = (rel.abs() <= self.max_window)[None, None]
            if pad_mask is not None:
                valid = valid & (~pad_mask[:, None, None, :])

            bar_eff: torch.Tensor | None = None
            if self.use_barrier and barrier is not None:
                bar_eff = self.bar_cap * torch.tanh(barrier.float() / self.bar_cap)
                if self.training and self.bar_drop > 0.0:
                    keep = (torch.rand((bsz, 1, 1), device=emb.device) >= self.bar_drop).float()
                    bar_eff = bar_eff * keep

            h_f = emb_f
            for blk in self.enc:
                h_f = blk(
                    h_f,
                    tok_dist_l=tok_l,
                    tok_dist_r=tok_r,
                    ent_dist_l=ent_l,
                    ent_dist_r=ent_r,
                    valid_mask=valid,
                    barrier=bar_eff,
                )
            h_f = self.norm(h_f)

            q = self.q_uv(h_f).view(bsz, seq_len, 2, self.d_model).permute(0, 2, 1, 3)
            k = self.k_tok(h_f)
            raw_dot = torch.einsum("brwd,bmd->brwm", q, k) * (self.d_model ** -0.5)

            uv_tl = F.softplus(self.uv_tok_l.float()).clamp(0.01, 0.25).view(1, 2, 1, 1)
            uv_tr = F.softplus(self.uv_tok_r.float()).clamp(0.01, 0.25).view(1, 2, 1, 1)
            uv_el = F.softplus(self.uv_ent_l.float()).clamp(0.05, 5.0).view(1, 2, 1, 1)
            uv_er = F.softplus(self.uv_ent_r.float()).clamp(0.05, 5.0).view(1, 2, 1, 1)
            dir_term = 3.0 * torch.tanh(self.uv_dir_head(h_f)).permute(0, 2, 1).unsqueeze(-1)

            scores = (
                4.0 * torch.tanh(raw_dot / 4.0)
                - uv_tl * tok_l
                - uv_tr * tok_r
                - uv_el * ent_l
                - uv_er * ent_r
                + dir_term * ((tok_l > 0).float() - (tok_r > 0).float())
                - 25.0 * F.relu(0.75 - cb_e)[:, None, None, :]
            )
            if bar_eff is not None:
                uv_bw = torch.sigmoid(self.uv_bar_logit.float()).view(1, 2, 1, 1)
                scores = scores - uv_bw * bar_eff.unsqueeze(1)

            scores = scores.masked_fill(~valid, -1e4)
            attn = F.softmax(scores, dim=-1)
            uv = torch.matmul(attn, emb_f.unsqueeze(1))
            u, v = uv.unbind(dim=1)
            r = F.normalize(self.rel_head(h_f), dim=-1, eps=1e-6)
            sal = torch.sigmoid(self.sal_net(h_f).squeeze(-1))
            if pad_mask is not None:
                sal = sal.masked_fill(pad_mask, 0.0)

        return u, r, v, sal, h_f


class HopfieldLateralScanReaderV2(nn.Module):
    """Decoupled 3-token-local lateral-scan reader (immune to stream word_embed drift)."""

    def __init__(
        self,
        vocab_words: int,
        d_model: int = D_MODEL,
        pad_id: int = 0,
        use_cleanup: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_words = vocab_words
        self.d_model = d_model
        self.pad_id = pad_id
        self.use_cleanup = bool(use_cleanup)

        # Decoupled detector embeddings insulate query relation detection from stream word_embed drift.
        self.det_emb = nn.Embedding(vocab_words, d_model, padding_idx=pad_id)
        nn.init.normal_(self.det_emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.det_emb.weight[pad_id].zero_()

        self.rel_emb_c = nn.Embedding(vocab_words, d_model, padding_idx=pad_id)
        self.rel_emb_l = nn.Embedding(vocab_words, d_model, padding_idx=pad_id)
        self.rel_emb_r = nn.Embedding(vocab_words, d_model, padding_idx=pad_id)
        base_std = d_model ** -0.5
        nn.init.normal_(self.rel_emb_c.weight, mean=0.0, std=base_std)
        nn.init.normal_(self.rel_emb_l.weight, mean=0.0, std=0.35 * base_std)
        nn.init.normal_(self.rel_emb_r.weight, mean=0.0, std=0.35 * base_std)
        with torch.no_grad():
            self.rel_emb_c.weight[pad_id].zero_()
            self.rel_emb_l.weight[pad_id].zero_()
            self.rel_emb_r.weight[pad_id].zero_()

        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv.bias)
        self.norm1 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_ratio=2.0)
        self.norm2 = RMSNorm(d_model)
        self.rel_gate = nn.Linear(d_model, 1)
        nn.init.normal_(self.rel_gate.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.rel_gate.bias, -1.5)

        self.cb_subj_gain = nn.Parameter(torch.tensor(12.0, dtype=torch.float32))
        self.slot_tau = nn.Parameter(torch.tensor(0.30, dtype=torch.float32))
        self.active_temp = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
        if self.use_cleanup:
            self.hopfield_beta = nn.Parameter(torch.tensor(24.0, dtype=torch.float32))
            self.hopfield_gate = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

    def det_embed(self, qt: torch.Tensor, embedder: ProseTokenEmbedder) -> torch.Tensor:
        is_ent = qt >= self.vocab_words
        w_ids = qt.clamp(0, self.vocab_words - 1)
        e_ids = (qt - self.vocab_words).clamp(0, V_ENT - 1)
        w_emb = self.det_emb(w_ids).float()
        e_emb = F.embedding(e_ids, embedder.ent_codebook.float())
        return torch.where(is_ent.unsqueeze(-1), e_emb, w_emb)

    def forward_local_features(self, emb_f: torch.Tensor) -> torch.Tensor:
        x = emb_f + self.conv(emb_f.transpose(1, 2)).transpose(1, 2)
        x = x + self.ffn(self.norm1(x))
        return self.norm2(x)

    def compute_relation_vectors(self, qt: torch.Tensor) -> torch.Tensor:
        w = torch.where(qt >= self.vocab_words, torch.full_like(qt, self.pad_id), qt)
        w_l = F.pad(w[:, :-1], (1, 0), value=self.pad_id)
        w_r = F.pad(w[:, 1:], (0, 1), value=self.pad_id)
        r_vec = (
            self.rel_emb_c(w).float()
            + self.rel_emb_l(w_l).float()
            + self.rel_emb_r(w_r).float()
        )
        return F.normalize(r_vec, dim=-1, eps=1e-6)

    def forward(
        self,
        query_tokens: torch.Tensor,
        embedder: ProseTokenEmbedder,
        mem_read_fn,
        *,
        max_hops: int = 3,
        cleanup_mode: str = "learned",
        return_stats: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if cleanup_mode not in ("learned", "off", "beta32"):
            raise ValueError(
                f"Invalid cleanup_mode {cleanup_mode!r}; expected 'learned', 'off', or 'beta32'"
            )

        bsz, n_q, q_len = query_tokens.shape
        n_flat = bsz * n_q
        qt = query_tokens.reshape(n_flat, q_len)
        pad_mask = qt == self.pad_id
        emb = embedder(qt)

        with torch.amp.autocast(query_tokens.device.type, enabled=False):
            emb_f = emb.float()
            cb = F.normalize(embedder.ent_codebook.float(), dim=-1)
            cb_e = (F.normalize(emb_f.detach(), dim=-1, eps=1e-6) @ cb.t()).max(dim=-1).values
            gain = F.softplus(self.cb_subj_gain.float()).clamp(4.0, 24.0)
            ptr0 = F.softmax((gain * cb_e).masked_fill(pad_mask, -1e4), dim=-1)
            u = torch.matmul(ptr0.unsqueeze(1), emb_f).squeeze(1)

            left_of_subj = ptr0.detach().cumsum(dim=1) < 0.5
            valid_tok = (~pad_mask) & left_of_subj

            h_f = self.forward_local_features(self.det_embed(qt, embedder))
            raw_s = self.rel_gate(h_f).squeeze(-1) * 2.0

            s_comp = raw_s.masked_fill(~valid_tok, 0.0)
            s_pad = F.pad(s_comp, (2, 2), value=0.0)
            s_win = torch.stack(
                (
                    s_pad[:, 0:q_len],
                    s_pad[:, 1 : q_len + 1],
                    s_pad[:, 2 : q_len + 2],
                    s_pad[:, 3 : q_len + 3],
                    s_pad[:, 4 : q_len + 4],
                ),
                dim=-1,
            )
            local_win = F.softmax(s_win * 2.0, dim=-1)[..., 2]
            p_rel = torch.sigmoid(raw_s) * local_win * valid_tok.float()

            r_all = self.compute_relation_vectors(qt)
            p_rev = p_rel.flip(dims=[1])
            c_right = (p_rev.cumsum(dim=1) - p_rev).flip(dims=[1])
            total_rel = p_rel.sum(dim=1, keepdim=True)
            tau = self.slot_tau.float().clamp(0.15, 0.65)
            temp = self.active_temp.float().clamp(2.0, 16.0)

            for hop_idx in range(max_hops):
                slot_w = p_rel * torch.exp(-0.5 * ((c_right - float(hop_idx)) / tau).pow(2))
                w_norm = slot_w / slot_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
                r_hop = F.normalize(
                    torch.bmm(w_norm.unsqueeze(1), r_all).squeeze(1), dim=-1, eps=1e-6
                )
                active = (
                    total_rel.new_ones((n_flat, 1))
                    if hop_idx == 0
                    else torch.sigmoid(temp * (total_rel - (float(hop_idx) + 0.5)))
                )

                if hop_idx >= 1 and self.use_cleanup and cleanup_mode != "off":
                    sim = F.normalize(u, dim=-1, eps=1e-6) @ cb.t()
                    if cleanup_mode == "beta32":
                        u_read = F.softmax(sim * 32.0, dim=-1) @ cb
                    else:
                        max_sim = sim.max(dim=-1, keepdim=True).values
                        beta = self.hopfield_beta.float().clamp(2.0, 48.0)
                        v_snap = F.softmax(sim * beta, dim=-1) @ cb
                        conf_gate = torch.sigmoid(10.0 * (max_sim - 0.35))
                        g = torch.sigmoid(self.hopfield_gate.float()) * conf_gate
                        u_read = (1.0 - g) * u + g * v_snap
                else:
                    u_read = u

                v_hat = mem_read_fn(
                    u_read.view(bsz, n_q, self.d_model),
                    r_hop.view(bsz, n_q, self.d_model),
                ).float().reshape(n_flat, self.d_model)
                u = active * v_hat + (1.0 - active) * u

        out_u = u.view(bsz, n_q, self.d_model)
        if return_stats:
            return out_u, total_rel.view(bsz, n_q)
        return out_u


__all__.extend(
    [
        "DirectionalEntityALiBiBlock",
        "SyntaxInvariantProseBinder",
        "HopfieldLateralScanReaderV2",
    ]
)


# ---------------------------------------------------------------------------
# Stage-6 Continual Real-Prose BrainLM shared blocks (strictly additive)
# ---------------------------------------------------------------------------


class CausalSWABlock(nn.Module):
    """Pre-LN RoPE causal sliding-window Transformer block (FP32 float-masked attention)."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        mlp_ratio: float = 2.5,
        window: int | None = 128,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim {head_dim} must be even for RoPE")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.window = window

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_ratio=mlp_ratio)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        *,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        with torch.amp.autocast(x.device.type, enabled=False):
            x_f = x.float()
            bsz, seq_len, _ = x_f.shape
            h = self.norm1(x_f)
            qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

            t = torch.arange(pos_offset, pos_offset + seq_len, device=x.device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.float().to(x.device))
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()[None, None, :, :]
            sin = emb.sin()[None, None, :, :]
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            idx = torch.arange(seq_len, device=x.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
            valid = (diff >= 0) & (diff < self.window) if self.window is not None else (diff >= 0)
            mask = valid[None, None]
            if pad_mask is not None:
                mask = mask & (~pad_mask[:, None, None, :])
            diag = torch.eye(seq_len, device=x.device, dtype=torch.bool)[None, None]
            mask = mask | diag

            scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            scores = scores.masked_fill(~mask, -1e4)
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            x_f = x_f + self.out_proj(out)
            x_f = x_f + self.mlp(self.norm2(x_f))
        return x_f.to(dtype=x.dtype)


class MultiScaleEntorhinalEncoder(nn.Module):
    """Dual-branch causal entorhinal encoder: short local residual + episodic windowed branch."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_mem_heads: int = 4,
        d_kh: int = 64,
    ) -> None:
        super().__init__()
        if n_mem_heads < 2:
            raise ValueError(f"n_mem_heads must be >= 2, got {n_mem_heads}")
        self.d_model = d_model
        self.n_mem_heads = n_mem_heads
        self.d_kh = d_kh
        self.n_short = n_mem_heads // 2
        self.n_epi = n_mem_heads - self.n_short

        # Short local branch (with raw residual).
        self.conv_short = nn.Conv1d(d_model, d_model, kernel_size=3, padding=0)
        nn.init.normal_(self.conv_short.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.conv_short.bias)
        self.norm_s = RMSNorm(d_model)
        self.qk_short = nn.Linear(d_model, self.n_short * d_kh, bias=False)
        self.qd_short = nn.Linear(d_model, self.n_short * d_kh, bias=False)
        self.kd_short = nn.Linear(d_model, self.n_short * d_kh, bias=False)
        nn.init.normal_(self.qd_short.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.kd_short.weight, mean=0.0, std=0.01)

        # Episodic contextual branch (no raw residual).
        self.conv_epi = nn.Conv1d(d_model, d_model, kernel_size=8, padding=0)
        nn.init.normal_(self.conv_epi.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.conv_epi.bias)
        self.blk_epi = CausalSWABlock(d_model, n_heads, mlp_ratio=2.0, window=14)
        self.norm_e = RMSNorm(d_model)
        self.qk_epi = nn.Linear(d_model, self.n_epi * d_kh, bias=False)
        self.qd_epi = nn.Linear(d_model, self.n_epi * d_kh, bias=False)
        self.kd_epi = nn.Linear(d_model, self.n_epi * d_kh, bias=False)
        nn.init.normal_(self.qd_epi.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.kd_epi.weight, mean=0.0, std=0.01)

    def encode_branches(
        self, cue_in: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(cue_in.device.type, enabled=False):
            x = cue_in.float()
            xs = self.norm_s(x + self.conv_short(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2))
            xe = self.conv_epi(F.pad(x.transpose(1, 2), (7, 0))).transpose(1, 2)
            xe = self.norm_e(self.blk_epi(xe, pad_mask=pad_mask))
        return xs, xe

    def to_heads(
        self, hs: torch.Tensor, he: torch.Tensor, *, is_q: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(hs.device.type, enabled=False):
            hs_f = hs.float()
            he_f = he.float()
            bsz, seq_len, _ = hs_f.shape
            if is_q:
                ks = self.qk_short(hs_f) + self.qd_short(hs_f)
                ke = self.qk_epi(he_f) + self.qd_epi(he_f)
            else:
                ks = self.qk_short(hs_f) + self.kd_short(hs_f)
                ke = self.qk_epi(he_f) + self.kd_epi(he_f)
            kh = torch.cat(
                (
                    ks.view(bsz, seq_len, self.n_short, self.d_kh),
                    ke.view(bsz, seq_len, self.n_epi, self.d_kh),
                ),
                dim=2,
            )
            kh = F.normalize(kh, dim=-1, eps=1e-6)
            kf = F.normalize(kh.reshape(bsz, seq_len, self.n_mem_heads * self.d_kh), dim=-1, eps=1e-6)
        return kh, kf


class BaseLMBrainModel(nn.Module, ABC):
    """Unified streaming autoregressive LM contract for Stage-6 BrainLM models."""

    name: str = "base_lm"
    vocab_size: int = 4096
    pad_id: int = 0
    uses_full_context: bool = False
    supports_sleep_scaling: bool = False
    supports_hnet_probe: bool = False
    seg_len: int = 128

    @abstractmethod
    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        """Allocate initial per-stream LM memory state."""

    @abstractmethod
    def step_stream(
        self,
        tokens: torch.Tensor,
        mem_state: Any,
        *,
        sleep_steps: int = 2,
        commit: bool = True,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any, Dict[str, Any]]:
        """Process stream [B, L] returning (log_probs [B, L, V], aux_loss, new_mem_state, info)."""

    def forward_lm(
        self,
        tokens: torch.Tensor,
        *,
        sleep_steps: int = 2,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any, Dict[str, Any]]:
        mem_state = self.init_memory(tokens.shape[0], tokens.device)
        return self.step_stream(
            tokens, mem_state, sleep_steps=sleep_steps, commit=True, memory_enabled=memory_enabled
        )

    def sleep_consolidate(self, mem_state: Any, *, sleep_steps: int = 2) -> Any:
        return mem_state

    def generate(
        self,
        prompt_ids: torch.Tensor,
        mem_state: Any,
        *,
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        top_k: int = 20,
        eos_id: int | None = None,
        sleep_steps: int = 0,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, Any]:
        with torch.no_grad():
            cur = prompt_ids.clone()
            gen_list: list[torch.Tensor] = []
            for step in range(max_new_tokens):
                lp, _, _, _ = self.step_stream(
                    cur,
                    mem_state,
                    sleep_steps=(sleep_steps if step == 0 else 0),
                    commit=False,
                    memory_enabled=memory_enabled,
                )
                logits = lp[:, -1, :].float()
                if temperature <= 0.0:
                    next_tok = logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = logits / float(temperature)
                    k = min(max(int(top_k), 1), scaled.shape[-1])
                    thresh = torch.topk(scaled, k, dim=-1).values[:, -1:]
                    scaled = scaled.masked_fill(scaled < thresh, float("-inf"))
                    next_tok = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)
                gen_list.append(next_tok)
                cur = torch.cat((cur, next_tok), dim=1)
                if eos_id is not None and cur.shape[0] == 1 and int(next_tok.item()) == int(eos_id):
                    break
            gen_ids = (
                torch.cat(gen_list, dim=1)
                if gen_list
                else prompt_ids.new_empty((prompt_ids.shape[0], 0))
            )
        return gen_ids, mem_state


__all__.extend(
    [
        "CausalSWABlock",
        "MultiScaleEntorhinalEncoder",
        "BaseLMBrainModel",
    ]
)
