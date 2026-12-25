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
