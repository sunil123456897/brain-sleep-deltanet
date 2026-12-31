"""Scalable building blocks for BrainV2 (SleepDeltaNet).

Includes:
- RMSNorm, SwiGLU, RotaryEmbedding (dynamic offset for streaming)
- CausalAttentionLayer (full O(L) KV cache or sliding-window O(1) KV cache)
- GatedDeltaNetLayer (causal depthwise conv1d k=4 + decoupled erase/write WY chunkwise state)
- SleepNeocortexModule (strictly O(1) in L and V; zero O(V) codebook; SHY norm ceiling + adaptive sleep)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import dataclasses
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from brain_v2.kernels import chunk_gated_deltanet_wy


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_non_emb_params(model: nn.Module) -> int:
    emb_ids = set()
    if hasattr(model, "tok_emb"):
        emb_ids.add(id(model.tok_emb.weight))
    return sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) not in emb_ids)


def measure_state_bytes(obj: Any) -> int:
    """Recursively measure exact tensor storage bytes in a recurrent state tree (deduplicated)."""
    seen: set[int] = set()

    def _walk(x: Any) -> int:
        if torch.is_tensor(x):
            ptr = x.data_ptr()
            if ptr in seen:
                return 0
            seen.add(ptr)
            return x.numel() * x.element_size()
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            return sum(_walk(getattr(x, f.name)) for f in dataclasses.fields(x))
        if isinstance(x, Mapping):
            return sum(_walk(v) for v in x.values())
        if isinstance(x, Sequence) and not isinstance(x, (str, bytes, bytearray)):
            return sum(_walk(v) for v in x)
        return 0

    return _walk(obj)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class RotaryEmbedding(nn.Module):
    def __init__(self, d_head: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(self, seq_len: int, offset: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    return (xf * cos + _rotate_half(xf) * sin).to(orig_dtype)


@dataclass
class AttnState:
    k: torch.Tensor      # [B, H, L_past or W, d_head]
    v: torch.Tensor      # [B, H, L_past or W, d_head]
    pos_offset: int
    valid_len: int       # Valid entries at tail of [k, v]


class CausalAttentionLayer(nn.Module):
    """Causal RoPE attention supporting both full O(L) KV cache and sliding-window O(1) cache."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        d_ff: int,
        window: Optional[int] = None,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.window = window

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.rope = RotaryEmbedding(d_head, theta=rope_theta)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> AttnState:
        w = self.window if self.window is not None else 0
        return AttnState(
            k=torch.zeros((batch_size, self.n_heads, w, self.d_head), device=device, dtype=dtype),
            v=torch.zeros((batch_size, self.n_heads, w, self.d_head), device=device, dtype=dtype),
            pos_offset=0,
            valid_len=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[AttnState] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, AttnState]:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k_new = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v_new = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        pos_offset = 0 if state is None else state.pos_offset
        cos, sin = self.rope.get_cos_sin(seq_len, pos_offset, x.device)
        q = apply_rope(q, cos, sin)
        k_new = apply_rope(k_new, cos, sin)

        if self.window is None:
            if state is not None and state.valid_len > 0:
                k_all = torch.cat((state.k[:, :, -state.valid_len :, :].to(k_new.dtype), k_new), dim=2)
                v_all = torch.cat((state.v[:, :, -state.valid_len :, :].to(v_new.dtype), v_new), dim=2)
                past_len = state.valid_len
                q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)[:, None]
                k_pos = torch.arange(0, past_len + seq_len, device=x.device)[None, :]
                attn_mask = k_pos <= q_pos
                out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
            else:
                k_all = k_new
                v_all = v_new
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
            new_state = AttnState(
                k=k_all.detach(),
                v=v_all.detach(),
                pos_offset=pos_offset + seq_len,
                valid_len=int(k_all.shape[2]),
            )
        else:
            w = self.window
            if state is not None and state.valid_len > 0:
                past_k = state.k.to(k_new.dtype)
                past_v = state.v.to(v_new.dtype)
                past_len = w
                past_valid = state.valid_len
                k_all = torch.cat((past_k, k_new), dim=2)
                v_all = torch.cat((past_v, v_new), dim=2)
            else:
                past_len = 0
                past_valid = 0
                k_all = k_new
                v_all = v_new

            tot_k = k_all.shape[2]
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)[:, None]
            k_pos = torch.arange(0, tot_k, device=x.device)[None, :]
            min_valid_k = past_len - past_valid
            attn_mask = (k_pos <= q_pos) & ((q_pos - k_pos) < w) & (k_pos >= min_valid_k)
            if pad_mask is not None:
                k_pad = torch.cat(
                    (torch.zeros((bsz, past_len), device=x.device, dtype=torch.bool), pad_mask),
                    dim=1,
                )
                m = attn_mask[None, None, :, :].expand(bsz, 1, seq_len, tot_k) & (~k_pad[:, None, None, :])
                diag_idx = q_pos.squeeze(-1)
                eye_pad = F.one_hot(diag_idx, num_classes=tot_k).bool()[None, None, :, :]
                attn_mask = m | eye_pad
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)

            if tot_k >= w:
                carry_k = k_all[:, :, -w:, :].detach()
                carry_v = v_all[:, :, -w:, :].detach()
            else:
                pad_n = w - tot_k
                carry_k = F.pad(k_all, (0, 0, pad_n, 0)).detach()
                carry_v = F.pad(v_all, (0, 0, pad_n, 0)).detach()
            new_valid = min(w, past_valid + seq_len)

            new_state = AttnState(
                k=carry_k,
                v=carry_v,
                pos_offset=pos_offset + seq_len,
                valid_len=new_valid,
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x, new_state


@dataclass
class DeltaNetState:
    s: torch.Tensor           # [B, H, d_k, d_v] FP32
    conv_state: torch.Tensor  # [B, D, 3]


class GatedDeltaNetLayer(nn.Module):
    """DeltaNet-2 style chunkwise Gated DeltaNet layer with causal depthwise conv1d (k=4).

    Decoupled per-head log-decay g_t <= 0 and write step beta_t in (0, 2).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        d_ff: int,
        chunk_size: int = 64,
        kernel_backend: str = "wy_pytorch",
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        self.kernel_backend = kernel_backend
        self.conv_kernel = conv_kernel

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_out_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=conv_kernel, groups=d_model, bias=True, padding=0
        )
        self.a_proj = nn.Linear(d_model, n_heads, bias=True)
        self.b_proj = nn.Linear(d_model, n_heads, bias=True)
        init_log_a = torch.linspace(-2.8, -0.5, n_heads, dtype=torch.float32)
        self.A_log = nn.Parameter(init_log_a)
        nn.init.constant_(self.a_proj.bias, -2.0)
        nn.init.constant_(self.b_proj.bias, -0.5)

        self.out_norm = RMSNorm(d_head)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> DeltaNetState:
        return DeltaNetState(
            s=torch.zeros((batch_size, self.n_heads, self.d_head, self.d_head), device=device, dtype=torch.float32),
            conv_state=torch.zeros((batch_size, self.d_model, self.conv_kernel - 1), device=device, dtype=dtype),
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[DeltaNetState] = None,
        pad_mask: Optional[torch.Tensor] = None,
        detach_conv: bool = True,
    ) -> Tuple[torch.Tensor, DeltaNetState]:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)

        ht = h.transpose(1, 2)  # [B, D, L]
        if state is None:
            conv_prev = ht.new_zeros((bsz, self.d_model, self.conv_kernel - 1))
            s_init = None
        else:
            conv_prev = state.conv_state.to(ht.dtype)
            s_init = state.s

        conv_in = torch.cat((conv_prev, ht), dim=2)
        x_c = F.silu(self.conv(conv_in)).transpose(1, 2)
        tail_conv = conv_in[:, :, -(self.conv_kernel - 1) :]
        new_conv_state = tail_conv.detach() if detach_conv else tail_conv

        q_raw = self.q_proj(x_c).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k_raw = self.k_proj(x_c).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v_raw = F.silu(self.v_proj(x_c)).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        q = F.normalize(q_raw.float(), dim=-1, eps=1e-6)
        k = F.normalize(k_raw.float(), dim=-1, eps=1e-6)
        v = v_raw.float()

        g = (-F.softplus(self.a_proj(x_c).float()) * torch.exp(self.A_log.float())).transpose(1, 2)
        beta = (2.0 * torch.sigmoid(self.b_proj(x_c).float())).transpose(1, 2)

        if pad_mask is not None:
            pm = pad_mask.unsqueeze(1)
            g = g.masked_fill(pm, 0.0)
            beta = beta.masked_fill(pm, 0.0)

        o_raw, s_new = chunk_gated_deltanet_wy(
            q, k, v, beta, g,
            initial_state=s_init,
            chunk_size=self.chunk_size,
            backend=self.kernel_backend,
        )
        o_norm = self.out_norm(o_raw.to(x.dtype))
        o_flat = o_norm.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        o_gated = o_flat * torch.sigmoid(self.g_out_proj(h))
        x = x + self.o_proj(o_gated)
        x = x + self.ffn(self.norm2(x))
        return x, DeltaNetState(s=s_new, conv_state=new_conv_state)


@dataclass
class SleepDeltaNetState:
    """Strictly O(1)-in-L and O(1)-in-V native in-layer dual-timescale state for BrainV3."""

    s_fast: torch.Tensor       # [B, H, d_k, d_v] FP32
    conv_state: torch.Tensor   # [B, D, 3]
    s_slow: torch.Tensor       # [B, H, d_k, d_v] FP32
    buf_k: torch.Tensor        # [B, K_buf, H, d_k] FP32
    buf_v: torch.Tensor        # [B, K_buf, H, d_v] FP32 (unit norm per head)
    buf_sal: torch.Tensor      # [B, K_buf, H] FP32
    tokens_since_sleep: int
    has_slow_written: bool


class SleepGatedDeltaNetLayer(nn.Module):
    """BrainV3 native dual-timescale GatedDeltaNet layer with in-layer SWS+REM sleep.

    Replaces the external 1-layer sidecar with a slow consolidated matrix S_slow directly inside
    the layer, sharing q, k, v, conv, g_out, o_proj, and SwiGLU. S_fast runs in 1 parallel WY pass
    over the full sequence L; S_slow consolidates salient unit-norm (k, v) traces every macro_seg
    tokens via Gershgorin-preconditioned SWS+REM cycles under a per-head SHY Frobenius cap.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        d_ff: int,
        chunk_size: int = 64,
        kernel_backend: str = "wy_pytorch",
        conv_kernel: int = 4,
        buf_seg: int = 256,
        macro_seg: int = 512,
        k_buf: int = 48,
        n_extract: int = 24,
        norm_cap_head: float = 6.0,
        sleep_tol: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        self.kernel_backend = kernel_backend
        self.conv_kernel = conv_kernel
        self.buf_seg = min(buf_seg, macro_seg)
        self.macro_seg = macro_seg
        self.k_buf = k_buf
        self.n_extract = n_extract
        self.norm_cap_head = float(norm_cap_head)
        self.sleep_tol = float(sleep_tol)

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_out_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=conv_kernel, groups=d_model, bias=True, padding=0
        )
        # Slightly faster working-memory decay for S_fast so S_slow owns long-term consolidation.
        self.a_proj = nn.Linear(d_model, n_heads, bias=True)
        self.b_proj = nn.Linear(d_model, n_heads, bias=True)
        self.A_log = nn.Parameter(torch.linspace(-1.8, -0.2, n_heads, dtype=torch.float32))
        nn.init.constant_(self.a_proj.bias, -1.2)
        nn.init.constant_(self.b_proj.bias, -0.5)

        self.out_norm = RMSNorm(d_head)
        self.slow_out_norm = RMSNorm(d_head)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

        # Tiny native sleep parameters (~3.2k params/layer at d_model=320, n_heads=5).
        self.sal_proj = nn.Linear(d_model, n_heads, bias=True)
        self.slow_mix_gate = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.sal_proj.bias, -0.5)
        nn.init.zeros_(self.slow_mix_gate.bias)

        self.slow_decay_logit = nn.Parameter(torch.tensor(-5.0, dtype=torch.float32))
        self.buf_decay_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.lr_sws_raw = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        self.lr_rem_raw = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))

        # Telemetry buffer (non-persistent, updated in eval mode when measuring mix share).
        self._last_mix_mean: Optional[float] = None

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> SleepDeltaNetState:
        return SleepDeltaNetState(
            s_fast=torch.zeros((batch_size, self.n_heads, self.d_head, self.d_head), device=device, dtype=torch.float32),
            conv_state=torch.zeros((batch_size, self.d_model, self.conv_kernel - 1), device=device, dtype=dtype),
            s_slow=torch.zeros((batch_size, self.n_heads, self.d_head, self.d_head), device=device, dtype=torch.float32),
            buf_k=torch.zeros((batch_size, self.k_buf, self.n_heads, self.d_head), device=device, dtype=torch.float32),
            buf_v=torch.zeros((batch_size, self.k_buf, self.n_heads, self.d_head), device=device, dtype=torch.float32),
            buf_sal=torch.zeros((batch_size, self.k_buf, self.n_heads), device=device, dtype=torch.float32),
            tokens_since_sleep=0,
            has_slow_written=False,
        )

    def _apply_shy_cap(self, s_slow: torch.Tensor) -> torch.Tensor:
        h_norm = s_slow.flatten(-2).norm(dim=-1, keepdim=False)  # [B, H]
        scale = (self.norm_cap_head / h_norm.clamp_min(self.norm_cap_head)).unsqueeze(-1).unsqueeze(-1)
        return s_slow * scale

    def _gershgorin_write(
        self,
        s_slow: torch.Tensor,
        kh: torch.Tensor,
        vh: torch.Tensor,
        sal: torch.Tensor,
        gram_h: torch.Tensor,
        lr_eff: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pred = torch.einsum("bkhd,bhdc->bkhc", kh, s_slow)
        err = (vh - pred) * sal.unsqueeze(-1)
        g_row = (gram_h * sal.permute(0, 2, 1).unsqueeze(2)).sum(dim=-1).clamp_min(1.0)  # [B, H, K]
        err_scaled = err / g_row.transpose(1, 2).unsqueeze(-1)
        delta = torch.einsum("bkhd,bkhc->bhdc", kh, err_scaled)
        return self._apply_shy_cap(s_slow + lr_eff * delta), pred

    def _weighted_residual_err(
        self,
        s_slow: torch.Tensor,
        buf_k: torch.Tensor,
        buf_v: torch.Tensor,
        buf_sal: torch.Tensor,
    ) -> torch.Tensor:
        pred = torch.einsum("bkhd,bhdc->bkhc", buf_k, s_slow)
        sq = (buf_v - pred).pow(2).sum(dim=-1)  # [B, K, H]
        denom = buf_sal.sum(dim=1).clamp_min(1e-6)  # [B, H]
        return ((sq * buf_sal).sum(dim=1) / denom).mean()

    def _sleep_core(
        self,
        s_slow_in: torch.Tensor,
        buf_k: torch.Tensor,
        buf_v: torch.Tensor,
        buf_sal: torch.Tensor,
        *,
        n_sleep: int,
    ) -> torch.Tensor:
        with torch.amp.autocast(s_slow_in.device.type, enabled=False):
            s_slow = s_slow_in.float()
            slow_decay = torch.sigmoid(self.slow_decay_logit.float()) * 0.05
            lr_sws = torch.sigmoid(self.lr_sws_raw.float()) * 1.1
            lr_rem = torch.sigmoid(self.lr_rem_raw.float()) * 1.1
            gram_all = torch.einsum("bihd,bjhd->bhij", buf_k, buf_k).abs()
            k_rem = max(1, self.k_buf // 2)

            for _ in range(n_sleep):
                s_slow = (1.0 - slow_decay) * s_slow
                s_slow, pred = self._gershgorin_write(s_slow, buf_k, buf_v, buf_sal, gram_all, lr_sws)

                err_norm = (pred - buf_v).norm(dim=-1) * buf_sal  # [B, K, H]
                rem_idx = torch.topk(err_norm.mean(dim=-1), k=k_rem, dim=1).indices
                idx_kv = rem_idx[:, :, None, None].expand(-1, -1, self.n_heads, self.d_head)
                idx_s = rem_idx[:, :, None].expand(-1, -1, self.n_heads)
                rem_k = buf_k.gather(1, idx_kv)
                rem_v = buf_v.gather(1, idx_kv)
                rem_sal = buf_sal.gather(1, idx_s)
                gram_rem = torch.einsum("bihd,bjhd->bhij", rem_k, rem_k).abs()
                s_slow, _ = self._gershgorin_write(s_slow, rem_k, rem_v, rem_sal, gram_rem, lr_rem)
        return s_slow

    def sleep_consolidate_layer(
        self,
        state: SleepDeltaNetState,
        *,
        max_sleep_steps: int = 8,
        tol: Optional[float] = None,
        adaptive: bool = True,
    ) -> Tuple[SleepDeltaNetState, Dict[str, Any]]:
        max_s = max(int(max_sleep_steps), 0)
        eff_tol = self.sleep_tol if tol is None else float(tol)
        if max_s == 0:
            max_h = float(state.s_slow.float().flatten(-2).norm(dim=-1).max().item())
            return state, {"steps_run": 0, "err_trace": [], "max_head_norm": max_h}

        s_slow = state.s_slow.detach().float()
        buf_k = state.buf_k.detach().float()
        buf_v = state.buf_v.detach().float()
        buf_sal = state.buf_sal.detach().float()
        err_trace: list[float] = []
        steps_run = 0
        with torch.no_grad():
            for s in range(max_s):
                s_slow = self._sleep_core(s_slow, buf_k, buf_v, buf_sal, n_sleep=1)
                steps_run = s + 1
                ev = float(self._weighted_residual_err(s_slow, buf_k, buf_v, buf_sal).item())
                err_trace.append(ev)
                if adaptive and s >= 1:
                    prev_e = err_trace[-2]
                    if (prev_e - ev) / (prev_e + 1e-6) < eff_tol:
                        break
        max_h = float(s_slow.flatten(-2).norm(dim=-1).max().item())
        new_state = SleepDeltaNetState(
            s_fast=state.s_fast.clone(),
            conv_state=state.conv_state.clone(),
            s_slow=s_slow,
            buf_k=state.buf_k.clone(),
            buf_v=state.buf_v.clone(),
            buf_sal=state.buf_sal.clone(),
            tokens_since_sleep=0,
            has_slow_written=True,
        )
        return new_state, {"steps_run": steps_run, "err_trace": err_trace, "max_head_norm": max_h}

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[SleepDeltaNetState] = None,
        pad_mask: Optional[torch.Tensor] = None,
        *,
        commit: bool = True,
        commit_last: bool = True,
        sleep_steps: int = 2,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, SleepDeltaNetState]:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        ht = h.transpose(1, 2)
        if state is None:
            conv_prev = ht.new_zeros((bsz, self.d_model, self.conv_kernel - 1))
            s_fast_init = None
            s_slow = x.new_zeros((bsz, self.n_heads, self.d_head, self.d_head), dtype=torch.float32)
            buf_k = x.new_zeros((bsz, self.k_buf, self.n_heads, self.d_head), dtype=torch.float32)
            buf_v = x.new_zeros((bsz, self.k_buf, self.n_heads, self.d_head), dtype=torch.float32)
            buf_sal = x.new_zeros((bsz, self.k_buf, self.n_heads), dtype=torch.float32)
            toks_since = 0
            slow_populated = False
        else:
            conv_prev = state.conv_state.to(ht.dtype)
            s_fast_init = state.s_fast
            s_slow = state.s_slow.float()
            buf_k = state.buf_k.float()
            buf_v = state.buf_v.float()
            buf_sal = state.buf_sal.float()
            toks_since = state.tokens_since_sleep
            slow_populated = bool(state.has_slow_written)

        conv_in = torch.cat((conv_prev, ht), dim=2)
        x_c = F.silu(self.conv(conv_in)).transpose(1, 2)
        new_conv_state = conv_in[:, :, -(self.conv_kernel - 1) :].detach()

        q_raw = self.q_proj(x_c).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k_raw = self.k_proj(x_c).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v_raw = F.silu(self.v_proj(x_c)).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        q = F.normalize(q_raw.float(), dim=-1, eps=1e-6)
        k = F.normalize(k_raw.float(), dim=-1, eps=1e-6)
        v = v_raw.float()
        v_unit = F.normalize(v, dim=-1, eps=1e-6)  # [B, H, L, d_v]

        g = (-F.softplus(self.a_proj(x_c).float()) * torch.exp(self.A_log.float())).transpose(1, 2)
        beta = (2.0 * torch.sigmoid(self.b_proj(x_c).float())).transpose(1, 2)
        if pad_mask is not None:
            pm = pad_mask.unsqueeze(1)
            g = g.masked_fill(pm, 0.0)
            beta = beta.masked_fill(pm, 0.0)

        # 1. Full-sequence parallel WY pass for fast working memory S_fast.
        o_fast, s_fast_new = chunk_gated_deltanet_wy(
            q, k, v, beta, g,
            initial_state=s_fast_init,
            chunk_size=self.chunk_size,
            backend=self.kernel_backend,
        )
        o_fast_norm = self.out_norm(o_fast.to(x.dtype))  # [B, H, L, d_head]

        sal_all = torch.sigmoid(self.sal_proj(x_c).float())  # [B, L, H]
        if pad_mask is not None:
            sal_all = sal_all.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        mix_logits_all = self.slow_mix_gate(x_c).float().transpose(1, 2).unsqueeze(-1)  # [B, H, L, 1]

        # 2. Lightweight macro-segment read/consolidate loop for native slow memory S_slow.
        o_chunks: list[torch.Tensor] = []
        mix_vals: list[float] = []
        n_sleep = max(int(sleep_steps), 0)
        k_t = k.transpose(1, 2)      # [B, L, H, d_k]
        v_unit_t = v_unit.transpose(1, 2)  # [B, L, H, d_v]

        for start in range(0, seq_len, self.buf_seg):
            end = min(start + self.buf_seg, seq_len)
            cur_len = end - start
            o_f_c = o_fast_norm[:, :, start:end]

            if memory_enabled and slow_populated:
                with torch.amp.autocast(x.device.type, enabled=False):
                    o_s_c = torch.einsum("bhld,bhdc->bhlc", q[:, :, start:end], s_slow.float())
                    o_s_norm = self.slow_out_norm(o_s_c.to(x.dtype)).float()
                    s_norm_h = s_slow.float().flatten(-2).norm(dim=-1)  # [B, H]
                    has_slow = torch.tanh(s_norm_h * 0.5)[:, :, None, None]
                    mix_c = torch.sigmoid(mix_logits_all[:, :, start:end]) * has_slow
                    o_blend_c = ((1.0 - mix_c) * o_f_c.float() + mix_c * o_s_norm).to(x.dtype)
                    if not self.training:
                        mix_vals.append(float(mix_c.mean().item()))
            else:
                o_blend_c = o_f_c
            o_chunks.append(o_blend_c)

            is_last_seg = end >= seq_len
            if commit and (commit_last or not is_last_seg):
                with torch.amp.autocast(x.device.type, enabled=False):
                    sal_c = sal_all[:, start:end]  # [B, cur_len, H]
                    k_ext = min(self.n_extract, cur_len)
                    top_idx = torch.topk(sal_c.mean(dim=-1), k=k_ext, dim=1).indices
                    idx_kv = top_idx[:, :, None, None].expand(-1, -1, self.n_heads, self.d_head)
                    idx_s = top_idx[:, :, None].expand(-1, -1, self.n_heads)
                    cand_k = k_t[:, start:end].gather(1, idx_kv)
                    cand_v = v_unit_t[:, start:end].gather(1, idx_kv)
                    cand_sal = sal_c.gather(1, idx_s)

                    buf_decay = torch.sigmoid(self.buf_decay_logit.float())
                    pool_k = torch.cat((buf_k, cand_k), dim=1)
                    pool_v = torch.cat((buf_v, cand_v), dim=1)
                    pool_sal = torch.cat((buf_sal * buf_decay, cand_sal), dim=1)
                    keep_idx = torch.topk(pool_sal.mean(dim=-1), k=self.k_buf, dim=1).indices
                    idx_kkv = keep_idx[:, :, None, None].expand(-1, -1, self.n_heads, self.d_head)
                    idx_ks = keep_idx[:, :, None].expand(-1, -1, self.n_heads)
                    buf_k = pool_k.gather(1, idx_kkv)
                    buf_v = pool_v.gather(1, idx_kkv)
                    buf_sal = pool_sal.gather(1, idx_ks)

                    toks_since += cur_len
                    if toks_since >= self.macro_seg:
                        if n_sleep > 0:
                            if self.training and torch.is_grad_enabled():
                                def _sleep_fn(*args: torch.Tensor):
                                    return self._sleep_core(*args, n_sleep=n_sleep)

                                s_slow = checkpoint(_sleep_fn, s_slow, buf_k, buf_v, buf_sal, use_reentrant=False)
                            else:
                                s_slow = self._sleep_core(s_slow, buf_k, buf_v, buf_sal, n_sleep=n_sleep)
                            slow_populated = True
                        toks_since = 0

        if not self.training:
            self._last_mix_mean = (sum(mix_vals) / len(mix_vals)) if mix_vals else 0.0

        o_all = torch.cat(o_chunks, dim=2) if len(o_chunks) > 1 else o_chunks[0]
        o_flat = o_all.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        o_gated = o_flat * torch.sigmoid(self.g_out_proj(h))
        x = x + self.o_proj(o_gated)
        x = x + self.ffn(self.norm2(x))

        if commit:
            new_state = SleepDeltaNetState(
                s_fast=s_fast_new,
                conv_state=new_conv_state,
                s_slow=s_slow,
                buf_k=buf_k,
                buf_v=buf_v,
                buf_sal=buf_sal,
                tokens_since_sleep=toks_since,
                has_slow_written=slow_populated,
            )
        else:
            new_state = state if state is not None else self.init_state(bsz, x.device, x.dtype)
        return x, new_state


class ResidualSleepGatedDeltaNetLayer(SleepGatedDeltaNetLayer):
    """BrainV3.5 native in-layer sleep addressing all 3 Stage-11 forensic bottlenecks.

    1. Exact WY working-memory surprise salience (zero O(V) cost): scores every token by
       z-standardized ||e_t|| where e_t = v_t - exp(g_t) * (k_t @ S_fast_{t-1}) comes directly
       from the WY solver's u_tilde / beta.
    2. Orthogonal innovation consolidation + per-head read adapter: consolidates normalized
       fast-memory prediction residuals e_unit instead of raw v_unit, and applies a per-head
       d_head x d_head readout adapter so S_slow can occupy the subspace complementary to S_fast.
    3. Zero-dilution additive residual readout: o_out = o_fast_norm + mix_c * slow_out_norm(o_s),
       preserving 100% direct gradient flow and crispness of S_fast.
    4. Verified sleep step (anti-degradation rollback): commits a SWS+REM sleep update per batch
       item only when weighted buffer residual error strictly decreases.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Initialize additive residual gate & norm cleanly so S_fast starts unperturbed.
        nn.init.constant_(self.slow_mix_gate.bias, -1.0)
        with torch.no_grad():
            self.slow_out_norm.weight.fill_(0.35)
        self.surp_gain_raw = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))
        self.slow_read_w = nn.Parameter(
            torch.eye(self.d_head, dtype=torch.float32).unsqueeze(0).repeat(self.n_heads, 1, 1)
        )
        self._last_sal_std: Optional[float] = None
        self._last_accept_rate: Optional[float] = None

    def _per_batch_residual_err(
        self,
        s_slow: torch.Tensor,
        buf_k: torch.Tensor,
        buf_v: torch.Tensor,
        buf_sal: torch.Tensor,
    ) -> torch.Tensor:
        pred = torch.einsum("bkhd,bhdc->bkhc", buf_k, s_slow)
        sq = (buf_v - pred).pow(2).sum(dim=-1)  # [B, K, H]
        denom = buf_sal.sum(dim=1).clamp_min(1e-6)  # [B, H]
        return ((sq * buf_sal).sum(dim=1) / denom).mean(dim=-1)  # [B]

    def _sleep_core(
        self,
        s_slow_in: torch.Tensor,
        buf_k: torch.Tensor,
        buf_v: torch.Tensor,
        buf_sal: torch.Tensor,
        *,
        n_sleep: int,
    ) -> torch.Tensor:
        with torch.amp.autocast(s_slow_in.device.type, enabled=False):
            s_slow = s_slow_in.float()
            slow_decay = torch.sigmoid(self.slow_decay_logit.float()) * 0.05
            lr_sws = torch.sigmoid(self.lr_sws_raw.float()) * 1.1
            lr_rem = torch.sigmoid(self.lr_rem_raw.float()) * 1.1
            gram_all = torch.einsum("bihd,bjhd->bhij", buf_k, buf_k).abs()
            k_rem = max(1, self.k_buf // 2)
            accept_sum = 0.0

            for _ in range(n_sleep):
                err_before = self._per_batch_residual_err(s_slow, buf_k, buf_v, buf_sal).detach()
                s_cand = (1.0 - slow_decay) * s_slow
                s_cand, pred = self._gershgorin_write(s_cand, buf_k, buf_v, buf_sal, gram_all, lr_sws)

                err_norm = (pred - buf_v).norm(dim=-1) * buf_sal  # [B, K, H]
                rem_idx = torch.topk(err_norm.mean(dim=-1), k=k_rem, dim=1).indices
                idx_kv = rem_idx[:, :, None, None].expand(-1, -1, self.n_heads, self.d_head)
                idx_s = rem_idx[:, :, None].expand(-1, -1, self.n_heads)
                rem_k = buf_k.gather(1, idx_kv)
                rem_v = buf_v.gather(1, idx_kv)
                rem_sal = buf_sal.gather(1, idx_s)
                gram_rem = torch.einsum("bihd,bjhd->bhij", rem_k, rem_k).abs()
                s_cand, _ = self._gershgorin_write(s_cand, rem_k, rem_v, rem_sal, gram_rem, lr_rem)

                err_after = self._per_batch_residual_err(s_cand, buf_k, buf_v, buf_sal).detach()
                # Verified consolidation rollback: only accept steps that strictly improve buffer fit.
                keep = (err_after < err_before).view(-1, 1, 1, 1)
                s_slow = torch.where(keep, s_cand, s_slow)
                if not self.training:
                    accept_sum += float(keep.float().mean().item())

            if not self.training and n_sleep > 0:
                self._last_accept_rate = accept_sum / float(n_sleep)
        return s_slow

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[SleepDeltaNetState] = None,
        pad_mask: Optional[torch.Tensor] = None,
        *,
        commit: bool = True,
        commit_last: bool = True,
        sleep_steps: int = 2,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, SleepDeltaNetState]:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        ht = h.transpose(1, 2)
        if state is None:
            conv_prev = ht.new_zeros((bsz, self.d_model, self.conv_kernel - 1))
            s_fast_init = None
            s_slow = x.new_zeros((bsz, self.n_heads, self.d_head, self.d_head), dtype=torch.float32)
            buf_k = x.new_zeros((bsz, self.k_buf, self.n_heads, self.d_head), dtype=torch.float32)
            buf_v = x.new_zeros((bsz, self.k_buf, self.n_heads, self.d_head), dtype=torch.float32)
            buf_sal = x.new_zeros((bsz, self.k_buf, self.n_heads), dtype=torch.float32)
            toks_since = 0
            slow_populated = False
        else:
            conv_prev = state.conv_state.to(ht.dtype)
            s_fast_init = state.s_fast
            s_slow = state.s_slow.float()
            buf_k = state.buf_k.float()
            buf_v = state.buf_v.float()
            buf_sal = state.buf_sal.float()
            toks_since = state.tokens_since_sleep
            slow_populated = bool(state.has_slow_written)

        conv_in = torch.cat((conv_prev, ht), dim=2)
        x_c = F.silu(self.conv(conv_in)).transpose(1, 2)
        new_conv_state = conv_in[:, :, -(self.conv_kernel - 1) :].detach()

        q_raw = self.q_proj(x_c).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k_raw = self.k_proj(x_c).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v_raw = F.silu(self.v_proj(x_c)).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        q = F.normalize(q_raw.float(), dim=-1, eps=1e-6)
        k = F.normalize(k_raw.float(), dim=-1, eps=1e-6)
        v = v_raw.float()

        g = (-F.softplus(self.a_proj(x_c).float()) * torch.exp(self.A_log.float())).transpose(1, 2)
        beta = (2.0 * torch.sigmoid(self.b_proj(x_c).float())).transpose(1, 2)
        if pad_mask is not None:
            pm = pad_mask.unsqueeze(1)
            g = g.masked_fill(pm, 0.0)
            beta = beta.masked_fill(pm, 0.0)

        # 1. Parallel WY pass returning exact pre-write innovation residual e_t = v_t - alpha_t * (k_t @ S_{t-1}).
        o_fast, s_fast_new, err_pre = chunk_gated_deltanet_wy(
            q, k, v, beta, g,
            initial_state=s_fast_init,
            chunk_size=self.chunk_size,
            backend=self.kernel_backend,
            return_err=True,
        )
        o_fast_norm = self.out_norm(o_fast.to(x.dtype))  # [B, H, L, d_head]

        # Exact innovation direction & surprise magnitude (zero O(V) cost, strictly causal).
        e_unit = F.normalize(err_pre, dim=-1, eps=1e-6)  # [B, H, L, d_v]
        surp_all = err_pre.detach().norm(dim=-1).transpose(1, 2)  # [B, L, H]
        sal_logits_all = self.sal_proj(x_c).float()  # [B, L, H]
        mix_logits_all = self.slow_mix_gate(x_c).float().transpose(1, 2).unsqueeze(-1)  # [B, H, L, 1]
        surp_gain = F.softplus(self.surp_gain_raw.float())

        # 2. Macro-segment additive residual read & verified sleep consolidation.
        o_chunks: list[torch.Tensor] = []
        mix_vals: list[float] = []
        sal_stds: list[float] = []
        n_sleep = max(int(sleep_steps), 0)
        k_t = k.transpose(1, 2)            # [B, L, H, d_k]
        e_unit_t = e_unit.transpose(1, 2)  # [B, L, H, d_v]

        for start in range(0, seq_len, self.buf_seg):
            end = min(start + self.buf_seg, seq_len)
            cur_len = end - start
            o_f_c = o_fast_norm[:, :, start:end]

            if memory_enabled and slow_populated:
                with torch.amp.autocast(x.device.type, enabled=False):
                    o_s_c = torch.einsum("bhld,bhdc->bhlc", q[:, :, start:end], s_slow.float())
                    o_s_proj = torch.einsum("bhlc,hcd->bhld", o_s_c, self.slow_read_w.float())
                    o_s_norm = self.slow_out_norm(o_s_proj.to(x.dtype)).float()
                    s_norm_h = s_slow.float().flatten(-2).norm(dim=-1)  # [B, H]
                    has_slow = torch.tanh(s_norm_h * 0.5)[:, :, None, None]
                    mix_c = torch.sigmoid(mix_logits_all[:, :, start:end]) * has_slow
                    # Zero-dilution additive residual: S_fast keeps full 1.0 weight.
                    o_blend_c = (o_f_c.float() + mix_c * o_s_norm).to(x.dtype)
                    if not self.training:
                        mix_vals.append(float(mix_c.mean().item()))
            else:
                o_blend_c = o_f_c
            o_chunks.append(o_blend_c)

            is_last_seg = end >= seq_len
            if commit and (commit_last or not is_last_seg):
                with torch.amp.autocast(x.device.type, enabled=False):
                    surp_c = surp_all[:, start:end]
                    if pad_mask is not None:
                        seg_pm = pad_mask[:, start:end].unsqueeze(-1)
                        surp_c = surp_c.masked_fill(seg_pm, 0.0)
                    s_mean = surp_c.mean(dim=1, keepdim=True)
                    s_std = surp_c.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-3)
                    surp_z = ((surp_c - s_mean) / s_std).clamp(-3.0, 4.0)
                    sal_c = torch.sigmoid(sal_logits_all[:, start:end] + surp_gain * surp_z)
                    if pad_mask is not None:
                        sal_c = sal_c.masked_fill(pad_mask[:, start:end].unsqueeze(-1), 0.0)
                    if not self.training:
                        sal_stds.append(float(sal_c.std(unbiased=False).item()))

                    k_ext = min(self.n_extract, cur_len)
                    top_idx = torch.topk(sal_c.mean(dim=-1), k=k_ext, dim=1).indices
                    idx_kv = top_idx[:, :, None, None].expand(-1, -1, self.n_heads, self.d_head)
                    idx_s = top_idx[:, :, None].expand(-1, -1, self.n_heads)
                    cand_k = k_t[:, start:end].gather(1, idx_kv)
                    cand_v = e_unit_t[:, start:end].gather(1, idx_kv)
                    cand_sal = sal_c.gather(1, idx_s)

                    buf_decay = torch.sigmoid(self.buf_decay_logit.float())
                    pool_k = torch.cat((buf_k, cand_k), dim=1)
                    pool_v = torch.cat((buf_v, cand_v), dim=1)
                    pool_sal = torch.cat((buf_sal * buf_decay, cand_sal), dim=1)
                    keep_idx = torch.topk(pool_sal.mean(dim=-1), k=self.k_buf, dim=1).indices
                    idx_kkv = keep_idx[:, :, None, None].expand(-1, -1, self.n_heads, self.d_head)
                    idx_ks = keep_idx[:, :, None].expand(-1, -1, self.n_heads)
                    buf_k = pool_k.gather(1, idx_kkv)
                    buf_v = pool_v.gather(1, idx_kkv)
                    buf_sal = pool_sal.gather(1, idx_ks)

                    toks_since += cur_len
                    if toks_since >= self.macro_seg:
                        if n_sleep > 0:
                            if self.training and torch.is_grad_enabled():
                                def _sleep_fn(*args: torch.Tensor):
                                    return self._sleep_core(*args, n_sleep=n_sleep)

                                s_slow = checkpoint(_sleep_fn, s_slow, buf_k, buf_v, buf_sal, use_reentrant=False)
                            else:
                                s_slow = self._sleep_core(s_slow, buf_k, buf_v, buf_sal, n_sleep=n_sleep)
                            slow_populated = True
                        toks_since = 0

        if not self.training:
            self._last_mix_mean = (sum(mix_vals) / len(mix_vals)) if mix_vals else 0.0
            self._last_sal_std = (sum(sal_stds) / len(sal_stds)) if sal_stds else 0.0

        o_all = torch.cat(o_chunks, dim=2) if len(o_chunks) > 1 else o_chunks[0]
        o_flat = o_all.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        o_gated = o_flat * torch.sigmoid(self.g_out_proj(h))
        x = x + self.o_proj(o_gated)
        x = x + self.ffn(self.norm2(x))

        if commit:
            new_state = SleepDeltaNetState(
                s_fast=s_fast_new,
                conv_state=new_conv_state,
                s_slow=s_slow,
                buf_k=buf_k,
                buf_v=buf_v,
                buf_sal=buf_sal,
                tokens_since_sleep=toks_since,
                has_slow_written=slow_populated,
            )
        else:
            new_state = state if state is not None else self.init_state(bsz, x.device, x.dtype)
        return x, new_state


class SparseDGRouter(nn.Module):
    """Frozen orthogonal sparse Dentate Gyrus expansion + trainable top-2 pattern-separation gate."""

    def __init__(
        self,
        d_in: int,
        n_experts: int = 16,
        expansion: int = 2,
        sparse_k: int = 64,
        seed: int = 20260701,
    ) -> None:
        super().__init__()
        hidden = d_in * expansion
        self.n_experts = n_experts
        self.sparse_k = min(sparse_k, hidden)

        # Build frozen random orthogonal-column expansion [d_in, hidden] (zero OOD drift, minimal params).
        gen = torch.Generator(device="cpu").manual_seed(seed)
        blocks = []
        rem = hidden
        while rem > 0:
            take = min(d_in, rem)
            q, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=gen, dtype=torch.float32))
            blocks.append(q[:, :take])
            rem -= take
        expand_w = torch.cat(blocks, dim=1)
        self.register_buffer("expand_w", expand_w)
        self.gate = nn.Linear(hidden, n_experts)

    def forward(self, keys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = keys.shape[:-1]
        x = keys.float().reshape(-1, keys.shape[-1])
        h = F.relu(torch.matmul(x, self.expand_w.float()))
        topk_vals, topk_idx = torch.topk(h, k=self.sparse_k, dim=-1)
        h_sparse = torch.zeros_like(h).scatter(-1, topk_idx, topk_vals)

        logits = self.gate(h_sparse).float()
        probs = F.softmax(logits, dim=-1)
        top2_vals, top2_idx = torch.topk(logits, k=2, dim=-1)
        top2_w = F.softmax(top2_vals, dim=-1)
        weights = torch.zeros_like(probs).scatter(-1, top2_idx, top2_w)

        mean_prob = probs.mean(dim=0)
        mean_freq = (weights > 0).float().mean(dim=0)
        aux_lb = self.n_experts * (mean_prob * mean_freq).sum()
        return weights.view(*orig_shape, self.n_experts), aux_lb


@dataclass
class SleepMemoryState:
    """Strictly O(1)-in-L and O(1)-in-V dual memory state (ZERO O(V) tensors)."""

    m_hip: torch.Tensor       # [B, H_m, d_kh, d_kh] FP32
    hip_kh: torch.Tensor      # [B, K_hip, H_m, d_kh] FP32
    hip_kf: torch.Tensor      # [B, K_hip, d_mem] FP32
    hip_vh: torch.Tensor      # [B, K_hip, H_m, d_kh] FP32 (unit norm per head)
    hip_sal: torch.Tensor     # [B, K_hip] FP32
    m_neo: torch.Tensor       # [B, E, H_m, d_kh, d_kh] FP32
    neo_pop: torch.Tensor     # [B, E] FP32
    prev_h_last: torch.Tensor # [B, 1, d_model] FP32
    has_prev: torch.Tensor    # [B, 1] FP32
    tokens_since_sleep: int


class SleepNeocortexModule(nn.Module):
    """SleepNeocortexModule v2: unit-norm per-head values, per-head SHY ceiling, O(K_hip) Hopfield & VTA predictor."""

    def __init__(
        self,
        d_model: int,
        n_mem_heads: int = 4,
        d_mem_head: int = 64,
        n_experts: int = 16,
        k_hip: int = 48,
        n_extract: int = 24,
        dg_expansion: int = 2,
        dg_sparse_k: int = 64,
        norm_cap_head: float = 6.0,
        ep_drop_train: float = 0.25,
        sleep_tol: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_mem_heads = n_mem_heads
        self.d_mem_head = d_mem_head
        self.d_mem = n_mem_heads * d_mem_head
        self.n_experts = n_experts
        self.k_hip = k_hip
        self.n_extract = n_extract
        self.norm_cap_head = float(norm_cap_head)
        self.ep_drop_train = float(ep_drop_train)
        self.sleep_tol = float(sleep_tol)

        self.pre_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, self.d_mem, bias=False)
        self.k_proj = nn.Linear(d_model, self.d_mem, bias=False)
        self.v_proj = nn.Linear(d_model, self.d_mem, bias=False)
        self.v_norm = RMSNorm(self.d_mem)
        self.out_proj = nn.Linear(self.d_mem, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)

        self.dg_router = SparseDGRouter(
            d_in=self.d_mem, n_experts=n_experts, expansion=dg_expansion, sparse_k=dg_sparse_k
        )

        # Lightweight causal latent next-hidden-state predictor for true VTA prediction-error surprise.
        self.next_h_pred = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, 64, bias=False),
            nn.SiLU(),
            nn.Linear(64, d_model, bias=False),
        )

        self.sal_net = nn.Sequential(
            RMSNorm(d_model + 1),
            nn.Linear(d_model + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.sal_net[-1].bias, -0.3)

        # 3-way softmax fusion over [episodic Hopfield, fast m_hip, slow DG-MoE m_neo].
        self.fuse_gate = nn.Sequential(
            nn.Linear(5, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.fuse_gate[-1].bias)

        self.mem_gate = nn.Sequential(
            nn.Linear(n_mem_heads + 3, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.mem_gate[-1].bias, -0.3)

        self.hip_decay_logit = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.neo_decay_logit = nn.Parameter(torch.tensor(-5.0, dtype=torch.float32))
        self.buf_decay_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.lr_hip_raw = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))
        self.lr_sws_raw = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        self.lr_rem_raw = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))
        self.hop_beta_raw = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))

    def init_state(self, batch_size: int, device: torch.device) -> SleepMemoryState:
        return SleepMemoryState(
            m_hip=torch.zeros((batch_size, self.n_mem_heads, self.d_mem_head, self.d_mem_head), device=device, dtype=torch.float32),
            hip_kh=torch.zeros((batch_size, self.k_hip, self.n_mem_heads, self.d_mem_head), device=device, dtype=torch.float32),
            hip_kf=torch.zeros((batch_size, self.k_hip, self.d_mem), device=device, dtype=torch.float32),
            hip_vh=torch.zeros((batch_size, self.k_hip, self.n_mem_heads, self.d_mem_head), device=device, dtype=torch.float32),
            hip_sal=torch.zeros((batch_size, self.k_hip), device=device, dtype=torch.float32),
            m_neo=torch.zeros(
                (batch_size, self.n_experts, self.n_mem_heads, self.d_mem_head, self.d_mem_head),
                device=device,
                dtype=torch.float32,
            ),
            neo_pop=torch.zeros((batch_size, self.n_experts), device=device, dtype=torch.float32),
            prev_h_last=torch.zeros((batch_size, 1, self.d_model), device=device, dtype=torch.float32),
            has_prev=torch.zeros((batch_size, 1), device=device, dtype=torch.float32),
            tokens_since_sleep=0,
        )

    def _apply_shy_cap(self, m_neo: torch.Tensor) -> torch.Tensor:
        """Per-head synaptic homeostasis: caps each [B, E, H_m] matrix to norm_cap_head."""
        h_norm = m_neo.flatten(-2).norm(dim=-1, keepdim=False)  # [B, E, H_m]
        scale = (self.norm_cap_head / h_norm.clamp_min(self.norm_cap_head)).unsqueeze(-1).unsqueeze(-1)
        return m_neo * scale

    def _neocortex_read(self, qh: torch.Tensor, qf: torch.Tensor, m_neo: torch.Tensor) -> torch.Tensor:
        g_w, _ = self.dg_router(qf)
        pred_e = torch.einsum("blhd,behdc->belhc", qh, m_neo)
        return torch.einsum("ble,belhc->blhc", g_w, pred_e)

    def _neocortex_delta_write(
        self,
        m_neo: torch.Tensor,
        neo_pop: torch.Tensor,
        kh: torch.Tensor,
        kf: torch.Tensor,
        vh: torch.Tensor,
        item_w: torch.Tensor,
        gram_h: torch.Tensor,
        lr_eff: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g_w, aux_lb = self.dg_router(kf)
        pred_e = torch.einsum("bkhd,behdc->bekhc", kh, m_neo)
        pred = torch.einsum("bke,bekhc->bkhc", g_w, pred_e)

        eff_g = g_w * item_w.unsqueeze(-1)
        eff_g_t = eff_g.transpose(1, 2)
        err_e = eff_g_t[:, :, :, None, None] * (vh - pred).unsqueeze(1)

        g_row = (
            (gram_h.unsqueeze(1) * eff_g_t[:, :, None, None, :])
            .sum(dim=-1)
            .clamp_min(1.0)
        )
        err_scaled = err_e / g_row.transpose(2, 3).unsqueeze(-1)
        delta = torch.einsum("bkhd,bekhc->behdc", kh, err_scaled)
        m_neo = self._apply_shy_cap(m_neo + lr_eff * delta)
        neo_pop = (neo_pop + eff_g.sum(dim=1)).clamp_max(1e4)
        return m_neo, neo_pop, pred, aux_lb

    def _weighted_residual_err(
        self,
        m_neo: torch.Tensor,
        hip_kh: torch.Tensor,
        hip_kf: torch.Tensor,
        hip_vh: torch.Tensor,
        hip_sal: torch.Tensor,
    ) -> torch.Tensor:
        pred = self._neocortex_read(hip_kh, hip_kf, m_neo)
        sq = (hip_vh - pred).pow(2).sum(dim=(-1, -2))
        denom = hip_sal.sum(dim=-1).clamp_min(1e-6)
        return ((sq * hip_sal).sum(dim=-1) / denom).mean()

    def _sleep_core(
        self,
        m_neo_in: torch.Tensor,
        neo_pop_in: torch.Tensor,
        hip_kh: torch.Tensor,
        hip_kf: torch.Tensor,
        hip_vh: torch.Tensor,
        hip_sal: torch.Tensor,
        *,
        n_sleep: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(m_neo_in.device.type, enabled=False):
            m_neo = m_neo_in.float()
            neo_pop = neo_pop_in.float()
            neo_decay = torch.sigmoid(self.neo_decay_logit.float()) * 0.08
            lr_sws = torch.sigmoid(self.lr_sws_raw.float()) * 1.1
            lr_rem = torch.sigmoid(self.lr_rem_raw.float()) * 1.1

            gram_h_hip = torch.einsum("bihd,bjhd->bhij", hip_kh, hip_kh).abs()
            k_rem = max(1, self.k_hip // 2)
            aux_acc = m_neo.new_zeros(())
            aux_count = 0

            for _ in range(n_sleep):
                m_neo = (1.0 - neo_decay) * m_neo
                m_neo, neo_pop, pred_neo, aux_sws = self._neocortex_delta_write(
                    m_neo, neo_pop, hip_kh, hip_kf, hip_vh, hip_sal, gram_h_hip, lr_sws
                )
                aux_acc = aux_acc + aux_sws
                aux_count += 1

                err_norm = (pred_neo - hip_vh).flatten(2).norm(dim=-1) * hip_sal
                rem_idx = torch.topk(err_norm, k=k_rem, dim=1).indices
                idx_h = rem_idx[:, :, None, None].expand(-1, -1, self.n_mem_heads, self.d_mem_head)
                idx_f = rem_idx[:, :, None].expand(-1, -1, self.d_mem)
                rem_kh = hip_kh.gather(1, idx_h)
                rem_kf = hip_kf.gather(1, idx_f)
                rem_vh = hip_vh.gather(1, idx_h)
                rem_sal = hip_sal.gather(1, rem_idx)
                gram_h_rem = torch.einsum("bihd,bjhd->bhij", rem_kh, rem_kh).abs()

                m_neo, neo_pop, _, aux_rem = self._neocortex_delta_write(
                    m_neo, neo_pop, rem_kh, rem_kf, rem_vh, rem_sal, gram_h_rem, lr_rem
                )
                aux_acc = aux_acc + aux_rem
                aux_count += 1

            aux_lb = 0.02 * (aux_acc / max(aux_count, 1))
        return m_neo, neo_pop, aux_lb

    def sleep_consolidate(
        self,
        state: SleepMemoryState,
        *,
        max_sleep_steps: int = 8,
        tol: Optional[float] = None,
        adaptive: bool = True,
    ) -> Tuple[SleepMemoryState, Dict[str, Any]]:
        """Offline SWS + REM consolidation strictly from episodic buffer (zero input tokens)."""
        max_s = max(int(max_sleep_steps), 0)
        eff_tol = self.sleep_tol if tol is None else float(tol)
        if max_s == 0:
            max_h = float(state.m_neo.float().flatten(-2).norm(dim=-1).max().item())
            return state, {"steps_run": 0, "err_trace": [], "max_head_norm": max_h}

        err_trace = []
        m_neo = state.m_neo.detach().float()
        neo_pop = state.neo_pop.detach().float()
        hip_kh = state.hip_kh.detach().float()
        hip_kf = state.hip_kf.detach().float()
        hip_vh = state.hip_vh.detach().float()
        hip_sal = state.hip_sal.detach().float()
        steps_run = 0

        with torch.no_grad():
            for s in range(max_s):
                m_neo, neo_pop, _ = self._sleep_core(
                    m_neo, neo_pop, hip_kh, hip_kf, hip_vh, hip_sal, n_sleep=1
                )
                steps_run = s + 1
                err_val = float(self._weighted_residual_err(m_neo, hip_kh, hip_kf, hip_vh, hip_sal).item())
                err_trace.append(err_val)
                if adaptive and s >= 1:
                    prev_e = err_trace[-2]
                    rel_drop = (prev_e - err_val) / (prev_e + 1e-6)
                    if rel_drop < eff_tol:
                        break

        max_head_norm = float(m_neo.flatten(-2).norm(dim=-1).max().item())
        mean_head_norm = float(m_neo.flatten(-2).norm(dim=-1).mean().item())
        new_state = SleepMemoryState(
            m_hip=state.m_hip.clone(),
            hip_kh=state.hip_kh.clone(),
            hip_kf=state.hip_kf.clone(),
            hip_vh=state.hip_vh.clone(),
            hip_sal=state.hip_sal.clone(),
            m_neo=m_neo,
            neo_pop=neo_pop,
            prev_h_last=state.prev_h_last.clone(),
            has_prev=state.has_prev.clone(),
            tokens_since_sleep=0,
        )
        return new_state, {
            "steps_run": steps_run,
            "err_trace": err_trace,
            "max_head_norm": max_head_norm,
            "mean_head_norm": mean_head_norm,
        }

    def read(
        self,
        h_mid: torch.Tensor,
        state: SleepMemoryState,
        *,
        memory_enabled: bool = True,
    ) -> torch.Tensor:
        if not memory_enabled:
            return h_mid
        bsz, seq_len, _ = h_mid.shape
        with torch.amp.autocast(h_mid.device.type, enabled=False):
            hn = self.pre_norm(h_mid.float())
            qf = F.normalize(self.q_proj(hn), dim=-1, eps=1e-6)
            qh = F.normalize(qf.view(bsz, seq_len, self.n_mem_heads, self.d_mem_head), dim=-1, eps=1e-6)

            # 1. Episodic Modern Hopfield readout (strictly O(K_hip), zero O(V) cost).
            hip_sal = state.hip_sal.float()  # [B, K_hip]
            slot_valid = hip_sal > 1e-6
            any_slot = slot_valid.any(dim=-1)  # [B]
            beta_hop = F.softplus(self.hop_beta_raw.float()) + 4.0
            scores = (
                torch.einsum("blhd,bkhd->bhlk", qh, state.hip_kh.float()) * beta_hop
                + torch.log(hip_sal.clamp_min(1e-4))[:, None, None, :]
            )
            scores = scores.masked_fill(~slot_valid[:, None, None, :], -1e9)
            # Keep slot 0 finite on completely empty rows to prevent NaN gradients; zero output after.
            empty_rows = ~any_slot
            if empty_rows.any():
                scores = scores.clone()
                scores[empty_rows, :, :, 0] = 0.0
            attn = F.softmax(scores, dim=-1)
            v_ep = torch.einsum("bhlk,bkhc->blhc", attn, state.hip_vh.float())
            v_ep = v_ep * any_slot.float().view(bsz, 1, 1, 1)

            # 2. Fast hippocampus matrix read.
            v_hip = torch.einsum("blhd,bhdc->blhc", qh, state.m_hip.float())

            # 3. Slow sparse DG-MoE neocortex read.
            v_neo = self._neocortex_read(qh, qf, state.m_neo.float())

            neo_sum = state.neo_pop.float().sum(dim=-1, keepdim=True)  # [B, 1]
            has_neo_bool = (neo_sum <= 1e-6).view(bsz, 1, 1)
            has_neo = torch.tanh(neo_sum * 0.1).view(bsz, 1, 1, 1)

            # Episodic dropout during training forces gradients through consolidated neocortex.
            ep_drop_mask = None
            if self.training and self.ep_drop_train > 0.0:
                ep_drop_mask = (torch.rand((bsz, 1, 1), device=h_mid.device) < self.ep_drop_train) & (~has_neo_bool)
                v_ep = v_ep * (~ep_drop_mask).unsqueeze(-1).float()

            n_ep = v_ep.norm(dim=-1, keepdim=True)
            n_hip = v_hip.norm(dim=-1, keepdim=True)
            n_neo = v_neo.norm(dim=-1, keepdim=True)
            cos_en = (
                F.normalize(v_ep, dim=-1, eps=1e-6) * F.normalize(v_neo, dim=-1, eps=1e-6)
            ).sum(dim=-1, keepdim=True)
            f_in = torch.cat((n_ep, n_hip, n_neo, cos_en, has_neo.expand_as(n_ep)), dim=-1)
            fuse_logits = self.fuse_gate(f_in)  # [B, L, H_m, 3]
            if ep_drop_mask is not None and ep_drop_mask.any():
                fuse_logits = fuse_logits.clone()
                fuse_logits[..., 0] = fuse_logits[..., 0].masked_fill(ep_drop_mask.expand(-1, seq_len, self.n_mem_heads), -1e9)
            if has_neo_bool.any():
                fuse_logits = fuse_logits.clone()
                fuse_logits[..., 2] = fuse_logits[..., 2].masked_fill(has_neo_bool.expand(-1, seq_len, self.n_mem_heads), -1e9)
            fuse_w = F.softmax(fuse_logits, dim=-1)
            v_mem_h = (
                fuse_w[..., 0:1] * v_ep
                + fuse_w[..., 1:2] * v_hip
                + fuse_w[..., 2:3] * v_neo
            )
            v_mem_flat = v_mem_h.reshape(bsz, seq_len, self.d_mem)

            head_norms = v_mem_h.norm(dim=-1)
            v_norm = v_mem_flat.norm(dim=-1, keepdim=True)
            has_any = torch.tanh(v_norm * 2.0)
            g_in = torch.cat((head_norms, v_norm, has_neo.squeeze(-1).expand(bsz, seq_len, 1), any_slot.float().view(bsz, 1, 1).expand(bsz, seq_len, 1)), dim=-1)
            gate = torch.sigmoid(self.mem_gate(g_in)) * has_any

            v_normed = self.v_norm(v_mem_flat)
        inj = self.out_proj(v_normed.to(dtype=h_mid.dtype)) * gate.to(dtype=h_mid.dtype)
        return h_mid + inj

    def commit_segment(
        self,
        h_mid: torch.Tensor,
        tok_emb_seg: torch.Tensor,
        state: SleepMemoryState,
        *,
        pad_mask: Optional[torch.Tensor] = None,
        run_sleep: bool = False,
        sleep_steps: int = 2,
    ) -> Tuple[SleepMemoryState, torch.Tensor]:
        bsz, seq_len, _ = h_mid.shape
        with torch.amp.autocast(h_mid.device.type, enabled=False):
            hf = h_mid.float()
            ef = tok_emb_seg.float()
            has_p = state.has_prev.float()

            prev0 = state.prev_h_last.float()
            if seq_len > 1:
                h_prev = torch.cat((prev0, hf[:, :-1, :]), dim=1)
            else:
                h_prev = prev0

            valid_prev = torch.ones((bsz, seq_len), device=h_mid.device, dtype=torch.bool)
            valid_prev[:, 0] = has_p.squeeze(-1) > 0.5
            if pad_mask is not None:
                valid_prev = valid_prev & (~pad_mask)

            hn_prev = self.pre_norm(h_prev)
            kf = F.normalize(self.k_proj(hn_prev), dim=-1, eps=1e-6)
            kh = F.normalize(kf.view(bsz, seq_len, self.n_mem_heads, self.d_mem_head), dim=-1, eps=1e-6)

            # Single fused v_proj + exact per-head unit normalization (fixes SHY norm starvation!).
            v_raw = self.v_proj(ef + 0.5 * self.pre_norm(hf)).view(
                bsz, seq_len, self.n_mem_heads, self.d_mem_head
            )
            vh = F.normalize(v_raw, dim=-1, eps=1e-6)

            # True VTA prediction-error surprise from lightweight causal latent next_h_pred (zero O(V) cost).
            pred_next = self.next_h_pred(h_prev.detach())
            target_next = hf.detach()
            vp_f = valid_prev.float()
            aux_pred = 0.05 * (
                ((pred_next - target_next).pow(2).mean(dim=-1) * vp_f).sum() / vp_f.sum().clamp_min(1.0)
            )
            surp = (target_next - pred_next.detach()).pow(2).mean(dim=-1).sqrt().clamp(0.0, 2.0)

            sal_in = torch.cat((hf, surp.unsqueeze(-1)), dim=-1)
            sal = torch.sigmoid(self.sal_net(sal_in).squeeze(-1)).masked_fill(~valid_prev, 0.0)

            hip_decay = torch.sigmoid(self.hip_decay_logit.float()) * 0.35
            lr_hip = torch.sigmoid(self.lr_hip_raw.float()) * 0.90
            m_hip = (1.0 - hip_decay) * state.m_hip.float()
            gram_h = torch.einsum("bihd,bjhd->bhij", kh, kh).abs()
            pred_h = torch.einsum("blhd,bhdc->blhc", kh, m_hip)
            err_h = (vh - pred_h) * sal[:, :, None, None]
            g_row_h = (gram_h * sal[:, None, None, :]).sum(dim=-1).transpose(1, 2).clamp_min(1.0)
            m_hip = m_hip + lr_hip * torch.einsum(
                "blhd,blhc->bhdc", kh, err_h / g_row_h.unsqueeze(-1)
            )

            k_ext = min(self.n_extract, seq_len)
            top_idx = torch.topk(sal, k=k_ext, dim=1).indices
            idx_eh = top_idx[:, :, None, None].expand(-1, -1, self.n_mem_heads, self.d_mem_head)
            idx_ef = top_idx[:, :, None].expand(-1, -1, self.d_mem)
            cand_kh = kh.gather(1, idx_eh)
            cand_kf = kf.gather(1, idx_ef)
            cand_vh = vh.gather(1, idx_eh)
            cand_sal = sal.gather(1, top_idx)

            buf_decay = torch.sigmoid(self.buf_decay_logit.float())
            pool_kh = torch.cat((state.hip_kh.float(), cand_kh), dim=1)
            pool_kf = torch.cat((state.hip_kf.float(), cand_kf), dim=1)
            pool_vh = torch.cat((state.hip_vh.float(), cand_vh), dim=1)
            pool_sal = torch.cat((state.hip_sal.float() * buf_decay, cand_sal), dim=1)

            keep_idx = torch.topk(pool_sal, k=self.k_hip, dim=1).indices
            idx_kh = keep_idx[:, :, None, None].expand(-1, -1, self.n_mem_heads, self.d_mem_head)
            idx_kf = keep_idx[:, :, None].expand(-1, -1, self.d_mem)
            hip_kh = pool_kh.gather(1, idx_kh)
            hip_kf = pool_kf.gather(1, idx_kf)
            hip_vh = pool_vh.gather(1, idx_kh)
            hip_sal = pool_sal.gather(1, keep_idx)

            m_neo = state.m_neo.float()
            neo_pop = state.neo_pop.float()
            aux_lb = h_mid.new_zeros((), dtype=torch.float32)
            toks_since = state.tokens_since_sleep + seq_len

            if run_sleep and sleep_steps > 0:
                if self.training and torch.is_grad_enabled():
                    def _sleep_fn(*args: torch.Tensor):
                        return self._sleep_core(*args, n_sleep=sleep_steps)

                    m_neo, neo_pop, aux_lb = checkpoint(
                        _sleep_fn, m_neo, neo_pop, hip_kh, hip_kf, hip_vh, hip_sal, use_reentrant=False
                    )
                else:
                    m_neo, neo_pop, aux_lb = self._sleep_core(
                        m_neo, neo_pop, hip_kh, hip_kf, hip_vh, hip_sal, n_sleep=sleep_steps
                    )
                toks_since = 0

            if pad_mask is not None:
                valid_len = (~pad_mask).sum(dim=1).clamp_min(1) - 1
                idx_last = valid_len[:, None, None].expand(-1, 1, self.d_model)
                new_prev_h = hf.gather(1, idx_last)
            else:
                new_prev_h = hf[:, -1:, :]
            new_has_prev = has_p.new_ones((bsz, 1))

        new_state = SleepMemoryState(
            m_hip=m_hip,
            hip_kh=hip_kh,
            hip_kf=hip_kf,
            hip_vh=hip_vh,
            hip_sal=hip_sal,
            m_neo=m_neo,
            neo_pop=neo_pop,
            prev_h_last=new_prev_h,
            has_prev=new_has_prev,
            tokens_since_sleep=toks_since,
        )
        return new_state, aux_lb + aux_pred
