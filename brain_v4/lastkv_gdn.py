"""Stage 16 (`brain_v4`): Hybrid 3:1 Gated DeltaNet + LastKV (RoPE-Local + NoPE-Global Top-Layer Shared KV).

Architecture & single-axis ablation design:
- `v4_gdn_lastkv`: 3:1 repeating `GatedDeltaNetLayer` (O(1) fast synaptic memory) + `LastKVAttentionLayer`.
  * Inside each chunk `c` of length `C = 256`, every attention layer runs shift-invariant causal RoPE
    attention over its own local sliding window `[q_pos - C + 1 .. q_pos]` (Zone 1).
  * Beyond `C = 256` (`k_pos <= q_pos - C`), ONLY the TOP attention layer (`L-1`, donor) commits its
    un-rotated `NoPE` `(K_donor, V_donor)` to a single shared global KV cache (Zone 2).
  * All earlier attention layers (e.g. `L3` at `n_layers=8`, or `L3, L7` at `n_layers=12`) query that
    single top-layer global KV via a zero-KV-overhead `DualSubspaceAdapter(M_k, M_v)` (`Q_past = Q @ M_k^T`,
    `O_donor @ M_v`) merged with Zone 1 via exact online-softmax LSE merging.
  * Because `L3` on chunk `c` reads what top layer `L7` resolved on chunks `0 .. c-1`, gradients flow
    differentiably across depth AND time (`deep -> shallow recurrent feedback`) while keeping RoPE
    strictly local (`<= C = 256`) so `4x-8x` length extrapolation (`L=4096, 8192`) has zero RoPE blowup!
- `v4_gdn_global2` (iso-param single-axis control): identical 3:1 GDN + RoPE-local(256) + NoPE-global
  2-zone attention, EXCEPT every attention layer maintains its OWN independent global KV cache (`2` global
  KV layers at `n_layers=8`, ZERO cross-depth sharing, ZERO deep -> shallow feedback).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_v2.config import BrainV2Config, get_tier_config
from brain_v2.layers import (
    DeltaNetState,
    GatedDeltaNetLayer,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    apply_rope,
)
from brain_v2.models import detach_state

V4_MODEL_KEYS: Tuple[str, ...] = (
    "v4_gdn_lastkv",
    "v4_gdn_global2",
)


def sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
    *,
    k_block_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact scaled dot-product attention returning `(out_fp32, lse_fp32)` with tiled K/V blocks.

    - `q`: `[B, H, Sq, D]`
    - `k`, `v`: `[B, H, Sk, D]`
    - `attn_mask`: `[Sq, Sk]` or `[B, 1, Sq, Sk]` boolean (`True` = attend, `False` = mask out).
    - Rows with ALL entries masked return `out = 0.0` and `lse = -inf` (zero NaNs in fwd & bwd).
    """
    bsz, n_h, sq, d_h = q.shape
    sk = k.shape[2]
    scale = 1.0 / math.sqrt(float(d_h))

    if sk == 0:
        out_empty = torch.zeros((bsz, n_h, sq, d_h), device=q.device, dtype=torch.float32)
        lse_empty = torch.full((bsz, n_h, sq), float("-inf"), device=q.device, dtype=torch.float32)
        return out_empty, lse_empty

    qf = q.float()
    if attn_mask.ndim == 2:
        mask_4d = attn_mask[None, None, :, :]
    else:
        mask_4d = attn_mask

    if sk <= k_block_size:
        scores = torch.matmul(qf, k.float().transpose(-1, -2)) * scale
        scores = scores.masked_fill(~mask_4d, float("-inf"))
        has_any = mask_4d.any(dim=-1)  # [1|B, 1, Sq]
        max_s = scores.max(dim=-1, keepdim=True).values
        safe_max = torch.where(has_any.unsqueeze(-1), max_s, torch.zeros_like(max_s))
        exp_s = torch.where(mask_4d, torch.exp(scores - safe_max), torch.zeros_like(scores))
        sum_exp = exp_s.sum(dim=-1, keepdim=True)
        safe_sum = torch.where(has_any.unsqueeze(-1), sum_exp.clamp_min(1e-30), torch.ones_like(sum_exp))
        probs = exp_s / safe_sum
        out = torch.matmul(probs, v.float())
        lse = torch.where(
            has_any,
            safe_max.squeeze(-1) + torch.log(sum_exp.squeeze(-1).clamp_min(1e-30)),
            torch.full((bsz, n_h, sq), float("-inf"), device=q.device, dtype=torch.float32),
        )
        return out, lse

    # Tiled online-softmax across K blocks for O(Sq * k_block_size) memory at L=4096/8192
    acc_out = torch.zeros((bsz, n_h, sq, d_h), device=q.device, dtype=torch.float32)
    acc_lse = torch.full((bsz, n_h, sq), float("-inf"), device=q.device, dtype=torch.float32)
    for st in range(0, sk, k_block_size):
        en = min(st + k_block_size, sk)
        ob, lb = sdpa_with_lse(qf, k[:, :, st:en, :], v[:, :, st:en, :], mask_4d[..., st:en], k_block_size=k_block_size)
        acc_out, acc_lse = merge_2zone_lse(acc_out, acc_lse, ob, lb)
    return acc_out, acc_lse


def merge_2zone_lse(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable online-softmax merge of two disjoint attention zones (safe on `-inf` rows)."""
    f1 = torch.isfinite(lse1)
    f2 = torch.isfinite(lse2)
    both_empty = (~f1) & (~f2)
    m_raw = torch.maximum(lse1, lse2)
    m = torch.where(both_empty, torch.zeros_like(m_raw), m_raw)

    w1 = torch.where(f1, torch.exp(torch.where(f1, lse1 - m, torch.zeros_like(lse1))), torch.zeros_like(lse1))
    w2 = torch.where(f2, torch.exp(torch.where(f2, lse2 - m, torch.zeros_like(lse2))), torch.zeros_like(lse2))
    denom = w1 + w2
    safe_denom = torch.where(both_empty, torch.ones_like(denom), denom.clamp_min(1e-30))

    out = (w1.unsqueeze(-1) * o1.float() + w2.unsqueeze(-1) * o2.float()) / safe_denom.unsqueeze(-1)
    lse = torch.where(both_empty, torch.full_like(m, float("-inf")), m + torch.log(safe_denom))
    return out, lse


class DualSubspaceAdapter(nn.Module):
    """Zero-KV-overhead per-head linear subspace adapter `(M_k, M_v)` (exact LastKV dual projection)."""

    def __init__(self, n_heads: int, d_head: int) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        eye = torch.eye(d_head, dtype=torch.float32).unsqueeze(0).repeat(n_heads, 1, 1)
        self.m_k = nn.Parameter(eye.clone())
        self.m_v = nn.Parameter(eye.clone())

    def reset_to_identity(self) -> None:
        with torch.no_grad():
            eye = torch.eye(self.d_head, device=self.m_k.device, dtype=self.m_k.dtype).unsqueeze(0).repeat(self.n_heads, 1, 1)
            self.m_k.copy_(eye)
            self.m_v.copy_(eye)

    def project_query(self, q_bhsd: torch.Tensor) -> torch.Tensor:
        # q_bhsd: [B, H, Sq, D] -> Q_past = Q @ M_k^T
        bsz, n_h, sq, d_h = q_bhsd.shape
        qh = q_bhsd.permute(1, 0, 2, 3).reshape(n_h, bsz * sq, d_h)
        mk_t = self.m_k.to(dtype=q_bhsd.dtype).transpose(-1, -2)
        return torch.bmm(qh, mk_t).view(n_h, bsz, sq, d_h).permute(1, 0, 2, 3).contiguous()

    def project_output(self, o_bhsd: torch.Tensor) -> torch.Tensor:
        # o_bhsd: [B, H, Sq, D] -> O_proj = O @ M_v
        bsz, n_h, sq, d_h = o_bhsd.shape
        oh = o_bhsd.permute(1, 0, 2, 3).reshape(n_h, bsz * sq, d_h)
        mv = self.m_v.to(dtype=o_bhsd.dtype)
        return torch.bmm(oh, mv).view(n_h, bsz, sq, d_h).permute(1, 0, 2, 3).contiguous()


@dataclass
class LastKVLayerState:
    local_k_rope: torch.Tensor           # [B, H, W, D] sliding local RoPE keys
    local_v: torch.Tensor                # [B, H, W, D] sliding local values
    local_valid: int
    pos_offset: int
    own_global_k: Optional[torch.Tensor] = None  # [B, H, L_past, D] only for independent-global control
    own_global_v: Optional[torch.Tensor] = None  # [B, H, L_past, D]


@dataclass
class LastKVModelState:
    layer_states: List[Any]
    shared_donor_k: Optional[torch.Tensor]  # [B, H, L_past, D] single top-layer NoPE KV cache (shared across all layers!)
    shared_donor_v: Optional[torch.Tensor]  # [B, H, L_past, D]


class LastKVAttentionLayer(nn.Module):
    """2-Zone Hybrid Attention: Shift-Invariant Local RoPE Window `C` + Global NoPE Donor KV.

    - Zone 1 (`q_pos - C < k_pos <= q_pos`): exact causal RoPE attention over layer's own `[prev_local, curr]`.
    - Zone 2 (`k_pos <= q_pos - C`): exact NoPE attention over shared top-layer donor KV (in `v4_gdn_lastkv`)
      or own global KV (in `v4_gdn_global2`), merged via exact online-softmax LSE merging.
    - Per-head QK-RMSNorm aligns logit scales across Zone 1 (local) and Zone 2 (top-layer donor) from step 0.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        d_ff: int,
        *,
        window: int = 256,
        rope_theta: float = 10000.0,
        use_adapter: bool = False,
        store_own_global: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.window = int(window)
        self.use_adapter = bool(use_adapter)
        self.store_own_global = bool(store_own_global)

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.q_norm = RMSNorm(d_head)
        self.k_norm = RMSNorm(d_head)
        self.far_gain = nn.Parameter(torch.ones(1, n_heads, 1, 1, dtype=torch.float32))
        self.adapter = DualSubspaceAdapter(n_heads, d_head) if self.use_adapter else None

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.rope = RotaryEmbedding(d_head, theta=rope_theta)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> LastKVLayerState:
        return LastKVLayerState(
            local_k_rope=torch.zeros((batch_size, self.n_heads, self.window, self.d_head), device=device, dtype=dtype),
            local_v=torch.zeros((batch_size, self.n_heads, self.window, self.d_head), device=device, dtype=dtype),
            local_valid=0,
            pos_offset=0,
            own_global_k=None,
            own_global_v=None,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[LastKVLayerState],
        donor_kv: Tuple[Optional[torch.Tensor], Optional[torch.Tensor]],
        *,
        detach_state_tensors: bool = False,
    ) -> Tuple[torch.Tensor, LastKVLayerState, Tuple[torch.Tensor, torch.Tensor]]:
        """Run one chunk `x: [B, Sq, D]` (`Sq <= window`). Returns `(out, new_state, (k_nope, v_new))`."""
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        q_raw = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k_raw = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v_new = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        q_nope = self.q_norm(q_raw).to(q_raw.dtype)
        k_nope = self.k_norm(k_raw).to(k_raw.dtype)

        pos_offset = 0 if state is None else state.pos_offset
        cos, sin = self.rope.get_cos_sin(seq_len, pos_offset, x.device)
        q_rope = apply_rope(q_nope, cos, sin)
        k_rope = apply_rope(k_nope, cos, sin)

        w = self.window
        # --- Zone 1: Shift-invariant local RoPE window [q_pos - w + 1 .. q_pos] ---
        if state is not None and state.local_valid > 0:
            p_len = state.local_valid
            past_k_loc = state.local_k_rope[:, :, -p_len:, :].to(k_rope.dtype)
            past_v_loc = state.local_v[:, :, -p_len:, :].to(v_new.dtype)
            k_loc_all = torch.cat((past_k_loc, k_rope), dim=2)
            v_loc_all = torch.cat((past_v_loc, v_new), dim=2)
        else:
            p_len = 0
            k_loc_all = k_rope
            v_loc_all = v_new

        tot_loc = k_loc_all.shape[2]
        q_loc_pos = torch.arange(p_len, p_len + seq_len, device=x.device)[:, None]
        k_loc_pos = torch.arange(0, tot_loc, device=x.device)[None, :]
        loc_mask = (k_loc_pos <= q_loc_pos) & ((q_loc_pos - k_loc_pos) < w)
        o_loc, lse_loc = sdpa_with_lse(q_rope, k_loc_all, v_loc_all, loc_mask)

        # --- Zone 2: Global NoPE donor KV strictly for positions k_pos <= q_pos - w ---
        if self.store_own_global:
            far_k = None if state is None else state.own_global_k
            far_v = None if state is None else state.own_global_v
        else:
            far_k, far_v = donor_kv

        max_far_needed = pos_offset + seq_len - w
        if far_k is not None and far_v is not None and far_k.shape[2] > 0 and max_far_needed > 0:
            far_avail = min(int(far_k.shape[2]), int(max_far_needed))
            fk = far_k[:, :, :far_avail, :].to(q_nope.dtype)
            fv = far_v[:, :, :far_avail, :].to(v_new.dtype)
            q_far = self.adapter.project_query(q_nope) if self.adapter is not None else q_nope
            q_far = q_far * self.far_gain.to(dtype=q_far.dtype)

            q_glob_pos = torch.arange(pos_offset, pos_offset + seq_len, device=x.device)[:, None]
            k_glob_pos = torch.arange(0, far_avail, device=x.device)[None, :]
            far_mask = k_glob_pos <= (q_glob_pos - w)
            o_far_raw, lse_far = sdpa_with_lse(q_far, fk, fv, far_mask)
            if self.adapter is not None:
                o_far = self.adapter.project_output(o_far_raw.to(x.dtype)).float()
            else:
                o_far = o_far_raw
            o_merged, _ = merge_2zone_lse(o_loc, lse_loc, o_far, lse_far)
        else:
            o_merged = o_loc

        out = o_merged.to(x.dtype).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))

        # Carry local window (fixed W tokens)
        if tot_loc >= w:
            carry_k = k_loc_all[:, :, -w:, :]
            carry_v = v_loc_all[:, :, -w:, :]
        else:
            pad_n = w - tot_loc
            carry_k = F.pad(k_loc_all, (0, 0, pad_n, 0))
            carry_v = F.pad(v_loc_all, (0, 0, pad_n, 0))
        new_valid = min(w, p_len + seq_len)

        own_gk, own_gv = None, None
        if self.store_own_global:
            if state is not None and state.own_global_k is not None:
                own_gk = torch.cat((state.own_global_k.to(k_nope.dtype), k_nope), dim=2)
                own_gv = torch.cat((state.own_global_v.to(v_new.dtype), v_new), dim=2)
            else:
                own_gk = k_nope
                own_gv = v_new

        if detach_state_tensors:
            carry_k = carry_k.detach()
            carry_v = carry_v.detach()
            if own_gk is not None:
                own_gk = own_gk.detach()
                own_gv = own_gv.detach()

        new_state = LastKVLayerState(
            local_k_rope=carry_k,
            local_v=carry_v,
            local_valid=new_valid,
            pos_offset=pos_offset + seq_len,
            own_global_k=own_gk,
            own_global_v=own_gv,
        )
        return x, new_state, (k_nope, v_new)


def _init_v4_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class HybridGDNLastKV(nn.Module):
    """3:1 Gated DeltaNet + LastKV (shared top-layer donor KV with deep->shallow chunk feedback)
    or iso-param 2-layer independent global KV control (`share_last_kv=False`).
    """

    uses_full_context = True
    supports_sleep = False

    def __init__(
        self,
        cfg: BrainV2Config,
        *,
        share_last_kv: bool = True,
        lastkv_chunk_size: int = 256,
        detach_donor_feedback: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.name = cfg.model_key
        self.share_last_kv = bool(share_last_kv)
        self.lastkv_chunk_size = int(lastkv_chunk_size)
        self.detach_donor_feedback = bool(detach_donor_feedback)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)

        attn_indices = [i for i in range(cfg.n_layers) if (i + 1) % 4 == 0]
        if not attn_indices or attn_indices[-1] != cfg.n_layers - 1:
            attn_indices.append(cfg.n_layers - 1)
        self.donor_layer_idx = attn_indices[-1]
        self.attn_indices = set(attn_indices)

        layers: List[nn.Module] = []
        for i in range(cfg.n_layers):
            if i in self.attn_indices:
                is_donor = i == self.donor_layer_idx
                layers.append(
                    LastKVAttentionLayer(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        d_head=cfg.d_head,
                        d_ff=cfg.d_ff,
                        window=self.lastkv_chunk_size,
                        rope_theta=cfg.rope_theta,
                        use_adapter=(self.share_last_kv and not is_donor),
                        store_own_global=(not self.share_last_kv),
                    )
                )
            else:
                layers.append(
                    GatedDeltaNetLayer(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        d_head=cfg.d_head,
                        d_ff=cfg.d_ff,
                        chunk_size=cfg.chunk_size,
                        kernel_backend=cfg.kernel_backend,
                    )
                )
        self.layers = nn.ModuleList(layers)
        self.out_norm = RMSNorm(cfg.d_model)

        self.apply(_init_v4_weights)
        for lyr in self.layers:
            if isinstance(lyr, GatedDeltaNetLayer):
                nn.init.constant_(lyr.a_proj.bias, -2.0)
                nn.init.constant_(lyr.b_proj.bias, -0.5)
            elif isinstance(lyr, LastKVAttentionLayer):
                nn.init.ones_(lyr.far_gain)
                if lyr.adapter is not None:
                    lyr.adapter.reset_to_identity()
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=cfg.d_model ** -0.5)
        with torch.no_grad():
            self.tok_emb.weight[cfg.pad_id].zero_()

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> LastKVModelState:
        return LastKVModelState(
            layer_states=[lyr.init_state(batch_size, device, dtype) for lyr in self.layers],
            shared_donor_k=None,
            shared_donor_v=None,
        )

    def detach_state(self, state: Optional[LastKVModelState]) -> Optional[LastKVModelState]:
        return detach_state(state)

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        state: Optional[LastKVModelState] = None,
        *,
        commit: bool = True,
        commit_last: bool = True,
        sleep_steps: Optional[int] = None,
        memory_enabled: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, LastKVModelState, Dict[str, Any]]:
        del commit_last, sleep_steps, memory_enabled
        bsz, seq_len = tokens.shape
        x_all = self.tok_emb(tokens)

        cur_states: List[Any] = [None] * len(self.layers) if state is None else list(state.layer_states)
        donor_k = None if state is None else state.shared_donor_k
        donor_v = None if state is None else state.shared_donor_v

        c_sz = self.lastkv_chunk_size
        out_chunks: List[torch.Tensor] = []

        for st in range(0, seq_len, c_sz):
            en = min(st + c_sz, seq_len)
            h = x_all[:, st:en, :]
            # Snapshot completed prior-chunk top-layer KV so every layer in chunk c sees identical past history
            chunk_donor_kv = (
                (donor_k.detach(), donor_v.detach())
                if (self.detach_donor_feedback and donor_k is not None and donor_v is not None)
                else (donor_k, donor_v)
            )
            new_donor_k_chunk: Optional[torch.Tensor] = None
            new_donor_v_chunk: Optional[torch.Tensor] = None

            for li, lyr in enumerate(self.layers):
                if isinstance(lyr, LastKVAttentionLayer):
                    h, nst, (k_nope, v_new) = lyr(
                        h,
                        cur_states[li],
                        chunk_donor_kv,
                        detach_state_tensors=False,
                    )
                    cur_states[li] = nst
                    if self.share_last_kv and li == self.donor_layer_idx:
                        new_donor_k_chunk = k_nope
                        new_donor_v_chunk = v_new
                else:
                    h, nst = lyr(h, state=cur_states[li], detach_conv=False)
                    cur_states[li] = nst

            if self.share_last_kv and new_donor_k_chunk is not None and new_donor_v_chunk is not None:
                if donor_k is None:
                    donor_k = new_donor_k_chunk
                    donor_v = new_donor_v_chunk
                else:
                    donor_k = torch.cat((donor_k.to(new_donor_k_chunk.dtype), new_donor_k_chunk), dim=2)
                    donor_v = torch.cat((donor_v.to(new_donor_v_chunk.dtype), new_donor_v_chunk), dim=2)

            out_chunks.append(h)

        h_out = self.out_norm(torch.cat(out_chunks, dim=1))
        aux = h_out.new_zeros((), dtype=torch.float32)

        if commit:
            out_state = detach_state(
                LastKVModelState(
                    layer_states=cur_states,
                    shared_donor_k=donor_k if self.share_last_kv else None,
                    shared_donor_v=donor_v if self.share_last_kv else None,
                )
            )
        else:
            out_state = state if state is not None else self.init_state(bsz, tokens.device, h_out.dtype)
        return h_out, aux, out_state, {}


def build_v4_model(
    model_key: str,
    tier: str = "tier_s",
    *,
    lastkv_chunk_size: int = 256,
    detach_donor_feedback: bool = False,
    **overrides: Any,
) -> HybridGDNLastKV:
    """Build an iso-parameter Stage-16 model calibrated to the exact `v2_gated_deltanet` budget."""
    if model_key not in V4_MODEL_KEYS:
        raise ValueError(f"Unknown v4 model_key {model_key!r}; expected one of {V4_MODEL_KEYS}")
    # Start from pinned v2_gated_deltanet tier config so total params stay strictly iso-param (~22.28M at tier_s).
    base_cfg = get_tier_config(tier=tier, model_key="v2_gated_deltanet", **overrides)
    cfg = BrainV2Config(**{**base_cfg.__dict__, "model_key": model_key})
    return HybridGDNLastKV(
        cfg,
        share_last_kv=(model_key == "v4_gdn_lastkv"),
        lastkv_chunk_size=lastkv_chunk_size,
        detach_donor_feedback=detach_donor_feedback,
    )
