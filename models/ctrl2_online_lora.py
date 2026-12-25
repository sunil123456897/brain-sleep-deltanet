"""CTRL-2: Online per-episode fast LoRA baseline (neural next-token write, O(1) state)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BaseBrainModel,
    D_MODEL,
    LocalContextStem,
    MultiHeadCrossAttention,
    MultiHeadSelfAttention,
    N_HEADS,
    PAD_ID,
    QUERY_LEN,
    RMSNorm,
    SharedTokenEmbedder,
    SwiGLU,
    TiedEntityHead,
    TransformerBlock,
)


class _LoRADecoderBlock(nn.Module):
    """Cross-attention decoder block whose FFN carries a per-episode fast rank-r LoRA delta."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm_q = RMSNorm(d_model)
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads)
        self.norm_c = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.cross_attn = MultiHeadCrossAttention(d_model, n_heads)
        self.norm_f = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_ratio=mlp_ratio)
        self.lora_in = nn.Linear(d_model, d_model, bias=False)
        self.lora_gate = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.lora_in.weight, std=d_model ** -0.5)
        nn.init.zeros_(self.lora_gate.weight)

    def forward(
        self,
        q: torch.Tensor,
        context: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
    ) -> torch.Tensor:
        q = q + self.self_attn(self.norm_q(q), use_rope=False)
        q = q + self.cross_attn(self.norm_c(q), self.norm_kv(context))
        h = self.norm_f(q)
        base_out = self.ffn(h)
        # Apply fast LoRA delta strictly in FP32 so BF16 autocast never wipes small updates.
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            x_f = F.normalize(self.lora_in(h.float()).float(), dim=-1, eps=1e-6)
            delta = torch.bmm(torch.bmm(x_f, lora_a.float()), lora_b.float())
        gate = torch.sigmoid(self.lora_gate(h))
        return q + base_out + (gate * delta.to(dtype=h.dtype))


class _QueryEncoder(nn.Module):
    """Concatenates all 5 query token embeddings to preserve exact [tag, subj, r1, r2, r3] slots."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.block = TransformerBlock(d_model, n_heads, mlp_ratio=2.0, max_seq_len=16)
        self.norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(QUERY_LEN * d_model, d_model, bias=False)

    def forward(self, embedder: SharedTokenEmbedder, query_tokens: torch.Tensor) -> torch.Tensor:
        bsz, n_q, q_len = query_tokens.shape
        q_emb = embedder(query_tokens.reshape(bsz * n_q, q_len))
        q_mask = query_tokens.reshape(bsz * n_q, q_len) != PAD_ID
        h = self.norm(self.block(q_emb, use_rope=True, attn_mask=q_mask[:, None, None, :]))
        h = h * q_mask.to(dtype=h.dtype).unsqueeze(-1)
        return self.q_proj(h.view(bsz, n_q, q_len * h.shape[-1]))


class Ctrl2OnlineLoRA(BaseBrainModel):
    """3-layer causal encoder + neural-gated online rank-16 fast LoRA SGD (no syntax hardcoding)."""

    name = "ctrl2_online_lora"
    uses_full_context = False
    supports_sleep_scaling = False

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_enc_layers: int = 3,
        n_dec_layers: int = 2,
        lora_rank: int = 16,
        inner_steps: int = 2,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_dec_layers = n_dec_layers
        self.lora_rank = lora_rank
        self.inner_steps = inner_steps

        self.embedder = SharedTokenEmbedder(d_model)
        self.stem = LocalContextStem(d_model, kernel_size=4)
        # Causal encoder ensures hidden state at position t never leaks token t+1.
        self.encoder = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=mlp_ratio, max_seq_len=256) for _ in range(n_enc_layers)]
        )
        self.enc_norm = RMSNorm(d_model)

        self.write_key_projs = nn.ModuleList(
            [nn.Linear(d_model, d_model, bias=False) for _ in range(n_dec_layers)]
        )
        self.write_val_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.write_val_proj.weight)
        self.gate_proj = nn.Linear(d_model, n_dec_layers, bias=True)
        nn.init.zeros_(self.gate_proj.bias)
        self.lora_lr_raw = nn.Parameter(torch.full((n_dec_layers,), -1.2, dtype=torch.float32))
        self.lora_aux_weight = 0.05

        # Fixed seeded rank-r basis per layer so E[||x @ A_0||^2] = 1 for unit-norm x.
        gen = torch.Generator(device="cpu").manual_seed(20261102)
        a_init = torch.randn(n_dec_layers, d_model, lora_rank, generator=gen, dtype=torch.float32)
        a_init = a_init * (1.0 / math.sqrt(float(lora_rank)))
        self.register_buffer("lora_a_init", a_init)

        self.query_enc = _QueryEncoder(d_model, n_heads)
        self.decoder = nn.ModuleList(
            [_LoRADecoderBlock(d_model, n_heads, mlp_ratio=2.0) for _ in range(n_dec_layers)]
        )
        self.out_norm = RMSNorm(d_model)
        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        return {
            "A": [
                self.lora_a_init[i].to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
                for i in range(self.n_dec_layers)
            ],
            "B": [
                torch.zeros(batch_size, self.lora_rank, self.d_model, device=device, dtype=torch.float32)
                for _ in range(self.n_dec_layers)
            ],
        }

    def _encode_day(self, day_tokens: torch.Tensor) -> torch.Tensor:
        x = self.stem(self.embedder(day_tokens))
        for blk in self.encoder:
            x = blk(x, use_rope=True, is_causal=True)
        return self.enc_norm(x)

    def _clip_matrix_norm(self, g: torch.Tensor, max_norm: float = 5.0) -> torch.Tensor:
        norms = g.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = (max_norm / norms).clamp(max=1.0).unsqueeze(-1)
        return g * scale

    def _clamp_state_norm(self, mat: torch.Tensor, max_norm: float) -> torch.Tensor:
        norms = mat.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return mat * (max_norm / norms).clamp(max=1.0).unsqueeze(-1)

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: Any,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[Any, Dict[str, torch.Tensor]]:
        # Keep day-to-day carry differentiable so query CE gradients reach Day 0.
        prev_a: List[torch.Tensor] = mem_state["A"]
        prev_b: List[torch.Tensor] = mem_state["B"]

        h_day = self._encode_day(day_tokens)
        if day_tokens.shape[1] < 2:
            return {"A": prev_a, "B": prev_b}, {}

        h_prev = h_day[:, :-1]
        e_next = self.embedder(day_tokens[:, 1:])

        new_a: List[torch.Tensor] = []
        new_b: List[torch.Tensor] = []
        aux_losses: List[torch.Tensor] = []

        with torch.amp.autocast(device_type=day_tokens.device.type, enabled=False):
            h_prev_f = h_prev.float()
            target = F.normalize(self.write_val_proj(e_next.float()).float(), dim=-1, eps=1e-6)
            gates = torch.sigmoid(self.gate_proj(h_prev_f).float())  # [B, L-1, n_dec_layers]
            max_a = 4.0 * math.sqrt(float(self.d_model))
            max_b = 4.0 * math.sqrt(float(self.d_model))

            for i in range(self.n_dec_layers):
                x = F.normalize(self.write_key_projs[i](h_prev_f).float(), dim=-1, eps=1e-6)
                w_mask = gates[:, :, i : i + 1]
                denom = w_mask.sum(dim=(1, 2)).clamp(min=1.0)
                a = prev_a[i].float()
                b = prev_b[i].float()
                lr = F.softplus(self.lora_lr_raw[i].float()).clamp(1e-3, 1.0)

                last_mse = x.new_zeros(())
                for _ in range(self.inner_steps):
                    z = torch.bmm(x, a)              # [B, L-1, r]
                    y_hat = torch.bmm(z, b)          # [B, L-1, d]
                    err = (y_hat - target) * w_mask  # [B, L-1, d]
                    last_mse = 0.5 * (err.pow(2).sum(dim=(1, 2)) / denom).mean()

                    # Analytic gradients of 0.5 * sum_t w_t ||(x_t @ A) @ B - target_t||^2.
                    grad_b = self._clip_matrix_norm(torch.bmm(z.transpose(1, 2), err))
                    err_bt = torch.bmm(err, b.transpose(1, 2))
                    grad_a = self._clip_matrix_norm(torch.bmm(x.transpose(1, 2), err_bt))

                    a = self._clamp_state_norm(a - lr * grad_a, max_a)
                    b = self._clamp_state_norm(b - lr * grad_b, max_b)

                new_a.append(a)
                new_b.append(b)
                aux_losses.append(last_mse)

        aux_loss = self.lora_aux_weight * torch.stack(aux_losses).mean()
        return {"A": new_a, "B": new_b}, {"aux_loss": aux_loss}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        ctx = self._encode_day(last_day_tokens)
        q = self.query_enc(self.embedder, query_tokens)
        a_list = mem_state["A"]
        b_list = mem_state["B"]
        for i, blk in enumerate(self.decoder):
            q = blk(q, ctx, a_list[i], b_list[i])
        return self.head(self.out_norm(q))


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return Ctrl2OnlineLoRA(d_model=d_model)
