"""Stage-2 CMU Offline-Sleep (arXiv:2605.26099) on NeuralTupleBindStem + Bochner-FHRR.

Architecture (strictly O(1) mem_state=128 KB/ep, zero hardcoded parsing, any day length):
  - SharedTokenEmbedder + NeuralTupleBindStem(max_window=12) + BochnerFHRRBinder(d_k=256).
  - FP32 linear delta matrix M: [B, 256, 128] with adaptive day-level decay.
  - Wake (sleep_steps == 0): single damped delta write (lr_wake), sleep modules skipped.
  - Offline Sleep (sleep_steps == N >= 1): N passes before evicting day buffer:
      (a) cross-digest current M retrieval with day representation to refine token salience
          and gently residual-adjust values (preserving unseen-entity codebook alignment);
      (b) offline delta-error refinement on M with Gershgorin preconditioning so N=1,2,4,8
          acts as iterative Kaczmarz/Richardson refinement resolving overwrites & crosstalk.
  - 3-hop iterative FHRR readout masked by active relation tokens + eye-init TiedEntityHead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    BaseBrainModel,
    BochnerFHRRBinder,
    D_MODEL,
    N_HEADS,
    NeuralTupleBindStem,
    PAD_ID,
    RMSNorm,
    SharedTokenEmbedder,
    TiedEntityHead,
)


@dataclass
class S2CMUMemState:
    mem: torch.Tensor  # [B, d_k, d_model] FP32


class S2CMUSleepModel(BaseBrainModel):
    """CMU offline-sleep delta associative memory with FHRR binding."""

    name = "s2_cmu_sleep"
    uses_full_context = False
    supports_sleep_scaling = True

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 256,
        max_window: int = 12,
        sigma: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k

        self.embedder = SharedTokenEmbedder(d_model)
        self.bind_stem = NeuralTupleBindStem(d_model=d_model, n_heads=n_heads, max_window=max_window)
        self.binder = BochnerFHRRBinder(d_model=d_model, d_k=d_k, sigma=sigma)

        # Wake/sleep delta plasticity parameters (all evaluated in FP32).
        self.decay_logit = nn.Parameter(torch.tensor(-5.0, dtype=torch.float32))
        self.lr_wake_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))   # 0.75 * sigmoid(0) = 0.375
        self.lr_sleep_raw = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))  # 1.2 * sigmoid(0.2) = 0.660

        # Offline memory-day cross-digestion refinement block (skipped when sleep_steps == 0).
        self.sleep_digest = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            RMSNorm(d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.sleep_sal_head = nn.Linear(d_model, 1)
        self.sleep_val_proj = nn.Linear(d_model, d_model, bias=False)
        self.sleep_v_gate = nn.Parameter(torch.tensor(-3.0, dtype=torch.float32))

        self.head = TiedEntityHead(self.embedder)

        with torch.no_grad():
            self.sleep_sal_head.bias.fill_(1.5)
            nn.init.normal_(self.sleep_val_proj.weight, mean=0.0, std=0.02)

    def init_memory(self, batch_size: int, device: torch.device) -> S2CMUMemState:
        return S2CMUMemState(
            mem=torch.zeros(batch_size, self.d_k, self.d_model, device=device, dtype=torch.float32)
        )

    def _delta_step(
        self,
        mem: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sal: torch.Tensor,
        gram_abs: torch.Tensor,
        lr: torch.Tensor,
    ) -> torch.Tensor:
        pred = torch.bmm(k, mem)  # [B, L, d]
        err = (v - pred) * sal.unsqueeze(-1)
        # Gershgorin preconditioning keeps contraction stable for arbitrary L and noisy step-0 sal.
        g_row = (gram_abs * sal.unsqueeze(1)).sum(dim=-1, keepdim=True).clamp_min(1.0)
        return mem + lr * torch.bmm(k.transpose(1, 2), err / g_row)

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: S2CMUMemState,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[S2CMUMemState, Dict[str, torch.Tensor]]:
        del day_idx
        emb = self.embedder(day_tokens)
        u, r, v, sal, h = self.bind_stem(emb)

        with torch.amp.autocast(day_tokens.device.type, enabled=False):
            # Differentiable day-to-day carry so Day-0 writes receive pure query CE gradients.
            mem = mem_state.mem.float()
            u_f = u.float()
            r_f = r.float()
            v_f = v.float()
            sal_f = sal.float()
            h_f = h.float()

            k = self.binder.bind(u_f, r_f)  # [B, L, d_k]
            gram_abs = torch.bmm(k, k.transpose(1, 2)).abs()

            decay = torch.sigmoid(self.decay_logit.float()) * 0.25
            lr_wake = torch.sigmoid(self.lr_wake_raw.float()) * 0.75
            mem = (1.0 - decay) * mem
            mem = self._delta_step(mem, k, v_f, sal_f, gram_abs, lr_wake)

            # Offline sleep passes before evicting day buffers (skipped strictly when sleep_steps == 0).
            if sleep_steps > 0:
                lr_sleep = torch.sigmoid(self.lr_sleep_raw.float()) * 1.2
                v_gate = torch.sigmoid(self.sleep_v_gate.float()) * 0.20
                for _ in range(sleep_steps):
                    m_ret = torch.bmm(k, mem)
                    digest = self.sleep_digest(torch.cat((h_f, m_ret), dim=-1))
                    sal_ref = sal_f * torch.sigmoid(self.sleep_sal_head(digest).squeeze(-1))
                    v_ref = v_f + v_gate * self.sleep_val_proj(digest)
                    mem = self._delta_step(mem, k, v_ref, sal_ref, gram_abs, lr_sleep)

        aux = {"aux_loss": day_tokens.new_zeros((), dtype=torch.float32)}
        return S2CMUMemState(mem=mem), aux

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: S2CMUMemState,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        del last_day_tokens
        with torch.amp.autocast(query_tokens.device.type, enabled=False):
            mem = mem_state.mem.float()
            u = self.embedder(query_tokens[:, :, 1]).float()
            rels = self.embedder(query_tokens[:, :, 2:5]).float()
            rel_active = query_tokens[:, :, 2:5] != PAD_ID

            for hop in range(3):
                k_q = self.binder.bind(u, rels[:, :, hop])
                v_hat = torch.bmm(k_q, mem)
                u = torch.where(rel_active[:, :, hop : hop + 1], v_hat, u)

            return self.head(u)


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return S2CMUSleepModel(d_model=d_model)
