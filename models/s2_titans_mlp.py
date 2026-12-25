"""Stage-2 s2_titans_mlp: NeuralTupleBindStem + BochnerFHRR + residual 2-layer Titans MLP (O(1))."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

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
    SwiGLU,
    TiedEntityHead,
)


class S2TitansMLP(BaseBrainModel):
    """Linear FHRR delta skip M_lin + 2-layer SiLU residual MLP memory (W1, W2, S1, S2) in FP32."""

    name = "s2_titans_mlp"
    uses_full_context = False
    supports_sleep_scaling = False

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_k: int = 256,
        mem_hidden: int = 256,
        max_window: int = 12,
        n_inner: int = 3,
        fhrr_sigma: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.mem_hidden = mem_hidden
        self.h_scale = 1.0 / math.sqrt(float(mem_hidden))
        self.n_inner = n_inner

        self.embedder = SharedTokenEmbedder(d_model)
        self.tuple_stem = NeuralTupleBindStem(d_model, n_heads=n_heads, max_window=max_window)
        self.binder = BochnerFHRRBinder(d_model, d_k=d_k, sigma=fhrr_sigma)

        self.ctrl_norm = RMSNorm(d_model)
        self.ctrl_adapter = SwiGLU(d_model, mlp_ratio=2.0)
        self.sal_delta = nn.Linear(d_model, 1, bias=True)
        nn.init.normal_(self.sal_delta.weight, std=0.02)
        nn.init.zeros_(self.sal_delta.bias)

        # Adaptive chunk-level decay, momentum, linear lr, and residual MLP lr.
        self.alpha_net = nn.Linear(d_model + 1, 1, bias=True)
        self.eta_net = nn.Linear(d_model + 1, 1, bias=True)
        self.lr_lin_net = nn.Linear(d_model + 1, 1, bias=True)
        self.lr_mlp_net = nn.Linear(d_model + 1, 1, bias=True)
        nn.init.normal_(self.alpha_net.weight, std=0.02)
        nn.init.constant_(self.alpha_net.bias, -5.0)
        nn.init.normal_(self.eta_net.weight, std=0.02)
        nn.init.constant_(self.eta_net.bias, -1.5)
        nn.init.normal_(self.lr_lin_net.weight, std=0.02)
        nn.init.constant_(self.lr_lin_net.bias, 0.5)
        nn.init.normal_(self.lr_mlp_net.weight, std=0.02)
        nn.init.constant_(self.lr_mlp_net.bias, -0.5)

        # Fixed seeded unit-variance W1 anchor preserves nonlinearity across D=24+.
        gen = torch.Generator(device="cpu").manual_seed(20260902)
        w1_init = torch.randn(d_k, mem_hidden, generator=gen, dtype=torch.float32)
        w1_init = F.normalize(w1_init, dim=0) * math.sqrt(float(d_k))
        self.register_buffer("w1_init", w1_init)

        self.head = TiedEntityHead(self.embedder)

    def init_memory(self, batch_size: int, device: torch.device) -> Any:
        m_lin = torch.zeros(batch_size, self.d_k, self.d_model, device=device, dtype=torch.float32)
        w1 = self.w1_init.to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        w2 = torch.zeros(batch_size, self.mem_hidden, self.d_model, device=device, dtype=torch.float32)
        s1 = torch.zeros_like(w1)
        s2 = torch.zeros_like(w2)
        return {"M_lin": m_lin, "W1": w1, "W2": w2, "S1": s1, "S2": s2}

    def _clip_grad(self, g: torch.Tensor, max_norm: float = 5.0) -> torch.Tensor:
        norm = g.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return g * (max_norm / norm).clamp(max=1.0).unsqueeze(-1)

    def _clamp_norm(self, mat: torch.Tensor, max_norm: float) -> torch.Tensor:
        norm = mat.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return mat * (max_norm / norm).clamp(max=1.0).unsqueeze(-1)

    def process_day(
        self,
        day_tokens: torch.Tensor,
        mem_state: Any,
        *,
        day_idx: int,
        sleep_steps: int = 1,
    ) -> Tuple[Any, Dict[str, torch.Tensor]]:
        # Keep all day-to-day carries differentiable so pure query CE gradients reach Day 0.
        m_lin = mem_state["M_lin"]
        w1 = mem_state["W1"]
        w2 = mem_state["W2"]
        s1 = mem_state["S1"]
        s2 = mem_state["S2"]

        emb = self.embedder(day_tokens)
        u, r, v, sal, h = self.tuple_stem(emb)
        k = self.binder.bind(u, r)

        with torch.amp.autocast(device_type=day_tokens.device.type, enabled=False):
            h_f = h.float()
            h_ctrl = self.ctrl_adapter(self.ctrl_norm(h_f))
            sal_eff = (sal.float() * torch.sigmoid(self.sal_delta(h_ctrl).squeeze(-1) + 2.0)).clamp(0.0, 1.0)
            v_f = v.float()

            ml_cur = m_lin.float()
            w1_cur = w1.float()
            w2_cur = w2.float()
            s1_cur = s1.float()
            s2_cur = s2.float()

            h1_0 = F.silu(torch.bmm(k, w1_cur)) * self.h_scale
            y_0 = torch.bmm(k, ml_cur) + torch.bmm(h1_0, w2_cur)
            err_0 = (y_0 - v_f) * sal_eff.unsqueeze(-1)
            surprise = err_0.norm(dim=-1).mean(dim=-1, keepdim=True)
            ctx = torch.cat([h_ctrl.mean(dim=1), surprise], dim=-1)

            alpha = torch.sigmoid(self.alpha_net(ctx)).clamp(1e-5, 0.3).unsqueeze(-1)
            eta = torch.sigmoid(self.eta_net(ctx)).clamp(0.0, 0.9).unsqueeze(-1)
            lr_lin = ((3.0 * torch.sigmoid(self.lr_lin_net(ctx))).clamp(0.05, 3.0) / float(self.n_inner)).unsqueeze(-1)
            lr_mlp = ((1.5 * torch.sigmoid(self.lr_mlp_net(ctx))).clamp(0.01, 1.5) / float(self.n_inner)).unsqueeze(-1)

            # Overlap-guarded effective salience keeps parallel chunk updates stable for any L.
            gram = torch.bmm(k, k.transpose(1, 2))
            overlap = torch.bmm(gram.pow(2), sal_eff.unsqueeze(-1)).squeeze(-1).clamp(min=1.0)
            w_sal = (sal_eff / overlap).unsqueeze(-1)

            # Apply day-level decay once per day; anchor W1 toward w1_init.
            w1_anchor = self.w1_init.to(device=w1_cur.device, dtype=torch.float32).unsqueeze(0)
            ml_cur = (1.0 - alpha) * ml_cur
            w1_cur = w1_anchor + (1.0 - alpha) * (w1_cur - w1_anchor)
            w2_cur = (1.0 - alpha) * w2_cur

            m_max = 4.0 * math.sqrt(float(self.d_model))
            w1_max = 2.0 * math.sqrt(float(self.d_k * self.mem_hidden))
            w2_max = 4.0 * math.sqrt(float(self.d_model))

            # Vectorized chunk-parallel analytic SGD + momentum over (M_lin, W1, W2).
            for _ in range(self.n_inner):
                z1 = torch.bmm(k, w1_cur)
                sig_z = torch.sigmoid(z1)
                h1 = (z1 * sig_z) * self.h_scale
                y_hat = torch.bmm(k, ml_cur) + torch.bmm(h1, w2_cur)
                err = (y_hat - v_f) * w_sal

                g_lin = torch.bmm(k.transpose(1, 2), err)
                g_w2 = self._clip_grad(torch.bmm(h1.transpose(1, 2), err))
                dh = torch.bmm(err, w2_cur.transpose(1, 2))
                silu_p = sig_z * (1.0 + z1 * (1.0 - sig_z))
                dz = dh * silu_p * self.h_scale
                g_w1 = self._clip_grad(torch.bmm(k.transpose(1, 2), dz))

                ml_cur = self._clamp_norm(ml_cur - lr_lin * g_lin, m_max)
                s1_cur = eta * s1_cur - lr_mlp * g_w1
                s2_cur = eta * s2_cur - lr_mlp * g_w2
                w1_cur = self._clamp_norm(w1_cur + s1_cur, w1_max)
                w2_cur = self._clamp_norm(w2_cur + s2_cur, w2_max)

        return {"M_lin": ml_cur, "W1": w1_cur, "W2": w2_cur, "S1": s1_cur, "S2": s2_cur}, {}

    def answer_queries(
        self,
        query_tokens: torch.Tensor,
        mem_state: Any,
        last_day_tokens: torch.Tensor,
    ) -> torch.Tensor:
        del last_day_tokens
        with torch.amp.autocast(device_type=query_tokens.device.type, enabled=False):
            cur_u = self.embedder(query_tokens[:, :, 1]).float()
            rel_toks = query_tokens[:, :, 2:5]
            rel_active = rel_toks != PAD_ID
            rel_embs = self.embedder(rel_toks).float()

            ml_f = mem_state["M_lin"].float()
            w1_f = mem_state["W1"].float()
            w2_f = mem_state["W2"].float()

            for hop in range(rel_toks.shape[-1]):
                k_q = self.binder.bind(cur_u, rel_embs[:, :, hop, :])
                h1 = F.silu(torch.bmm(k_q, w1_f)) * self.h_scale
                v_ret = torch.bmm(k_q, ml_f) + torch.bmm(h1, w2_f)
                cur_u = torch.where(rel_active[:, :, hop].unsqueeze(-1), v_ret, cur_u)

        return self.head(cur_u)


def build_model(d_model: int = D_MODEL) -> BaseBrainModel:
    return S2TitansMLP(d_model=d_model)
