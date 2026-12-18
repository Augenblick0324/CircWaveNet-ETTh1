"""Question 3 Proposed Model: CircWaveNet.

CircWaveNet: A Cycle-Aligned Dual-Branch Convolutional Network for Long-Term Time Series Forecasting.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.data import HISTORY, VARIABLES


LOAD_NAMES = tuple(VARIABLES[:-1])
NUM_LOADS = len(LOAD_NAMES)
OT_INDEX = VARIABLES.index("OT")
CYCLE_LEN = 24


class CycleAlignedRecencyNorm(nn.Module):
    """4x24h cycle-aligned recency-weighted reversible normalization (CARN)."""

    def __init__(self, num_vars=len(VARIABLES), cycle_len=CYCLE_LEN, eps_scale=0.1):
        super().__init__()
        self.num_vars = num_vars
        self.cycle_len = cycle_len
        self.eps_scale = eps_scale
        self.decay_logit = nn.Parameter(torch.full((num_vars,), 0.2))

    def cycle_weights(self, num_cycles, device, dtype):
        decay = F.softplus(self.decay_logit).to(device=device, dtype=dtype)
        idx = torch.arange(num_cycles, device=device, dtype=dtype).unsqueeze(1)
        return F.softmax(idx * decay.unsqueeze(0), dim=0)

    def normalize(self, x):
        batch, seq_len, channels = x.shape
        num_cycles = seq_len // self.cycle_len
        cycle_means = x.reshape(batch, num_cycles, self.cycle_len, channels).mean(dim=2)
        weights = self.cycle_weights(num_cycles, x.device, x.dtype)
        mean = (cycle_means * weights.unsqueeze(0)).sum(dim=1, keepdim=True)
        centered = x - mean
        scale = torch.sqrt(centered.square().mean(dim=1, keepdim=True) + self.eps_scale ** 2)
        return centered / scale, mean, scale

    def denormalize(self, y, mean, scale):
        return y * scale + mean


class UniformRevIN(nn.Module):
    """Equal-weight reversible instance normalization without affine parameters."""

    def __init__(self, eps_scale=0.1):
        super().__init__()
        self.eps_scale = eps_scale

    def normalize(self, x):
        mean = x.mean(dim=1, keepdim=True)
        centered = x - mean
        scale = torch.sqrt(centered.square().mean(dim=1, keepdim=True) + self.eps_scale ** 2)
        return centered / scale, mean, scale

    def denormalize(self, y, mean, scale):
        return y * scale + mean


class LastPointAnchorNorm(nn.Module):
    """Single last-observation subtraction anchor (NLinear-style)."""

    def normalize(self, x):
        anchor = x[:, -1:, :]
        return x - anchor, anchor, None

    def denormalize(self, y, anchor, scale):
        return y + anchor


class GatedDilatedConvBlock(nn.Module):
    """WaveNet-style gated multi-scale causal dilated 1D convolution block."""

    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.15):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.filter_conv = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.gate_conv = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.residual_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.skip_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.GroupNorm(num_groups=4, num_channels=channels)

    def forward(self, x):
        padded = F.pad(x, (self.pad, 0))
        gated = self.dropout(torch.tanh(self.filter_conv(padded)) * torch.sigmoid(self.gate_conv(padded)))
        return self.norm(x + self.residual_proj(gated)), self.skip_proj(gated)


class EnvelopeWaveNetBranch(nn.Module):
    """Channel-independent slow envelope encoder + order-preserving linear projector."""

    def __init__(self, history, horizon, d_model=32, dilations=(1, 2, 4), dropout=0.15):
        super().__init__()
        self.horizon = horizon
        self.in_proj = nn.Conv1d(1, d_model, kernel_size=1)
        self.blocks = nn.ModuleList([
            GatedDilatedConvBlock(d_model, kernel_size=3, dilation=d, dropout=dropout) for d in dilations
        ])
        self.out_proj = nn.Sequential(nn.GELU(), nn.Conv1d(d_model, 1, kernel_size=1))
        self.temporal_proj = nn.Linear(history, horizon)
        with torch.no_grad():
            self.temporal_proj.weight.fill_(1.0 / history)
            self.temporal_proj.bias.zero_()

    def forward(self, envelope):
        batch, seq_len, channels = envelope.shape
        x = envelope.permute(0, 2, 1).reshape(batch * channels, 1, seq_len)
        h = self.in_proj(x)
        skip_sum = torch.zeros_like(h)
        for block in self.blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip
        projected = self.temporal_proj((x + self.out_proj(skip_sum)).squeeze(1))
        return projected.reshape(batch, channels, self.horizon).permute(0, 2, 1)


class PhaseLockedHarmonicBranch(nn.Module):
    """24h phase-aligned diurnal harmonic extractor with circular 1D clock convolutions."""

    def __init__(self, history, horizon, d_phase=32, cycle_len=CYCLE_LEN, dropout=0.15):
        super().__init__()
        self.cycle_len = cycle_len
        self.in_cycles = history // cycle_len
        self.out_cycles = horizon // cycle_len
        self.cycle_in = nn.Conv1d(self.in_cycles, d_phase, kernel_size=1)
        self.circ_conv1 = nn.Conv1d(d_phase, d_phase, kernel_size=3, padding=1, padding_mode="circular")
        self.circ_conv2 = nn.Conv1d(d_phase, d_phase, kernel_size=5, padding=2, padding_mode="circular")
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.GroupNorm(num_groups=4, num_channels=d_phase)
        self.base_head = nn.Conv1d(d_phase, 1, kernel_size=1)
        self.day_evolve = nn.Conv1d(d_phase, self.out_cycles, kernel_size=1)
        self.direct_cycle_mix = nn.Linear(self.in_cycles, self.out_cycles)
        with torch.no_grad():
            self.direct_cycle_mix.weight.fill_(1.0 / self.in_cycles)
            self.direct_cycle_mix.bias.zero_()
            nn.init.normal_(self.day_evolve.weight, std=0.01)
            self.day_evolve.bias.zero_()

    def forward(self, residual):
        batch, _, channels = residual.shape
        folded = residual.permute(0, 2, 1).reshape(batch * channels, self.in_cycles, self.cycle_len)
        direct = self.direct_cycle_mix(folded.transpose(1, 2)).transpose(1, 2)
        h = self.cycle_in(folded)
        h = self.norm(h + F.gelu(self.circ_conv2(self.dropout(F.gelu(self.circ_conv1(h))))))
        out_cycles = direct + 0.5 * self.base_head(h).expand(-1, self.out_cycles, -1) + self.day_evolve(h)
        return out_cycles.reshape(batch, channels, self.out_cycles * self.cycle_len).permute(0, 2, 1)


class AsymmetricThermalLagCoupling(nn.Module):
    """Unidirectional causal load-to-OT lag coupling module (ATLC)."""

    def __init__(self, num_loads=NUM_LOADS, init_taus=(2.0, 6.0, 16.0, 48.0), max_lag=48, clamp_limit=4.0, init_gate=0.01, dropout=0.15):
        super().__init__()
        self.num_loads = num_loads
        self.num_taus = len(init_taus)
        self.max_lag = max_lag
        self.clamp_limit = clamp_limit
        self.tau_min = 0.5
        init_raw = [math.log(math.expm1(max(t - self.tau_min, 0.1))) for t in init_taus]
        self.tau_raw = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))
        self.register_buffer("lags", torch.arange(max_lag, dtype=torch.float32))
        self.w_lin = nn.Parameter(torch.empty(num_loads, self.num_taus))
        self.w_quad = nn.Parameter(torch.empty(num_loads, self.num_taus))
        nn.init.normal_(self.w_lin, std=0.05)
        nn.init.normal_(self.w_quad, std=0.03)
        self.refine = nn.Sequential(
            nn.Linear(num_loads * self.num_taus * 2, 16), nn.GELU(), nn.Dropout(dropout), nn.Linear(16, 1)
        )
        with torch.no_grad():
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)
        self.injection_gate = nn.Parameter(torch.tensor(float(init_gate), dtype=torch.float32))

    def get_taus(self):
        return self.tau_min + F.softplus(self.tau_raw)

    def get_kernels(self):
        decay = torch.exp(-self.lags.unsqueeze(0) / self.get_taus().unsqueeze(1))
        return decay / decay.sum(dim=1, keepdim=True)

    def _causal_filter(self, seq):
        batch, total_len, num_loads = seq.shape
        weight = torch.flip(self.get_kernels(), dims=[1]).unsqueeze(1)
        x = F.pad(seq.permute(0, 2, 1).reshape(batch * num_loads, 1, total_len), (self.max_lag - 1, 0), mode="replicate")
        return F.conv1d(x, weight).reshape(batch, num_loads, self.num_taus, total_len).permute(0, 3, 1, 2)

    def forward(self, hist_loads, fut_loads):
        hist_len = hist_loads.shape[1]
        loads = torch.cat([hist_loads, fut_loads], dim=1)
        u_lin = self.clamp_limit * torch.tanh(loads / self.clamp_limit)
        u_quad = (u_lin.square() - 1.0) / self.clamp_limit
        h_lin_all = self._causal_filter(u_lin)
        h_quad_all = self._causal_filter(u_quad)
        h_lin = h_lin_all[:, hist_len:] - h_lin_all[:, :hist_len].mean(dim=1, keepdim=True)
        h_quad = h_quad_all[:, hist_len:] - h_quad_all[:, :hist_len].mean(dim=1, keepdim=True)
        phys_lin = (h_lin * self.w_lin.view(1, 1, self.num_loads, self.num_taus)).sum(dim=(2, 3))
        phys_quad = (h_quad * self.w_quad.view(1, 1, self.num_loads, self.num_taus)).sum(dim=(2, 3))
        refine = self.refine(torch.cat([h_lin.flatten(2), h_quad.flatten(2)], dim=-1)).squeeze(-1)
        return self.injection_gate * (phys_lin + phys_quad + refine)

    @torch.no_grad()
    def export_physics(self):
        taus = self.get_taus().detach().cpu()
        order = torch.argsort(taus)
        taus_s = taus[order]
        kernels = self.get_kernels().detach().cpu()[order]
        gate = float(self.injection_gate.detach().cpu().item())
        eff_lin = gate * self.w_lin.detach().cpu()[:, order]
        eff_quad = gate * self.w_quad.detach().cpu()[:, order]
        return {
            "load_names": list(LOAD_NAMES),
            "tau_hours": taus_s.tolist(),
            "injection_gate": gate,
            "max_lag_hours": self.max_lag,
            "effective_linear_weights": eff_lin.tolist(),
            "effective_quadratic_weights": eff_quad.tolist(),
            "impulse_response_linear": (eff_lin @ kernels).tolist(),
        }


class CircWaveNet(nn.Module):
    """CircWaveNet: Cycle-Aligned Dual-Branch Convolutional Network (44k / 68k params)."""

    def __init__(
        self,
        horizon: int,
        *,
        history: int = HISTORY,
        d_model: int = 32,
        d_phase: int = 32,
        dilations=(1, 2, 4),
        envelope_kernel: int = 25,
        dropout: float = 0.15,
        norm_mode: str = "carn",
        use_phase: bool = True,
        use_atlc: bool = True,
    ):
        super().__init__()
        if norm_mode not in ("carn", "revin", "last_point", "none"):
            raise ValueError(f"Unsupported norm_mode: {norm_mode}")
        self.norm_mode = norm_mode
        self.use_phase = use_phase
        self.use_atlc = use_atlc
        self.envelope_kernel = envelope_kernel

        self.carn = CycleAlignedRecencyNorm() if norm_mode == "carn" else None
        self.revin = UniformRevIN() if norm_mode == "revin" else None
        self.last_anchor = LastPointAnchorNorm() if norm_mode == "last_point" else None
        self.envelope_branch = EnvelopeWaveNetBranch(history, horizon, d_model=d_model, dilations=dilations, dropout=dropout)
        self.phase_branch = PhaseLockedHarmonicBranch(history, horizon, d_phase=d_phase, dropout=dropout) if use_phase else None
        self.atlc = AsymmetricThermalLagCoupling(dropout=dropout) if use_atlc else None

    def _extract_envelope(self, x):
        pad = self.envelope_kernel // 2
        xp = F.pad(x.permute(0, 2, 1), (pad, pad), mode="replicate")
        return F.avg_pool1d(xp, kernel_size=self.envelope_kernel, stride=1).permute(0, 2, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.norm_mode == "carn":
            x_norm, mean, scale = self.carn.normalize(inputs)
        elif self.norm_mode == "revin":
            x_norm, mean, scale = self.revin.normalize(inputs)
        elif self.norm_mode == "last_point":
            x_norm, mean, scale = self.last_anchor.normalize(inputs)
        else:
            x_norm, mean, scale = inputs, None, None

        if self.use_phase:
            envelope = self._extract_envelope(x_norm)
            y_base = self.envelope_branch(envelope) + self.phase_branch(x_norm - envelope)
        else:
            y_base = self.envelope_branch(x_norm)

        if self.use_atlc:
            ot_delta = self.atlc(x_norm[:, :, :NUM_LOADS], y_base[:, :, :NUM_LOADS])
            y_norm = torch.cat([y_base[:, :, :NUM_LOADS], y_base[:, :, OT_INDEX:] + ot_delta.unsqueeze(-1)], dim=-1)
        else:
            y_norm = y_base

        if self.norm_mode == "carn":
            return self.carn.denormalize(y_norm, mean, scale)
        if self.norm_mode == "revin":
            return self.revin.denormalize(y_norm, mean, scale)
        if self.norm_mode == "last_point":
            return self.last_anchor.denormalize(y_norm, mean, scale)
        return y_norm

    def export_atlc_physics(self):
        return self.atlc.export_physics() if self.atlc is not None else None


class ValueSlopeLoss(nn.Module):
    """Composite MSE value loss + small-weight first-order temporal slope loss."""

    def __init__(self, slope_weight: float = 0.05):
        super().__init__()
        self.slope_weight = float(slope_weight)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = F.mse_loss(pred, target)
        if self.slope_weight > 0.0:
            loss = loss + self.slope_weight * F.mse_loss(pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1])
        return loss
