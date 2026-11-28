"""online_adaptive_policy.py — Test-Time Online Self-Supervised Thermal Adaptation Policy.

Implements `OnlineAdaptiveThermalPolicy` for the NeurIPS 2026 Smart Buildings
Competition, extending `EmptyDayConsistentPolicy` (from `physics_foundation.py`)
with online test-time self-supervised adaptation inside `get_action(obs)`.

Key mechanisms:
1. Self-Supervised Online Label Extraction (No Reward Needed):
   At step t+1, actual zone temperatures T_{t+1} arrive in obs_{t+1}. Comparing
   against the uncontaminated causal Base RLS 1-step temperature prediction yields
   exact per-zone drift residual targets y_t without waiting for environment reward.
2. Rolling 24-Hour Test-Time Replay Buffer:
   `self._test_buffer = deque(maxlen=288)` stores the most recent 24h (288 x 5-min)
   of valid causal transitions (x_{t-1}, y_t, optional frozen embedding) for the
   specific building currently under test.
3. Lightweight CPU Online Adapter Update (< 2 ms/step budget):
   Freezes any pretrained `ThermalResidualResNet` ensemble and adapts only a
   lightweight `OnlineThermalAdapter` on CPU using `torch.set_grad_enabled(True)`
   on small mini-batches every K steps (default K=12 = 1 hour, SGD lr=1e-5). Uses
   zero-copy NumPy parameter views for sub-millisecond eval inference while
   preserving exact PyTorch autograd parity.
4. 5-Layer Physical Safety Scaffold:
   - Layer 1: Zero-Init Identity (adapter output == 0.0 identically at t=0).
   - Layer 2: Bounded Box Clamp (`[-2.0K, +2.0K]` smooth tanh clamp + drift clamp).
   - Layer 3: One-Way Physics Safety Interlock (`T_zone < T_low - 0.15K` immediately
     disables neural intervention and boosts hot water setpoint to 345K).
   - Layer 4: Epistemic Shrinkage (`MSE_nn > 1.2 * MSE_base` against uncontaminated
     Pure-Base RLS shrinks `alpha_eff -> 0`, returning 100% control to Base).
   - Layer 5: Smooth Sigmoid Climate Gating (`alpha_climate = sigmoid((10C - OAT)/2.5C)`)
     available both for optional smooth warm-idling (`use_smooth_physics=True`) and via
     the dict-safe `SmoothClimateGatedActionWrapper` for optional 4D AHU residual policies.
5. Standalone Kaggle Inference Server Compatibility:
   Works cleanly with `smart_buildings_inference_server.SmartBuildingsInferenceServer`,
   both with pretrained `ThermalResidualResNet` ensembles and completely standalone.
"""

from collections import deque
import copy
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from physics_foundation import EmptyDayConsistentPolicy, TransferPolicy, bounded_rls
from thermal_residual_net import (
    THERMAL_FEAT_DIM,
    THERMAL_FEAT_V3_COLS,
    THERMAL_FEAT_V3_DIM,
    ThermalResidualResNet,
    extract_wall_neighbors_simple,
)

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def compute_climate_sigmoid(
    oat_c: float,
    center_temp_c: float = 10.0,
    transition_width_c: float = 2.5,
) -> float:
    """Continuous sigmoid climate gate: ~1 in cold weather (<5C), ~0 in warm weather (>15C)."""
    z = (float(center_temp_c) - float(oat_c)) / max(float(transition_width_c), 1e-4)
    z = float(np.clip(z, -20.0, 20.0))
    return 1.0 / (1.0 + math.exp(-z))


def compute_safety_low_band(
    policy: EmptyDayConsistentPolicy,
    obs_arr: np.ndarray,
    observed: np.ndarray,
) -> np.ndarray:
    """Compute side-effect-free, un-dampened lower band T_low for Layer 3 safety interlock.

    Mirrors EmptyDayConsistentPolicy -> ErrorReserveJointThermalPolicy -> TransferPolicy._band
    without mutating `empty_day_relaxed_steps` and without `recovery_steps` dampening, so
    `T_zone < T_low - 0.15K` fires at the true 0.15K threshold even when `recovery_steps > 1.0`.
    """
    hour = policy._hour(obs_arr)
    if not np.isfinite(hour):
        hour = (policy.start_hour + policy.step_count / 12.0) % 24.0

    if policy.comfort_now_index is not None and np.isfinite(obs_arr[policy.comfort_now_index]):
        now = bool(obs_arr[policy.comfort_now_index] > 0.5)
    else:
        now = bool(policy.start_hour <= hour < policy.end_hour)

    if policy.comfort_soon_index is not None and np.isfinite(obs_arr[policy.comfort_soon_index]):
        soon = bool(obs_arr[policy.comfort_soon_index] > 0.5)
    else:
        soon = now

    # Empty-day relaxation check (read-only: does NOT increment empty_day_relaxed_steps)
    if now and policy.occupancy_index is not None:
        occupants = float(obs_arr[policy.occupancy_index])
        elapsed = (hour - policy.start_hour) % 24.0
        scheduled_duration = (policy.end_hour - policy.start_hour) % 24.0
        confirm_h = float(getattr(policy, "EMPTY_CONFIRMATION_HOURS", 2.0))
        if np.isfinite(occupants) and occupants == 0.0 and confirm_h <= elapsed < scheduled_duration:
            return np.full(policy.n_zones, float(policy.parameters["standby_minimum"]), dtype=float)

    default = policy.comfort_band if now else policy.eco_band
    low = np.full(policy.n_zones, float(default[0]), dtype=float)
    high = np.full(policy.n_zones, float(default[1]), dtype=float)
    valid = (policy.zone_low_obs >= 0) & (policy.zone_high_obs >= 0)
    if np.any(valid):
        sensor_low = obs_arr[policy.zone_low_obs[valid]].astype(float)
        sensor_high = obs_arr[policy.zone_high_obs[valid]].astype(float)
        good = (
            np.isfinite(sensor_low)
            & np.isfinite(sensor_high)
            & (sensor_low > 150.0)
            & (sensor_high < 450.0)
            & (sensor_high > sensor_low)
        )
        indices = np.flatnonzero(valid)[good]
        low[indices] = sensor_low[good]
        high[indices] = sensor_high[good]

    if now:
        low = np.maximum(low, float(policy.comfort_band[0]))
        high = np.minimum(high, float(policy.comfort_band[1]))
    elif soon:
        remaining = max(0.0, (policy.start_hour - hour) % 24.0)
        progress = float(
            np.clip(1.0 - remaining / max(0.1, float(policy.parameters["precondition_hours"])), 0.0, 1.0)
        )
        low = np.full(
            policy.n_zones,
            policy.eco_band[0] + progress * (policy.comfort_band[0] - policy.eco_band[0]),
            dtype=float,
        )
        high = np.full(
            policy.n_zones,
            policy.eco_band[1] + progress * (policy.comfort_band[1] - policy.eco_band[1]),
            dtype=float,
        )
    else:
        low[:] = float(policy.parameters["standby_minimum"])
        high[:] = float(policy.parameters["standby_maximum"])

    margin = float(policy.parameters["comfort_margin"]) if (now or soon) else 0.0
    low += margin
    high -= margin

    if now and hasattr(policy, "model_error"):
        extra = np.minimum(
            np.clip(0.5 * (policy.model_error - 0.08), 0.0, 0.25),
            0.25 * np.maximum(high - low, 0.0),
        )
        low = low + extra
    return low


class OnlineThermalAdapter(nn.Module):
    """Lightweight CPU adapter with Zero-Init Identity and bounded smooth box clamp.

    Combines:
    - A direct zero-initialized linear skip (`in_dim -> 1`) so step-1 gradients
      immediately correct linear distribution shift on the 18 Universal v3 features.
    - A small nonlinear bottleneck (`in_dim -> hidden_dim -> 1`, zero-init output)
      to capture nonlinear solar/occupancy/thermal-lag interactions.
    - An optional zero-initialized linear head (`emb_dim -> 1`) over frozen
      `ThermalResidualResNet` penultimate embeddings when pretrained nets are provided.
    """

    def __init__(
        self,
        in_dim: int = THERMAL_FEAT_V3_DIM,
        hidden_dim: int = 32,
        emb_dim: int = 0,
        max_corr: float = 2.0,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.emb_dim = int(emb_dim)
        self.max_corr = float(max_corr)

        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, 1)
        self.linear_skip = nn.Linear(self.in_dim, 1)
        self.emb_head = nn.Linear(self.emb_dim, 1) if self.emb_dim > 0 else None

        self.reset_identity(seed=seed)

    def reset_identity(self, seed: Optional[int] = None) -> None:
        """Layer 1 Safety: Deterministic Zero-Init Identity so adapter(x) == 0.0 at t=0."""
        with torch.no_grad():
            bound = 1.0 / math.sqrt(max(self.in_dim, 1))
            if seed is not None:
                gen = torch.Generator(device=self.fc1.weight.device)
                gen.manual_seed(int(seed))
                self.fc1.weight.uniform_(-bound, bound, generator=gen)
            else:
                self.fc1.weight.uniform_(-bound, bound)
            self.fc1.bias.zero_()
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()
            self.linear_skip.weight.zero_()
            self.linear_skip.bias.zero_()
            if self.emb_head is not None:
                self.emb_head.weight.zero_()
                self.emb_head.bias.zero_()

    def forward(self, x: torch.Tensor, emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = F.gelu(self.fc1(x), approximate="tanh")
        raw = self.linear_skip(x) + self.fc2(h)
        if self.emb_head is not None and emb is not None:
            raw = raw + self.emb_head(emb)
        # Layer 2 Safety: Smooth bounded box clamp in (-max_corr, +max_corr)
        scale = max(self.max_corr, 1e-6)
        return scale * torch.tanh(raw / scale)


class OnlineAdaptiveThermalPolicy(EmptyDayConsistentPolicy):
    """EmptyDayConsistentPolicy upgraded with Online Test-Time Self-Supervised Adaptation.

    Directly compatible with `smart_buildings_inference_server.SmartBuildingsInferenceServer`
    (all optional parameters have safe defaults, CPU-only inference/update, strict action bounds).
    """

    name = "online_adaptive_thermal_policy"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any = None,
        parameters: Optional[dict[str, Any]] = None,
        thermal_nets: Optional[Union[nn.Module, Sequence[nn.Module]]] = None,
        alpha_nn: float = 0.75,
        online_lr: float = 1e-5,
        update_freq: int = 12,
        batch_size: int = 16,
        buffer_maxlen: int = 288,
        adapter_hidden: int = 32,
        adapter_clip: float = 2.0,
        max_drift_corr: float = 0.80,
        mse_fail_ratio: float = 1.20,
        mse_warmup_steps: int = 6,
        mse_window: int = 36,
        interlock_margin_k: float = 0.15,
        interlock_water_k: float = 345.0,
        loss_type: str = "huber",
        optimizer_type: str = "sgd",
        anchor_weight: float = 1e-4,
        grad_clip_norm: float = 0.5,
        use_smooth_physics: bool = False,
        climate_center_c: float = 10.0,
        climate_width_c: float = 2.5,
        online_adaptation: bool = True,
        seed: int = 42,
    ):
        self.building_meta_data = building_meta_data
        self.cpu_dev = torch.device("cpu")

        # Deep-copy and freeze any pretrained thermal networks strictly on CPU
        # so caller GPU/CPU modules are never mutated and GPU/CPU mismatch cannot occur.
        if thermal_nets is None:
            raw_nets: list[nn.Module] = []
        elif isinstance(thermal_nets, (list, tuple)):
            raw_nets = [n for n in thermal_nets if n is not None]
        else:
            raw_nets = [thermal_nets]

        self.thermal_nets: list[nn.Module] = []
        self._net_in_dims: list[int] = []
        emb_dims: list[int] = []
        for idx, net in enumerate(raw_nets):
            net_cpu = copy.deepcopy(net).to(self.cpu_dev)
            net_cpu.eval()
            for p in net_cpu.parameters():
                p.requires_grad_(False)
            in_d = self._infer_net_in_dim(net_cpu)
            if in_d < 1 or in_d > THERMAL_FEAT_V3_DIM:
                raise ValueError(
                    f"thermal_nets[{idx}] expects in_dim={in_d}, which exceeds supported "
                    f"Universal v3 feature dim ({THERMAL_FEAT_V3_DIM})."
                )
            self.thermal_nets.append(net_cpu)
            self._net_in_dims.append(in_d)
            emb_dims.append(self._infer_net_emb_dim(net_cpu))

        # Enable frozen-embedding adapter head only if all nets expose matching penultimate dim
        self._use_frozen_emb = (
            bool(emb_dims) and all(d > 0 for d in emb_dims) and len(set(emb_dims)) == 1
        )
        self._emb_dim = emb_dims[0] if self._use_frozen_emb else 0

        self.alpha_nn = float(np.clip(alpha_nn, 0.0, 1.0))
        self.online_lr = float(online_lr)
        self.update_freq = max(1, int(update_freq))
        self.batch_size = max(1, int(batch_size))
        self.buffer_maxlen = max(16, int(buffer_maxlen))
        self.adapter_hidden = max(4, int(adapter_hidden))
        self.adapter_clip = float(max(adapter_clip, 0.1))
        self.max_drift_corr = float(max(max_drift_corr, 0.05))
        self.target_clip = float(self.adapter_clip)
        self.mse_fail_ratio = float(max(mse_fail_ratio, 1.01))
        self.mse_warmup_steps = max(1, int(mse_warmup_steps))
        self.mse_window = max(self.mse_warmup_steps, int(mse_window))
        self.interlock_margin_k = float(max(interlock_margin_k, 0.0))
        self.interlock_water_k = float(interlock_water_k)
        self.loss_type = str(loss_type).lower()
        self.optimizer_type = str(optimizer_type).lower()
        self.anchor_weight = float(max(anchor_weight, 0.0))
        self.grad_clip_norm = float(max(grad_clip_norm, 1e-3))
        self.use_smooth_physics = bool(use_smooth_physics)
        self.climate_center_c = float(climate_center_c)
        self.climate_width_c = float(climate_width_c)
        self.online_adaptation = bool(online_adaptation)
        self._seed = int(seed)

        self._init_parameters = dict(self.DEFAULTS)
        if parameters:
            self._init_parameters.update(parameters)

        self.adapter = OnlineThermalAdapter(
            in_dim=THERMAL_FEAT_V3_DIM,
            hidden_dim=self.adapter_hidden,
            emb_dim=self._emb_dim,
            max_corr=self.adapter_clip,
            seed=self._seed,
        ).to(self.cpu_dev)
        self.adapter.eval()

        # super().__init__ calls self.reset(), which initializes buffers, RNG, and optimizer
        super().__init__(building_meta_data, action_spec, parameters)
        self._base_hot_water_target = float(self._init_parameters["hot_water_target"])

    @staticmethod
    def _infer_net_in_dim(net: nn.Module) -> int:
        if hasattr(net, "in_proj") and isinstance(net.in_proj, nn.Sequential) and len(net.in_proj) > 0:
            first = net.in_proj[0]
            if hasattr(first, "in_features"):
                return int(first.in_features)
        for mod in net.modules():
            if isinstance(mod, nn.Linear):
                return int(mod.in_features)
        return THERMAL_FEAT_V3_DIM

    @staticmethod
    def _infer_net_emb_dim(net: nn.Module) -> int:
        if (
            hasattr(net, "in_proj")
            and hasattr(net, "block1")
            and hasattr(net, "block2")
            and hasattr(net, "head")
            and hasattr(net, "max_corr")
            and isinstance(net.head, nn.Linear)
        ):
            return int(net.head.in_features)
        return 0

    def _build_optimizer(self) -> torch.optim.Optimizer:
        if self.optimizer_type == "adamw":
            return torch.optim.AdamW(
                self.adapter.parameters(),
                lr=self.online_lr,
                weight_decay=self.anchor_weight,
            )
        return torch.optim.SGD(
            self.adapter.parameters(),
            lr=self.online_lr,
            momentum=0.9,
            weight_decay=self.anchor_weight,
        )

    def _sync_adapter_numpy_views(self) -> None:
        """Bind zero-copy NumPy views to CPU adapter tensors for ultra-fast eval inference."""
        self._np_w1 = self.adapter.fc1.weight.detach().numpy()
        self._np_b1 = self.adapter.fc1.bias.detach().numpy()
        self._np_w2 = self.adapter.fc2.weight.detach().numpy()
        self._np_b2 = self.adapter.fc2.bias.detach().numpy()
        self._np_ws = self.adapter.linear_skip.weight.detach().numpy()
        self._np_bs = self.adapter.linear_skip.bias.detach().numpy()
        if self.adapter.emb_head is not None:
            self._np_we = self.adapter.emb_head.weight.detach().numpy()
            self._np_be = self.adapter.emb_head.bias.detach().numpy()
        else:
            self._np_we = None
            self._np_be = None

    def reset(self) -> None:
        if hasattr(self, "_init_parameters"):
            self.parameters = dict(self._init_parameters)
        super().reset()
        # Reset adapter to exact deterministic Zero-Init Identity and fresh optimizer state
        self.adapter.reset_identity(seed=self._seed)
        self.adapter.eval()
        self.adapter_opt = self._build_optimizer()
        self._sync_adapter_numpy_views()

        # Optional smooth warm-idling state
        self._heat_impulse = 0.0
        self._water_target_smooth = 310.0

        # Isolated deterministic RNG for buffer sampling
        self._rng = np.random.default_rng(self._seed)

        # Rolling 24-hour test-time replay buffer (288 x 5-min steps)
        self._test_buffer: deque = deque(maxlen=self.buffer_maxlen)

        # Temporal feature histories matching ThermalAugmentedV3Policy
        self._temp_hist: deque = deque(maxlen=7)
        self._oat_hist: deque = deque(maxlen=7)
        self.wall_neighbors = extract_wall_neighbors_simple(
            self.metadata.get("zone_map"), self.zone_ids
        )

        # Pre-computed static geometric arrays for vectorized O(1) per-step feature building
        self._log_area_feat = (
            np.log1p(np.clip(self.zone_area, 0.0, 1e5)) / 5.0
        ).astype(np.float32)
        self._nbr_weight_mat = np.zeros((self.n_zones, self.n_zones), dtype=np.float32)
        self._has_nbr = np.zeros(self.n_zones, dtype=np.float32)
        for j, nl in enumerate(self.wall_neighbors):
            if nl:
                self._nbr_weight_mat[j, nl] = 1.0 / float(len(nl))
                self._has_nbr[j] = 1.0
        self._x18_buf = np.zeros((self.n_zones, THERMAL_FEAT_V3_DIM), dtype=np.float32)
        self._x18_buf[:, 10] = self._log_area_feat

        # Strictly causal context & per-step mode-keyed frozen-net cache
        self._cur_ctx = None
        self._prev_ctx = None
        self._learned_this_step = False
        self._step_counter = 0
        self._cached_frozen_mode: Optional[bool] = None
        self._cached_frozen_out: Optional[tuple[np.ndarray, Optional[np.ndarray]]] = None
        self._cached_step_nn_corr: Optional[np.ndarray] = None
        self._logged_nn_corr_this_step = False

        # Safety & Epistemic Shrinkage state
        self._effective_alpha = self.alpha_nn
        self._safety_interlock_active = False
        self._interlock_count = 0
        self._shrinkage_zero_count = 0
        self._online_updates_count = 0

        # Rolling prediction MSE diagnostics (24h history + recent gating window)
        self._online_mse_history: deque = deque(maxlen=self.buffer_maxlen)
        self._base_mse_history: deque = deque(maxlen=self.buffer_maxlen)
        self._recent_mse_nn: deque = deque(maxlen=self.mse_window)
        self._recent_mse_base: deque = deque(maxlen=self.mse_window)
        self._ema_mse_nn: Optional[float] = None
        self._ema_mse_base: Optional[float] = None
        self._nn_corr_log: list[float] = []
        self._alpha_log: list[float] = []
        self._loss_log: list[float] = []
        self._update_times_ms: list[float] = []

    @property
    def effective_alpha(self) -> float:
        return float(self._effective_alpha)

    @property
    def online_mse_nn(self) -> float:
        return float(np.mean(self._online_mse_history)) if self._online_mse_history else 0.0

    @property
    def online_mse_base(self) -> float:
        return float(np.mean(self._base_mse_history)) if self._base_mse_history else 0.0

    def get_diagnostics(self) -> dict[str, Any]:
        """Return summary telemetry for monitoring online adaptation and safety triggers."""
        return {
            "steps": int(self._step_counter),
            "buffer_len": len(self._test_buffer),
            "online_updates": int(self._online_updates_count),
            "mean_update_ms": float(np.mean(self._update_times_ms)) if self._update_times_ms else 0.0,
            "effective_alpha": float(self._effective_alpha),
            "mean_alpha": float(np.mean(self._alpha_log)) if self._alpha_log else float(self.alpha_nn),
            "mean_nn_corr_K": float(np.mean(self._nn_corr_log)) if self._nn_corr_log else 0.0,
            "mse_base": self.online_mse_base,
            "mse_nn": self.online_mse_nn,
            "rmse_base_K": math.sqrt(max(self.online_mse_base, 0.0)),
            "rmse_nn_K": math.sqrt(max(self.online_mse_nn, 0.0)),
            "interlock_triggers": int(self._interlock_count),
            "shrinkage_zero_steps": int(self._shrinkage_zero_count),
            "last_update_loss": float(self._loss_log[-1]) if self._loss_log else None,
        }

    # ------------------------------------------------------------------
    # Universal v3 Feature Extraction (18 dims, strictly causal & vectorized)
    # ------------------------------------------------------------------
    def _hour(self, obs: Any) -> float:
        """NaN-safe hour-of-day extraction matching TransferPolicy._hour on valid inputs."""
        sine = self.field_index.get("hod_sin_000")
        cosine = self.field_index.get("hod_cos_000")
        if sine is not None and cosine is not None:
            s_val = float(obs[sine])
            c_val = float(obs[cosine])
            if np.isfinite(s_val) and np.isfinite(c_val) and (s_val != 0.0 or c_val != 0.0):
                return (math.atan2(s_val, c_val) % (2.0 * math.pi)) * 12.0 / math.pi
        return (self.start_hour + self.step_count / 12.0) % 24.0

    def _extract_base_ctx(self, obs_arr: np.ndarray) -> tuple[float, float, float]:
        s_idx = self.field_index.get("hod_sin_000")
        c_idx = self.field_index.get("hod_cos_000")
        if (
            s_idx is not None
            and c_idx is not None
            and np.isfinite(obs_arr[s_idx])
            and np.isfinite(obs_arr[c_idx])
        ):
            h_sin = float(obs_arr[s_idx])
            h_cos = float(obs_arr[c_idx])
        else:
            hour = self._hour(obs_arr)
            h_sin = math.sin(hour * math.pi / 12.0)
            h_cos = math.cos(hour * math.pi / 12.0)
        occ_raw = float(obs_arr[self.occupancy_index]) if self.occupancy_index is not None else 0.0
        occ_norm = math.log1p(max(occ_raw, 0.0)) / 5.0 if np.isfinite(occ_raw) else 0.0
        return (h_sin, h_cos, occ_norm)

    def _extract_ctx_v3(
        self, obs_arr: np.ndarray, temps: np.ndarray, oat_c: float
    ):
        """Extract time/occupancy/temporal/spatial context from obs_arr (vectorized)."""
        h_sin, h_cos, occ_norm = self._extract_base_ctx(obs_arr)

        temps_f32 = temps.astype(np.float32, copy=True)
        self._temp_hist.append(temps_f32)
        self._oat_hist.append(float(oat_c))

        t_15m = self._temp_hist[max(0, len(self._temp_hist) - 4)]
        t_30m = self._temp_hist[0]
        dT_15m = (temps_f32 - t_15m) * 0.5
        dT_30m = (temps_f32 - t_30m) * 0.5
        d_oat_30m = float(np.clip((oat_c - self._oat_hist[0]) * 0.2, -3.0, 3.0))

        s_idx = self.field_index.get("dow_sin_000")
        c_idx = self.field_index.get("dow_cos_000")
        if (
            s_idx is not None
            and c_idx is not None
            and np.isfinite(obs_arr[s_idx])
            and np.isfinite(obs_arr[c_idx])
        ):
            dow_sin, dow_cos = float(obs_arr[s_idx]), float(obs_arr[c_idx])
        else:
            ang = 2.0 * math.pi * ((self.step_count / 12.0) % 168.0) / 168.0
            dow_sin, dow_cos = math.sin(ang), math.cos(ang)

        spread = np.zeros(self.n_zones, dtype=np.float32)
        for grp in self.groups:
            if grp.size > 1:
                g_t = temps_f32[grp]
                spread[grp] = float(g_t.max() - g_t.min()) * 0.5

        nbr_diff = ((self._nbr_weight_mat @ temps_f32) - temps_f32 * self._has_nbr) * 0.2

        extra7 = np.empty((self.n_zones, 7), dtype=np.float32)
        extra7[:, 0] = np.clip(nbr_diff, -5.0, 5.0)
        extra7[:, 1] = np.clip(dT_15m, -5.0, 5.0)
        extra7[:, 2] = np.clip(dT_30m, -5.0, 5.0)
        extra7[:, 3] = np.clip(spread, 0.0, 5.0)
        extra7[:, 4] = dow_sin
        extra7[:, 5] = dow_cos
        extra7[:, 6] = d_oat_30m
        if not np.isfinite(extra7).all():
            np.nan_to_num(extra7, copy=False, nan=0.0, posinf=5.0, neginf=-5.0)
        return (h_sin, h_cos, occ_norm, extra7)

    def _build_v3_features_from_base(self, feats: np.ndarray, ctx) -> np.ndarray:
        """Populate [n_zones, 18] float32 feature matrix in-place from precomputed base features."""
        h_sin, h_cos, occ_norm, extra7 = ctx
        x = self._x18_buf
        x[:, 0] = h_sin
        x[:, 1] = h_cos
        x[:, 2] = occ_norm
        np.clip(feats[:, 1], -5.0, 5.0, out=x[:, 3])
        np.clip(feats[:, 2], -5.0, 5.0, out=x[:, 4])
        np.clip(feats[:, 3], -5.0, 5.0, out=x[:, 5])
        x[:, 6] = feats[:, 4]
        np.clip(self.model_error, 0.0, 2.0, out=x[:, 7])
        np.clip(self.residual * 0.5, -2.5, 2.5, out=x[:, 8])
        x[:, 9] = np.log(np.clip(self.theta[:, 5], 1e-3, 10.0))
        # x[:, 10] already holds static self._log_area_feat
        x[:, 11:18] = extra7
        if not np.isfinite(x).all():
            np.nan_to_num(x, copy=False, nan=0.0, posinf=5.0, neginf=-5.0)
        return x

    # ------------------------------------------------------------------
    # Frozen Ensemble + Lightweight Adapter CPU Forward Helpers
    # ------------------------------------------------------------------
    def _forward_frozen_nets(
        self, x_v3: np.ndarray
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Run frozen pretrained thermal nets strictly on CPU with no grad."""
        if not self.thermal_nets:
            return np.zeros(self.n_zones, dtype=np.float64), None

        preds: list[np.ndarray] = []
        embs: list[np.ndarray] = []
        with torch.no_grad():
            xt_full = torch.from_numpy(x_v3)
            for net, in_d in zip(self.thermal_nets, self._net_in_dims):
                xt = xt_full[:, :in_d] if in_d < xt_full.shape[1] else xt_full
                if self._use_frozen_emb:
                    h = net.in_proj(xt)
                    h = F.gelu(h + net.block1(h))
                    h = F.gelu(h + net.block2(h))
                    out = net.max_corr * torch.tanh(net.head(h))
                    preds.append(out.reshape(self.n_zones).numpy().astype(np.float64))
                    embs.append(h.numpy().astype(np.float32))
                else:
                    out = net(xt)
                    preds.append(out.reshape(self.n_zones).numpy().astype(np.float64))

        delta_frozen = preds[0] if len(preds) == 1 else np.mean(preds, axis=0)
        if not np.isfinite(delta_frozen).all():
            delta_frozen = np.nan_to_num(delta_frozen, nan=0.0, posinf=0.0, neginf=0.0)
        if embs:
            emb_frozen = embs[0] if len(embs) == 1 else np.mean(embs, axis=0).astype(np.float32)
        else:
            emb_frozen = None
        return delta_frozen, emb_frozen

    def _forward_adapter_fast(
        self, x_v3: np.ndarray, emb_frozen: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Zero-copy NumPy eval pass matching `OnlineThermalAdapter.forward` (< 0.02 ms)."""
        h_pre = x_v3 @ self._np_w1.T + self._np_b1
        h = 0.5 * h_pre * (1.0 + np.tanh(_SQRT_2_OVER_PI * (h_pre + 0.044715 * h_pre * h_pre * h_pre)))
        raw = (x_v3 @ self._np_ws.T + self._np_bs) + (h @ self._np_w2.T + self._np_b2)
        if self._np_we is not None and emb_frozen is not None:
            raw = raw + (emb_frozen @ self._np_we.T + self._np_be)
        scale = max(self.adapter.max_corr, 1e-6)
        out = (scale * np.tanh(raw[:, 0] / scale)).astype(np.float64)
        if not np.isfinite(out).all():
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    # ------------------------------------------------------------------
    # Layer 4: Epistemic Shrinkage Gate
    # ------------------------------------------------------------------
    def _update_epistemic_alpha(self) -> None:
        """Shrink alpha_eff -> 0 if recent/EMA online MSE exceeds mse_fail_ratio * MSE_base.

        Uses both a fast EMA (immediate shutdown on sudden spikes) and a recent rolling
        window (`self.mse_window`, default 36 steps = 3h) so that once online adaptation
        recovers from an initial OOD shift, `alpha_eff` can re-engage without waiting 24h.
        """
        if self.alpha_nn <= 0.0:
            self._effective_alpha = 0.0
            return
        if len(self._recent_mse_nn) < self.mse_warmup_steps:
            self._effective_alpha = self.alpha_nn
            return

        mse_base_win = float(np.mean(self._recent_mse_base))
        mse_nn_win = float(np.mean(self._recent_mse_nn))
        ratio_win = mse_nn_win / max(mse_base_win, 1e-6)

        if self._ema_mse_base is not None and self._ema_mse_nn is not None:
            ratio_ema = self._ema_mse_nn / max(self._ema_mse_base, 1e-6)
            ratio = max(ratio_win, ratio_ema)
        else:
            ratio = ratio_win

        if not np.isfinite(ratio) or ratio > self.mse_fail_ratio:
            self._effective_alpha = 0.0
            self._shrinkage_zero_count += 1
        elif ratio <= 1.0:
            self._effective_alpha = self.alpha_nn
        else:
            frac = (ratio - 1.0) / max(self.mse_fail_ratio - 1.0, 1e-6)
            weight = 0.5 * (1.0 + math.cos(math.pi * float(np.clip(frac, 0.0, 1.0))))
            self._effective_alpha = self.alpha_nn * weight

    # ------------------------------------------------------------------
    # Online Adaptation Gradient Step (< 2ms on CPU)
    # ------------------------------------------------------------------
    def _sample_mini_batch(
        self, batch_size: int
    ) -> Optional[tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]:
        """Sample a flat mini-batch of `batch_size` zone transitions from the 24h test buffer."""
        n_steps = len(self._test_buffer)
        if n_steps == 0:
            return None

        step_indices = self._rng.integers(0, n_steps, size=batch_size)
        xs = []
        ys = []
        embs = [] if self._use_frozen_emb else None

        for s_idx in step_indices:
            x_step, y_step, e_step = self._test_buffer[int(s_idx)]
            nz = x_step.shape[0]
            if nz == 0:
                continue
            z_idx = int(self._rng.integers(0, nz))
            xs.append(x_step[z_idx])
            ys.append(y_step[z_idx])
            if embs is not None and e_step is not None:
                embs.append(e_step[z_idx])

        if not xs:
            return None

        x_b = np.stack(xs, axis=0).astype(np.float32, copy=False)
        y_b = np.stack(ys, axis=0).astype(np.float32, copy=False)
        e_b = (
            np.stack(embs, axis=0).astype(np.float32, copy=False)
            if (embs is not None and len(embs) == len(xs))
            else None
        )
        return x_b, y_b, e_b

    def _update_online_adapter(self, batch_size: Optional[int] = None) -> Optional[float]:
        """Execute 1 lightweight CPU gradient step on `self.adapter` with explicit grad enabled."""
        if not self.online_adaptation:
            return None
        bs = int(batch_size or self.batch_size)
        if len(self._test_buffer) < min(bs, self.update_freq):
            return None

        t0 = time.perf_counter()
        sampled = self._sample_mini_batch(bs)
        if sampled is None:
            return None
        x_np, y_np, e_np = sampled

        # Explicit torch.set_grad_enabled(True) ensures adaptation works inside outer torch.no_grad()
        with torch.set_grad_enabled(True):
            x_b = torch.from_numpy(x_np).to(self.cpu_dev)
            y_b = torch.from_numpy(y_np).to(self.cpu_dev)
            e_b = torch.from_numpy(e_np).to(self.cpu_dev) if e_np is not None else None

            self.adapter.train()
            pred = self.adapter(x_b, e_b)
            if self.loss_type == "mse":
                loss = F.mse_loss(pred, y_b)
            else:
                loss = F.huber_loss(pred, y_b, delta=0.2)

            if not torch.isfinite(loss):
                self.adapter.eval()
                return None

            self.adapter_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.adapter.parameters(), self.grad_clip_norm)
            self.adapter_opt.step()
            self.adapter.eval()

            if not all(torch.isfinite(p).all() for p in self.adapter.parameters()):
                self.adapter.reset_identity(seed=self._seed)
                self.adapter_opt = self._build_optimizer()
                self._sync_adapter_numpy_views()
                return None

            self._sync_adapter_numpy_views()
            loss_val = float(loss.detach().item())
            self._online_updates_count += 1
            self._loss_log.append(loss_val)
            self._update_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return loss_val

    # ------------------------------------------------------------------
    # Strictly Causal Self-Supervised Learning + Uncontaminated Pure-Base RLS
    # ------------------------------------------------------------------
    def _learn(self, observed: np.ndarray) -> None:
        if self._learned_this_step:
            return
        self._learned_this_step = True

        delay = int(self.parameters["observation_delay"])
        if self.previous_observed is None or len(self.history) <= delay or self._prev_ctx is None:
            return

        applied = list(self.history)[-(delay + 1)]
        old = self.previous_observed

        # 1. Pure-Base RLS 1-step causal prediction (uncontaminated by NN/adapter bias)
        features = self._features(old, applied["outside"], applied["mode"], applied["slow"])
        drift_base = np.einsum("ij,ij->i", self.theta[:, :5], features) + self.residual
        gain = self.theta[:, 5] / 1000.0
        denom = np.maximum(1.0 + gain * applied["conductance"], 1e-6)
        pred_base = (
            old + drift_base + gain * (applied["conductance"] * applied["supply"] + applied["reheat"])
        ) / denom

        # 2. Causal Universal v3 features at step t-1 + frozen net & adapter predictions
        x_v3 = self._build_v3_features_from_base(features, self._prev_ctx)
        delta_frozen, emb_frozen = self._forward_frozen_nets(x_v3)
        delta_adapter = self._forward_adapter_fast(x_v3, emb_frozen)
        delta_total_raw = np.clip(
            delta_frozen + delta_adapter, -self.max_drift_corr, self.max_drift_corr
        )

        # 3. Apples-to-apples MSE check: Candidate (Base + alpha_nn * NN) vs Pure Base
        cand_corr = self.alpha_nn * delta_total_raw
        pred_cand = pred_base + cand_corr / denom

        delta_obs = observed - old
        valid_obs = (
            np.isfinite(observed)
            & np.isfinite(old)
            & np.isfinite(pred_base)
            & np.isfinite(pred_cand)
            & (np.abs(delta_obs) <= 3.0)
        )

        if np.any(valid_obs):
            err_base = np.clip(observed[valid_obs] - pred_base[valid_obs], -2.0, 2.0)
            err_cand = np.clip(observed[valid_obs] - pred_cand[valid_obs], -2.0, 2.0)
            step_mse_base = float(np.mean(err_base * err_base))
            step_mse_nn = float(np.mean(err_cand * err_cand))

            self._base_mse_history.append(step_mse_base)
            self._online_mse_history.append(step_mse_nn)
            self._recent_mse_base.append(step_mse_base)
            self._recent_mse_nn.append(step_mse_nn)
            if self._ema_mse_base is None:
                self._ema_mse_base = step_mse_base
                self._ema_mse_nn = step_mse_nn
            else:
                self._ema_mse_base = 0.90 * self._ema_mse_base + 0.10 * step_mse_base
                self._ema_mse_nn = 0.90 * self._ema_mse_nn + 0.10 * step_mse_nn

            # Layer 4 Safety: Epistemic Shrinkage update
            self._update_epistemic_alpha()

            # 4. Self-Supervised Ground Truth Label Extraction (exact stationary Base RLS error)
            y_total = np.clip((observed - pred_base) * denom, -self.target_clip, self.target_clip)
            y_adapter = np.clip(y_total - delta_frozen, -self.target_clip, self.target_clip)
            self._test_buffer.append((
                x_v3[valid_obs].astype(np.float32, copy=True),
                y_adapter[valid_obs, None].astype(np.float32, copy=True),
                emb_frozen[valid_obs].astype(np.float32, copy=True) if emb_frozen is not None else None,
            ))

        # 5. Periodic Online Adaptation Update (every K steps, e.g., K=12 = 1 hour)
        if self.online_adaptation and (self._step_counter % self.update_freq == 0):
            self._update_online_adapter(batch_size=self.batch_size)

        # 6. Update Pure-Base RLS (never contaminated by NN bias -> exact fallback if alpha_eff -> 0)
        nn_corr = self._effective_alpha * delta_total_raw
        pred_used = pred_base + nn_corr / denom
        error = np.where(
            np.isfinite(observed - pred_used),
            np.minimum(np.abs(observed - pred_used), 2.0),
            2.0,
        )
        previous_error = self.model_error.copy()

        power = (applied["conductance"] * (applied["supply"] - observed) + applied["reheat"]) / 1000.0
        x_rls = np.column_stack((features, power))
        valid_rls = np.isfinite(x_rls).all(axis=1) & np.isfinite(delta_obs) & (np.abs(delta_obs) <= 3.0)
        lower = np.zeros_like(self.theta)
        upper = np.ones_like(self.theta) * np.array([2.0, 5.0, 2.0, 2.0, 2.0, 1.0])
        lower[:, 0] = -2.0
        lower[:, 5] = 0.5 * self._thermal_prior
        upper[:, 5] = 1.5 * self._thermal_prior
        if np.any(valid_rls):
            fit, cov = bounded_rls(
                self.theta[valid_rls],
                self.covariance[valid_rls],
                x_rls[valid_rls],
                delta_obs[valid_rls] - self.residual[valid_rls],
                lower[valid_rls],
                upper[valid_rls],
                float(self.parameters["forgetting_factor"]),
            )
            self.theta[valid_rls], self.covariance[valid_rls] = fit, cov
        remaining = np.clip(delta_obs - np.einsum("ni,ni->n", self.theta, x_rls), -5.0, 5.0)
        rate = float(self.parameters["disturbance_rate"])
        self.residual = np.clip((1.0 - rate) * self.residual + rate * remaining, -5.0, 5.0)
        self.model_error = 0.94 * previous_error + 0.06 * error

    # ------------------------------------------------------------------
    # Free Thermal Drift Prediction (Injects Online-Adapted Residual)
    # ------------------------------------------------------------------
    def _free_drift(self, temperature: np.ndarray, outside: np.ndarray, mode: bool) -> np.ndarray:
        features = self._features(temperature, outside, mode, self.slow_temperature)
        base_drift = np.clip(
            np.einsum("ij,ij->i", self.theta[:, :5], features) + self.residual, -5.0, 5.0
        )
        if self._safety_interlock_active or self._effective_alpha <= 0.0 or self._cur_ctx is None:
            return base_drift

        x_v3 = self._build_v3_features_from_base(features, self._cur_ctx)
        if self.thermal_nets:
            mode_key = bool(mode)
            if self._cached_frozen_mode != mode_key or self._cached_frozen_out is None:
                self._cached_frozen_out = self._forward_frozen_nets(x_v3)
                self._cached_frozen_mode = mode_key
            delta_frozen, emb_frozen = self._cached_frozen_out
        else:
            delta_frozen = np.zeros(self.n_zones, dtype=np.float64)
            emb_frozen = None

        delta_adapter = self._forward_adapter_fast(x_v3, emb_frozen)
        delta_total = np.clip(delta_frozen + delta_adapter, -self.max_drift_corr, self.max_drift_corr)
        nn_corr = self._effective_alpha * delta_total
        self._cached_step_nn_corr = nn_corr
        if not self._logged_nn_corr_this_step:
            self._nn_corr_log.append(float(np.mean(np.abs(nn_corr))))
            self._logged_nn_corr_this_step = True

        return np.clip(base_drift + nn_corr, -5.0, 5.0)

    # ------------------------------------------------------------------
    # Main Control Loop (Kaggle Inference Server API)
    # ------------------------------------------------------------------
    def _clip_action_to_spec(self, action: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        cont = np.clip(np.nan_to_num(action["continuous_action"], nan=-1.0), -1.0, 1.0).astype(np.float32)
        disc = np.nan_to_num(action["discrete_action"], nan=0).astype(np.int32)
        if self.action_spec is not None:
            try:
                c_spec = self.action_spec["continuous_action"]
                d_spec = self.action_spec["discrete_action"]
                if hasattr(c_spec, "low") and hasattr(c_spec, "high"):
                    cont = np.clip(cont, c_spec.low, c_spec.high).astype(np.float32)
                if hasattr(d_spec, "low") and hasattr(d_spec, "high"):
                    disc = np.clip(disc, d_spec.low, d_spec.high).astype(np.int32)
            except (KeyError, TypeError):
                pass
        return {"continuous_action": cont, "discrete_action": disc}

    def get_action(self, obs: Any) -> dict[str, np.ndarray]:
        self._step_counter += 1
        self._learned_this_step = False
        self._safety_interlock_active = False
        self._cached_frozen_mode = None
        self._cached_frozen_out = None
        self._cached_step_nn_corr = None
        self._logged_nn_corr_this_step = False

        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        observed = self._zone_temperatures(obs_arr)
        if self.slow_temperature is None:
            self.slow_temperature = observed.copy()

        outside_ahu = np.array([
            self._temperature(obs_arr, index, "outside_air_temperature_sensor", 290.0)
            for index in self.outside_obs
        ], dtype=float)
        oat_c = float(np.mean(outside_ahu)) - 273.15 if outside_ahu.size > 0 else 15.0

        # 1. Extract Universal v3 context for step t
        self._cur_ctx = self._extract_ctx_v3(obs_arr, observed, oat_c)

        # 2. Run causal self-supervised label extraction, online adapter update, and RLS (strictly once)
        self._learn(observed)

        # 3. Check Layer 3 One-Way Physics Safety Interlock (side-effect-free & un-dampened by recovery_steps)
        low_band = compute_safety_low_band(self, obs_arr, observed)
        undercooling = bool(np.any(observed < low_band - self.interlock_margin_k))

        if self.use_smooth_physics:
            self.parameters["precondition_hours"] = float(np.clip(1.2 - oat_c / 15.0, 0.75, 2.5))
            heat_needed = float(np.sum(np.maximum(low_band - observed, 0.0)))
            self._heat_impulse = 0.96 * self._heat_impulse + 0.04 * heat_needed
            alpha_climate = compute_climate_sigmoid(oat_c, self.climate_center_c, self.climate_width_c)
            warm_water = 310.0 + 15.0 * float(np.clip(self._heat_impulse / 2.0, 0.0, 1.0))
            cold_water = 325.0 + 20.0 * float(np.clip(self._heat_impulse / 1.5, 0.0, 1.0))
            target_water = (1.0 - alpha_climate) * warm_water + alpha_climate * cold_water
            if undercooling:
                self._water_target_smooth = self.interlock_water_k
            else:
                self._water_target_smooth = 0.85 * self._water_target_smooth + 0.15 * target_water
            self.parameters["hot_water_target"] = float(np.clip(self._water_target_smooth, 310.0, 350.0))
        else:
            self.parameters["hot_water_target"] = self.interlock_water_k if undercooling else self._base_hot_water_target

        if undercooling:
            self._safety_interlock_active = True
            self._interlock_count += 1

        self._alpha_log.append(0.0 if self._safety_interlock_active else float(self._effective_alpha))

        # 4. Execute optimal physics control (calls _free_drift; _learn is a no-op)
        action = super().get_action(obs_arr)

        # Enforce immediate 345K hot-water boost on the current step when Layer 3 interlock is active
        # using TransferPolicy._native_action directly so WarmStandbyPolicy cannot override the boost.
        if undercooling and self.water_indices:
            boost_norm = float(
                TransferPolicy._native_action(
                    self, "supply_water_temperature_setpoint", self.interlock_water_k, 310.0, 350.0
                )
            )
            for w_idx in self.water_indices:
                if 0 <= w_idx < action["continuous_action"].size:
                    action["continuous_action"][w_idx] = boost_norm

        # Save strictly causal context for next step's ground-truth label extraction
        self._prev_ctx = self._cur_ctx
        return self._clip_action_to_spec(action)


class SmoothClimateGatedActionWrapper:
    """Dict-safe Smooth Sigmoid Climate Gating wrapper for pairing a Base policy with a 4D residual policy.

    Operates directly on official Kaggle dict actions
    `{'continuous_action': float32[...], 'discrete_action': int32[...]}`:
    - AHU channels (`temp_indices`, `pressure_indices`, `recirculation_indices`) blend smoothly
      with `alpha_climate = sigmoid((center_temp_c - oat_c) / transition_width_c)` so warm
      weather (> 15C) locks AHU setpoints to Base (Water-Only mode) and cold weather (< 5C)
      unlocks full 4D AHU coordination.
    - Hot-water channel (`water_indices`) follows the residual policy (unless the One-Way
      Physics Safety Interlock triggers, forcing 345K hot water immediately).
    """

    def __init__(
        self,
        base_policy: EmptyDayConsistentPolicy,
        residual_policy: Optional[Any] = None,
        center_temp_c: float = 10.0,
        transition_width_c: float = 2.5,
        interlock_margin_k: float = 0.15,
        interlock_water_k: float = 345.0,
    ):
        self.base_policy = base_policy
        self.residual_policy = residual_policy
        self.center_temp_c = float(center_temp_c)
        self.transition_width_c = float(transition_width_c)
        self.interlock_margin_k = float(interlock_margin_k)
        self.interlock_water_k = float(interlock_water_k)

    def reset(self) -> None:
        if hasattr(self.base_policy, "reset"):
            self.base_policy.reset()
        if self.residual_policy is not None and hasattr(self.residual_policy, "reset"):
            self.residual_policy.reset()

    def compute_climate_alpha(self, oat_c: float) -> float:
        return compute_climate_sigmoid(oat_c, self.center_temp_c, self.transition_width_c)

    def get_action(self, obs: Any) -> dict[str, np.ndarray]:
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        # Evaluate pre-step, side-effect-free, un-dampened Layer 3 interlock BEFORE policies mutate state
        observed = self.base_policy._zone_temperatures(obs_arr)
        low_band = compute_safety_low_band(self.base_policy, obs_arr, observed)
        undercooling = bool(np.any(observed < low_band - self.interlock_margin_k))

        base_act = self.base_policy.get_action(obs)
        if self.residual_policy is None:
            return base_act

        res_act = self.residual_policy.get_action(obs)
        outside_ahu = np.array([
            self.base_policy._temperature(obs_arr, idx, "outside_air_temperature_sensor", 290.0)
            for idx in getattr(self.base_policy, "outside_obs", [])
        ], dtype=float)
        oat_c = float(np.mean(outside_ahu)) - 273.15 if outside_ahu.size > 0 else 15.0
        alpha = self.compute_climate_alpha(oat_c)

        base_c = np.asarray(base_act["continuous_action"], dtype=np.float32)
        res_c = np.asarray(res_act["continuous_action"], dtype=np.float32)
        combined_c = base_c.copy()

        ahu_idx = (
            list(getattr(self.base_policy, "temp_indices", []))
            + list(getattr(self.base_policy, "pressure_indices", []))[: getattr(self.base_policy, "num_ahus", 0)]
            + list(getattr(self.base_policy, "recirculation_indices", []))
        )
        for idx in ahu_idx:
            if 0 <= idx < combined_c.size and idx < res_c.size:
                combined_c[idx] = (1.0 - alpha) * base_c[idx] + alpha * res_c[idx]

        water_idx = list(getattr(self.base_policy, "water_indices", []))
        for idx in water_idx:
            if 0 <= idx < combined_c.size and idx < res_c.size:
                combined_c[idx] = res_c[idx]

        if undercooling:
            combined_c = base_c.copy()
            if water_idx:
                boost_norm = float(
                    TransferPolicy._native_action(
                        self.base_policy,
                        "supply_water_temperature_setpoint",
                        self.interlock_water_k,
                        310.0,
                        350.0,
                    )
                )
                for w_idx in water_idx:
                    if 0 <= w_idx < combined_c.size:
                        combined_c[w_idx] = boost_norm

        cont = np.clip(np.nan_to_num(combined_c, nan=-1.0), -1.0, 1.0).astype(np.float32)
        disc = np.nan_to_num(np.asarray(base_act["discrete_action"]), nan=0).astype(np.int32)
        action_spec = getattr(self.base_policy, "action_spec", None)
        if action_spec is not None:
            try:
                c_spec = action_spec["continuous_action"]
                d_spec = action_spec["discrete_action"]
                if hasattr(c_spec, "low") and hasattr(c_spec, "high"):
                    cont = np.clip(cont, c_spec.low, c_spec.high).astype(np.float32)
                if hasattr(d_spec, "low") and hasattr(d_spec, "high"):
                    disc = np.clip(disc, d_spec.low, d_spec.high).astype(np.int32)
            except (KeyError, TypeError):
                pass
        return {
            "continuous_action": cont,
            "discrete_action": disc,
        }
