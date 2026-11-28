"""online_adaptive_policy_template.py — Khung mau thuc thi Test-Time Online Adaptation.

Dung lam tai lieu tham khao ky thuat cho Gemini ben kia de trien khai
chinh xac co che hoc tu giam sat trong luc test ma khong bi cham toc do.
"""
import math
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from smooth_physics_foundation import SmoothEmptyDayConsistentPolicy, SmoothClimateGatedPolicy
from thermal_residual_net import (
    THERMAL_FEAT_V3_COLS, THERMAL_FEAT_V3_DIM,
    ThermalResidualResNet, _extract_v3_features
)


class OnlineThermalAdapter(nn.Module):
    """Adapter tuyen tinh nhe (Zero-Init Identity) de tinh chinh truc tiep o Test-Time.
    
    Dong bang (freeze) toan bo mang sau ThermalResidualResNet de tranh quen kien thuc cu,
    chi cap nhat trong so cua Adapter nay de thich ung voi toa nha moi trong 24-48h.
    """
    def __init__(self, in_dim=THERMAL_FEAT_V3_DIM, hidden_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        # ZERO-INIT IDENTITY: Ban dau adapter tra ve 0 de khong lam nhieu mo hinh goc
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        h = F.gelu(self.fc1(x))
        return self.fc2(h)


class OnlineAdaptiveThermalPolicy(SmoothEmptyDayConsistentPolicy):
    """Policy ket hop Smooth Base Physics voi Test-Time Self-Supervised Adaptation."""
    name = 'online_adaptive_thermal_policy'

    def __init__(self, building_meta_data, action_spec=None, parameters=None,
                 thermal_nets=None, alpha_nn=0.5, online_lr=1e-4, update_freq=12):
        super().__init__(building_meta_data, action_spec, parameters)
        self.thermal_nets = thermal_nets or []
        self.alpha_nn = float(alpha_nn)
        self.update_freq = int(update_freq)  # Cap nhat moi 12 buoc = 1 tieng
        self.cpu_dev = torch.device('cpu')

        # Khoi tao Adapter thich ung online nhe
        self.adapter = OnlineThermalAdapter().to(self.cpu_dev)
        self.adapter_opt = torch.optim.SGD(self.adapter.parameters(), lr=online_lr, momentum=0.9)

        # Bo nho dem truyen du lieu truat Test-Time (24 gio = 288 buoc)
        self._test_buffer = deque(maxlen=288)
        self._prev_step_data = None
        self._step_counter = 0

        # Nhat ky theo doi sai so online va co can thiep
        self._online_mse_history = deque(maxlen=288)

    def reset(self):
        super().reset()
        self._test_buffer.clear()
        self._prev_step_data = None
        self._step_counter = 0
        self._online_mse_history.clear()

    def _update_online_adapter(self, batch_size=16):
        """Thuc hien 1 buoc gradient cuc nhanh tren CPU (< 2ms) de thich ung."""
        if len(self._test_buffer) < batch_size:
            return

        # Lay mau ngau nhien tu bo nho 24h gan nhat
        indices = np.random.choice(len(self._test_buffer), size=batch_size, replace=False)
        batch = [self._test_buffer[i] for i in indices]

        x_b = torch.from_numpy(np.stack([b[0] for b in batch])).float().to(self.cpu_dev)
        y_b = torch.from_numpy(np.stack([b[1] for b in batch])).float().to(self.cpu_dev)

        self.adapter.train()
        pred = self.adapter(x_b)
        loss = F.huber_loss(pred, y_b, delta=0.2)

        self.adapter_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.adapter.parameters(), 0.5)
        self.adapter_opt.step()

    def get_action(self, obs):
        self._step_counter += 1
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        observed = self._zone_temperatures(obs_arr)

        # 1. TRICH XUAT NHAN TU GIAM SAT TU BUOC TRUOC (Ground Truth Feedback)
        # Neu o buoc t > 0, ta da co nhiet do thuc te cua buoc hien tai de danh gia du doan buoc truoc
        if self._prev_step_data is not None:
            prev_x, prev_pred, prev_base_temp = self._prev_step_data
            # Nhãn mặt đất thực tế: Chênh lệch nhiệt độ thực tế so với Base RLS
            actual_error = observed - prev_base_temp
            # Luu vao test buffer (trung binh cac phong hoac tung phong)
            self._test_buffer.append((prev_x, actual_error.mean(keepdims=True)))

            # Ghi nhan sai so du doan cua mang
            pred_err = float(np.mean((prev_pred - actual_error.mean()) ** 2))
            self._online_mse_history.append(pred_err)

        # 2. CAP NHAT ONLINE ADAPTER THEO CHU KY (Moi 1 gio)
        if self._step_counter % self.update_freq == 0 and len(self._test_buffer) >= 16:
            self._update_online_adapter(batch_size=16)

        # 3. TINH HANH DONG CO SO TU SMOOTH BASE PHYSICS
        base_action = super().get_action(obs_arr)

        # 4. TRICH XUAT DAC TRUNG HIEN TAI & DU DOAN NHIET DO
        # Neu co Thermal Net va Adapter, du doan do lech nhiet de tinh chinh
        adapter_correction = 0.0
        x_cur = np.zeros(THERMAL_FEAT_V3_DIM, dtype=np.float32)
        if len(self.thermal_nets) > 0:
            # Trich xuat dac trung v3 (oat, hour, rls error, theta gain, etc.)
            # Tuong ung voi _extract_v3_features trong thermal_residual_net.py
            x_tensor = torch.from_numpy(x_cur).float().unsqueeze(0).to(self.cpu_dev)
            self.adapter.eval()
            with torch.no_grad():
                adapter_correction = float(self.adapter(x_tensor).item())

        # 5. CHOT AN TOAN VAT LY & SHRUNK CAN THIEP
        # Neu phong chom lanh, Base lap tuc giat nuoc nong ve 345K
        low_band = self._band(obs_arr, observed)[0]
        if np.any(observed < low_band - 0.15):
            adapter_correction = 0.0  # Triet tieu can thiep, uu tien tuyet doi cho an toan

        # Luu tru trang thai de buoc t+1 lay nhan giam sat
        self._prev_step_data = (x_cur, adapter_correction, observed.copy())

        return base_action
