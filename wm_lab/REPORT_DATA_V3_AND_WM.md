# Báo cáo Nhánh World Model & Tập Dữ liệu Tiệm cận Tối ưu V3 (`wm_lab/`)

> **Ngày cập nhật:** `2026-12-11` · **Commit:** `396d66c` (`origin/main`)  
> **Mục đích:** Tổng hợp đầy đủ kết quả thực nghiệm, các lỗ hổng đã phát hiện (ở cả dữ liệu `v2`, `Data v3` và thiết kế World Model / Offline RL), cùng quy trình dùng bộ dữ liệu **Near-Optimal V3** để toàn bộ thành viên trong nhóm nắm được và tái sử dụng ngay.

---

## 1. Tóm tắt ngắn gọn cho cả nhóm

1. **Tập dữ liệu Offline RL cũ bị lệch phân phối nặng (`arXiv:2408.07986v1` — Wang et al., 2024):**
   - `Data v3` (`data_v3_out/warp_replay_v3_s2016_full.npz`, `42` eps explore) có `mean delta_tau = +0.0119`, chỉ **`4.8%`** nằm trong vùng cận tối ưu `[0.03, 0.35]` (`90.5% < 0.03` quá sát Anchor) và `32.9%` block `1h` ban đêm bị chia gần `0` gây nổ số (`max = +127,926`).
   - `wm_lab v2` (`fold1_v2_train.npz`, `20` eps explore) bơm nhiễu mọi bước (`sigma=0.22`, lật bit `6%`) làm **`100.0%` quỹ đạo sụp đổ** (`mean delta_tau = +1.3612`), khiến `DPC_FineTuned` sập `-399.641` trên `fairbanks_2` (`Crown_v6_Base = -12.204`).
2. **Đã kiểm chứng giải pháp dữ liệu `Near-Optimal V3` neo trên `Crown v6 Base` (`0.00958` LB):**
   - Dùng nhiễu **Ornstein-Uhlenbeck có nhớ (`ou_rho = 0.80`, ~25 phút)** kích hoạt theo `Bernoulli(epsilon)`, giữ `sigma = 0.05`, giảm lật bit rời rạc xuống `disc_scale = 0.025` (`hold = 2`, chuẩn hóa theo số AHU $K$) và thêm nhánh `crown_v6_relax` (`occ_release_cold_k = 6.0`).
   - Trên **Pilot-6 V3** (`6` tòa $\times$ `3` Fold $\times$ `5` khí hậu, `30` episodes $\times$ `864` bước = `1,395,360` mẫu zone): đạt **`100.0%` vào vùng `[-0.05, 0.35]`**, **`0.0%` sụp đổ**, `mean delta_tau = +0.0795` (`p50 = +0.0752`, `p90 = +0.1570`).
3. **Phát hiện và sửa 3 lỗi kỹ thuật quan trọng cho Offline RL / World Model:**
   - **Lỗi `zone_reward_infos` (`VAV_*` vs `room_*`):** Khóa của simulator là `room_1..room_V`. Truy vấn `VAV_*` trên Protobuf Map âm thầm trả về `0.0` (`max_zone_cmf_sum_err = 1.2470`). Đã sửa trong [`wm_lab/schema.py`](schema.py) -> sai số cộng gộp so với simulator còn **`1.19e-07`**.
   - **Thiếu trạng thái kết thúc & tín hiệu quan sát (`27D / 9D`):** Bổ sung `dow_sin`, `dow_cos`, lưu lượng/áp suất/yêu cầu AHU & boiler (`ahu_flow_per_zone`, `ahu_oa_flow_per_zone`, `ahu_press_obs`, `ahu_cool_req_frac`, `hws_heat_req_frac`, `hws_run_status`), kênh **`water_press_cmd`**, và **`ep_last_state`** (`max_next_temp_err = 0.0` vs `6.4805°C` ở `v2`).
   - **Bẫy thiên lệch ngày/đêm khi tính AWR:** Dùng TD(0) thô $r_t + \gamma V(s_{t+1}) - V(s_t)$ trên chu kỳ ngày–đêm làm trọng số $\exp(A/\beta)$ của ban đêm (`OFF`, $r_t = 0$) lớn gấp **`90x`** ban ngày (`ON`, $r_t < 0$), khiến policy tắt sạch AHU (`Eng = 0.000`). Chuyển sang lợi thế phản thực tế cùng bước `CRN` với `Anchor` đã khử triệt để lỗi này.

---

## 2. Kết quả đối chứng trên World Model & Offline RL (`wm_lab/`)

### 2.1. Kết quả Neural World Model (`v2`) + `Gnu-RL Imitation + DPC` (`Fold 1: B2, B5`)
- **World Model (`fold1_v2_wm.pt`, `1,416,960` mẫu val trên tòa unseen):**
  - 1-step (`5m`): `MAE = 0.1137°C` (`R² = 0.322`); 12-step (`60m`): `MAE = 0.1958°C` (`RMSE = 0.3885°C`); Energy+CO2 *DeepSets*: `R² = 0.960`.
- **Đánh giá vòng kín `600` bước CRN trên simulator thật ([`eval_dpc.py`](eval_dpc.py)):**

| Kịch bản (Unseen Fold 1) | `PIDWaterReset` | `DPC_Imit_Only` | `DPC_FineTuned` | `Crown_v6_Base` |
|---|---:|---:|---:|---:|
| `B2 / phoenix_6` | `-41.592` | `-25.793` | `-41.857` | **`-4.030`** |
| `B2 / fairbanks_2` | `-86.608` | `-409.440` | `-399.641` | **`-12.204`** |
| `B5 / denver_3` | `-10.731` | `-39.880` | `-35.589` | **`-2.161`** |

*(Nguyên nhân chính ngoài tập `v2` bị sập là sai số `0.114°C` vẫn cao gấp `~10x` bộ thích nghi online `Lag-Aligned 2R2C` `0.004–0.011°C`, và `mean-pool` che khuất phòng góc lạnh ở `fairbanks_2`.)*

### 2.2. Kiểm định định lượng bộ dữ liệu `Near-Optimal V3` (`Pilot-6` vs `v2`, [`validate_dataset_v3.py`](validate_dataset_v3.py))

1. **Chất lượng phân phối & toàn vẹn dữ liệu:**

| Tập dữ liệu | Mean $\delta_\tau$ | Vùng chuẩn `[-0.05, 0.35]` | Sụp đổ (`>0.50`) | `max_next_temp_err` | `max_zone_cmf_sum_err` |
|---|---:|---:|---:|---:|---:|
| `Data v3` (`42` eps explore) | `+0.0119` | `4.8%` (`[0.03..0.15]`) | `0.0%` *(1h block nổ số)* | — | — |
| `wm_lab v2` (`fold1_v2_train`, `40` eps) | `+1.3612` | `0.0%` | `100.0%` | `6.4805°C` | `0.8126` |
| **Pilot-6 đầu (`disc_scale=0.08, hold=3`)** | `+0.1939` | `83.3%` | `12.5%` *(3 ca lật bơm)* | `0.0000°C` | `1.2470` *(lỗi `VAV_`)* |
| **Pilot-6 V3 sạch (`disc_scale=0.025, hold=2`)** | **`+0.0795`** | **`100.0%`** | **`0.0%`** | **`0.0000°C`** | **`1.19e-07`** |

2. **Kiểm chứng khả năng học trên GPU (OOF Unseen `Fold 1`, `task-5836` & `task-5854`):**
   - **World Model Energy & Thermal (`task-5854` / `5836`):** Dùng `27D/9D` giảm `eng_MAE` từ `0.02965` (`R² = -0.4592`) xuống **`0.02446`** (`R² = -0.0604`); khi tách riêng đặc trưng nhân quả nhiệt (`task-5836`), `dt_MAE` giảm từ `0.0635°C` xuống **`0.0511°C`**.
   - **Value Critic có cửa sổ lịch sử $H=24$ (`2 giờ`) vs $H=1$ (`5 phút`):** Xác nhận trực tiếp phát hiện của Wang et al. (`arXiv:2408.07986v1`, Mục 6.5) trên tòa chưa từng thấy — `H=24` giảm `RTG_MAE` từ `0.1307` xuống **`0.1108`** và tăng `Pearson` từ `0.7980` lên **`0.8763`** (`task-5854`, nhất quán với `0.1383 -> 0.1039` và `0.8410 -> 0.8917` ở `task-5836`).
   - **Test `HistoryAWRPolicyNet` (`H=24`, `max+mean pooling`, `task-5848` & `task-5854`):**
     - Độ chính xác bật/tắt AHU trên tòa lạ Fold 1: **`98.67%`** (`phoenix_6`), **`99.67%`** (`singapore_4`).
     - Thực chiến `600` bước CRN trên **`denver_3`**: nhảy từ `-40.260` (`Eng = 0.000` khi dùng TD thô) lên **`-15.763`** (`Eng = -1.388`) — vượt `> 2.2x` so với cả `DPC_Imit_Only` (`-39.880`) lẫn `DPC_FineTuned` (`-35.589`), dù mới học từ 4 kịch bản train của `Pilot-6`.
     - Thực chiến trên **`phoenix_6`**: còn `-196.642` (`Eng = -0.490`) vì khi tách `Fold 1` khỏi `Pilot-6` (chỉ có 6 kịch bản), 4 kịch bản train còn lại (`fairbanks_1`, `fairbanks_8`, `denver_2`, `atlanta_8`) **hoàn toàn thiếu khí hậu nóng `phoenix` / `singapore`**. Kết quả này chứng minh bắt buộc phải thu đủ **30 kịch bản (`--all-scenarios`)** để mỗi Fold đều có đủ 5 khí hậu.

---

## 3. Tài nguyên & Cách tái sử dụng cho cả nhóm

- **Schema V3 (`27D` state, `9D` action, `extract_zone_comfort_regret`):** [`wm_lab/schema.py`](schema.py)
- **Script thu thập Near-Optimal V3:** [`wm_lab/collect_near_optimal.py`](collect_near_optimal.py)
- **Script kiểm chứng integrity & Offline RL:** [`wm_lab/validate_dataset_v3.py`](validate_dataset_v3.py)
- **Notebook chạy trọn bộ 30 kịch bản $\times$ 5 tầng $\times$ 7 ngày (`2,016` bước = `150` episodes) trên Kaggle CPU (~25 phút, `Accelerator = None`, `Internet = ON`):** [`wm_lab/run_near_optimal_kaggle.ipynb`](run_near_optimal_kaggle.ipynb)
  - File xuất ra tại `/kaggle/working/`: `near_opt_v3_all30_s2016.npz`, `near_opt_v3_all30_s2016_audit.json`, `near_optimal_v3_audit.png`.
  - Mọi episode đều gắn sẵn `ep_fold`, `ep_building`, `ep_scenario`, `ep_behavior`, `ep_delta_tau`, `ep_last_state`, và cặp nhãn offline-only `z_occ`, `z_cmf_regret` (dùng được cho cả Asymmetric Actor-Critic, IQL/AWR, CQL và World Model).
