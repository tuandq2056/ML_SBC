# Insights & Danh Sách Vấn Đề Cần Sửa (Cập Nhật 2026-12-01)

Tài liệu tổng hợp các phát hiện đã kiểm chứng trực tiếp từ:
1. Kết quả OOF 30 kịch bản (`run_nextgen_rl_v3_train_eval.ipynb`) và Ablation 10 kịch bản (`run_arm7_fast_ablation_kaggle.ipynb`) trên Kaggle.
2. Kiểm tra trực tiếp mã nguồn simulator (`setpoint_energy_carbon_regret.py`, `electricity_energy_cost.py`, `boiler.py`, `air_handler.py`, `vav.py`).
3. Đối chiếu các notebook công khai Kaggle Code & bài báo Round 1 NeurIPS 2026 (`alexchilton` Residual PPO, `AsteriosPanoras/supervisory-layer-hvac`, `arXiv:2611.33946`).

---

## 1. Tóm Tắt Số Liệu Đã Kiểm Chứng Trên Kaggle (Mốc `arm5` = Public LB `0.00984`)

### A. Vòng OOF 30 kịch bản × 2,016 bước (`Data v3` Dual RL vs `arm5`)
- **`arm5_param_iql_v3`:** `-12.2673` (**`+0.0157` vs `arm5`**, thắng `17/30`, `worst = -0.1105`, `fairbanks +0.0810`). Là nhánh RL duy nhất thắng sạch `arm5`, nhưng chỉ ăn vào phần comfort (`-0.4502 → -0.4130`) vốn chỉ chiếm **2.2%** tổng loss.
- **`arm5_ahu_iql_v3`:** Thắng `21/30` kịch bản (`denver +0.0327`, `phoenix +0.0201`, `864s +0.0195`), nhưng **nổ 1–2 ca Fairbanks (`worst = -1.6875`)** làm trung bình tụt về `-0.0115`.
- **`arm6_full_if_else`:** Thua `24/30` (`-0.0138` vs `arm5`) do `arm6b_tropical_ceiling` làm tăng điện chiller ở miền nóng (`singapore -0.0339`, `phoenix -0.0226`) mà không giảm comfort regret → **Loại bỏ**.

### B. Vòng Ablation độc lập 10 kịch bản × 2,016 bước (`arm7a..arm8b` vs `arm5`)
- **`arm8a_mpc_ahu` (5-step Lookahead MPC):** **Thắng `arm5` trên 4/5 khí hậu** (`singapore +0.0248`, `denver +0.0197`, `atlanta +0.0093`, `phoenix +0.0049`), cắt mạnh nhất bảng cả `energy_cost` (`38.440 → 38.366`, **`-0.074`**) lẫn `carbon` (`37.715 → 37.681`, **`-0.034`**). Chỉ thua đúng **Fairbanks (`-0.0641`)** do thiếu Hard Comfort Shield và ước lượng dư `cap_heat_w`.
- **`arm7b_boiler_discharge`:** Thắng tốt ở **Fairbanks (`+0.0211`)** và Phoenix (`+0.0136`), nhưng thua Atlanta (`-0.0473`) vì xả bồn cuối ngày cả khi trời ấm → chỉ nên kích hoạt khi trời lạnh (`OAT < 5°C`) hoặc phát hiện đúng tank boiler.
- **Các nhánh đã loại bỏ hoàn toàn:**
  - `arm7c_tou_precool` (`-0.0912`, thua `9/10`): ép pre-cool `0.8K` bằng chiller tốn điện nhiều hơn chênh lệch giá `18¢ → 20¢`.
  - `arm7d_fast_vacancy` (`-0.0640`, thua `9/10`): rút xác nhận vắng xuống 15 phút là quá sớm (người đến sau 06:15 bị phạt comfort nặng).
  - `arm7a_cost_med / low` (`-0.0017 / -0.0121`): giảm `comfort_cost` để đổi comfort lấy điện bị lỗ ròng (khớp đúng định lý Shadow Price của `arXiv:2611.33946`).

---

## 2. Danh Sách Vấn Đề Cần Sửa Ngay

### [BUG CODE — Ưu tiên #1] 2 lỗi trong `nextgen_rl_v3.py` (dòng 846–861)
Trong `NextGenRLMixin._select_water_target`:
1. **Sai tên method override (Dead code):** Base `NextGenEnergyBalancedBasePolicy` trong `nextgen_physics_base.py` (dòng 812) đặt tên method là **`_water_target(self)`**, không phải `_select_water_target(self)`. Do đó trục RL điều khiển bồn nước `u[2]` hiện **hoàn toàn không được gọi**.
2. **Sai tên hằng số (Crash tiềm ẩn):** Dòng 858 gọi `self.ACTIVE_DOWNWARD_STEP_K`, trong khi `NextGenEnergyBalancedBasePolicy` (dòng 792) khai báo là **`ACTIVE_STEPDOWN_LIMIT_K`**. Nếu đổi tên method sang `_water_target` mà không sửa hằng này sẽ bị `AttributeError`.

### [BASE PHYSICS — Ưu tiên #2] 4 lỗ hổng lớn của `arm5` (`97.8%` loss nằm ở Energy + Carbon)
1. **1-step myopic (mù đa bước):** Không thấy hậu quả thổi gió lạnh qua `MIN_DAMPER=0.1` gây tốn reheat/chiller ở các bước sau.
   - *Hướng sửa đã có trong `nextgen_physics_base.py`:* `arm8_mpc_shield` và `arm8_mpc_shield_h8` (thêm **Hard 1-Step Comfort Shield** + **Exact Coil Cap** theo nhiệt độ nước thực tế để giữ nguyên gain 4/5 khí hậu của `arm8a` và trị dứt điểm lỗ Fairbanks). Cần chạy kiểm chứng trên Kaggle (`run_arm7_fast_ablation_kaggle.ipynb`).
2. **Thiếu xả nhiệt sàn ban đêm bằng gió trời miễn phí (`Night Economizer Purge`):**
   - `arm5` giữ `standby_maximum = 305 K` suốt đêm. Trong bài `AsteriosPanoras/supervisory-layer-hvac` (`PenguinPrecool`), quy tắc học online độ nóng dư buổi sáng lúc `05:00` rồi mở Economizer ban đêm (`00:00–05:00` khi `OAT <= T_zone - 2K`, `0 W` chiller) đã thắng nhánh Penguin trên **10/10 tòa ẩn (`+1.88%`)**, tốc độ `< 0.001 ms/bước`.
   - *Cần làm:* Tích hợp cơ chế `Night Economizer Free-Cooling` vào nền `arm5` / `arm8_mpc_shield` và đo ablation.
3. **Bồn nước nóng giữ nhiệt thừa ở khí hậu cực lạnh:**
   - Giữ `arm7b` nhưng chỉ bật khi `OAT < 5°C` (`arm8_mpc_shield_cold_tank`) hoặc kết hợp bộ nhận diện Tank-vs-ASHP (`boost2_tank_margin` trong `nextgen_boost_policies.py`).
4. **Hàm mục tiêu AHU chưa tính đủ `gas_cost_ratio` theo giờ (`0.48–0.55`) & điện bơm nước (`pump_w`):**
   - Cần kiểm chứng `boost1_reward_aligned` trên nền `arm5` / `arm8_mpc_shield`.

### [RL ARCHITECTURE — Ưu tiên #3] 4 lý do RL trên `Data v3` chưa đột phá & cách sửa
1. **Nhắm sai phần thưởng:** Ở `arm5`, Comfort chỉ còn `2.2%`, Energy+Carbon là `97.8%`. RL chỉ chỉnh `comfort_margin` sẽ bị chặn trần ở ~`+0.015`.
2. **Định lý Shadow Price (`arXiv:2611.33946`):** Trọng số comfort `0.6` đắt gấp **`3.9×`** chi phí năng lượng để giữ nó → tuyệt đối không để RL đánh đổi comfort lấy điện; RL phải đứng sau **Hard Comfort Shield** và chỉ tối ưu bài toán **đa giờ** (tích/xả nhiệt sàn & bồn nước).
3. **Lệch phân phối & mất cấu trúc từng phòng:**
   - `Data v3` thu trên `arm0` (`tank 338.5K`) gây Q-overestimation khi chạy trên `arm5` (`tank 326K`).
   - Gộp toàn tòa thành 1 vector `35D` (`z_mean, z_max`) làm mất đặc trưng từng phòng. Tham khảo `alexchilton` (*Residual PPO*, LB `0.01053`): tách 3 mạng chia sẻ trọng số theo thực thể (`zone_net`, `ahu_net`, `plant_net`), chuẩn hóa bằng hằng số vật lý cố định, chuẩn hóa Advantage riêng theo từng khí hậu (tránh Fairbanks nuốt gradient), và sinh thêm tòa nhà bằng `scenario_generator.py`.
4. **Phải là Pre-Offline Training + Test-Time Online Adaptation trên tòa mới:**
   - Train trước (offline) để học prior/backbone tổng quát, xuất trọng số gọn, khi vào tòa nhà mới chỉ thu thập dữ liệu của chính tòa đó để thích nghi online.

### [KAGGLE RUNTIME — Bắt buộc] Chống Timeout trần 9 tiếng khi Submit
- Server chấm điểm chạy ~300k–400k bước (simulator tự ăn sẵn 6–7 tiếng CPU).
- **Bắt buộc:**
  1. Notebook submit **tuyệt đối không có bước train trên `data_v3`**, chỉ có 2 cell inference và xuất duy nhất `/kaggle/working/submission.parquet`.
  2. **Không gọi PyTorch lặp lại nhiều lần trên từng AHU ở mỗi bước 5 phút.** Nếu dùng trọng số RL đã train trước, phải **xuất sang mảng `NumPy` thuần** (0 `torch`) và dùng `hold = 6–12` bước (chỉ suy luận lại mỗi 30–60 phút như `alexchilton`).
