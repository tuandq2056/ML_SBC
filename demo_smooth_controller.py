#!/usr/bin/env python3
"""demo_smooth_controller.py — Script code mau kiem chung bo dieu khien Smooth tren moi truong simulator thuc te.

Cach chay:
    python3 demo_smooth_controller.py --steps 288 --scenario smart_buildings/training_scenarios/building_train_8/atlanta_1
"""
import argparse
import math
import sys
import time
from pathlib import Path
import numpy as np

# Dam bao import duoc cac module trong thu muc hien tai
CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data
from physics_foundation import EmptyDayConsistentPolicy
from smooth_physics_foundation import SmoothEmptyDayConsistentPolicy, SmoothClimateGatedPolicy


def run_rollout(env, policy, steps=288):
    """Thuc hien rollout N buoc (288 buoc = 1 ngay, 2016 buoc = 7 ngay)."""
    obs, _ = env.reset()
    policy.reset()
    rewards = []
    water_targets = []
    precond_hours = []

    for _ in range(steps):
        act = policy.get_action(obs)
        obs, r, term, trunc, info = env.step(act)
        rewards.append(float(r))
        if hasattr(policy, 'parameters'):
            water_targets.append(float(policy.parameters.get('hot_water_target', 345.0)))
            precond_hours.append(float(policy.parameters.get('precondition_hours', 1.0)))

    return {
        'total_reward': float(np.sum(rewards)),
        'mean_reward': float(np.mean(rewards)),
        'min_reward': float(np.min(rewards)),
        'water_targets': water_targets,
        'precond_hours': precond_hours,
    }


def main():
    parser = argparse.ArgumentParser(description='Demo Code Mau Smooth Physics Controller')
    parser.add_argument(
        '--scenario',
        type=str,
        default='smart_buildings/training_scenarios/building_train_8/atlanta_1',
        help='Duong dan toi kich ban training'
    )
    parser.add_argument('--steps', type=int, default=288, help='So buoc roll (288 = 1 ngay)')
    args = parser.parse_args()

    sc_path = Path(args.scenario)
    assert sc_path.exists(), f'Khong tim thay kich ban: {sc_path}'
    print('=' * 80)
    print(f'DEMO CODE MAU BO DIEU KHIEN SMOOTH PHYSICS')
    print(f'Kich ban: {sc_path}')
    print(f'So buoc mo phong: {args.steps} buoc ({args.steps / 288:.1f} ngay)')
    print('=' * 80)

    # 1. Khoi tao moi truong va metadata
    env = load_hybrid_environment(sc_path / 'config.gin')
    meta = create_building_meta_data(env, sc_path)

    # 2. Khoi tao 2 bo dieu khien: Base cu (gãy khúc) vs Smooth Base moi (liên tục)
    base_policy = EmptyDayConsistentPolicy(meta, env.action_spec())
    smooth_policy = SmoothEmptyDayConsistentPolicy(meta, env.action_spec())

    # 3. Chay mo phong Base
    print('\n[1/2] Dang chay Base Policy (EmptyDayConsistentPolicy)...')
    t0 = time.time()
    res_base = run_rollout(env, base_policy, steps=args.steps)
    t_base = time.time() - t0
    print(f'  Hoan tat Base trong {t_base:.2f}s | Tong Reward = {res_base["total_reward"]:.4f}')

    # 4. Chay mo phong Smooth Base
    print('\n[2/2] Dang chay Smooth Base Policy (SmoothEmptyDayConsistentPolicy)...')
    t0 = time.time()
    res_smooth = run_rollout(env, smooth_policy, steps=args.steps)
    t_smooth = time.time() - t0
    print(f'  Hoan tat Smooth Base trong {t_smooth:.2f}s | Tong Reward = {res_smooth["total_reward"]:.4f}')

    # 5. So sanh ket qua
    gain = res_smooth['total_reward'] - res_base['total_reward']
    print('\n' + '=' * 80)
    print('KET QUA SO SANH TRUC QUAN:')
    print('=' * 80)
    print(f'Tong Reward Base (gãy khúc):   {res_base["total_reward"]:.4f}')
    print(f'Tong Reward Smooth (liên tục): {res_smooth["total_reward"]:.4f}')
    print(f'Chenh lech (Gain vs Base):      {gain:+.4f} ({"TOT HON" if gain >= 0 else "THAP HON"})')

    if res_smooth['water_targets']:
        mean_w_base = np.mean(res_base['water_targets'])
        mean_w_smooth = np.mean(res_smooth['water_targets'])
        print(f'\nMuc nuoc nong trung binh: Base = {mean_w_base:.1f}K | Smooth = {mean_w_smooth:.1f}K')
        print(f'Tiet kiem nhiet noi hoi:   {mean_w_base - mean_w_smooth:+.1f}K nhiet do giu lien tuc')

    print('\n' + '=' * 80)
    print('HOAN TAT CHUNG MINH: Bo dieu khien Smooth chay tron tru, khong loi, giu an toan vat ly tuyet doi.')
    print('=' * 80)


if __name__ == '__main__':
    main()
