import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Testing on device: {device}")

# GPU Replay Buffer
class GPUReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 10000, device=device):
        self.capacity = capacity
        self.device = device
        self.obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((capacity, act_dim), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, s, a, r, s_next):
        idx = self.ptr
        self.obs[idx] = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        self.actions[idx] = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self.rewards[idx] = float(r)
        self.next_obs[idx] = torch.as_tensor(s_next, dtype=torch.float32, device=self.device)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idxs = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idxs], self.actions[idxs], self.rewards[idxs], self.next_obs[idxs]

# Residual Actor & Critic
class ResidualActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, max_delta: float = 0.15):
        super().__init__()
        self.max_delta = max_delta
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, act_dim),
            nn.Tanh()
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.max_delta * self.net(obs)

class ContinuousCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1)
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))

# Test buffer and training loop
obs_dim = 352
act_dim = 92
buf = GPUReplayBuffer(obs_dim, act_dim, capacity=5000, device=device)
actor = ResidualActor(obs_dim, act_dim).to(device)
critic = ContinuousCritic(obs_dim, act_dim).to(device)

opt_actor = torch.optim.AdamW(actor.parameters(), lr=3e-4)
opt_critic = torch.optim.AdamW(critic.parameters(), lr=1e-3)

# Add dummy transitions
for _ in range(1000):
    s = np.random.randn(obs_dim)
    a = np.random.randn(act_dim)
    r = np.random.randn()
    s_next = np.random.randn(obs_dim)
    buf.add(s, a, r, s_next)

print(f"Replay buffer filled: {buf.size} transitions on {device}")

# Benchmark 200 training steps with batch_size=512
BATCH_SIZE = 512
t0 = time.time()
pbar = tqdm(range(200), desc="GPU Actor-Critic Training", unit="step")
for step in pbar:
    s_b, a_b, r_b, s_next_b = buf.sample(BATCH_SIZE)
    
    # Critic update (Bellman target)
    with torch.no_grad():
        target_q = r_b + 0.99 * critic(s_next_b, a_b)
    current_q = critic(s_b, a_b)
    loss_c = nn.functional.mse_loss(current_q, target_q)
    
    opt_critic.zero_grad()
    loss_c.backward()
    opt_critic.step()
    
    # Actor update (Maximize Q)
    delta_a = actor(s_b)
    loss_a = -critic(s_b, a_b + delta_a).mean()
    
    opt_actor.zero_grad()
    loss_a.backward()
    opt_actor.step()
    
    if step % 20 == 0:
        pbar.set_postfix({
            'Q-Loss': f"{loss_c.item():.4f}",
            'A-Loss': f"{loss_a.item():.4f}",
            'VRAM': f"{torch.cuda.memory_allocated(0)/1e6:.1f}MB" if torch.cuda.is_available() else "0MB"
        })

print(f"200 GPU steps took {time.time()-t0:.2f}s")
