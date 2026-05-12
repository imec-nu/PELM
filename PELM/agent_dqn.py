import math
import time
from dataclasses import dataclass
from typing import Dict, List
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a_vec, r, s2, done):
        self.buf.append((np.array(s, dtype=np.float32),
                         np.array(a_vec, dtype=np.int64),
                         float(r),
                         np.array(s2, dtype=np.float32),
                         float(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (np.stack(s), np.stack(a), np.array(r, dtype=np.float32),
                np.stack(s2), np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buf)
    
class BranchQNet(nn.Module):
    def __init__(self, state_dim: int, branch_dims: Dict[str, int], hidden: int = 32):
        super().__init__()
        self.shared_backbone = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.heads = nn.ModuleDict({
            name: nn.Linear(hidden, dim) for name, dim in branch_dims.items()
        })

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared_backbone(x)
        return {name: head(h) for name, head in self.heads.items()}


class DQNAgent:
    def __init__(self,
                 num_model_layers: int,
                 len_cpu_freq: int,
                 len_gpu_freq: int,
                 state_dim: int = 32,
                 device: str = "cpu",
                 lr: float = 1e-4,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.2,
                 epsilon_decay: float = 0.998,
                 buffer_size: int = 256,
                 batch_size: int = 64,
                 target_update_every: int = 60,
                 target_speed: int = 10,
                 warning_temperature: int = 70,
                 double_dqn: bool = True,
                 branch_loss_weights: Dict[str, float] = None):
        
        # ----- action bins -----
        self.vd_lo = max(1, (num_model_layers * 3) // 4)
        self.vd_hi = num_model_layers
        self.VERIFY_DEPTH_BINS: List[int] = list(range(self.vd_lo, self.vd_hi + 1))

        self.ex_hi = max(1, num_model_layers // 3)
        self.ex_lo = num_model_layers // 8
        self.EXIT_LAYER_BINS: List[int] = list(range(self.ex_lo, self.ex_hi + 1))

        self.ns_hi = 4
        self.ns_lo = 0
        self.NSPEC_BINS: List[int] = list(range(self.ns_lo, self.ns_hi + 1))

        self.H_C_F0 = len_cpu_freq
        self.H_C_F1 = len_cpu_freq
        self.H_C_F2 = len_cpu_freq
        self.H_G_F  = len_gpu_freq
        self.H_VD   = len(self.VERIFY_DEPTH_BINS)
        self.H_EXIT = len(self.EXIT_LAYER_BINS)
        self.H_NS   = len(self.NSPEC_BINS)
        print(f"dim: cpu_f0 {self.H_C_F0}, cpu_f1 {self.H_C_F1}, cpu_f2 {self.H_C_F2}, gpu_f {self.H_G_F}, vd {self.H_VD}, exit {self.H_EXIT}, ns {self.H_NS}")
        self.branch_names = ["cpu_f0", "cpu_f1", "cpu_f2", "gpu_f", "vd", "exit", "ns"]
        self.branch_dims = {
            "cpu_f0": self.H_C_F0,
            "cpu_f1": self.H_C_F1,
            "cpu_f2": self.H_C_F2,
            "gpu_f":  self.H_G_F,
            "vd":     self.H_VD,
            "exit":   self.H_EXIT,
            "ns":     self.H_NS,
        }

        # ----- nets -----
        self.device = device
        self.policy = BranchQNet(state_dim, self.branch_dims).to(self.device)
        self.target = BranchQNet(state_dim, self.branch_dims).to(self.device)
        print(self.policy)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()

        self.optim = optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.double_dqn = double_dqn

        # ----- ε-greedy -----
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.prev_state = None

        # ----- buffer/train -----
        self.buffer = ReplayBuffer(buffer_size)
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.train_steps = 0
        self.cpu_busy_th = 0.15
        self.gpu_busy_th = 0.1

        # ----- loss weights -----
        if branch_loss_weights is None:
            branch_loss_weights = {"cpu_f0":1.0, "cpu_f1":1.0, "cpu_f2":1.0,
                                   "gpu_f":1.0, "vd":1.2, "exit":1.2, "ns":1.0}
        self.branch_loss_weights = branch_loss_weights

        # ----- others -----
        self.num_of_layer = num_model_layers
        self.target_speed = target_speed
        self.warning_temperature = warning_temperature
        self.temp_room = 5
        self.thermal_gap_threshold = 150 # thermal_gap (seconds)


    def _pack_action(self, a: Dict[str, int]) -> List[int]:
        return [int(a[n]) for n in self.branch_names]

    def _unpack_action(self, a_vec: np.ndarray) -> Dict[str, int]:
        return {n: int(a_vec[i]) for i, n in enumerate(self.branch_names)}

    def get_action(self, state: np.ndarray) -> Dict[str, int]:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        act_idx: Dict[str, int] = {}
        source = ''
        if random.random() < self.epsilon:
            # explore
            source = 'explore'
            if self.prev_state is None:
                # choose max
                act_idx['cpu_f0'] = self.H_C_F0 - 1
                act_idx['cpu_f1'] = self.H_C_F1 - 1
                act_idx['cpu_f2'] = self.H_C_F2 - 1
                act_idx['gpu_f']  = self.H_G_F - 1
                act_idx['vd']     = self.vd_hi
                act_idx['exit']   = self.ex_lo
                act_idx['ns']     = self.ns_lo
                self.prev_state = state
            else:
                # caculate thermal gap
                temp_gap = self.warning_temperature - state[8]
                thermal_gap = temp_gap / max(self.epsilon, state[11])
                delta_temp = state[11]
                # compare speed
                speed_prev = self.prev_state[-9]
                speed_now = state[-9]
                
                cluster0_busy = state[0] > self.cpu_busy_th
                cluster1_busy = state[1] > self.cpu_busy_th
                cluster2_busy = state[2] > self.cpu_busy_th
                gpu_busy = state[3] > self.gpu_busy_th
                if speed_now != 0:
                    speedup_ratio = speed_now / max(1e-6, speed_prev)
                    # -2 is verify depth, -1 is lpat, normalize the speed with verify depth / lpat
                    speedup_ratio = speedup_ratio / (state[-2]/state[-1])  # normalized by lpat
                    if speedup_ratio > 1.2:
                        if temp_gap > self.temp_room:
                        # thermal safe, speedup observed → maintain high freq
                            act_idx['cpu_f0'] = random.randint(int(0.9*self.H_C_F0)-1, self.H_C_F0-1) if cluster0_busy else random.randint(0, int(0.3*self.H_C_F0)-1)
                            act_idx['cpu_f1'] = random.randint(int(0.9*self.H_C_F1)-1, self.H_C_F1-1) if cluster1_busy else random.randint(0, int(0.3*self.H_C_F1)-1)
                            act_idx['cpu_f2'] = random.randint(int(0.9*self.H_C_F2)-1, self.H_C_F2-1) if cluster2_busy else random.randint(0, int(0.3*self.H_C_F2)-1)
                            act_idx['gpu_f'] = (state[16]-1 if state[16]-1 >= 0 else 0) if gpu_busy else 0
                            act_idx['vd'] = (state[-2]+1 if state[-2]+1<=self.vd_hi else self.vd_hi)
                        else:
                            # thermal risky, speedup observed → scale down
                            act_idx['cpu_f0'] = random.randint(int(0.9*self.H_C_F0)-1, self.H_C_F0-1) if cluster0_busy else random.randint(0, int(0.1*self.H_C_F0)-1)
                            act_idx['cpu_f1'] = random.randint(int(0.9*self.H_C_F1)-1, self.H_C_F1-1) if cluster1_busy else random.randint(0, int(0.1*self.H_C_F1)-1)
                            act_idx['cpu_f2'] = random.randint(int(0.9*self.H_C_F2)-1, self.H_C_F2-1) if cluster2_busy else random.randint(0, int(0.1*self.H_C_F2)-1)
                            level_down_gpu = random.randint(1,2)
                            act_idx['gpu_f'] = (state[16]-level_down_gpu if state[16]-level_down_gpu >= 0 else 0) if gpu_busy else 0
                            act_idx['vd'] = (state[-2]-2 if state[-2]-2>=self.vd_lo else self.vd_lo)
                    elif speedup_ratio > 0.95:
                        if temp_gap > self.temp_room:
                            # thermal safe, moderate speedup observed → maintain medium freq
                            act_idx['cpu_f0'] = random.randint(int(0.9*self.H_C_F0)-1, self.H_C_F0-1) if cluster0_busy else random.randint(0, int(0.4*self.H_C_F0)-1)
                            act_idx['cpu_f1'] = random.randint(int(0.9*self.H_C_F1)-1, self.H_C_F1-1) if cluster1_busy else random.randint(0, int(0.4*self.H_C_F1)-1)
                            act_idx['cpu_f2'] = random.randint(int(0.9*self.H_C_F2)-1, self.H_C_F2-1) if cluster2_busy else random.randint(0, int(0.4*self.H_C_F2)-1)
                            act_idx['gpu_f'] = random.randint(int(0.4*self.H_G_F)-1, self.H_G_F-1) if gpu_busy else 0
                            act_idx['vd'] = state[-2]
                        else:
                            # thermal risky, moderate speedup observed → scale down
                            act_idx['cpu_f0'] = random.randint(int(0.9*self.H_C_F0)-1, self.H_C_F0-1) if cluster0_busy else random.randint(0, int(0.2*self.H_C_F0)-1)
                            act_idx['cpu_f1'] = random.randint(int(0.9*self.H_C_F1)-1, self.H_C_F1-1) if cluster1_busy else random.randint(0, int(0.2*self.H_C_F1)-1)
                            act_idx['cpu_f2'] = random.randint(int(0.9*self.H_C_F2)-1, self.H_C_F2-1) if cluster2_busy else random.randint(0, int(0.2*self.H_C_F2)-1)
                            act_idx['gpu_f'] = random.randint(int(0.2*self.H_G_F)-1, int(0.8*self.H_G_F)-1) if gpu_busy else 0
                            act_idx['vd'] = (state[-2]-3 if state[-2]-3>=self.vd_lo else self.vd_lo)
                    else:
                        if temp_gap > self.temp_room:
                            # thermal safe, no speedup observed → scale up
                            level_up_cpu = random.randint(1,8)
                            level_up_gpu = random.randint(1,3)
                            act_idx['cpu_f0'] = (state[13]+level_up_cpu if state[13]+level_up_cpu<=self.H_C_F0-1 else self.H_C_F0-1)
                            act_idx['cpu_f1'] = (state[14]+level_up_cpu if state[14]+level_up_cpu<=self.H_C_F1-1 else self.H_C_F1-1)
                            act_idx['cpu_f2'] = (state[15]+level_up_cpu if state[15]+level_up_cpu<=self.H_C_F2-1 else self.H_C_F2-1)
                            act_idx['gpu_f'] = (state[16]+level_up_gpu if state[16]+level_up_gpu<=self.H_G_F-1 else self.H_G_F-1)
                            act_idx['vd'] = state[-2]
                        else:
                            # thermal risky, no speedup observed → scale down
                            act_idx['cpu_f0'] = random.randint(int(0.7*self.H_C_F0)-1, self.H_C_F0-1) if cluster0_busy else random.randint(0, int(0.3*self.H_C_F0)-1)
                            act_idx['cpu_f1'] = random.randint(int(0.7*self.H_C_F1)-1, self.H_C_F1-1) if cluster1_busy else random.randint(0, int(0.3*self.H_C_F1)-1)
                            act_idx['cpu_f2'] = random.randint(int(0.7*self.H_C_F2)-1, self.H_C_F2-1) if cluster2_busy else random.randint(0, int(0.3*self.H_C_F2)-1)
                            act_idx['gpu_f'] = random.randint(int(0.3*self.H_G_F)-1, int(0.8*self.H_G_F)-1) if gpu_busy else 0
                            act_idx['vd'] = (state[-2]-3 if state[-2]-3>=self.vd_lo else self.vd_lo)


                else:
                    if temp_gap > self.temp_room:
                        act_idx['vd'] = state[-2]
                        # thermal safe, speed is zero → scale up
                        level_up_cpu = random.randint(1,4)
                        level_up_gpu = random.randint(1,2)
                        act_idx['cpu_f0'] = (state[13]+level_up_cpu if state[13]+level_up_cpu<=self.H_C_F0-1 else self.H_C_F0-1)
                        act_idx['cpu_f1'] = (state[14]+level_up_cpu if state[14]+level_up_cpu<=self.H_C_F1-1 else self.H_C_F1-1)
                        act_idx['cpu_f2'] = (state[15]+level_up_cpu if state[15]+level_up_cpu<=self.H_C_F2-1 else self.H_C_F2-1)
                        act_idx['gpu_f'] = (state[16]+level_up_gpu if state[16]+level_up_gpu<=self.H_G_F-1 else self.H_G_F-1)
                    else:
                        # thermal risky, speed is zero → scale down
                        level_down_vd = random.randint(0,2)
                        act_idx['vd'] = (state[-2]-level_down_vd if state[-2]-level_down_vd>=self.vd_lo else self.vd_lo)
                        if not gpu_busy:
                            act_idx['cpu_f0'] = random.randint(int(0.3*self.H_C_F0)-1, self.H_C_F0-1) if cluster0_busy else random.randint(0, int(0.3*self.H_C_F0)-1)
                            act_idx['cpu_f1'] = random.randint(int(0.3*self.H_C_F1)-1, self.H_C_F1-1) if cluster1_busy else random.randint(0, int(0.3*self.H_C_F1)-1)
                            act_idx['cpu_f2'] = random.randint(int(0.3*self.H_C_F2)-1, self.H_C_F2-1) if cluster2_busy else random.randint(0, int(0.3*self.H_C_F2)-1)
                            act_idx['gpu_f'] =  0
                        else:   
                            act_idx['cpu_f0'] = random.randint(int(0.3*self.H_C_F0)-1, self.H_C_F0-1) if cluster0_busy else random.randint(0, int(0.3*self.H_C_F0)-1)
                            act_idx['cpu_f1'] = random.randint(int(0.3*self.H_C_F1)-1, self.H_C_F1-1) if cluster1_busy else random.randint(0, int(0.3*self.H_C_F1)-1)
                            act_idx['cpu_f2'] = random.randint(int(0.3*self.H_C_F2)-1, self.H_C_F2-1) if cluster2_busy else random.randint(0, int(0.3*self.H_C_F2)-1)
                            act_idx['gpu_f'] =  random.randint(int(0.7*self.H_G_F)-1, self.H_G_F-1)
                # decide next exit & ns
                lpat_prev = self.prev_state[-1]
                lpat_now = state[-1]
                if speed_now ==0:
                    # if speed is zero, keep previous exit & ns
                    act_idx['exit'] = self.ex_hi
                    act_idx['ns'] = 1
                else:
                    if lpat_now <= lpat_prev:
                        # print(f'lpat_now: {lpat_now}, lpat_prev: {lpat_prev}, lower exit & higher ns')
                        ns_level_change = random.choice([0, 1]) if state[-3]!=0 else 1
                        if ns_level_change == 0:
                            exit_level_change = 1
                        else:
                            exit_level_change = random.choice([0, 1])
                        act_idx['exit'] = (state[-4]-exit_level_change if state[-4]-exit_level_change>=self.ex_lo else self.ex_lo)
                        act_idx['ns'] = (state[-3]+ns_level_change if state[-3]+ns_level_change<=self.ns_hi else self.ns_hi)
                    else:
                        # print(f'lpat_now: {lpat_now}, lpat_prev: {lpat_prev}, higher exit & lower ns')
                        ns_level_change = random.choice([0, 1])
                        if ns_level_change == 0:
                            exit_level_change = random.choice([1,2,3])
                        else:
                            exit_level_change = random.choice([0, 1, 2, 3])
                        act_idx['exit'] = (state[-4]+exit_level_change if state[-4]+exit_level_change<=self.ex_hi else self.ex_hi)
                        act_idx['ns'] = (state[-3]-ns_level_change if state[-3]-ns_level_change>=self.ns_lo else self.ns_lo)
                    self.prev_state = state
        else:
            source = 'exploit'
            with torch.no_grad():
                q_heads = self.policy(s)
                for name, q in q_heads.items():
                    act_idx[name] = int(torch.argmax(q, dim=1).item())
                act_idx['exit'] = self.EXIT_LAYER_BINS[act_idx['exit']]
                act_idx['ns'] = self.NSPEC_BINS[act_idx['ns']]
                act_idx['vd'] = self.VERIFY_DEPTH_BINS[act_idx['vd']]
        # print(f'Action from {source}: {act_idx}')
        return act_idx        

    def _after_update(self):
        if self.train_steps % 5 == 0:
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        if self.train_steps % self.target_update_every == 0:
            self.target.load_state_dict(self.policy.state_dict())
        self.train_steps += 1
        
    def store_transition(self, s, a_dict, r, s2, done):
        self.buffer.push(s, self._pack_action(a_dict), r, s2, done)

    def train_network(self):
        if len(self.buffer) < self.batch_size:
            return
        # time_start = time.time()
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        s  = torch.as_tensor(s,  dtype=torch.float32, device=self.device)
        a  = torch.as_tensor(a,  dtype=torch.long,   device=self.device)  # [B, 7]
        r  = torch.as_tensor(r,  dtype=torch.float32, device=self.device) # [B]
        s2 = torch.as_tensor(s2, dtype=torch.float32, device=self.device)
        d  = torch.as_tensor(d,  dtype=torch.float32, device=self.device)

        q_now = self.policy(s)      # dict[name] -> [B, dim_b]
        with torch.no_grad():
            q_tgt = self.target(s2)

        if self.double_dqn:
            with torch.no_grad():
                q_next_policy = self.policy(s2)

        losses = []
        for bi, name in enumerate(self.branch_names):
            # Q(s,a)
            q_branch = q_now[name]                         # [B, dim_b]
            a_idx = a[:, bi].unsqueeze(1)                  # [B,1]
            # print(f"Training branch {name}, action indices: {a_idx.squeeze().cpu().numpy()}, Q-values: {q_branch.cpu().detach().numpy()}")
            q_sa = torch.gather(q_branch, dim=1, index=a_idx).squeeze(1)  # [B]
            # max_a' Q_target(s', a')
            if self.double_dqn:
                next_best = torch.argmax(q_next_policy[name], dim=1, keepdim=True)  # [B,1]
                q_next = torch.gather(q_tgt[name], 1, next_best).squeeze(1)        # [B]
            else:
                q_next = torch.max(q_tgt[name], dim=1).values                       # [B]

            target = r + self.gamma * (1.0 - d) * q_next
            loss_b = nn.functional.mse_loss(q_sa, target)
            losses.append(self.branch_loss_weights[name] * loss_b)

        loss = torch.stack(losses).sum()

        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optim.step()
        self._after_update()
        # time_end = time.time()
        # print(f"Training step took {time_end - time_start:.4f} seconds.")

    def decode_action_to_values(self, a_dict: Dict[str, int],
                                cpu_freq_table: List[float],
                                gpu_freq_table: List[float]) -> Dict[str, int]:
        return {
            "cpu_f0": cpu_freq_table[a_dict["cpu_f0"]],
            "cpu_f1": cpu_freq_table[a_dict["cpu_f1"]],
            "cpu_f2": cpu_freq_table[a_dict["cpu_f2"]],
            "gpu_f":  gpu_freq_table[a_dict["gpu_f"]],
            "vd":     self.VERIFY_DEPTH_BINS[a_dict["vd"]],
            "exit":   self.EXIT_LAYER_BINS[a_dict["exit"]],
            "ns":     self.NSPEC_BINS[a_dict["ns"]],
        }    

    def compute_reward(
        self,
        speed, target_speed,
        cpu_cur_freq, gpu_cur_freq,
        cpu_temp, gpu_temp, tj_temp, warning_temperature,
        cpu_util, gpu_util,
        cpu_power, gpu_power,
        delta_cpu_temp, delta_gpu_temp, delta_tj_temp,
        verify_depth,
        lpat
    ):

        if speed <= 1e-6:
            speed_score = 0
        else:
            ratio = speed / target_speed
            if 0.95 <= ratio <= 1.2:
                speed_score = (ratio - 0.95) * (self.H_G_F - gpu_cur_freq) * (verify_depth/lpat if lpat!=0 else 1)  # 0.5
            elif ratio < 0.95:
                speed_score = (ratio - 0.95) * 10 # Moderate penalty for underspeed
            else:
                speed_score = (-ratio + (2*1.2 - 0.95))  # Mild penalty for overspeed
                if speed_score < 0:
                    speed_score *= (gpu_cur_freq+1) * (verify_depth/lpat if lpat!=0 else 1)  # Reduce penalty severity for significant overspeed
                else:
                    speed_score *= (self.H_G_F - gpu_cur_freq) * (verify_depth/lpat if lpat!=0 else 1)  # Boost reward for slight overspeed

        max_temp = tj_temp
        temp_gap = warning_temperature - max_temp          # Static margin (°C)
        delta_t = delta_tj_temp  # °C/s

        ambient_temp = 25.0                        # Estimated ambient temperature
        r_max = 1.0                                # Safe temperature rise limit (°C/s)
        alpha = 0.7                                # Dynamic temperature rise penalty weight

        static_margin = (temp_gap) / (warning_temperature - ambient_temp)     # Normalized static margin
        dynamic_trend = (delta_t / r_max)                             # Temperature rise trend
        heat_score = static_margin - alpha * dynamic_trend            # Composite thermal redundancy metric
        heat_score = np.clip(heat_score, -1.0, 1.0)                   # Clamping range

        def mismatch(util, idx, max_idx):
            if max_idx <= 0:
                return 0.0
            f_norm = idx / max_idx
            if util > f_norm + 0.05:   # Utilization far exceeds frequency → penalty
                return util - f_norm
            else:
                return 0.0

        util_penalty = 0.0
        for cluster_util, f_idx in zip(cpu_util, cpu_cur_freq):
            util_penalty += 3.33 * mismatch(cluster_util, f_idx, self.H_C_F0 - 1)
        vd_norm = verify_depth / self.num_of_layer   # 0=shortest VD, 1=deepest VD
        center_temp = warning_temperature - (self.temp_room+3)
        f_temp = np.tanh(tj_temp - center_temp)
        vd_reward = f_temp * (1.0 - vd_norm) * (2 if f_temp > 0 else 3)  # 0.4
        temp_penalty = (1 / (1 + np.exp(-(tj_temp - warning_temperature))))  # Over-temperature penalty (sigmoid centered at warning_temperature)
        slope_penalty = delta_t                 # Rapid temperature rise penalty
        power_penalty = 0.03 * (cpu_power + gpu_power) # Power consumption penalty

        reward = (
            1.0 * speed_score
            - temp_penalty
            - slope_penalty
            - power_penalty
            - util_penalty
            + vd_reward
        )

        return float(reward), {
            "speed_score": speed_score,
            "heat_score": heat_score,
            "util_penalty": util_penalty,
            "vd_reward": vd_reward,
            "temp_penalty": temp_penalty,
            "slope_penalty": slope_penalty,
            "power_penalty": power_penalty,
        }
