import numpy as np
from multiprocessing import shared_memory
from utils.Manager import manager
import time
import os
import signal
from PELM.agent_dqn import DQNAgent
import random
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
torch.backends.cudnn.enabled = False
torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0




TEMP_LIMIT = 78
# cpu_freq_list = [115200, 192000, 268800, 345600, 422400, 499200, 576000, 652800, 729600, 806400, 883200, 960000, 1036800, 1113600, 1190400, 1267200, 1344000, 1420800, 1497600, 1574400, 1651200, 1728000, 1804800, 1881600, 1958400, 2035200, 2112000, 2188800, 2201600]
# gpu_freq_list = [306000000, 408000000, 510000000, 612000000, 714000000, 816000000, 918000000, 1020000000, 1122000000, 1224000000, 1300500000]



def freq_to_act(f: torch.Tensor, freq_list: list):
    pos = f * (len(freq_list)-1)
    return min(25, round(pos.item()))

names = [
    *[f"cpu_util_{i}" for i in range(3)],
    "gpu_util", "cpu_power", "gpu_power", "cpu_temp", "gpu_temp", "tj_temp",
    "delta_cpu_temp", "delta_gpu_temp", "delta_tj_temp", "speed",
    *[f"cpu_freq_{i}" for i in range(3)],
    "gpu_freq", "EX", "NS", "VD", "lpat",
    "speed_score", "heat_score", "util_penalty", "vd_reward", "temp_penalty", "slope_penalty", "power_penalty",
]

def run(shm_size, shm_name, log_dir, stop_dvfs, num_model_layers, lock, log_data, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    TARGET_SPEED = 6 if num_model_layers >32 else 10 if num_model_layers >16 else 25
    WARN_TEMP = 70

    shm = shared_memory.SharedMemory(name=shm_name)
    arr = np.ndarray((shm_size,), dtype=np.float64, buffer=shm.buf) 

    m = manager()

    log_path = f"{log_dir}/monitor_log_pelm.csv"
  
    columns = [
        "time_elapsed",
        "sample_id",
        "cpu_util_0", "cpu_util_1", "cpu_util_2", "gpu_util",
        "cpu_power", "gpu_power",
        "cpu_temp", "gpu_temp", "tj_temp",
        "dt_cpu_temp", "dt_gpu_temp", "dt_tj_temp",
        "speed",
        "cpu_cur_freq_0", "cpu_cur_freq_1", "cpu_cur_freq_2", "gpu_cur_freq",
        "ee_layer", "num_spec", "verify_depth", "lpat",
        "speed_score", "heat_score", "util_penalty", "vd_reward", "temp_penalty", "slope_penalty", "power_penalty",
    ]

    data_buffer = []

    time_start = time.time()

    # Initial state
    num_cpu_freq = len(m.cpu_freq_list)
    num_gpu_freq = len(m.gpu_freq_list)
    cpu_cur_freq = [num_cpu_freq-1]*3
    gpu_cur_freq = num_gpu_freq-1
    early_exit_layer = num_model_layers//8
    num_spec = 1
    verify_depth = num_model_layers
    lpat = 0
    time_now, cpu_cur_freq, gpu_cur_freq, cpu_util, gpu_util, cpu_power, gpu_power, sys_power, cpu_temp, gpu_temp, tj_temp, delta_cpu_temp, delta_gpu_temp, delta_tj_temp = m.gather_readings()
    speed = 0

    state = np.array((*cpu_util, gpu_util, cpu_power, gpu_power, cpu_temp, gpu_temp, tj_temp, delta_cpu_temp, delta_gpu_temp, delta_tj_temp, speed, *cpu_cur_freq, gpu_cur_freq, early_exit_layer, num_spec, verify_depth, lpat))
    
    agent = DQNAgent(
        num_model_layers=num_model_layers, 
        len_cpu_freq=len(m.cpu_freq_list), 
        len_gpu_freq=len(m.gpu_freq_list),
        state_dim=len(state)
    )

    m.setUserspace()
    m.set_cpu_freq(0, cpu_cur_freq[0])
    m.set_cpu_freq(4, cpu_cur_freq[0])
    m.set_cpu_freq(8, cpu_cur_freq[0])
    m.set_gpu_freq(gpu_cur_freq)
    
    try:
        while not stop_dvfs.is_set():
            # sample action
            ac_time_start = time.time()
            action_dict = agent.get_action(state)
            ac_time_end = time.time()
            # print(f"Action selection time: {ac_time_end - ac_time_start:.6f}s")
            # update action
            # TODO
            m.set_cpu_freq(0, int(action_dict['cpu_f0']))
            m.set_cpu_freq(4, int(action_dict['cpu_f1']))
            m.set_cpu_freq(8, int(action_dict['cpu_f2']))
            m.set_gpu_freq(int(action_dict['gpu_f']))
            with lock:
                arr[2] = int(action_dict['exit'])
                arr[3] = int(action_dict['ns'])
                arr[4] = int(action_dict['vd'])

            
            # wait for next state
            time.sleep(0.1)
            # collect next state
            time_now, cpu_cur_freq, gpu_cur_freq, cpu_util, gpu_util, cpu_power, gpu_power, sys_power, cpu_temp, gpu_temp, tj_temp, delta_cpu_temp, delta_gpu_temp, delta_tj_temp = m.gather_readings()
            with lock:
                lpat = int(arr[46])

                start = 5
                end = int(arr[1]) if int(arr[45]) == 0 else 44
                speed_list = arr[start:end]
                speed = sum(speed_list)/len(speed_list) if len(speed_list) > 0 else 0
                arr[45] = 0
                arr[1] = 5
            sample_id = int(arr[0])

            # form next state
            next_state = (*cpu_util, gpu_util, cpu_power, gpu_power, cpu_temp, gpu_temp, tj_temp, delta_cpu_temp, delta_gpu_temp, delta_tj_temp, speed, *cpu_cur_freq, gpu_cur_freq, int(arr[2]), int(arr[3]), int(arr[4]), lpat)



            # get reward 
            reward, reward_details = agent.compute_reward(
                speed, TARGET_SPEED,
                cpu_cur_freq, gpu_cur_freq,
                cpu_temp, gpu_temp, tj_temp, WARN_TEMP,
                cpu_util, gpu_util,
                cpu_power, gpu_power,
                delta_cpu_temp, delta_gpu_temp, delta_tj_temp,
                int(action_dict['vd']),
                lpat
            )

            # log data
            data_buffer.append((time_now-time_start,)+(sample_id,)+next_state+tuple(reward_details.values())) # log next state and reward details
            values = next_state + tuple(reward_details.values())
            # line = " | ".join(
            #     f"{name:<10}: {val:>15.3f}" if isinstance(val, float) else f"{name:<10}: {val:>10}"
            #     for name, val in zip(names, values)
            # )
            # print(line)
            # add to replay buffer
            next_state = np.array(next_state)
            # store only states with meaningful speed and gpu util
            if gpu_util == 0 or speed > 0:
                a_idx_dict_store = {
                    "cpu_f0": action_dict["cpu_f0"],
                    "cpu_f1": action_dict["cpu_f1"],
                    "cpu_f2": action_dict["cpu_f2"],
                    "gpu_f":  action_dict["gpu_f"],
                    "vd":     agent.VERIFY_DEPTH_BINS.index(action_dict["vd"]),
                    "exit":   agent.EXIT_LAYER_BINS.index(action_dict["exit"]),
                    "ns":     agent.NSPEC_BINS.index(action_dict["ns"]),
                }
                agent.store_transition(state, a_idx_dict_store, reward, next_state, done=0)
            # else:
            #     print("Skipping storing transition due to no meaningful speed or gpu util")
            
            # train the dqn
            tr_time_start = time.time()
            agent.train_network()
            tr_time_end = time.time()
            # print(f"Training time: {tr_time_end - tr_time_start:.6f}s on {len(agent.buffer.buf)} samples")
            
            # next state
            state = next_state


            if tj_temp > TEMP_LIMIT:
                print("Reach temp limit, stop experiment!")
                pid = os.getppid()   
                os.kill(pid, signal.SIGTERM)
                stop_dvfs.set()
                break
            # time.sleep(0.1)

    finally:
        m.setdefault()
        if log_data:
            print(f"Writing {len(data_buffer)} rows to file...")
            os.makedirs(log_dir, exist_ok=True)
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(",".join(columns) + "\n")
                for row in data_buffer:
                    f.write(",".join(map(str, row)) + "\n")
        shm.close()
