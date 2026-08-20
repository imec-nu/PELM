import os
import time
import subprocess
import sys
from utils.Connector import Connector_client
from utils.shared import get_cpu_avai_freq, get_gpu_avai_freq, get_proc_list
from dataclasses import dataclass
from typing import List
from multiprocessing import shared_memory
import numpy as np
from collections import deque

IP_ADDR = "192.168.1.13"
SERVER_PORT = 44556
fan_speed_list = [0, 51, 102, 153, 204, 255]
# cpu_freq_list = [115200, 192000, 268800, 345600, 422400, 499200, 576000, 652800, 729600, 806400, 883200, 960000, 1036800, 1113600, 1190400, 1267200, 1344000, 1420800, 1497600, 1574400, 1651200, 1728000, 1804800, 1881600, 1958400, 2035200, 2112000, 2188800, 2201600]
# gpu_freq_list = [306000000, 408000000, 510000000, 612000000, 714000000, 816000000, 918000000, 1020000000, 1122000000, 1224000000, 1300500000]


# echo pwm-fan | sudo tee /sys/bus/platform/drivers/pwm-fan/unbind
# echo pwm-fan | sudo tee /sys/bus/platform/drivers/pwm-fan/bind
# cat /sys/devices/virtual/thermal/thermal_zone8/trip_point_*_temp
# 75000
# 95000
# 104500
# unbind pwm-fan cooling device
# dev=$(ls /sys/bus/platform/drivers/pwm-fan | grep pwm-fan | head -1)
# echo $dev | sudo tee /sys/bus/platform/drivers/pwm-fan/unbind
CORES_PER_CLUSTER = 4
GPU_FREQ_BACKEND_ENV = 'PELM_GPU_FREQ_BACKEND'
GPU_DEVFREQ_ROOT = '/sys/devices/platform/gpu.0/devfreq/17000000.gpu'


@dataclass(frozen=True)
class GPUFreqBackend:
    read_path: str
    write_paths: tuple[str, ...]


GPU_FREQ_BACKENDS = {
    'devfreq': GPUFreqBackend(
        read_path=f'{GPU_DEVFREQ_ROOT}/cur_freq',
        # Preserve the original PELM write order and behavior.
        write_paths=(
            f'{GPU_DEVFREQ_ROOT}/userspace/set_freq',
            f'{GPU_DEVFREQ_ROOT}/max_freq',
            f'{GPU_DEVFREQ_ROOT}/min_freq',
        ),
    ),
    'bpmp': GPUFreqBackend(
        read_path='/sys/kernel/debug/bpmp/debug/clk/gpusysclk/rate',
        write_paths=(
            '/sys/kernel/debug/bpmp/debug/clk/gpusysclk/rate',
            '/sys/kernel/debug/bpmp/debug/clk/gpc0clk/rate',
            '/sys/kernel/debug/bpmp/debug/clk/gpc1clk/rate',
        ),
    ),
}


def _read_sysfs(path):
    with open(path, 'r') as f:
        return f.read().strip()


def _write_sysfs(path, value):
    with open(path, 'w') as f:
        f.write(str(value))

def fan_manual_ctr(enable):
    subprocess.run(["sudo", "systemctl", "stop" if enable==True else "start", "nvfancontrol"])

def setFANspeed(i):
    fname='/sys/devices/platform/pwm-fan/hwmon/hwmon2/pwm1'
    f=open(fname,'w')
    f.write(f'{fan_speed_list[i]}')
    # print(f'[Fan] Set speed {fan_speed_list[i]}')
    f.close()

@dataclass
class action:
    cpu_freq_id: List[int]
    gpu_freq_id: int
    exit_layer: int
    num_speculations: int

class manager:
    def __init__(self):
        self.cpu_freq_list = get_cpu_avai_freq()
        self.gpu_freq_list = get_gpu_avai_freq()
        self.cpu_list = get_proc_list()
        self.gpu_freq_backend = os.environ.get(
            GPU_FREQ_BACKEND_ENV, 'devfreq'
        ).strip().lower()
        if self.gpu_freq_backend not in GPU_FREQ_BACKENDS:
            raise ValueError(
                f'{GPU_FREQ_BACKEND_ENV} must be one of '
                f'{tuple(GPU_FREQ_BACKENDS)}, got {self.gpu_freq_backend!r}'
            )
        self._gpu_freq_backend = GPU_FREQ_BACKENDS[self.gpu_freq_backend]
        backend_paths = (
            self._gpu_freq_backend.read_path,
            *self._gpu_freq_backend.write_paths,
        )
        missing_paths = [path for path in backend_paths if not os.path.exists(path)]
        if missing_paths:
            mount_hint = ''
            if self.gpu_freq_backend == 'bpmp':
                mount_hint = (
                    ' Bind-mount host /sys into the privileged container '
                    '(for example, `-v /sys:/sys:rw`).'
                )
            raise RuntimeError(
                f'{self.gpu_freq_backend} GPU frequency backend requested, '
                f'but control nodes are unavailable: {missing_paths}.'
                f'{mount_hint}'
            )
        self.prev_cpu_stat = self.read_cpu_stat()
        self.last_read_time_cpu = time.time()
        self.prev_thermal_stat = manager.read_temp()
        self.last_read_time_temp = time.time()

        self.buf_cpu_temp = deque(maxlen=50)
        self.buf_gpu_temp = deque(maxlen=50)
        self.buf_tj_temp = deque(maxlen=50)
        self.buf_temp_time = deque(maxlen=50)
        # print(f"Manager initialized")

    def setUserspace(self):
        for i in self.cpu_list:
            with open('/sys/devices/system/cpu/cpu%s/cpufreq/scaling_governor' %(i),'w') as f:
                f.write('userspace')
                print(f'[cpu{i}]Set userspace ', end="")
                f.close()
        _write_sysfs(f'{GPU_DEVFREQ_ROOT}/governor', 'userspace')
        print('[gpu]Set userspace')

    def setdefault(self):
        for i in self.cpu_list:
            with open('/sys/devices/system/cpu/cpu%s/cpufreq/scaling_governor' %(i),'w') as f:
                f.write('schedutil')
                # print(f'[cpu{i}]Set \'schedutil\'',end="")
                f.close()
        _write_sysfs(f'{GPU_DEVFREQ_ROOT}/max_freq', max(self.gpu_freq_list))
        _write_sysfs(f'{GPU_DEVFREQ_ROOT}/min_freq', min(self.gpu_freq_list))
        _write_sysfs(f'{GPU_DEVFREQ_ROOT}/governor', 'nvhost_podgov')
        # print('[gpu]nvhost_podgov')

    def output_governor(self):
        for i in self.cpu_list:
            fname = f'/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_governor'
            with open(fname, 'r') as f:
                governor = f.read().strip()
                # print(f'[cpu{i}]Current governor: {governor}')
        governor = _read_sysfs(f'{GPU_DEVFREQ_ROOT}/governor')
        # print(f'[gpu]Current governor: {governor}')

    def get_cpu_cur_freq(self):
        cpu_cur_freq_list = []
        for id in self.cpu_list[::CORES_PER_CLUSTER]:
            fname = f'/sys/devices/system/cpu/cpu{id}/cpufreq/scaling_cur_freq'
            with open(fname, 'r') as f:
                cur_freq = f.read().strip()
                freq_id = self.cpu_freq_list.index(int(cur_freq))
                cpu_cur_freq_list.append(freq_id)
        return cpu_cur_freq_list

    def get_gpu_cur_freq(self):
        cur_freq = int(_read_sysfs(self._gpu_freq_backend.read_path))
        return self.gpu_freq_list.index(cur_freq)
    
    def get_fan_pwm(self):
        fname = '/sys/devices/platform/pwm-fan/hwmon/hwmon0/pwm1'
        with open(fname, 'r') as f:
            cur_pwm = f.read().strip()
        return cur_pwm
    
    def get_power(self, vol_file, cur_file):
        power_path = "/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon3"
        with open(f"{power_path}/{vol_file}", "r") as f:
            vol = f.read().strip()
        with open(f"{power_path}/{cur_file}", "r") as f:
            cur = f.read().strip()
        power = int(vol) * int(cur) / 1000000
        return power
    
    def read_power(self):
        cpu_power = self.get_power("in2_input", "curr2_input")
        gpu_power = self.get_power("in1_input", "curr1_input")
        sys_power = self.get_power("in3_input", "curr3_input")
        return cpu_power, gpu_power, sys_power

    @staticmethod
    def read_temp():
        fname_cpu = '/sys/devices/virtual/thermal/thermal_zone0/temp'
        fname_gpu = '/sys/devices/virtual/thermal/thermal_zone1/temp'
        # fname_tboard = '/sys/devices/virtual/thermal/thermal_zone9/temp'
        fname_tj = '/sys/devices/virtual/thermal/thermal_zone8/temp'
        with open(fname_cpu, 'r') as f:
            cpu_temp = f.read().strip()
        with open(fname_gpu, 'r') as f:
            try:
                gpu_temp = f.read().strip()
            except:
                gpu_temp = cpu_temp
        # with open(fname_tboard, 'r') as f:
        #     tboard_temp = f.read().strip()
        with open(fname_tj, 'r') as f:
            tj = f.read().strip()
        cpu_temp = int(cpu_temp) / 1000
        gpu_temp = int(gpu_temp) / 1000
        # tboard_temp = int(tboard_temp) / 1000
        tj = int(tj) / 1000
        return cpu_temp, gpu_temp, tj

    def read_cpu_stat(self):
        stats = {}
        with open("/proc/stat", "r") as f:
            for line in f:
                if line.startswith("cpu"):
                    parts = line.strip().split()
                    cpu = parts[0]
                    values = list(map(int, parts[1:]))
                    idle = values[3] + values[4] # idle + iowait
                    total = sum(values[:8])
                    stats[cpu] = {"idle": idle, "total": total}
        return stats

    def get_cpu_util(self, new_stat, time_now):
        delta_time = time_now - self.last_read_time_cpu
        usage = {}
        if delta_time > 0.001:
            for cpu in new_stat:
                idle_diff = (new_stat[cpu]["idle"] - self.prev_cpu_stat[cpu]["idle"])
                total_diff = (new_stat[cpu]["total"] - self.prev_cpu_stat[cpu]["total"])
                if total_diff > 0:
                    usage[cpu] = int(100 * (1 - idle_diff / total_diff))
                else:
                    usage[cpu] = int(0)
            self.prev_cpu_stat = new_stat
            self.last_read_time_cpu = time_now
        else:
            # print(f"Delta time too small ({delta_time}), returning 0 usage")
            for cpu in new_stat:
                usage[cpu] = 0
        values = list(usage.values())
        N = len(values)
        # print(values)
        util = [max(values[i*CORES_PER_CLUSTER:(i+1)*CORES_PER_CLUSTER])/100 for i in range(N//CORES_PER_CLUSTER)]
        return util
    
    def get_temp_delta_deprecated(self, cpu_temp, gpu_temp, tj_temp, time_now):
        delta_time = time_now - self.last_read_time_temp
        if delta_time >= 0.001:
            delta_cpu_temp = (cpu_temp - self.prev_thermal_stat[0]) / delta_time
            delta_gpu_temp = (gpu_temp - self.prev_thermal_stat[1]) / delta_time
            delta_tj_temp = (tj_temp - self.prev_thermal_stat[2]) / delta_time
            self.prev_thermal_stat = (cpu_temp, gpu_temp, tj_temp)
            self.last_read_time_temp = time_now
        else:
            delta_cpu_temp = 0.0
            delta_gpu_temp = 0.0
            delta_tj_temp = 0.0
        return delta_cpu_temp, delta_gpu_temp, delta_tj_temp

    def get_temp_delta(self, cpu_temp, gpu_temp, tj_temp, time_now):
        self.buf_cpu_temp.append(cpu_temp)
        self.buf_gpu_temp.append(gpu_temp)
        self.buf_tj_temp.append(tj_temp)
        self.buf_temp_time.append(time_now)
        if len(self.buf_cpu_temp) >= 2:
            delta_time = self.buf_temp_time[-1] - self.buf_temp_time[0]
            if delta_time >= 0.001:
                delta_cpu_temp = (self.buf_cpu_temp[-1] - self.buf_cpu_temp[0]) / delta_time
                delta_gpu_temp = (self.buf_gpu_temp[-1] - self.buf_gpu_temp[0]) / delta_time
                delta_tj_temp = (self.buf_tj_temp[-1] - self.buf_tj_temp[0]) / delta_time
                self.last_read_time_temp = time_now
            else:
                delta_cpu_temp = 0.0
                delta_gpu_temp = 0.0
                delta_tj_temp = 0.0
        else:
            delta_cpu_temp = 0.0
            delta_gpu_temp = 0.0
            delta_tj_temp = 0.0
        return delta_cpu_temp, delta_gpu_temp, delta_tj_temp
    
    def get_gpu_util(self):
        fname = '/sys/devices/platform/gpu.0/load'
        with open(fname, 'r') as f:
            util = f.read().strip()
        return int(util)/1000

    def gather_readings(self):
        # func_start_time = time.time()
        cpu_cur_freq = self.get_cpu_cur_freq()
        gpu_cur_freq = self.get_gpu_cur_freq()
        cpu_power, gpu_power, sys_power = self.read_power()
        cpu_temp, gpu_temp, tj_temp = manager.read_temp()
        new_cpu_util_stat = self.read_cpu_stat()
        time_now = time.time()
        delta_cpu_temp, delta_gpu_temp, delta_tj_temp = self.get_temp_delta(cpu_temp, gpu_temp, tj_temp, time_now)
        cpu_util = self.get_cpu_util(new_cpu_util_stat, time_now)
        gpu_util = self.get_gpu_util()
        # func_end_time = time.time()
        # print(f"Function execution time: {func_end_time - func_start_time} seconds")
        # print(f'cpu_util: {cpu_util}, gpu_util: {gpu_util}')
        # print(f'cpu_freq: {cpu_cur_freq}, gpu_freq: {gpu_cur_freq}, cpu_power: {cpu_power} W, gpu_power: {gpu_power} W, sys_power: {sys_power} W, cpu_temp: {cpu_temp} °C, gpu_temp: {gpu_temp} °C, tj_temp: {tj_temp} °C, delta_cpu_temp: {delta_cpu_temp} °C/s, delta_gpu_temp: {delta_gpu_temp} °C/s, delta_tj_temp: {delta_tj_temp} °C/s, cpu_util: {[cpu_util[f"cpu{i}"] for i in self.cpu_list]}, gpu_util: {gpu_util}')
        # print(f'cpu_freq: {cpu_cur_freq}, gpu_freq: {gpu_cur_freq}, cpu_power: {cpu_power} W, gpu_power: {gpu_power} W, sys_power: {sys_power} W, cpu_temp: {cpu_temp} °C, gpu_temp: {gpu_temp} °C, tj_temp: {tj_temp} °C, delta_cpu_temp: {delta_cpu_temp} °C/s, delta_gpu_temp: {delta_gpu_temp} °C/s, delta_tj_temp: {delta_tj_temp} °C/s, cpu_util: {cpu_util}, gpu_util: {gpu_util}')
        return time_now, cpu_cur_freq, gpu_cur_freq, cpu_util, gpu_util, cpu_power, gpu_power, sys_power, cpu_temp, gpu_temp, tj_temp, delta_cpu_temp, delta_gpu_temp, delta_tj_temp

    def set_cpu_freq(self, cpu_id, freq_id):
        if freq_id < 0 or freq_id >= len(self.cpu_freq_list):
            raise ValueError(f"Invalid frequency ID for CPU{cpu_id}: {freq_id}")
        fname = f'/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_setspeed'
        with open(fname, 'w') as f:
            f.write(f'{self.cpu_freq_list[freq_id]}')
            # print(f'[cpu{cpu_id}] Set clock {self.cpu_freq_list[freq_id]}')
    
    def set_gpu_freq(self, freq_id):
        if freq_id < 0 or freq_id >= len(self.gpu_freq_list):
            raise ValueError(f"Invalid frequency ID for GPU: {freq_id}")
        target_freq = self.gpu_freq_list[freq_id]
        for path in self._gpu_freq_backend.write_paths:
            _write_sysfs(path, target_freq)
        # print(f'[gpu] Set clock {self.gpu_freq_list[freq_id]}')



if __name__ == "__main__":
    m = manager()
    m.setdefault()
