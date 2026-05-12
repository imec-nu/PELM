import os

def get_cpu_avai_freq():
        fname = '/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_frequencies'
        with open(fname, 'r') as f:
            content = f.read().strip()
        freq_list = [int(freq) for freq in content.split()]
        return freq_list

def get_gpu_avai_freq():
        fname = '/sys/devices/platform/gpu.0/devfreq/17000000.gpu/available_frequencies'
        with open(fname, 'r') as f:
            content = f.read().strip()
        freq_list = [int(freq) for freq in content.split()]
        return freq_list

def get_proc_list():
    return [i for i in range(os.cpu_count())]