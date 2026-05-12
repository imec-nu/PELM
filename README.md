# PELM: Power Efficient On-Device LLM Inference with Speculative Decoding and Dynamic Voltage Frequency Scaling

This repository contains the code artifact for the SenSys '26 paper:

> PELM: Power Efficient On-Device LLM Inference with Speculative Decoding and Dynamic Voltage Frequency Scaling

Paper link: https://doi.org/10.1145/3774906.3802783

PELM targets power-efficient Large Language Model (LLM) inference on mobile and edge platforms, where sustained generation is constrained not only by compute capacity but also by power and thermal limits. Conventional DVFS methods adjust processor frequencies, but they leave the LLM workload itself unchanged. PELM expands this optimization space by jointly controlling hardware frequency and decoding-side computation.

The key observation is that not all generated tokens require full-depth inference to preserve generation quality. PELM therefore combines three knobs: CPU/GPU DVFS, speculative decoding, and dynamic verification depth. A lightweight online controller selects these settings according to runtime speed, utilization, power, and temperature feedback. Across the evaluated models, datasets, and hardware platforms, PELM improves on prior power governing methods with up to 23.1% speedup and 52.4% energy reduction while maintaining comparable task performance.

## System Requirements

The artifact was tested with the following software stack:

- JetPack 6.2.1
- Python 3.10.12
- PyTorch 2.8.0
- Transformers 4.53.2
- Datasets 4.0.0
- tqdm
- protobuf 6.31.1
- sentencepiece 0.2.1

The provided `run_experiment.sh` script is the experiment launch script. It starts the PELM evaluation workflow and configures the platform-specific fan, thermal, and DVFS settings used by the experiments.

## Citation

```bibtex
@inproceedings{10.1145/3774906.3802783,
author = {Yang, Weisi and Xia, Stephen},
title = {PELM: Power Efficient On-Device LLM Inference with Speculative Decoding and Dynamic Voltage Frequency Scaling},
year = {2026},
isbn = {9798400723094},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3774906.3802783},
doi = {10.1145/3774906.3802783},
booktitle = {Proceedings of the 2026 ACM/IEEE International Conference on Embedded Artificial Intelligence and Sensing Systems},
pages = {438–451},
numpages = {14},
series = {SenSys '26}
}
```
