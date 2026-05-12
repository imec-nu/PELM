import gc
import multiprocessing
import subprocess
from utils.Manager import manager
import time


import signal
import os
import sys
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from copy import deepcopy
import time
import pdb
from generators.generator_base import HuggingfaceLlamaGenerator, GenerationStrategy, GenerationConfig
from generators.autoregressive_generator import AutoRegressiveGenerationStrategy
from generators.self_speculation_generator import SelfSpeculativeGenerationStrategy
from generators.control_exit_ss_generator import ControlExitSSGenerationStrategy

from utils.load_data import make_evaluation_set
from tqdm import tqdm
import json
import random
import numpy as np
from datetime import datetime
from multiprocessing import Process, Event, shared_memory, Lock




def handle_sigterm(signum, frame):
    print("[main] received SIGTERM, exiting...")
    sys.exit(0) 

signal.signal(signal.SIGTERM, handle_sigterm)

CACHE_DIR = "/cache/"
STOP_WORDS = {
    "cnn_dm_summarization": ["Article", "Summary"],
    "human_eval": ["class", "def", "#", "print"],
    "gsm8k": ["Question", "Answer", "</s>", "<|im_end|>", "Question:", "\n"],
    "wmt14_en_de": ["English", "Phrase", "\n"],
    "nq_open": ["Question", "Answer", "\n"],
    "xsum_summarization": ["Article", "Summary", "\n"],
}
MAX_LENGTH = {
    "cnn_dm_summarization": 512,
    "human_eval": 512,
    "gsm8k": 512,
    "wmt14_en_de": 128,
    "nq_open": 128,
    "xsum_summarization": 128,
}

DATASET_SET=["human_eval","gsm8k","cnn_dm_summarization","wmt14_en_de","nq_open"]
N_SHOTS = {
    "human_eval": 0,
    "gsm8k": 5,
    "cnn_dm_summarization": 1,
    "wmt14_en_de": 0,
    "nq_open": 0,
}

def seed_everything(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)  
    random.seed(seed)                        
    np.random.seed(seed)                     
    torch.manual_seed(seed)                   
    torch.cuda.manual_seed_all(seed)          
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.benchmark = False    

    return seed

def load_model_and_tokenizer(checkpoint: str):
    model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto", use_safetensors=True, torch_dtype=torch.float16, cache_dir=CACHE_DIR)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, cache_dir=CACHE_DIR)
    model.eval()
    return model, tokenizer

def make_dvfs_process(dvfs, shm_name, shm_size, log_dir, num_model_layers, lock, log_data):
    stop_event = Event()

    if dvfs == "pelm":
        from PELM import pelm_dqn
        p = Process(target=pelm_dqn.run, args=(shm_size, shm_name, log_dir, stop_event, num_model_layers, lock, log_data))
    else:
        raise Exception(f"Unsupported DVFS method: {dvfs}")
    return p, stop_event

def main(args):
    
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    formatted_time = datetime.now().strftime("%Y_%m_%d_%H_%M")
    print(args.log_data)
    if args.log_data:
        log_dir = f'./{args.save_path}/{formatted_time}-{args.dvfs}-{args.checkpoint.replace("/", "-")}-{args.fan_config}-{args.seed}/'
        print(formatted_time)
        os.makedirs(log_dir, exist_ok=True)
        print(f"Logging to directory:")
        print(f"{log_dir}")
    else:
        log_dir = ""
    seed_everything(args.seed)

    # model and tokenizer
    model, tokenizer = load_model_and_tokenizer(args.checkpoint)
    if args.generation_strategy == "control_exit_ss":
        generation_strategy: GenerationStrategy = ControlExitSSGenerationStrategy()
    elif args.generation_strategy == "autoregressive":
        generation_strategy: GenerationStrategy = AutoRegressiveGenerationStrategy()
    elif args.generation_strategy == "self_speculative":
        generation_strategy: GenerationStrategy = SelfSpeculativeGenerationStrategy()
    else:
        raise Exception(
            f"Unsupported generation strategy: {args.generation_strategy}"
        )
    generator = HuggingfaceLlamaGenerator(
        model=model,
        tokenizer=tokenizer,
        generation_strategy=generation_strategy
    )

    arr = np.arange(47, dtype=np.float64)
    shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
    shared_arr = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf) #0: sample_id, 1: speed_list_ptr, 2: E, 3: S, 4: D 5-44: speed_list 45:list_full 46: lpat
    np.copyto(shared_arr, arr)
    shared_arr[:] = 0
    lock = Lock()
    dvfs_proc, stop_dvfs = make_dvfs_process(args.dvfs, shm.name, arr.size, log_dir, len(model.model.layers), lock, args.log_data)

    evaluation_set = []
    # data
    data_path = f'./data/evaluation_set/{args.sample_per_dataset*len(DATASET_SET)}_samples_{"shuffle-in" if args.shuffle_within_dataset else "no-shuffle-in"}_{"shuffle-across-" if args.shuffle_across_dataset else "no-shuffle-across"}{args.shuffle_across_dataset_granularity if args.shuffle_across_dataset else ""}_{args.seed}.json'
    evaluation_set = make_evaluation_set(
        shuffle_within_dataset=args.shuffle_within_dataset,
        shuffle_across_dataset=args.shuffle_across_dataset,
        shuffle_across_dataset_granularity=args.shuffle_across_dataset_granularity,
        samples_per_dataset=args.sample_per_dataset,
        dataset_set=DATASET_SET,
        data_path=data_path,
        n_shot_set=N_SHOTS,
        seed=args.seed,
        tokenizer=tokenizer
    )
    

    # Warmup
    # warmup = 1
    print("Warming up...")
    while True:
        model.generation_config.pad_token_id = tokenizer.eos_token_id
        model.generate(**tokenizer("This is a warmup prompt", return_tensors="pt").to(device), max_new_tokens=128)
        _,_, tj_temp = manager.read_temp()
        if tj_temp > 45:
            print("Finished warming up")
            break




    try:
        # begin DVFS process
        dvfs_proc.start()
        # run sample
        for sp_id, sample in enumerate(tqdm(evaluation_set)):
            shared_arr[0] = sp_id
            shared_arr[1] = 5  # speed list pointer start
            shared_arr[5:45] = 0  # reset speed list
            shared_arr[45] = 0  # reset speed list full flag
            shared_arr[46] = 0  # reset lpat

            prompt = sample.input
            if args.dvfs == "pelm":
                while(shared_arr[4]==0): # wait until verify_depth is set
                    time.sleep(0.01)
            with torch.no_grad():
                response = generator.generate(
                    prompt=prompt,
                    generation_config=GenerationConfig(
                        max_steps=MAX_LENGTH[sample.dataset_name] if sample.dataset_name in MAX_LENGTH else 512,
                        exit_layer=shared_arr[2],
                        # sample=True if generation_strategy_wanted == "self_speculative" else False,
                        sample=args.sample,
                        num_speculations=shared_arr[3],
                        verify_depth=shared_arr[4],
                        stop_words= STOP_WORDS[sample.dataset_name] if sample.dataset_name in STOP_WORDS else None,
                    ),
                    shared_arr=shared_arr,
                    lock=lock
                )
            # save sample
            save_path = os.path.join(log_dir, f"{sample.dataset_name}_{N_SHOTS[sample.dataset_name]}shot_result.jsonl")
            if args.log_data:
                with open(save_path, "a", encoding="utf-8") as f:
                    data = {
                        "id": sample.id,
                        "dataset": sample.dataset_name,
                        "prompt": prompt,
                        "reference": sample.output,
                        "response": response.decoded_prediction,
                        "len_resp": response.num_tokens_generated,
                        "t_resp": response.total_time,
                        "speed": response.tokens_per_second
                    }
                    if getattr(sample, "test", None) is not None and getattr(sample, "entry_point", None) is not None:
                            data["test"] = sample.test
                            data["entry_point"] = sample.entry_point
                    
                    json.dump(data, f, ensure_ascii=False)
                    f.write('\n')
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        stop_dvfs.set()
        dvfs_proc.join()
        shm.close()
        shm.unlink()
        

def cli_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="The prompt template to use.",
    )
    # parser.add_argument(
    #     "--n_shot",
    #     type=int,
    #     default=0,
    #     help="Number of examples for in-context learning.",
    # )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Enable sampling in decoding.",
    )
    parser.add_argument(
        "--sample_per_dataset",
        type=int,
        default=1,
        help="Number of samples to use from the dataset. Default is 1. Use -1 to use the entire dataset.",
    )
    parser.add_argument(
        "--generation_strategy",
        type=str,
        default="autoregressive",
        choices=["autoregressive", "self_speculative", "control_exit_ss"],
        help="The generation strategy to use.",
    )
    parser.add_argument(
        "--exit_layer",
        type=int,
        default=-1,
        help="The layer at which to exit early. If None, no early exit is performed.",
    )
    parser.add_argument(
        "--num_speculations",
        type=int,
        default=2,
        help="Number of speculations to make per generation step (only relevant for self-speculative generation).",
    )
    parser.add_argument(
        "--verify_depth",
        type=int,
        default=32,
        help="Number of speculations to make per generation step (only relevant for self-speculative generation).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--shuffle_within_dataset",
        action="store_true",
    )
    parser.add_argument(
        "--shuffle_across_dataset",
        action="store_true",
    )
    parser.add_argument(
        "--shuffle_across_dataset_granularity",
        type=int,
        default=1
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="facebook/layerskip-llama3-8B"
    )
    parser.add_argument(
        "--dvfs",
        type=str,
        default="pelm",
        choices=["pelm"],
    )
    parser.add_argument(
        "--fan_config",
        type=int,
        help="Fan speed config (0-255)"
    )
    parser.add_argument(
        "--log_data",
        action="store_true",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default=""
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="data"
    )
    args = parser.parse_args()
    return args


import time
if __name__ == "__main__":
    args = cli_parser()
    main(args)