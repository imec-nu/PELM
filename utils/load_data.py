# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

from datasets import load_dataset
import pandas as pd

# for language modeling problems how long to use the prefix as
PREFIX_LENGTH: int = 100
CACHE_DIR: str = "/cache/"

@dataclass
class EvaluationExample:
    id: int
    input: str
    output: Union[str, List[str]]
    test: Optional[str] = None
    entry_point: Optional[str] = None
    dataset_name: Optional[str] = None


class DatasetFormat:
    CHAT_FORMAT: str = "chat_format"
    CNN_DM_SUMMARIZATION: str = "cnn_dm_summarization"
    CNN_DM_LM: str = "cnn_dm_lm"
    XSUM_SUMMARIZATION: str = "xsum_summarization"
    HUMAN_EVAL: str = "human_eval"
    CUSTOM_JSONL: str = "custom_jsonl"
    TOP_V2: str = "top_v2"
    GSM8K: str = "gsm8k"
    WMT14_EN_DE: str = "wmt14_en_de"
    NQ_OPEN: str = "nq_open"


def check_length_constraints(prompt: str, max_length: Optional[int]=None, min_length: Optional[int]=None, tokenizer=None) -> bool:
    if max_length is None and min_length is None:
        return True
    else:
        if tokenizer is None:
            raise ValueError("If max_length or min_length is specified, a tokenizer must be provided.")
        length = tokenizer(prompt, return_tensors="pt")['input_ids'].shape[-1]
        if max_length is not None and length > max_length:
            return False
        if min_length is not None and length < min_length:
            return False
        return True


def get_valid_dataset_formats():
    # Extract the values of class attributes, excluding internal dunder methods
    return [value for key, value in DatasetFormat.__dict__.items() if not key.startswith('__')]

def apply_template(message:str, template:str) -> str:
    """
    Applies a template to a given message.
    
    Parameters:
        message (str): The message to insert into the template.
        template (str): The template with a placeholder for the message in `{message}`.
        
    Returns:
        str: The formatted message with the template applied.
    """
    if template is None:
        return message
    return template.format(message=message) 


def LowercaseProcessingFunction(input: str) -> str:
    return input.lower()


# TODO: fix or remove TOPv2 benchmarking
def prepare_evaluation_examples_chat_format(data_path: str, template: str = None) -> List[EvaluationExample]:
    SINGLE_TURN_TEMPLATE: str = "\n[{role}]\n{message}\n[/{role}]"
    evaluation_data_points = []

    def stringify_conversation(conversation: List[Dict[str, str]]) -> str:
        return "".join(
            [
                SINGLE_TURN_TEMPLATE.format(role=x["role"], message=x["message"])
                for x in conversation
            ]
        )

    for line in open(data_path):
        json_line = json.loads(line)
        i: int = 0
        while i < len(json_line["data"]):
            if json_line["data"][i]["role"] == "PARSER":
                prompt = apply_template(message=stringify_conversation(json_line["data"][1:i]) + "\n[PARSER]\n", 
                                        template=template) 
                evaluation_data_points.append(
                    EvaluationExample(
                        input=prompt,
                        output=stringify_conversation([json_line["data"][i]]),
                    )
                )
            i += 1
    return evaluation_data_points


def prepare_cnn_dm_lm_format(template: str = None) -> List[EvaluationExample]:
    evaluation_data_points = []
    for data_point in load_dataset("cnn_dailymail", "3.0.0")["test"]:
        words = data_point["article"].split()
        prompt = apply_template(message=" ".join(words[:PREFIX_LENGTH]), template=template)
        evaluation_data_points.append(
            EvaluationExample(
                input=prompt,
                output=" ".join(words[PREFIX_LENGTH:]),
            )
        )
    return evaluation_data_points


def prepare_cnn_dm_summarization_format(n_shot: int = 0, seed: int = 42, template: str = None, max_length: int = None, min_length: int = None, tokenizer = None) -> List[EvaluationExample]:
    prompt_shots = ""
    if n_shot > 0:
        prompt_keys=["article", "highlights"]
        shots = load_dataset("abisee/cnn_dailymail", name="3.0.0", split="train", cache_dir=CACHE_DIR).shuffle(seed=seed).select(range(n_shot))
        for i in range(n_shot):
            prompt = "Article: " + shots[i][prompt_keys[0]] + "\nSummary: " + shots[i][prompt_keys[1]].replace("\n", "") + "\n"
            prompt_shots += prompt
        prompt_shots += "\n"

    evaluation_data_points = []
    for i, data_point in enumerate(load_dataset("abisee/cnn_dailymail", name="3.0.0", split="test", cache_dir=CACHE_DIR)):
        idx = i
        article = data_point["article"]
        highlights = data_point["highlights"]
        prompt = apply_template(message="Summarize the following news article in 2–3 sentences.\n\n"+prompt_shots + f"Article: {article}\nSummary:", template=template) 
        if check_length_constraints(prompt, max_length=max_length, min_length=min_length, tokenizer=tokenizer):
            evaluation_data_points.append(
                EvaluationExample(
                    id=idx,
                    input=prompt,
                    output=f" {highlights}",
                    dataset_name="cnn_dm_summarization"
                )
            )
    return evaluation_data_points

def prepare_xsum_summarization_format(n_shot: int = 0, seed: int = 42, template: str = None) -> List[EvaluationExample]:
    prompt_shots = ""
    if n_shot > 0:
        prompt_keys=["document", "summary"]
        shots = load_dataset("xsum", split="train", cache_dir=CACHE_DIR).shuffle(seed=seed).select(range(n_shot))
        for i in range(n_shot):
            prompt = "Article: " + shots[i][prompt_keys[0]] + "\nSummary: " + shots[i][prompt_keys[1]].replace("\n", "") + "\n"
            prompt_shots += prompt
        prompt_shots += "\n"

    evaluation_data_points = []
    for i, data_point in enumerate(load_dataset('xsum', split='test', cache_dir=CACHE_DIR, trust_remote_code=True)):
        idx = i
        article = data_point["document"]
        highlights = data_point["summary"]
        prompt = apply_template(message=prompt_shots + f"Article: {article}\nSummary:", template=template) 
        evaluation_data_points.append(
            EvaluationExample(
                id=idx,
                input=prompt,
                output=f" {highlights}",
                dataset_name="xsum"
            )
        )
    return evaluation_data_points

def prepare_human_eval(template: str = None, max_length: int = None, min_length: int = None, tokenizer = None) -> List[EvaluationExample]:
    evaluation_data_points = []
    for i, data_point in enumerate(load_dataset('openai_humaneval', split='test', cache_dir=CACHE_DIR)):
        prompt = apply_template(message=data_point["prompt"], template=template) 
        if check_length_constraints(prompt, max_length=max_length, min_length=min_length, tokenizer=tokenizer):
            evaluation_data_points.append(
                EvaluationExample(
                    id=i,
                    input=prompt,
                    output=data_point["canonical_solution"],
                    test=data_point["test"],
                    entry_point=data_point["entry_point"],
                    dataset_name="human_eval"
                )
            )
    return evaluation_data_points

def prepare_gsm8k_format(n_shot: int = 0, seed: int = 42, template: str = None, max_length: int = None, min_length: int = None, tokenizer = None) -> List[EvaluationExample]:
    prompt_shots = ""
    if n_shot > 0:
        prompt_keys=["question", "answer"]
        shots = load_dataset("gsm8k", "main", split="train", cache_dir=CACHE_DIR).shuffle(seed=seed).select(range(n_shot))
        for i in range(n_shot):
            prompt = "Question: " + shots[i][prompt_keys[0]] + "\nAnswer: " + shots[i][prompt_keys[1]].replace("\n", "") + "\n"
            prompt_shots += prompt
        prompt_shots += "\n"

    evaluation_data_points = []
    for i, data_point in enumerate(load_dataset("gsm8k", "main", split="test", cache_dir=CACHE_DIR)):
        question = data_point["question"]
        answer = data_point["answer"]
        prompt = apply_template(message=prompt_shots + f"Question: {question}\nAnswer:", template=template) 
        if check_length_constraints(prompt, max_length=max_length, min_length=min_length, tokenizer=tokenizer):
            evaluation_data_points.append(
                EvaluationExample(
                    id=i,
                    input=prompt,
                    output=f" {answer}",
                    dataset_name="gsm8k"
                )
            )
    return evaluation_data_points

def prepare_wmt14_en_de(template: str = None, max_length: int = None, min_length: int = None, tokenizer = None) -> List[EvaluationExample]:
    evaluation_data_points = []
    for i, data_point in enumerate(load_dataset("wmt14", "de-en", split="test", cache_dir=CACHE_DIR)):
        source = data_point["translation"]["en"]
        target = data_point["translation"]["de"]
        prompt = apply_template(message=f"English phrase: {source}\nGerman phrase:", template=template)
        if check_length_constraints(prompt, max_length=max_length, min_length=min_length, tokenizer=tokenizer):
            evaluation_data_points.append(
                EvaluationExample(
                    id=i,
                    input=prompt,
                    output=target,
                    dataset_name="wmt14_en_de"
                )
            )
    return evaluation_data_points

def prepare_nq_open(template: str = None, max_length: int = None, min_length: int = None, tokenizer = None) -> List[EvaluationExample]:
    evaluation_data_points = []
    for i, data_point in enumerate(load_dataset("nq_open", split="validation", cache_dir=CACHE_DIR)):
        question = data_point["question"]
        answer = data_point["answer"]
        prompt = apply_template(message=f"Question: {question}\nAnswer:", template=template)
        if check_length_constraints(prompt, max_length=max_length, min_length=min_length, tokenizer=tokenizer):
            evaluation_data_points.append(
                EvaluationExample(
                    id=i,
                    input=prompt,
                    output=answer,
                    dataset_name="nq_open"
                )
            )
    return evaluation_data_points

def prepare_top_v2(template: str = None) -> List[EvaluationExample]:
    evaluation_data_points = []
    for data_point in load_dataset('WillHeld/top_v2', split='test', cache_dir=CACHE_DIR):
        # apply template if it exists
        prompt = apply_template(message=data_point["utterance"], template=template)
        evaluation_data_points.append(
            EvaluationExample(
               input= prompt,
                output=data_point["semantic_parse"],
            )
        )
    return evaluation_data_points

def prepare_custom(data_path: str, prompt_field: str = "prompt", response_field: str = "response", template: str = None) -> List[EvaluationExample]:
    evaluation_data_points = []
    for _, data_point in pd.read_json(data_path, lines=True).iterrows():
        prompt = apply_template(message=data_point[prompt_field], template=template)  
        evaluation_data_points.append(
            EvaluationExample(
                input=prompt,
                output=data_point[response_field],
            )
        )
    return evaluation_data_points

def get_data(
    random_shuffle: bool,
    dataset: str,
    data_path: Optional[str] = None,
    n_shot: int = 0,
    seed: int = 42,
    prompt_field: str = "prompt",
    response_field: str = "response",
    template: str = None,
    num_samples: int=None,
    max_length: Optional[int] = None,
    min_length: Optional[int] = None,
    tokenizer = None
) -> List[EvaluationExample]:
    if dataset == DatasetFormat.CNN_DM_SUMMARIZATION:
        evaluation_data_points = prepare_cnn_dm_summarization_format(n_shot=n_shot, seed=seed, template=template, max_length=max_length, min_length=min_length, tokenizer=tokenizer)
    elif dataset == DatasetFormat.XSUM_SUMMARIZATION:
        evaluation_data_points = prepare_xsum_summarization_format(n_shot=n_shot, seed=seed, template=template)
    elif dataset == DatasetFormat.CNN_DM_LM:
        evaluation_data_points = prepare_cnn_dm_lm_format(template)
    elif dataset == DatasetFormat.HUMAN_EVAL:
        evaluation_data_points = prepare_human_eval(template, max_length=max_length, min_length=min_length, tokenizer=tokenizer)
    # elif dataset == DatasetFormat.CUSTOM_JSONL:
    #     evaluation_data_points = prepare_custom(data_path, prompt_field=prompt_field, 
    #                                             response_field=response_field, template=template)
    elif dataset == DatasetFormat.TOP_V2:
        evaluation_data_points = prepare_top_v2(template)
    elif dataset == DatasetFormat.GSM8K:
        evaluation_data_points = prepare_gsm8k_format(n_shot=n_shot, seed=seed, template=template, max_length=max_length, min_length=min_length, tokenizer=tokenizer)
    elif dataset == DatasetFormat.WMT14_EN_DE:
        evaluation_data_points = prepare_wmt14_en_de(template=template, max_length=max_length, min_length=min_length, tokenizer=tokenizer)
    elif dataset == DatasetFormat.NQ_OPEN:
        evaluation_data_points = prepare_nq_open(template=template, max_length=max_length, min_length=min_length, tokenizer=tokenizer)
    else:
        raise NotImplementedError(f"Unknown dataset format {dataset}")

    if random_shuffle:
        random.shuffle(evaluation_data_points)
    print(f'Number of samples in {dataset} dataset: {len(evaluation_data_points)}')
    if num_samples!=-1 and num_samples<len(evaluation_data_points):
        evaluation_data_points = evaluation_data_points[:num_samples]
    print(f'Number of samples used in {dataset} dataset: {len(evaluation_data_points)}')
    return evaluation_data_points

def example_to_dict(example: EvaluationExample) -> Dict[str, Any]:
    return {
        "id": example.id,
        "input": example.input,
        "output": example.output,
        "test": example.test,
        "entry_point": example.entry_point,
        "dataset_name": example.dataset_name,
    }


def make_evaluation_set(
    dataset_set: List[str],
    data_path: Optional[str] = None,
    n_shot_set: Dict[str, int] = {},
    seed: int = 42,
    shuffle_within_dataset: bool = False,
    shuffle_across_dataset: bool = False,
    shuffle_across_dataset_granularity: int = 1,
    samples_per_dataset: int=1,
    tokenizer = None) -> List[EvaluationExample]:
    evaluation_set = []
    # check if evaluation set is saved in data_path

    if data_path is not None:
        data_dir = "/".join(data_path.split("/")[:-1])
        os.makedirs(data_dir, exist_ok=True)
        try:
            print(f"Loading evaluation set from {data_path}")
            with open(data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                evaluation_set = [EvaluationExample(**d) for d in data]
            print(f"Loaded {len(evaluation_set)} examples from {data_path}")
            return evaluation_set
        except Exception as e:
            print(f"Failed to load evaluation set from {data_path}: {e}")
            print("Generating evaluation set from scratch...")
            for dataset in dataset_set:
                print(f"Loading dataset: {dataset}")
                evaluation_set.extend(get_data(
                    random_shuffle=shuffle_within_dataset,
                    num_samples=samples_per_dataset,
                    dataset=dataset, # cnn_dm_summarization, human_eval, gsm8k, wmt14_en_de, nq_open
                    n_shot=n_shot_set[dataset],
                    seed=seed,
                    # min_length=100,
                    max_length=2048 if dataset == "cnn_dm_summarization" else None,
                    tokenizer=tokenizer)
                )
            if shuffle_across_dataset:
                # shuffle according to granularity
                if shuffle_across_dataset_granularity <= 1:
                    random.shuffle(evaluation_set)
                else:
                    grouped = [evaluation_set[i:i + shuffle_across_dataset_granularity] for i in range(0, len(evaluation_set), shuffle_across_dataset_granularity)]
                    random.shuffle(grouped)
                    evaluation_set = [item for group in grouped for item in group]
            if data_path is not None:
                print(f"Saving evaluation set to {data_path}")
                with open(data_path, "w", encoding="utf-8") as f:
                    json.dump([example_to_dict(e) for e in evaluation_set], f, ensure_ascii=False, indent=2)
            print(f"Number of samples in the evaluation set: {len(evaluation_set)}")
    else:
        raise ValueError("data_path must be provided to load or save the evaluation set.")
    return evaluation_set