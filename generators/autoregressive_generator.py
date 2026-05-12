# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import time
from typing import List, Optional

import torch

import transformers
from generators.generator_base import (
    GenerationConfig,
    GenerationStrategy,
    GenerationStrategyResult,
    RepetitionStoppingCriteria,
)
from generators.llama_model_utils import (
    decode_next_token,
    forward,
    forward_early,
)


class AutoRegressiveGenerationStrategy(GenerationStrategy):
    def generate_token_ids(
        self,
        model: transformers.LlamaForCausalLM,
        input_ids: List[int],
        eos_token_ids: List[int],
        generation_config: GenerationConfig,
        logits_processors: Optional[transformers.generation.logits_process.LogitsProcessorList] = None,
        stopping_criteria: Optional[transformers.StoppingCriteriaList] = None,
        streamer: Optional[transformers.TextStreamer] = None,
        shared_arr=None,
        lock=None,
    ) -> GenerationStrategyResult:
        """Variant of `generate` with inputs/outputs formatted as token_ids."""
        past_key_values = None

        input_ids: torch.Tensor = torch.tensor([input_ids]).to(model.device)
        output_ids: List[int] = []

        exit_query_cache = None
        for _ in range(generation_config.max_steps):
            
            start_time = time.time()
            if generation_config.exit_layer > 0:
                # print("Using early exit generation")
                model_output = forward_early(
                    model,
                    input_ids,
                    past_key_values,
                    len(model.model.layers) if generation_config.exit_layer == -1 else generation_config.exit_layer,
                    exit_query_cache,
                )
                # print(f"logits shape: {model_output.logits.shape}")
                # get the token decoded directly from the logits of the output
                # next_token = model_output.logits
                # # decode the next token
                # next_token, _ = decode_next_token(logits=next_token, token_idx=-1, sample=generation_config.sample, temperature=generation_config.temperature, top_k=generation_config.top_k, top_p=generation_config.top_p)
                # next_token = next_token.item()
                # print(f"next_token: {next_token}", flush=True)
            else:
                # print("Using normal generation")
                model_output = forward(
                    model,
                    input_ids,
                    past_key_values,
                )
            # shared_arr[1] = 
            # decode_time = time.time() - start_time
            # print(f"speed: {1/decode_time} tokens per second")
            logits = model_output.logits
            if logits_processors:
                logits = logits_processors(input_ids, logits)
            past_key_values = model_output.past_key_values
            next_token, _ = decode_next_token(logits=logits, token_idx=-1, sample=generation_config.sample, temperature=generation_config.temperature, top_k=generation_config.top_k, top_p=generation_config.top_p)
            if streamer:
                streamer.put(next_token)
            next_token = next_token.item()
            
            end_time = time.time()
            shared_arr[1] = 1/max((end_time - start_time), 1e-5)
            if next_token in eos_token_ids:
                break
            if stopping_criteria:
                stop=False
                for criteria in stopping_criteria:
                    if isinstance(criteria, RepetitionStoppingCriteria):
                        if criteria(output_ids, scores=None):
                            stop=True
                            break
                    else:
                        if criteria(input_ids, scores=None):
                            stop=True
                            break
                if stop:
                            break
            output_ids.append(next_token)
            # Don't concatenate `next_token` to original `input_ids` since we're using
            # the KV cache (`past_key_values`) to speed up generation.
            input_ids = torch.tensor([[next_token]]).to(input_ids)

        return GenerationStrategyResult(
            predicted_tokens=output_ids,
            acceptance_rate=None,
        )
