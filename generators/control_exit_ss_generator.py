# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import pdb
from typing import Any, List, Optional, Tuple
import torch

import transformers
from generators.generator_base import (
    GenerationConfig,
    GenerationStrategy,
    GenerationStrategyResult,
    RepetitionStoppingCriteria,
)
from generators.speculative_streamer import SpeculativeTextStreamer
from generators.llama_model_utils import (
    crop_past_key_values,
    decode_next_token,
    forward_control,
    forward_early,
    forward_remainder,
)
import numpy as np
import time

def max_fn(x, eps=1e-6):
    x_max = torch.where(x > 0, x, 0)
    return x_max / (torch.sum(x_max) + eps)

class ControlExitSSGenerationStrategy(GenerationStrategy):
    def generate_token_ids(
        self,
        model: transformers.LlamaForCausalLM,
        input_ids: List[int],
        eos_token_ids: List[int],
        generation_config: GenerationConfig,
        logits_processors: Optional[transformers.generation.logits_process.LogitsProcessorList] = None,
        stopping_criteria: Optional[transformers.StoppingCriteriaList] = None,
        streamer: Optional[transformers.TextStreamer] = None,
        shared_arr: Optional[np.ndarray] = None,
        lock: Optional[Any] = None
    ) -> GenerationStrategyResult:
        
        ctrl_exit_layer = int(shared_arr[2])
        ctrl_num_speculations = int(shared_arr[3])
        ctrl_verify_depth = int(shared_arr[4])
        if ctrl_exit_layer >= ctrl_verify_depth and ctrl_num_speculations > 0:
            raise ValueError(f"exit_layer {ctrl_exit_layer} must be less than verify_depth {ctrl_verify_depth} if speculation is used")
        
        
        past_key_values = None
        hidden_queue_cache = None
        input_ids_list = input_ids
        input_ids: torch.Tensor = torch.tensor([input_ids_list]).to(model.device)
        output_ids: List[int] = []

        calls: int = 0
        total_draft_matches = 0
        total_generations = 0
        # plan = [(3, 6), (5, 3), (1, 2), (29, 3), (8, 3), (11, 3), (4, 14)]
        # i = 0
        # temp_verify_depth = ctrl_verify_depth
        # nxt_verify_depth = ctrl_verify_depth-8
        while len(output_ids) < generation_config.max_steps:
            # ctrl_exit_layer = ctrl_exit_layer_set[i % 4]
            # ctrl_verify_depth = ctrl_verify_depth_set[i % 3]
            # i += 1
            # ctrl_num_speculations, ctrl_exit_layer = plan[i]
            # i+=1
            # if i >= len(plan):
            #     break
            # temp_verify_depth = ctrl_verify_depth
            # ctrl_verify_depth = nxt_verify_depth
            # nxt_verify_depth = temp_verify_depth
            # print(f'now vvd:{ctrl_verify_depth}')
            ctrl_exit_layer = int(shared_arr[2])
            ctrl_num_speculations = int(shared_arr[3])
            ctrl_verify_depth = int(shared_arr[4])
            ctrl_num_speculations = min(ctrl_num_speculations, generation_config.max_steps - len(output_ids) - 1)
            time_start = time.time()
            (
                input_ids,
                single_step_output_ids,
                output_ids,
                past_key_values,
                hidden_queue_cache,
                number_of_matches,
            ) = self.single_step_speculation(
                model=model,
                input_ids_list=input_ids_list,
                input_ids=input_ids,
                output_ids=output_ids,
                num_speculations=ctrl_num_speculations,
                past_key_values=past_key_values,
                hidden_queue_cache=hidden_queue_cache,
                exit_layer=ctrl_exit_layer,
                verify_depth=ctrl_verify_depth,
                eos_token_ids=eos_token_ids,
                calls=calls,
                sample=generation_config.sample,
                temperature=generation_config.temperature,
                top_k=generation_config.top_k,
                top_p=generation_config.top_p,
                logits_processors=logits_processors,
                stopping_criteria=stopping_criteria,
                streamer=streamer,
            )
            calls += 1
            total_draft_matches += number_of_matches
            total_generations += 1 if ctrl_num_speculations == 0 else ctrl_num_speculations
            eos_found = False
            time_end = time.time()
            # update speed in shared memory
            speed = len(single_step_output_ids)/(time_end - time_start) #calculate speed
            # print(f"num_speculations: {ctrl_num_speculations}, ctrl_exit_layer: {ctrl_exit_layer}, ctrl_verify_depth: {ctrl_verify_depth}, len of single step output ids: {len(single_step_output_ids)}")
            with lock:
                shared_arr[46] = (ctrl_num_speculations*ctrl_exit_layer+ctrl_verify_depth)/(len(single_step_output_ids) if len(single_step_output_ids)>0 else 1) # lpat
                ptr = int(shared_arr[1])
                shared_arr[ptr] = speed
                ptr += 1
                shared_arr[1] = ptr
                if ptr > 44:
                    shared_arr[1] = 5
                    shared_arr[45] = 1


            # print(f"tokens per second: {speed}, ctrl_exit_layer: {ctrl_exit_layer}, ctrl_num_speculations: {ctrl_num_speculations}, ctrl_verify_depth: {ctrl_verify_depth}")
            for eos_token_id in eos_token_ids:
                if eos_token_id in output_ids:
                    # break out of loop when we get an EOS token
                    # remove the EOS token id
                    output_ids = output_ids[: output_ids.index(eos_token_id)]
                    eos_found = True
                    break
            if eos_found:
                break
            if stopping_criteria:
                stop=False
                for criteria in stopping_criteria:
                    if isinstance(criteria, RepetitionStoppingCriteria):
                        if criteria(output_ids, scores=None):
                            stop=True
                            break
                    else:
                        for single_token_id in single_step_output_ids:
                            # print(f"single token id: {single_token_id}")
                            # print(stopping_criteria(torch.tensor([[single_token_id]]), scores=None))
                            if torch.all(stopping_criteria(torch.tensor([[single_token_id]]), scores=None)):
                                stop=True
                                break
                if stop:
                            break
                # if torch.any(stopping_criteria(torch.tensor([single_step_output_ids]), scores=None)):
                #     break
        return GenerationStrategyResult(
            predicted_tokens=output_ids,
            acceptance_rate=total_draft_matches / total_generations,
        )

    # TODO: remove calls, input_ids_list, rely on generation config
    def single_step_speculation(
        self,
        model: transformers.LlamaForCausalLM,
        input_ids: torch.Tensor,
        input_ids_list: List[int],
        output_ids: List[int],
        num_speculations: int,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
        hidden_queue_cache: Optional[List[torch.Tensor]],
        eos_token_ids: List[int],
        calls: int,
        exit_layer: int,
        verify_depth: int,
        sample: Optional[bool] = False,
        temperature: Optional[float] = 0.7,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.95,
        logits_processors: Optional[transformers.generation.logits_process.LogitsProcessorList] = None,
        stopping_criteria: Optional[transformers.StoppingCriteriaList] = None,
        streamer: Optional[transformers.TextStreamer] = None
    ):

        draft_input_ids = input_ids.clone()
        draft_output_ids: List[int] = []
        # if sample:
        draft_probabilities: List[torch.Tensor] = []
        hidden_queue_cache = [None for _ in range(len(model.model.layers))] if hidden_queue_cache is None else hidden_queue_cache
        # pdb.set_trace()
        for _ in range(1 if num_speculations==0 else num_speculations):
            # time_start = time.time()
            draft_result = forward_control(
                model,
                draft_input_ids,
                past_key_values,
                hidden_queue_cache,
                verify_depth if num_speculations == 0 else exit_layer
            )
            # time_end = time.time()
            # print(f"draft forward layers {verify_depth if num_speculations == 0 else exit_layer} took {time_end - time_start:.4f} seconds")
            past_key_values = draft_result.past_key_values
            hidden_queue_cache = draft_result.hidden_queue_cache
            draft_logits = draft_result.logits
            if logits_processors:
                draft_logits = logits_processors(draft_input_ids, draft_logits)
            draft_next_token, draft_next_prob = decode_next_token(logits=draft_logits, token_idx=-1, sample=sample, temperature=temperature, top_k=top_k, top_p=top_p)
            draft_next_token = draft_next_token.item()
            draft_output_ids.append(draft_next_token)
            # if sample:
            draft_probabilities.append(draft_next_prob)
            draft_input_ids = torch.tensor([[draft_next_token]]).to(draft_input_ids)
            if draft_next_token in eos_token_ids:
                # break out of loop when we get an EOS token
                break

            # input_ids (1 x T_p) and draft_output_ids (1 x T_d) are concatenated together to make
            # 1 x (T_d  + T_p)
        draft_output_ids = torch.tensor(draft_output_ids).unsqueeze(0).to(input_ids)
        prefill_token_ids = torch.cat(
            [input_ids, draft_output_ids],
            dim=-1,
        )

        # pdb.set_trace()
        # logits: 1 x (T_d  + T_p) x V
        # print(draft_output_ids.shape)
        # print(num_speculations)
        # print(input_ids.shape)
        if num_speculations != 0:
            # time_start = time.time()
            verify_results = forward_control(
                model,
                prefill_token_ids[:, -1].unsqueeze(0),
                past_key_values,
                hidden_queue_cache,
                verify_depth,
            )
            # time_end = time.time()
            # print(f"verify forward layers {verify_depth} took {time_end - time_start:.4f} seconds")
            logits = verify_results.logits
            if logits_processors:
                logits = logits_processors(prefill_token_ids, logits)
            past_key_values = verify_results.past_key_values
            # only select the logits relevant to what the draft has outputted.
            # verification_logits: 1 x T_d x V
            # print(logits.shape, num_speculations)
            verification_logits = logits[:, -(num_speculations+1):, :]

            # verified_tokens: 1 x (T_d)
            # There is a predicted token for every token in the draft output ids list, however note that the
            # first tokens (or first N tokens) are coming from the prompt
            verified_tokens, verified_probabilities = decode_next_token(logits=verification_logits, sample=sample, temperature=temperature, top_k=top_k, top_p=top_p)
            # print(verified_probabilities.shape, len(draft_probabilities), draft_probabilities[0].shape)
            # skip verification of the last token as it is a new token predicted from the main model
            verified_tokens = verified_tokens.to(prefill_token_ids)
            # number of matches is the index of the number of tokens we are accepting from the draft
            if not sample:
                number_of_matches = 0
                # print(f"draft ids shape: {draft_output_ids.shape}")
                if draft_output_ids.numel() != 0:
                    stop_ac = False
                    for i in range(draft_output_ids.numel()):
                        sorted_probs, sorted_indices = torch.sort(verified_probabilities[0][i], descending=True)
                        
                        token_id = draft_output_ids[0, i].item()  # pick one draft token
                        rank = (sorted_indices == token_id).nonzero(as_tuple=True)[0].item()
                        
                        # print(f"rank: {rank}, prob: {sorted_probs[rank].item()}, verified prob: {verified_probabilities[0, i, token_id].item()}")
                        # change acceptance criteria here
                        if rank==0 and not stop_ac: # or rank<=1 or <=(1 if torch.rand((1,))<0.5 else 0)
                            # print(f"accepting token at rank {rank}")
                            number_of_matches += 1
                        else:
                            stop_ac = True
                # number_of_matches = ((~(verified)).cumsum(dim=-1) < 1).sum().item()
            else:
                number_of_matches = 0
                rand = torch.rand_like(draft_output_ids, dtype=torch.float)
                for i in range(draft_output_ids.numel()):
                    if rand[0, i] < min(1, verified_probabilities[i, draft_output_ids[0, i]].item() / draft_probabilities[i][0, draft_output_ids[0, i]].item()):
                        number_of_matches += 1
                    else:
                        verified_tokens[0][number_of_matches] = torch.multinomial(max_fn((verified_probabilities[i, :] - draft_probabilities[i])), num_samples=1).item()
                        break
            # accept the `number_of_matches` tokens from the draft with one more from the main model
            # since we re-use the same cachem the input id should only be the last accepted token TODO check this
            input_ids = verified_tokens[:, number_of_matches : number_of_matches + 1]
            # single_output_ids is accepted draft_input_ids plus verified_stokens
            single_step_output_ids = draft_output_ids[0, : number_of_matches].tolist()
            single_step_output_ids.append(verified_tokens[0][number_of_matches].item())
            output_ids.extend(single_step_output_ids)
            # output_ids.extend(draft_output_ids[0, : number_of_matches].tolist())
            # output_ids.extend(verified_tokens[0][number_of_matches : number_of_matches + 1].tolist())

            
            # we want the entire output sequence + input sequence
            past_key_values = crop_past_key_values(
                past_key_values, len(input_ids_list) + len(output_ids) - 1
            )
            # we also need to crop the hidden_queue_cache
            if verify_depth < len(model.model.layers):
                if hidden_queue_cache[verify_depth] is not None:
                    hidden_queue_cache[verify_depth] = hidden_queue_cache[verify_depth][:, :hidden_queue_cache[verify_depth].shape[1]-(num_speculations-number_of_matches), :]
        else:
            number_of_matches = 0
            input_ids = draft_output_ids[:, -1].unsqueeze(0)
            output_ids.append(draft_output_ids[0, -1].item())
            single_step_output_ids = [draft_output_ids[0, -1].item()]
        # print(f"number_of_matches: {number_of_matches}, number of draft_output_ids: {draft_output_ids.numel()}")
        return (
            input_ids,
            single_step_output_ids,
            output_ids,
            past_key_values,
            hidden_queue_cache,
            number_of_matches
        )
