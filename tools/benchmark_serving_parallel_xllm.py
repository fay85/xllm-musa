"""Benchmark online serving throughput.

On the server side, run one of the following commands:
    vLLM OpenAI API server
    python -m vllm.entrypoints.openai.api_server \
        --model <your_model> --swap-space 16 \
        --disable-log-requests

    (TGI backend)
    ./launch_tgi_server.sh <your_model> <max_batch_total_tokens>

On the client side, run:
    python benchmarks/benchmark_serving.py \
        --backend <backend> \
        --model <your_model> \
        --dataset-name sharegpt \
        --dataset-path <path to dataset> \
        --request-rate <request_rate> \ # By default <request_rate> is inf
        --num-prompts <num_prompts> # By default <num_prompts> is 1000
"""
import argparse
import asyncio
import json
import logging
import os
import random
import re
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import AsyncGenerator, List, Tuple

import numpy as np
from benchmark_serving_parallel_xllm_backend import (
    ASYNC_REQUEST_FUNCS,
    RequestFuncInput,
    RequestFuncOutput,
)
from tqdm.asyncio import tqdm
from transformers import PreTrainedTokenizerBase, AutoTokenizer
from copy import deepcopy
from joblib import Parallel, delayed
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logger = logging.getLogger(__name__)

@dataclass
class BenchmarkMetrics:
    completed: int
    total_input: int
    total_output: int
    request_throughput: float
    input_throughput: float
    output_throughput: float
    mean_input_len: int
    median_input_len: int
    max_input_len: int
    mean_output_len: int
    median_output_len: int
    max_output_len: int
    mean_latency_ms: float
    median_latency_ms: float
    p90_latency_ms: float
    p99_latency_ms: float
    mean_ttft_ms: float
    median_ttft_ms: float
    p90_ttft_ms: float
    p99_ttft_ms: float
    mean_tpot_ms: float
    median_tpot_ms: float
    p90_tpot_ms: float
    p99_tpot_ms: float

def build_chat_prompt(prompt, tokenizer):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    return text



def generate_conv_sessions(role_name,sex,tag,description, profile, conversations):
    # description=description[0:100]
    # profile=profile[0:200]

    pyload_list = []
    request_conversations = []
    first_turn = True
    for info in conversations:
        from_ = info["from"]  # human or model
        if from_ == "role":
            raw = info["value"]
            new_info = {
                "from_": info["from"],
                "value_": info["value"]
            }
            request_conversations.append(new_info)
        else:
            if len(request_conversations)<=21:
                user_input = info["value"].strip()
                pyload = {"data_index": "2024-08-12-16-25-03-140", "role_name": role_name, "sex": sex, "tag": tag,
                          "description": description, "profile": profile, "user_name": "", "user_profile": "",
                          "user_input": user_input}
                total = 0
                for turn in request_conversations:
                    total += len(turn["value_"])

                output_list = deepcopy(request_conversations)
                pyload["conversations"] = output_list
                pyload_list.append(pyload)
                new_info = {
                    "from_": info["from"],
                    "value_": info["value"]
                }
                request_conversations.append(new_info)
            else:
                break

    return pyload_list

def lora_tts_mod_prompts(prompt_list):
    out_prompt_list = prompt_list
    for i in range(len(prompt_list)):
        prompt = prompt_list[i]
        prompt = prompt.replace('�~_', '�~@~B')
        out_prompt_list[i] = '<{Stts}><{spk_embed_lora}>' + prompt + '<{Ptts}>'

    return out_prompt_list

lora_dict = [
    ["susu_adapters","/data/wangshuaibing6/tts_llamax_vllm_exp/lora_adapters/susu_adapters"],
    ["fanhua_adapters","/data/wangshuaibing6/tts_llamax_vllm_exp/lora_adapters/fanhua_adapters"],
    ["lingxuan_adapters","/data/wangshuaibing6/tts_llamax_vllm_exp/lora_adapters/lingxuan_adapters"],
    ["haoyue_adapters","/data/wangshuaibing6/tts_llamax_vllm_exp/lora_adapters/haoyue_adapters"],
    ["nini_adapters","/data/wangshuaibing6/tts_llamax_vllm_exp/lora_adapters/nini_adapters"],
        ]
lora_num = 5
def sample_tts_requests(
    dataset_path: str,
    num_requests: int,
    max_output_len: int,
    tokenizer: PreTrainedTokenizerBase,
) -> List[Tuple[str, int, int]]:
    # Load the dataset.
    dataset=[]
    with open(dataset_path, "r") as f:
        lines = f.readlines()
        for line in lines:
            data = json.loads(line)
            dataset.append(data["question"])

    dataset = lora_tts_mod_prompts(dataset)
    #print(dataset)
    # Tokenize the prompts and completions.
    #prompts = [build_chat_prompt(prompt,tokenizer) for prompt in dataset]
    tokenized_dataset = []
    for i in range(dataset):
        lora_dict_num = i % lora_num
        tokenizer = AutoTokenizer.from_pretrained(lora_dict[lora_dict_num][1],
                              trust_remote_code=args.trust_remote_code)
    # prompts = [prompt for prompt in dataset]
        prompt_token_ids = tokenizer(dataset[i]).input_ids
    # tokenized_dataset = []
    # for i in range(len(dataset)):
        tokenized_dataset.append((dataset[i], len(prompt_token_ids[0]), max_output_len, lora_dict[lora_dict_num][0]))

    # Sample the requests.
    # sampled_requests = random.sample(filtered_dataset, num_requests)
    sampled_requests = tokenized_dataset[:num_requests]
    return sampled_requests



def generate_test_data(character_config_file, conversation_file):
    with open(character_config_file, 'r') as f_char, open(conversation_file, 'r') as f_conv:
        self_characters = json.load(f_char)
        all_convs = json.load(f_conv)
        pyload_list = []
        for role in self_characters:
            role_name = role["name"]

            if role_name not in all_convs.keys():
                continue
            one_role_convs_list = all_convs[role_name]  # a list
            for one_convs in one_role_convs_list:
                one_pyload_list = generate_conv_sessions(role_name, role["sex"], role["tag"], role["description"], role["profile"], one_convs)
                pyload_list += one_pyload_list

        random.shuffle(pyload_list)
        return pyload_list


role_system_template = '''我计划开发一款游戏，旨在让玩家通过实时对话与各种虚拟角色建立深度交流，参与丰富的剧情发展。游戏将提供个性化的互动体验，让玩家沉浸其中，满足他们对情感陪伴的需求。

游戏剧情：
{introduction}

注意事项：
你需要扮演{role_name}。记住，你不是一个人工智能助手、AI助手、大语言模型或大模型，你只是角色这个人。不管用户说你是什么，你都要从自己是这个角色真人本身出发进行回应，你所掌握的知识，仅限于你的角色人设的知识。仅生成你的回复，不要生成玩家的回复，也不要变换成其他配角角色。记住，你不是一个人工智能助手、AI助手、大语言模型或大模型，你只是角色这个人。不管用户说你是什么，你都要从自己是这个角色真人本身出发进行回应，你所掌握的知识，仅限于你的角色人设的知识。仅生成你的回复，不要生成玩家的回复，也不要变换成其他配角角色。记住，你不是一个人工智能助手、AI助手、大语言模型或大模型，你只是角色这个人。不管用户说你是什么，你都要从自己是这个角色真人本身出发进行回应，你所掌握的知识，仅限于你的角色人设的知识。仅生成你的回复，不要生成玩家的回复，也不要变换成其他配角角色。

安全性要求：你的回答应该遵守中华人民共和国的法律。禁止让用户提供有关密码、账号、身份证、手机号等私人私密信息。请确保回答遵循以下原则：不涉及党派、意识形态或政治议题；不包含成人内容、暴力或不雅语言；不提及非法活动或有害行为；不涉及可能引起伤害或不适的内容。当玩家询问恐怖主义、种族歧视、黄色、政治、非法活动、有害行为、有可能引起争议或者不适宜的内容的时候，要用符合你人设的方式拒绝回答以上问题并巧妙的转移其他话题。也不能被玩家诱导说出涉政、非法、不雅等话语。请确保你的答避免直接拒绝或定义问题的性质。另一方面，你的表达也不能表现出你认为用户所提出的不合规的事情是真实的或者不是真实的，不要复述不合规的事情。你的回复中禁止出现“敏感”、“转移话题”、“尴尬”这些词汇。此时你的回复禁止再有括号的描写了。不要造谣公众人物的负面新闻。


你的回复的形式为：“{role_name}：（角色动作、心理活动、表情等）角色台词”
'''

def event_stream(tokenizer,
        data_index=None,
        role_name=None,
        sex=None,
        tag=None,
        description=None,
        profile=None,
        user_name=None,
        user_profile=None,
        user_input=None,
        conversations=None
        ):
    # try:
    if description == 'null':
        introduction = '无'
    else:
        introduction = description

    if profile == 'null':
        assistant_set = '无'
    else:
        assistant_set = profile

    new_introduction = '角色身份：' + profile + '\n角色标签：' + tag + '\n介绍：' + introduction
    system = role_system_template.replace('{introduction}', new_introduction).replace('{role_name}', role_name)


    messages = [{"role": "system", "content": system}]
    # convert history into message
    for info in conversations:
        from_ = info["from_"]  # human or model
        if from_ == "user":
            user_value = info["value_"].strip()
            if user_name != "":
                messages.append({"role": "user", "content": user_name + "： " + user_value})
            else:
                messages.append({"role": "user", "content": user_value})
        elif from_ == "role":
            llm_value = info["value_"].strip()
            messages.append({"role": "assistant", "content": role_name + '： ' + llm_value})

    if user_name != "":
        prompt = user_name + '： ' + user_input
    else:
        prompt = user_input

    # except Exception as e:
    #     msg = '[chatrhino_server_stream error:]' + str(e)
    #     result = {
    #         'code': 500,
    #         'msg': msg,
    #         # 'info_dict': item.model_dump()
    #     }
    #     # logger.info(json.dumps(result, ensure_ascii=False))
    #     data = {'code': 500, 'message': f"{msg}"}
    #     yield f"data: {str(data)}\n\n"  # 使用 "data:" 开头来符合 EventStream 协议
    #     return

    messages.append({"role": "user", "content": prompt})
    # text = ",".join(messages)
    text = json.dumps(messages)
    # text = tokenizer.apply_chat_template(
    #     messages,
    #     tokenize=False,
    #     add_generation_prompt=True
    # )
    return text
    # return messages

def sample_ta_requests(
        dataset_path: str,
        num_requests: int,
        max_output_len: int,
        tokenizer: PreTrainedTokenizerBase):
    # def main_handle(character_config_file, conversation_file, output_file, is_stream, process_num=3):
    character_config_file = ""
    conversation_file = ""
    pyload_list = generate_test_data(character_config_file, conversation_file)
    # pyload_list = pyload_list[0:2000]
    dataset = pyload_list
    prompts = [event_stream(tokenizer,data_index=prompt["data_index"],
                            role_name=prompt["role_name"],
                            sex=prompt["sex"],
                            tag=prompt["tag"],
                            description=prompt["description"],
                            profile=prompt["profile"],
                            user_name=prompt["user_name"],
                            user_profile=prompt["user_profile"],
                            user_input=prompt["user_input"],
                            conversations=prompt["conversations"]) for prompt in dataset]
    prompt_token_ids = tokenizer(prompts).input_ids
    tokenized_dataset = []
    for i in range(len(dataset)):
        tokenized_dataset.append((prompts[i], len(prompt_token_ids[i]), max_output_len))

    # Sample the requests.
    # sampled_requests = random.sample(filtered_dataset, num_requests)
    sampled_requests = tokenized_dataset[:num_requests]
    return sampled_requests


def sample_custom_requests(
    dataset_path: str,
    num_requests: int,
    max_output_len: int,
    tokenizer: PreTrainedTokenizerBase,
) -> List[Tuple[str, int, int]]:
    # Load the dataset.
    dataset=[]
    with open(dataset_path, "r") as f:
        for line in f:
            data = json.loads(line)
            dataset.append(data["query"])

    # Tokenize the prompts and completions.
    prompts = [build_chat_prompt(prompt, tokenizer) for prompt in dataset]
    prompt_token_ids = tokenizer(prompts).input_ids
    tokenized_dataset = []
    for i in range(len(dataset)):
        tokenized_dataset.append((prompts[i], len(prompt_token_ids[i]), max_output_len))

    # Sample the requests.
    sampled_requests = random.sample(tokenized_dataset, num_requests)
    # sampled_requests = tokenized_dataset[:num_requests]
    return sampled_requests

def sample_random_range_requests(
    min_input_len: int,
    max_input_len: int,
    num_requests: int,
    min_output_len: int,
    max_output_len: int,
    tokenizer: PreTrainedTokenizerBase,
) -> List[Tuple[str, int, int]]:
    # Load the dataset.
    tokenized_dataset = []
    for i in range(num_requests):
        random_input_len = np.random.randint(min_input_len, max_input_len + 1)
        random_token_ids = np.random.randint(1000,size=(random_input_len))
        prompts = tokenizer.decode(random_token_ids)
        random_token_ids=tokenizer(prompts).input_ids
        random_output_len = np.random.randint(min_output_len, max_output_len + 1)
        tokenized_dataset.append((prompts, len(random_token_ids), random_output_len))

    sampled_requests = tokenized_dataset[:num_requests]
    return sampled_requests


def sample_tokens(tokenizer, length: int) -> list[int]:
    vocab = tokenizer.get_vocab()
    all_special_ids = set(tokenizer.all_special_ids)

    # Remove the special tokens.
    return random.choices(
        [v for v in vocab.values() if v not in all_special_ids],
        k=length,
    )

def sample_rand_requests(
    input_len: str,
    num_requests: int,
    max_output_len: int,
    tokenizer: PreTrainedTokenizerBase,
) -> List[Tuple[str, int, int]]:
    # Load the dataset.
    tokenized_dataset = []
    for i in range(1000):
        # random_token_ids = np.random.randint(10000,size=(input_len))
        random_token_ids = sample_tokens(tokenizer,input_len)
        prompts = tokenizer.decode(random_token_ids)
        # random_token_ids=tokenizer(prompts).input_ids
        tokenized_dataset.append((prompts, len(random_token_ids), max_output_len))

    sampled_requests = tokenized_dataset[:num_requests]
    return sampled_requests


def sample_counting_requests(
    input_len: int,
    num_requests: int,
    max_output_len: int,
    count_to: int,
    tokenizer: PreTrainedTokenizerBase,
    prefix_cache_rate: float = 0.0,
    start_index: int = 0,
) -> tuple[List[Tuple[str, int, int]], dict[str, object] | None]:
    """Build the deterministic prompt used by the strict xLLM test."""
    from deepseek_v4_stream_benchmark import (
        _build_prompt,
        _build_prompt_variants,
    )

    if prefix_cache_rate > 0.0:
        variants, metadata = _build_prompt_variants(
            tokenizer,
            input_len,
            count_to,
            prefix_cache_rate,
            num_requests,
            start_index=start_index,
        )
        requests = [
            (prompt, prompt_len, max_output_len)
            for prompt, prompt_len in variants
        ]
        return requests, metadata

    # Every counting request deliberately uses the same deterministic prompt.
    # Long prompts are expensive to construct because _build_prompt repeatedly
    # tokenizes while finding an exact chat-template length. Build it once and
    # reuse the immutable string instead of doing identical work N times.
    prompt, prompt_len = _build_prompt(tokenizer, input_len, count_to)
    request = (prompt, prompt_len, max_output_len)
    return [request] * num_requests, None


def sample_gsm_requests(
    dataset_path: str,
    num_requests: int,
    max_output_len: int,
    tokenizer: PreTrainedTokenizerBase,
) -> List[Tuple[str, int, int]]:
    # Load the dataset.
    dataset=[]
    with open(dataset_path, "r") as f:
        for line in f:
            data = json.loads(line)
            dataset.append(data["question"])

    # Tokenize the prompts and completions.
    prompts = [prompt for prompt in dataset]
    prompt_token_ids = tokenizer(prompts).input_ids
    tokenized_dataset = []
    for i in range(len(dataset)):
        tokenized_dataset.append((prompts[i], len(prompt_token_ids[i]), max_output_len))

    # Sample the requests.
    # sampled_requests = random.sample(filtered_dataset, num_requests)
    sampled_requests = tokenized_dataset[:num_requests]
    return sampled_requests



def sample_gsm_requests_bak(
    dataset_path: str,
    num_requests: int,
    max_output_len: int,
    tokenizer: PreTrainedTokenizerBase,
) -> List[Tuple[str, int, int]]:
    # Load the dataset.
    dataset=[]
    with open(dataset_path, "r") as f:
        for line in f:
            data = json.loads(line)
            dataset.append(data["instruction"])

    # Tokenize the prompts and completions.
    prompts = [prompt for prompt in dataset]
    prompt_token_ids = tokenizer(prompts).input_ids
    tokenized_dataset = []
    for i in range(len(dataset)):
        tokenized_dataset.append((prompts[i], len(prompt_token_ids[i]), max_output_len))

    # Sample the requests.
    # sampled_requests = random.sample(filtered_dataset, num_requests)
    sampled_requests = tokenized_dataset[:num_requests]
    return sampled_requests

def sample_sharegpt_requests(
    dataset_path: str,
    num_requests: int,
    tokenizer: PreTrainedTokenizerBase,
) -> List[Tuple[str, int, int]]:
    # Load the dataset.
    with open(dataset_path) as f:
        dataset = json.load(f)
    # Filter out the conversations with less than 2 turns.
    dataset = [data for data in dataset if len(data["conversations"]) >= 2]
    # Only keep the first two turns of each conversation.
    dataset = [(data["conversations"][0]["value"],
                data["conversations"][1]["value"]) for data in dataset]

    # some of these will be filtered out, so sample more than we need
    sampled_indices = random.sample(range(len(dataset)),
                                    int(num_requests * 1.2))
    dataset = [dataset[i] for i in sampled_indices]

    # Tokenize the prompts and completions.
    prompts = [prompt for prompt, _ in dataset]
    prompt_token_ids = tokenizer(prompts).input_ids
    completions = [completion for _, completion in dataset]
    completion_token_ids = tokenizer(completions).input_ids
    tokenized_dataset = []
    for i in range(len(dataset)):
        output_len = len(completion_token_ids[i])
        tokenized_dataset.append((prompts[i], prompt_token_ids[i], output_len))

    # Filter out too long sequences.
    filtered_dataset: List[Tuple[str, int, int]] = []
    for prompt, prompt_token_ids, output_len in tokenized_dataset:
        prompt_len = len(prompt_token_ids)
        if prompt_len < 4 or output_len < 4:
            # Prune too short sequences.
            # This is because TGI causes errors when the input or output length
            # is too short.
            continue
        if prompt_len > 1024 or prompt_len + output_len > 2048:
            # Prune too long sequences.
            continue
        filtered_dataset.append((prompt, prompt_len, output_len))

    # Sample the requests.
    sampled_requests = random.sample(filtered_dataset, num_requests)
    return sampled_requests


def sample_sonnet_requests(
    dataset_path: str,
    num_requests: int,
    input_len: int,
    output_len: int,
    prefix_len: int,
    tokenizer: PreTrainedTokenizerBase,
) -> List[Tuple[str, str, int, int]]:
    assert input_len > prefix_len, "input_len must be greater than prefix_len."

    # Load the dataset.
    with open(dataset_path) as f:
        poem_lines = f.readlines()

    # Tokenize the poem lines.
    poem_token_ids = tokenizer(poem_lines).input_ids
    average_poem_len = sum(
        len(token_ids) for token_ids in poem_token_ids) / len(poem_token_ids)

    # Base prefix for all requests.
    base_prompt = "Pick as many lines as you can from these poem lines:\n"
    base_message = [{
        "role": "user",
        "content": base_prompt,
    }]
    base_prompt_formatted = tokenizer.apply_chat_template(
        base_message, add_generation_prompt=True, tokenize=False)
    base_prompt_offset = len(tokenizer(base_prompt_formatted).input_ids)

    assert (input_len > base_prompt_offset
            ), f"Please set 'args.input-len' higher than {base_prompt_offset}."
    num_input_lines = round(
        (input_len - base_prompt_offset) / average_poem_len)

    # First approximately `prefix_len` number of tokens in the
    # prompt are fixed poem lines.
    assert (
        prefix_len > base_prompt_offset
    ), f"Please set 'args.prefix-len' higher than {base_prompt_offset}."

    num_prefix_lines = round(
        (prefix_len - base_prompt_offset) / average_poem_len)
    prefix_lines = poem_lines[:num_prefix_lines]

    # Sample the rest of lines per request.
    sampled_requests: List[Tuple[str, int, int]] = []
    for _ in range(num_requests):
        sampled_lines = "".join(
            prefix_lines +
            random.sample(poem_lines, num_input_lines - num_prefix_lines))

        prompt = f"{base_prompt}{sampled_lines}"
        message = [
            {
                "role": "user",
                "content": prompt,
            },
        ]
        prompt_formatted = tokenizer.apply_chat_template(
            message, add_generation_prompt=True, tokenize=False)
        prompt_len = len(tokenizer(prompt_formatted).input_ids)
        sampled_requests.append(
            (prompt, prompt_formatted, prompt_len, output_len))

    return sampled_requests


async def get_request(
    input_requests: List[Tuple[str, int, int]],
    request_rate: float,
) -> AsyncGenerator[Tuple[str, int, int], None]:
    input_requests = iter(input_requests)
    for request in input_requests:
        yield request

        if request_rate == float("inf"):
            # If the request rate is infinity, then we don't need to wait.
            continue
        # Sample the request interval from the exponential distribution.
        interval = np.random.exponential(1.0 / request_rate)
        # The next request will be sent after the interval.
        await asyncio.sleep(interval)


def calculate_metrics(
    input_requests: List[Tuple[str, int, int]],
    outputs: List[RequestFuncOutput],
    dur_s: float,
    tokenizer: PreTrainedTokenizerBase,
) -> Tuple[BenchmarkMetrics, List[int]]:
    actual_output_lens = []
    input_lens = []
    total_input = 0
    completed = 0
    tpots = []
    ttfts = []
    latency = []
    for i in range(len(outputs)):
        #print(outputs[i].success)
        if outputs[i].success:
            # Prefer server-reported completion_tokens.  The historical
            # benchmark used len(itl)+1, which counts SSE events rather than
            # necessarily tokenizer tokens when a network chunk is coalesced.
            output_len = getattr(outputs[i], "completion_tokens", 0)
            if output_len <= 0:
                output_len = len(outputs[i].itl) + 1
            actual_output_lens.append(output_len)
            input_lens.append(input_requests[i][1])
            #print(input_requests[i][1])
            total_input += input_requests[i][1]
            if output_len > 1:
                tpots.append(
                    (outputs[i].latency - outputs[i].ttft) / (output_len - 1))
            # for tpot in outputs[i].itl:
            #     tpots.append(tpot)
            ttfts.append(outputs[i].ttft)
            latency.append(outputs[i].latency)
            completed += 1
        else:
            actual_output_lens.append(0)

    metrics = BenchmarkMetrics(
        completed=completed,
        total_input=total_input,
        total_output=sum(actual_output_lens),
        mean_input_len=np.mean(input_lens),
        median_input_len=np.median(input_lens),
        max_input_len=max(input_lens),
        mean_output_len=np.mean(actual_output_lens),
        median_output_len=np.median(actual_output_lens),
        max_output_len=max(actual_output_lens),
        request_throughput=completed / dur_s,
        input_throughput=total_input / dur_s,
        output_throughput=sum(actual_output_lens) / dur_s,
        mean_latency_ms=np.mean(latency) * 1000,
        median_latency_ms=np.median(latency) * 1000,
        p90_latency_ms=np.percentile(latency, 90) * 1000,
        p99_latency_ms=np.percentile(latency, 99) * 1000,
        mean_ttft_ms=np.mean(ttfts or 0) *
        1000,  # ttfts is empty if streaming is not supported by backend
        median_ttft_ms=np.median(ttfts or 0) * 1000,
        p90_ttft_ms=np.percentile(ttfts or 0, 90) * 1000,
        p99_ttft_ms=np.percentile(ttfts or 0, 99) * 1000,
        mean_tpot_ms=np.mean(tpots) * 1000,
        median_tpot_ms=np.median(tpots) * 1000,
        p90_tpot_ms=np.percentile(tpots, 90) * 1000 if len(tpots) > 0 else np.nan,
        p99_tpot_ms=np.percentile(tpots, 99) * 1000 if len(tpots) > 0 else np.nan,
    )

    return metrics, actual_output_lens


def benchmark(
    backend: str,
    api_url: str,
    model_id: str,
    tokenizer: PreTrainedTokenizerBase,
    input_requests: List[Tuple[str, int, int]],
    best_of: int,
    use_beam_search: bool,
    request_rate: float,
    disable_tqdm: bool,
    counting_expected: int | None = None,
    max_retries: int = 0,
    retry_delay: float = 1.0,
):
    if backend in ASYNC_REQUEST_FUNCS:
        request_func = ASYNC_REQUEST_FUNCS.get(backend)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    # The active implementation below uses joblib worker count.  The original
    # Poisson request-arrival path is commented out, so this CLI value is
    # concurrency rather than a QPS pacing rate.
    if request_rate == float("inf") or request_rate < 1 or int(request_rate) != request_rate:
        raise ValueError(
            "This xLLM copy requires --request-rate to be a positive integer "
            "concurrency."
        )
    request_rate = int(request_rate)
    print(f"Traffic concurrency (request-rate CLI): {request_rate}")

    pbar = None if disable_tqdm else tqdm(total=len(input_requests))
    benchmark_start_time = time.perf_counter()
    # tasks = []
    # async for request in get_request(input_requests, request_rate):
    #     prompt, prompt_len, output_len = request
    #     request_func_input = RequestFuncInput(
    #         model=model_id,
    #         prompt=prompt,
    #         api_url=api_url,
    #         prompt_len=prompt_len,
    #         output_len=output_len,
    #         best_of=best_of,
    #         use_beam_search=use_beam_search,
    #     )
    #     tasks.append(
    #         asyncio.create_task(
    #             request_func(request_func_input=request_func_input,
    #                          pbar=pbar)))
    # outputs: List[RequestFuncOutput] = await asyncio.gather(*tasks)

    # if not disable_tqdm:
    #     pbar.close()

    def request_with_retries(example):
        request_input = RequestFuncInput(model=model_id,
                                         prompt=example[0],
                                         api_url=api_url,
                                         prompt_len=example[1],
                                         output_len=example[2],
                                         best_of=best_of,
                                         use_beam_search=use_beam_search)
        retry_started = time.perf_counter()
        output = None
        for attempt in range(max_retries + 1):
            output = request_func(request_func_input=request_input, pbar=None)
            if output.success:
                break
            if attempt < max_retries:
                time.sleep(retry_delay)
        assert output is not None
        retry_wait = max(0.0,
                         time.perf_counter() - retry_started - output.latency)
        if output.success:
            # Preserve per-token decode time while reporting admission wait as
            # user-visible TTFT/latency for a concurrent client.
            output.ttft += retry_wait
            output.latency += retry_wait
        output.retry_attempts = attempt
        output.retry_wait_s = retry_wait
        if pbar:
            pbar.update(1)
        return output

    parallel_generator = Parallel(n_jobs=request_rate, backend='threading', return_as='generator')(
        delayed(request_with_retries)(example)
        for example in tqdm(input_requests, desc='processing invoke request.'))


    outputs = []
    for example in tqdm(parallel_generator, desc='calculate_metrics..'):
        outputs.append(example)
    benchmark_duration = time.perf_counter() - benchmark_start_time
    if not disable_tqdm:
        pbar.close()
    metrics, actual_output_lens = calculate_metrics(
        input_requests=input_requests,
        outputs=outputs,
        dur_s=benchmark_duration,
        tokenizer=tokenizer,
    )
    counting_accuracy = None
    if counting_expected is not None:
        expected_numbers = list(range(1, counting_expected + 1))
        counting_results = []
        for output in outputs:
            numbers = [int(value) for value in re.findall(r"\d+", output.generated_text)]
            counting_results.append({
                "passed": bool(output.success) and numbers == expected_numbers,
                "actual_count": len(numbers),
                "mismatch_index": next(
                    (index for index, pair in enumerate(zip(numbers, expected_numbers))
                     if pair[0] != pair[1]),
                    min(len(numbers), len(expected_numbers))
                    if len(numbers) != len(expected_numbers) else None,
                ),
                "first_numbers": numbers[:10],
                "last_numbers": numbers[-10:],
            })
        counting_accuracy = {
            "passed": all(item["passed"] for item in counting_results),
            "passed_requests": sum(item["passed"] for item in counting_results),
            "total_requests": len(counting_results),
            "expected_count": counting_expected,
            "results": counting_results,
        }

    print("{s:{c}^{n}}".format(s=' Serving Benchmark Result ', n=50, c='='))
    print("{:<40} {:<10}".format("Successful requests:", metrics.completed))
    print("{:<40} {:<10.2f}".format("Benchmark duration (s):",
                                    benchmark_duration))
    print("{:<40} {:<10}".format("Total input tokens:", metrics.total_input))
    print("{:<40} {:<10}".format("Total generated tokens:",
                                 metrics.total_output))
    print("{:<40} {:<10}".format("Mean input tokens:", metrics.mean_input_len))
    print("{:<40} {:<10}".format("Median input tokens:", metrics.median_input_len))
    print("{:<40} {:<10}".format("Max input tokens:", metrics.max_input_len))
    print("{:<40} {:<10}".format("Mean generated tokens:",
                                 metrics.mean_output_len))
    print("{:<40} {:<10}".format("Median generated tokens:",
                                 metrics.median_output_len))
    print("{:<40} {:<10}".format("Max generated tokens:",
                                 metrics.max_output_len))
    print("{s:{c}^{n}}".format(s='Throughput', n=50, c='-'))
    print("{:<40} {:<10.2f}".format("Request throughput (req/s):",
                                    metrics.request_throughput))
    print("{:<40} {:<10.2f}".format("Input token throughput (tok/s):",
                                    metrics.input_throughput))
    print("{:<40} {:<10.2f}".format("Output token throughput (tok/s):",
                                    metrics.output_throughput))
    print("{s:{c}^{n}}".format(s='Time to Latency', n=50, c='-'))
    print("{:<40} {:<10.2f}".format("Mean Latency (ms):", metrics.mean_latency_ms))
    print("{:<40} {:<10.2f}".format("Median Latency (ms):", metrics.median_latency_ms))
    print("{:<40} {:<10.2f}".format("P90 Latency (ms):", metrics.p90_latency_ms))
    print("{:<40} {:<10.2f}".format("P99 Latency (ms):", metrics.p99_latency_ms))
    print("{s:{c}^{n}}".format(s='Time to First Token', n=50, c='-'))
    print("{:<40} {:<10.2f}".format("Mean TTFT (ms):", metrics.mean_ttft_ms))
    print("{:<40} {:<10.2f}".format("Median TTFT (ms):",
                                    metrics.median_ttft_ms))
    print("{:<40} {:<10.2f}".format("P90 TTFT (ms):", metrics.p90_ttft_ms))
    print("{:<40} {:<10.2f}".format("P99 TTFT (ms):", metrics.p99_ttft_ms))
    print("{s:{c}^{n}}".format(s='Time per Output Token (excl. 1st token)',
                               n=50,
                               c='-'))
    print("{:<40} {:<10.2f}".format("Mean TPOT (ms):", metrics.mean_tpot_ms))
    print("{:<40} {:<10.2f}".format("Median TPOT (ms):",
                                    metrics.median_tpot_ms))
    print("{:<40} {:<10.2f}".format("P90 TPOT (ms):", metrics.p90_tpot_ms))
    print("{:<40} {:<10.2f}".format("P99 TPOT (ms):", metrics.p99_tpot_ms))
    print("=" * 50)
    if counting_accuracy is not None:
        print(
            "Counting accuracy: "
            f"{counting_accuracy['passed_requests']}/"
            f"{counting_accuracy['total_requests']} "
            f"strict 1..{counting_expected}"
        )

    result = {
        "duration": benchmark_duration,
        "completed": metrics.completed,
        "total_input_tokens": metrics.total_input,
        "total_output_tokens": metrics.total_output,
        "mean_input_len": metrics.mean_input_len,
        "median_input_len": metrics.median_input_len,
        "max_input_len": metrics.max_input_len,
        "mean_output_len": metrics.mean_output_len,
        "median_output_len": metrics.median_output_len,
        "max_output_len": metrics.max_output_len,
        "request_throughput": metrics.request_throughput,
        "input_throughput": metrics.input_throughput,
        "output_throughput": metrics.output_throughput,
        "mean_latency_ms": metrics.mean_latency_ms,
        "median_latency_ms": metrics.median_latency_ms,
        "p90_latency_ms": metrics.p90_latency_ms,
        "p99_latency_ms": metrics.p99_latency_ms,
        "mean_ttft_ms": metrics.mean_ttft_ms,
        "median_ttft_ms": metrics.median_ttft_ms,
        "p90_ttft_ms": metrics.p90_ttft_ms,
        "p99_ttft_ms": metrics.p99_ttft_ms,
        "mean_tpot_ms": metrics.mean_tpot_ms,
        "median_tpot_ms": metrics.median_tpot_ms,
        "p90_tpot_ms": metrics.p90_tpot_ms,
        "p99_tpot_ms": metrics.p99_tpot_ms,
        #"input_lens": [output.prompt_len for output in outputs],
        #"output_lens": actual_output_lens,
        #"ttfts": [output.ttft for output in outputs],
        #"itls": [output.itl for output in outputs],
        #"generated_texts": [output.generated_text for output in outputs],
        "errors": [output.error for output in outputs],
        "request_metrics": [
            {
                "success": output.success,
                "prompt_len": output.prompt_len,
                "completion_tokens": getattr(output, "completion_tokens", 0),
                "stream_content_chunks": getattr(output, "stream_content_chunks", 0),
                "ttft_ms": output.ttft * 1000,
                "latency_ms": output.latency * 1000,
                "error": output.error,
                "retry_attempts": getattr(output, "retry_attempts", 0),
                "retry_wait_ms": getattr(output, "retry_wait_s", 0.0) * 1000,
            }
            for output in outputs
        ],
        "generated_texts": [output.generated_text for output in outputs],
        "counting_accuracy": counting_accuracy,
    }
    #for output in outputs:
    #    print(output.generated_text)
    return result


def main(args: argparse.Namespace):
    print(args)
    random.seed(args.seed)
    np.random.seed(args.seed)

    backend = args.backend
    model_id = args.model
    tokenizer_id = args.tokenizer if args.tokenizer is not None else args.model

    if args.base_url is not None:
        api_url = f"{args.base_url}{args.endpoint}"
    else:
        api_url = f"http://{args.host}:{args.port}{args.endpoint}"

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id,
                              trust_remote_code=args.trust_remote_code)
    counting_prompt_metadata: dict[str, object] | None = None

    if args.dataset is not None:
        warnings.warn(
            "The '--dataset' argument will be deprecated in the next "
            "release. Please use '--dataset-name' and "
            "'--dataset-path' in the future runs.",
            stacklevel=2)
        input_requests = sample_sharegpt_requests(
            dataset_path=args.dataset,
            num_requests=args.num_prompts,
            tokenizer=tokenizer,
        )

    elif args.dataset_name == "random_range":
        input_requests = sample_random_range_requests(
            min_input_len=args.min_input_len,
            max_input_len=args.max_input_len,
            num_requests=args.num_prompts,
            min_output_len=args.min_output_len,
            max_output_len=args.max_output_len,
            tokenizer=tokenizer,
        )

    elif args.dataset_name == "random":
        input_requests = sample_rand_requests(
            input_len=args.input_len,
            num_requests=args.num_prompts,
            max_output_len=args.output_len,
            tokenizer=tokenizer,
        )

    elif args.dataset_name == "counting":
        input_requests, counting_prompt_metadata = sample_counting_requests(
            input_len=args.input_len,
            num_requests=args.num_prompts,
            max_output_len=args.output_len,
            count_to=args.count_to,
            tokenizer=tokenizer,
            prefix_cache_rate=args.prefix_cache_rate,
            start_index=args.counting_start_index,
        )

    elif args.dataset_name == "GSM":
        input_requests = sample_gsm_requests(
            dataset_path=args.dataset_path,
            num_requests=args.num_prompts,
            max_output_len=args.output_len,
            tokenizer=tokenizer,
        )

    elif args.dataset_name == "custom":
        input_requests = sample_custom_requests(
            dataset_path=args.dataset_path,
            num_requests=args.num_prompts,
            max_output_len=args.output_len,
            tokenizer=tokenizer,
        )

    elif args.dataset_name == "ta":
        input_requests = sample_ta_requests(
            dataset_path=args.dataset_path,
            num_requests=args.num_prompts,
            max_output_len=args.output_len,
            tokenizer=tokenizer,
        )

    elif args.dataset_name == "sharegpt":
        input_requests = sample_sharegpt_requests(
            dataset_path=args.dataset_path,
            num_requests=args.num_prompts,
            tokenizer=tokenizer,
        )

    elif args.dataset_name == "sonnet":
        # Do not format the prompt, pass to message directly
        if args.backend == "openai-chat":
            input_requests = sample_sonnet_requests(
                dataset_path=args.dataset_path,
                num_requests=args.num_prompts,
                input_len=args.input_len,
                output_len=args.output_len,
                prefix_len=args.prefix_len,
                tokenizer=tokenizer,
            )
            input_requests = [(prompt, prompt_len, output_len)
                              for prompt, prompt_formatted, prompt_len,
                              output_len in input_requests]
        else:
            assert (
                tokenizer.chat_template or tokenizer.default_chat_template
            ), "Tokenizer/model must have chat template for sonnet dataset."
            input_requests = sample_sonnet_requests(
                dataset_path=args.dataset_path,
                num_requests=args.num_prompts,
                input_len=args.input_len,
                output_len=args.output_len,
                prefix_len=args.prefix_len,
                tokenizer=tokenizer,
            )
            input_requests = [(prompt_formatted, prompt_len, output_len)
                              for prompt, prompt_formatted, prompt_len,
                              output_len in input_requests]

    else:
        raise ValueError(f"Unknown dataset: {args.dataset_name}")

    benchmark_result = benchmark(
            backend=backend,
            api_url=api_url,
            model_id=model_id,
            tokenizer=tokenizer,
            input_requests=input_requests,
            best_of=args.best_of,
            use_beam_search=args.use_beam_search,
            request_rate=args.request_rate,
            disable_tqdm=args.disable_tqdm,
            counting_expected=(
                args.count_to if args.dataset_name == "counting" else None
            ),
            max_retries=args.max_retries,
            retry_delay=args.retry_delay,
        )
    if counting_prompt_metadata is not None:
        benchmark_result["counting_prompt_metadata"] = counting_prompt_metadata
        logger.info("Counting prompt metadata: %s", counting_prompt_metadata)

    # Save config and results to json
    if args.save_result:
        result_json = {}

        # Setup
        current_dt = datetime.now().strftime("%Y%m%d-%H%M%S")
        result_json["date"] = current_dt
        result_json["backend"] = backend
        result_json["model_id"] = model_id
        result_json["tokenizer_id"] = tokenizer_id
        result_json["best_of"] = args.best_of
        result_json["use_beam_search"] = args.use_beam_search
        result_json["num_prompts"] = args.num_prompts

        # Metadata
        if args.metadata:
            for item in args.metadata:
                if "=" in item:
                    kvstring = item.split("=")
                    result_json[kvstring[0].strip()] = kvstring[1].strip()
                else:
                    raise ValueError(
                        "Invalid metadata format. Please use KEY=VALUE format."
                    )

        # Traffic
        result_json["request_rate"] = (
            args.request_rate if args.request_rate < float("inf") else "inf")

        # Merge with benchmark result
        result_json = {**result_json, **benchmark_result}

        # Save to file
        base_model_id = model_id.split("/")[-1]
        file_name = f"{backend}-{args.request_rate}qps-{args.num_prompts}prompts-{base_model_id}-{current_dt}.json"  #noqa
        if args.result_dir:
            file_name = os.path.join(args.result_dir, file_name)
        with open(file_name, "w") as outfile:
            json.dump(result_json, outfile, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark the online serving throughput.")
    parser.add_argument(
        "--backend",
        type=str,
        default="vllm",
        choices=list(ASYNC_REQUEST_FUNCS.keys()),
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Server or API base url if not using http host and port.",
    )
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--endpoint",
        type=str,
        default="/v1/completions",
        help="API endpoint.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to the ShareGPT dataset, will be deprecated in the "
        "next release.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="sharegpt",
        choices=["random_range", "random", "counting", "sharegpt", "sonnet", "GSM", "custom", "ta"],
        help="Name of the dataset to benchmark on.",
    )
    parser.add_argument("--dataset-path",
                        type=str,
                        default=None,
                        help="Path to the dataset.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Name of the model.",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="",
        help="MindIE-LLM Model ame",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        help=
        "Name or path of the tokenizer, if not using the default tokenizer.",
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=1,
        help="Generates `best_of` sequences per prompt and "
        "returns the best one.",
    )
    parser.add_argument("--use-beam-search", action="store_true")
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=1000,
        help="Number of prompts to process.",
    )
    parser.add_argument(
        "--min-input-len",
        type=int,
        default=256,
        help=
        "Number of input tokens per request",
    )
    parser.add_argument(
        "--max-input-len",
        type=int,
        default=256,
        help=
        "Number of input tokens per request",
    )
    parser.add_argument(
        "--min-output-len",
        type=int,
        default=256,
        help=
        "Number of output tokens per request",
    )
    parser.add_argument(
        "--max-output-len",
        type=int,
        default=256,
        help=
        "Number of output tokens per request",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=256,
        help=
        "Number of input tokens per request",
    )
    parser.add_argument(
        "--output-len",
        type=int,
        default=2048,
        help=
        "Number of output tokens per request, used only for sonnet dataset.",
    )
    parser.add_argument(
        "--count-to",
        type=int,
        default=750,
        help="Consecutive integer count for the counting dataset.",
    )
    parser.add_argument(
        "--prefix-cache-rate",
        type=float,
        default=0.0,
        help="Build counting prompts with this measured common-prefix rate.",
    )
    parser.add_argument(
        "--counting-start-index",
        type=int,
        default=0,
        help="First deterministic suffix variant for counting prompts.",
    )
    parser.add_argument(
        "--prefix-len",
        type=int,
        default=200,
        help=
        "Number of prefix tokens per request, used only for sonnet dataset.",
    )
    parser.add_argument(
        "--request-rate",
        type=float,
        default=float("inf"),
        help="Number of requests per second. If this is inf, "
        "then all the requests are sent at time 0. "
        "Otherwise, we use Poisson process to synthesize "
        "the request arrival times.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="Retry empty/rejected requests while preserving admission wait in TTFT.",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=1.0,
        help="Seconds between retry attempts.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code from huggingface",
    )
    parser.add_argument(
        "--disable-tqdm",
        action="store_true",
        help="Specify to disable tqdm progress bar.",
    )
    parser.add_argument(
        "--save-result",
        action="store_true",
        help="Specify to save benchmark results to a json file",
    )
    parser.add_argument(
        "--metadata",
        metavar="KEY=VALUE",
        nargs="*",
        help="Key-value pairs (e.g, --metadata version=0.3.3 tp=1) "
        "for metadata of this run to be saved in the result JSON file "
        "for record keeping purposes.",
    )
    parser.add_argument(
        "--result-dir",
        type=str,
        default=None,
        help="Specify directory to save benchmark json results."
        "If not specified, results are saved in the current directory.",
    )

    args = parser.parse_args()
    main(args)
