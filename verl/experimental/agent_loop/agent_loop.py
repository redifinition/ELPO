#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2024 Bytedance
# Licensed under the Apache License, Version 2.0

import asyncio
import copy
import json
import logging
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import hydra
import numpy as np
import ray
import torch
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict
from tensordict import TensorDict
from transformers import AutoProcessor, AutoTokenizer

from verl.protocol import DataProto
from verl.single_controller.ray.base import RayWorkerGroup
from verl.trainer.ppo.reward import load_reward_manager
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.model import compute_position_id_with_mask
from verl.utils.rollout_trace import (
    RolloutTraceConfig,
    rollout_trace_attr,
    rollout_trace_op,
)
from verl.workers.rollout.async_server import TokenOutput, async_server_class


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class AsyncLLMServerManager:
    """
    A class to manage multiple OpenAI compatible LLM servers. This class provides
    - Load balance: least requests load balancing
    - Sticky session: send multi-turn chat completions to same server for automatic prefix caching
    """

    def __init__(
        self,
        config: DictConfig,
        server_handles: list[ray.actor.ActorHandle],
        max_cache_size: int = 10000,
    ):
        """Initialize the AsyncLLMServerManager.

        Args:
            config (DictConfig): YAML config.
            server_handles (List[ray.actor.ActorHandle]): OpenAI compatible LLM server actor handles.
            max_cache_size (int, optional): max cache size for request_id to server mapping. Defaults to 10000.
        """
        self.config = config
        self.server_handles = server_handles
        import heapq, random

        random.shuffle(self.server_handles)

        # Least requests load balancing
        self.weighted_serveres = [[0, (hash(server), server)] for server in server_handles]
        heapq.heapify(self.weighted_serveres)

        # LRU cache to map request_id to server
        from cachetools import LRUCache

        self.request_id_to_server = LRUCache(maxsize=max_cache_size)

    def _choose_server(self, request_id: str) -> ray.actor.ActorHandle:
        # TODO: implement server pressure awareness load balancing
        if request_id in self.request_id_to_server:
            return self.request_id_to_server[request_id]

        server = self.weighted_serveres[0][1][1]
        self.weighted_serveres[0][0] += 1
        import heapq

        heapq.heapreplace(self.weighted_serveres, self.weighted_serveres[0])
        self.request_id_to_server[request_id] = server
        return server

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.

        Returns:
            TokenOutput: token output
        """
        server = self._choose_server(request_id)
        output = await server.generate.remote(
            request_id=request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            image_data=image_data,
        )
        return output


class AgentLoopMetrics(BaseModel):
    """Agent loop performance metrics."""

    generate_sequences: float = 0.0
    tool_calls: float = 0.0


class AgentLoopOutput(BaseModel):
    """Agent loop output."""

    prompt_ids: list[int]
    """Prompt token ids."""
    response_ids: list[int]
    """Response token ids including LLM generated token, tool response token."""
    response_mask: list[int]
    """Response mask, 1 for LLM generated token, 0 for tool response token."""
    response_logprobs: Optional[list[float]] = None
    """Log probabilities for the response tokens."""
    multi_modal_data: Optional[dict[str, Any]] = None
    """Multi-modal data for multi-modal tools."""
    reward_score: Optional[float] = None
    """Reward score for the trajectory."""
    num_turns: int = 0
    """Number of chat turns, including user, assistant, tool."""
    metrics: AgentLoopMetrics
    """Auxiliary performance metrics"""
    extra_fields: dict[str, Any] = {}
    """Extra fields for dynamic addition."""


class _InternalAgentLoopOutput(AgentLoopOutput):
    """Internal agent loop output with padded sequences."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt_ids: torch.Tensor
    """Padded prompt token ids."""
    response_ids: torch.Tensor
    """Padded response token ids."""
    input_ids: torch.Tensor
    """Padded input ids(prompt_ids + response_ids)."""
    position_ids: torch.Tensor
    """Padded position ids."""
    response_mask: torch.Tensor
    """Padded response mask."""
    attention_mask: torch.Tensor
    """Padded attention mask."""
    response_logprobs: Optional[torch.Tensor] = None
    """Padded log probabilities for the response tokens."""
    multi_modal_inputs: Optional[dict[str, torch.Tensor]] = None
    """Multi-modal inputs for processors (e.g., pixel_values, image_grid_thw)."""


# make hydra.utils.instantiate happy
class _DummyConfig:
    def __init__(self, config: DictConfig) -> None:
        self.config = config


class AgentLoopBase:
    """An agent loop takes a input message, chat with OpenAI compatible LLM server and interact with various
    environments."""

    _class_initialized = False

    def __init__(
        self,
        trainer_config: _DummyConfig,
        server_manager: AsyncLLMServerManager,
        tokenizer: AutoTokenizer,
        processor: AutoProcessor,
        **kwargs,
    ):
        """Initialize agent loop, each sample will have its own loop instance.

        Args:
            trainer_config (_DummyConfig): trainer config.
            server_manager (AsyncLLMServerManager): OpenAI compatible LLM server manager.
            tokenizer (AutoTokenizer): Tokenizer for tokenize messages.
            processor (AutoProcessor): Processor for process messages.
        """
        self.init_class(
            config=trainer_config.config,
            tokenizer=tokenizer,
            processor=processor,
            **kwargs,
        )
        self.config = trainer_config.config
        self.server_manager = server_manager
        self.tokenizer = tokenizer
        self.processor = processor
        self.loop = asyncio.get_running_loop()

    @classmethod
    def init_class(
        cls,
        config: DictConfig,
        tokenizer: AutoTokenizer,
        processor: AutoProcessor,
        **kwargs,
    ):
        """This is used to do heavy initialization work that should shared across all instances. It's only called once.

        Args:
            config (DictConfig): trainer config.
            tokenizer (AutoTokenizer): Tokenizer for tokenize messages.
            processor (AutoProcessor): Processor for process multi_modal data.
            **kwargs: extra kwargs from config file passed in by `hydra.utils.instantiate`.
        """
        if cls._class_initialized:
            return
        cls._class_initialized = True

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        raise NotImplementedError


# ---------------- Registry ----------------
_agent_loop_registry: dict[str, dict] = {}


def register(agent_name: str):
    """Register agent loop class."""

    def decorator(subclass: type[AgentLoopBase]) -> type[AgentLoopBase]:
        fqdn = f"{subclass.__module__}.{subclass.__qualname__}"
        _agent_loop_registry[agent_name] = {"_target_": fqdn}
        return subclass

    return decorator


@ray.remote(num_cpus=1)
class RewardManagerWorker:
    """Reward manager worker to compute reward score asynchronously to overlap with agent loop."""

    def __init__(self, config: DictConfig, local_path: str) -> None:
        tokenizer = hf_tokenizer(local_path, trust_remote_code=True)
        self.reward_manager = load_reward_manager(
            config,
            tokenizer,
            num_examine=0,
            **config.reward_model.get("reward_kwargs", {}),
        )
        self.loop = asyncio.get_event_loop()

    async def compute_score(self, output: AgentLoopOutput, kwargs: dict) -> dict:
        prompts = torch.tensor(output.prompt_ids, dtype=torch.long).unsqueeze(0)
        responses = (
            torch.tensor(output.response_ids, dtype=torch.long).unsqueeze(0)
        )
        attention_mask = torch.ones(
            (1, prompts.shape[1] + responses.shape[1]), dtype=torch.long
        )
        batch = TensorDict(
            {
                "prompts": prompts,
                "responses": responses,
                "attention_mask": attention_mask,
            },
            batch_size=1,
        )
        non_tensor_batch = {
            **{k: np.array([v]) for k, v in kwargs.items()},
            "__num_turns__": np.array([output.num_turns]),
        }
        data = DataProto(
            batch=batch,
            non_tensor_batch=non_tensor_batch,
        )
        result = await self.loop.run_in_executor(
            None,
            self.reward_manager,
            data,
            True,  # return_dict
        )

        reward_score = result["reward_tensor"].sum(dim=-1).item()
        reward_extra_info = {
            k: v[0] for k, v in result.get("reward_extra_info", {}).items()
        }
        return {"reward_score": reward_score, "reward_extra_info": reward_extra_info}


@ray.remote
class AgentLoopWorker:
    """Agent loop worker takes a batch of messages and run each message in an agent loop."""

    def __init__(self, config: DictConfig, server_handles: list[ray.actor.ActorHandle]):
        self.config = config
        self.server_manager = AsyncLLMServerManager(config, server_handles)

        model_path = config.actor_rollout_ref.model.path
        self.model_name = "/".join(model_path.split("/")[-2:])
        local_path = copy_to_local(config.actor_rollout_ref.model.path)
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=True)
        self.processor = hf_processor(local_path, trust_remote_code=True)

        # 树化分发缓存（之前用于 repeat+按 rollout_n 取第 k 个 leaf，现在可以保留但不再使用）
        self._tree_cache: dict[tuple[int, int], list[AgentLoopOutput]] = {}

        agent_loop_config_path = (
            config.actor_rollout_ref.rollout.agent.agent_loop_config_path
        )
        if agent_loop_config_path:
            agent_loop_configs = OmegaConf.load(agent_loop_config_path)
            for agent_loop_config in agent_loop_configs:
                _agent_loop_registry[agent_loop_config.name] = agent_loop_config

        if self.config.actor_rollout_ref.model.get("custom_chat_template", None) is not None:
            if self.processor is not None:
                self.processor.chat_template = (
                    self.config.actor_rollout_ref.model.custom_chat_template
                )
            self.tokenizer.chat_template = (
                self.config.actor_rollout_ref.model.custom_chat_template
            )

        self.reward_manager_worker = RewardManagerWorker.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(),
                soft=False,
            ),
        ).remote(self.config, local_path)

        trace_config = self.config.actor_rollout_ref.rollout.get("trace", {})
        RolloutTraceConfig.init(
            self.config.trainer.project_name,
            self.config.trainer.experiment_name,
            trace_config.get("backend"),
            trace_config.get("token2text", False),
        )

    async def generate_sequences(self, batch: DataProto) -> DataProto:
        config = self.config.actor_rollout_ref.rollout
        sampling_params = dict(
            temperature=config.temperature,
            top_p=config.top_p,
            repetition_penalty=1.0,
            logprobs=config.calculate_log_probs,
        )

        # override sampling params for validation
        if batch.meta_info.get("validate", False):
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["temperature"] = config.val_kwargs.temperature

        # 默认 agent_name：启用树化时默认用 tree_tool_agent
        default_agent_name = (
            self.config.actor_rollout_ref.rollout.agent.get("name", None)
        )
        print(default_agent_name)
        enable_tree = bool(
            getattr(
                self.config.actor_rollout_ref.rollout.agent,
                "enable_tree_rollout",
                False,
            )
        )
        if default_agent_name is None:
            default_agent_name = (
                "tree_tool_agent" if enable_tree else "single_turn_agent"
            )

        # 如果 batch 里没带 agent_name，就用默认
        if enable_tree:
            batch.non_tensor_batch["agent_name"] = np.array(
                [default_agent_name] * len(batch), dtype=object
            )
        else:
            if "agent_name" not in batch.non_tensor_batch:
                batch.non_tensor_batch["agent_name"] = np.array(
                    [default_agent_name] * len(batch), dtype=object
                )

        if "index" in batch.non_tensor_batch:
            index = batch.non_tensor_batch["index"]
        else:
            index = np.arange(len(batch))

        trajectory_info = await get_trajectory_info(
            batch.meta_info.get("global_steps", -1),
            index.tolist(),
            batch.meta_info.get("validate", False),
        )

        total = len(batch)

        async def _run_one(i: int):
            """跑第 i 个样本，对应一个 agent loop，返回 (i, [outputs...])。"""
            kwargs = {k: v[i] for k, v in batch.non_tensor_batch.items()}
            outs = await self._run_agent_loop(
                sampling_params,
                trajectory=trajectory_info[i],
                **kwargs,
            )
            return i, outs

        # Create all tasks and pass them to the event loop in parallel at once.
        tasks = [asyncio.create_task(_run_one(i)) for i in range(total)]

        # Each sample corresponds to a leaf list.
        outputs_per_sample: list[list[_InternalAgentLoopOutput]] = [[] for _ in range(total)]

        done = 0
        log_every = int(
            getattr(
                self.config.actor_rollout_ref.rollout.agent,
                "progress_log_every",
                8,
            )
            or 0
        )

        for fut in asyncio.as_completed(tasks):
            idx, outs = await fut
            outputs_per_sample[idx] = outs
            done += 1

            if log_every > 0 and (done % log_every == 0 or done == total):
                try:
                    step = trajectory_info[idx]["step"]
                    sample_index = trajectory_info[idx]["sample_index"]
                except Exception:
                    step = batch.meta_info.get("global_steps", -1)
                    sample_index = idx

                logger.info(
                    f"[AgentLoopWorker] rollout progress: "
                    f"step={step}, sample_index={sample_index}, "
                    f"local_done={done}/{total}"
                )

        flat_outputs: list[_InternalAgentLoopOutput] = [
            out for outs in outputs_per_sample for out in outs
        ]

        output = self._postprocess(flat_outputs)
        return output

    def _ensure_non_empty_prompt(self, ids: list[int]) -> list[int]:
        if ids:
            return ids
        tok = getattr(self.tokenizer, "bos_token_id", None)
        if tok is None:
            tok = getattr(self.tokenizer, "eos_token_id", None)
        if tok is None:
            tok = getattr(self.tokenizer, "pad_token_id", 0)
        return [int(tok)]

    def _to_internal_output(
        self,
        output: AgentLoopOutput,
    ) -> _InternalAgentLoopOutput:
        """Pad a single AgentLoopOutput / concatenate input_ids / generate position_ids."""
        self.tokenizer.padding_side = "left"

        prompt_len = self.config.actor_rollout_ref.rollout.prompt_length
        safe_prompt_ids = self._ensure_non_empty_prompt(list(output.prompt_ids))

        if prompt_len > 0 and len(safe_prompt_ids) > prompt_len:
            safe_prompt_ids = safe_prompt_ids[-prompt_len:]

        prompt_output = self.tokenizer.pad(
            {"input_ids": safe_prompt_ids},
            padding="max_length",
            max_length=prompt_len,
            return_tensors="pt",
            return_attention_mask=True,
        )
        # ---- normalize prompt_output tensors to 2D LongTensor ----
        p_ids = prompt_output["input_ids"]
        if not torch.is_tensor(p_ids):
            p_ids = torch.tensor(p_ids, dtype=torch.long)
        if p_ids.dim() == 1:
            p_ids = p_ids.unsqueeze(0)
        prompt_output["input_ids"] = p_ids

        p_am = prompt_output.get("attention_mask", None)
        if p_am is None:
            p_am = torch.ones_like(p_ids)
        else:
            if not torch.is_tensor(p_am):
                p_am = torch.tensor(p_am, dtype=torch.long)
            if p_am.dim() == 1:
                p_am = p_am.unsqueeze(0)
            if p_am.size() != p_ids.size():
                p_am = torch.ones_like(p_ids)
        prompt_output["attention_mask"] = p_am

        self.tokenizer.padding_side = "right"
        response_output = self.tokenizer.pad(
            {"input_ids": output.response_ids},
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.response_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        # ---- normalize response_output tensors to 2D LongTensor ----
        r_ids = response_output["input_ids"]
        if not torch.is_tensor(r_ids):
            r_ids = torch.tensor(r_ids, dtype=torch.long)
        if r_ids.dim() == 1:
            r_ids = r_ids.unsqueeze(0)
        response_output["input_ids"] = r_ids

        r_am = response_output.get("attention_mask", None)
        if r_am is None:
            r_am = torch.ones_like(r_ids)
        else:
            if not torch.is_tensor(r_am):
                r_am = torch.tensor(r_am, dtype=torch.long)
            if r_am.dim() == 1:
                r_am = r_am.unsqueeze(0)
            if r_am.size() != r_ids.size():
                r_am = torch.ones_like(r_ids)
        response_output["attention_mask"] = r_am

        response_mask_output = self.tokenizer.pad(
            {"input_ids": output.response_mask},
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.response_length,
            return_tensors="pt",
            return_attention_mask=False,
        )
        rm_ids = response_mask_output["input_ids"]
        if not torch.is_tensor(rm_ids):
            rm_ids = torch.tensor(rm_ids, dtype=torch.long)
        if rm_ids.dim() == 1:
            rm_ids = rm_ids.unsqueeze(0)
        response_mask_output["input_ids"] = rm_ids

        response_logprobs = None
        if output.response_logprobs is not None:
            pad_size = (
                self.config.actor_rollout_ref.rollout.response_length
                - len(output.response_logprobs)
            )
            response_logprobs = torch.tensor(
                output.response_logprobs + [0.0] * pad_size,
                dtype=torch.float32,
            ).unsqueeze(0)

        response_mask = (
            response_mask_output["input_ids"] * response_output["attention_mask"]
        )
        attention_mask = torch.cat(
            [prompt_output["attention_mask"], response_output["attention_mask"]],
            dim=1,
        )
        input_ids = torch.cat(
            [prompt_output["input_ids"], response_output["input_ids"]],
            dim=1,
        )

        multi_modal_inputs = None
        if (
            self.processor is not None
            and hasattr(self.processor, "image_processor")
            and "Qwen2VLImageProcessor"
            in self.processor.image_processor.__class__.__name__
        ):
            from verl.models.transformers.qwen2_vl import get_rope_index

            images = (
                output.multi_modal_data.get("image", None)
                if output.multi_modal_data
                else None
            )
            current_text = self.tokenizer.decode(
                input_ids.squeeze(0), skip_special_tokens=True
            )
            multi_modal_inputs = self.processor(
                text=[current_text], images=images, return_tensors="pt"
            )
            multi_modal_inputs.pop("input_ids", None)
            multi_modal_inputs.pop("attention_mask", None)
            multi_modal_inputs = dict(multi_modal_inputs)

            image_grid_thw = multi_modal_inputs.get("image_grid_thw")
            video_grid_thw = multi_modal_inputs.get("video_grid_thw")
            second_per_grid_ts = multi_modal_inputs.get("second_per_grid_ts")

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids.squeeze(0),
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                attention_mask=attention_mask.squeeze(0),
            ).unsqueeze(0)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        return _InternalAgentLoopOutput(
            prompt_ids=prompt_output["input_ids"],
            response_ids=response_output["input_ids"],
            input_ids=input_ids,
            position_ids=position_ids,
            response_mask=response_mask,
            attention_mask=attention_mask,
            response_logprobs=response_logprobs,
            multi_modal_inputs=multi_modal_inputs,
            multi_modal_data=output.multi_modal_data,
            reward_score=output.reward_score,
            num_turns=output.num_turns,
            metrics=output.metrics,
            extra_fields=output.extra_fields,
        )

    async def _run_agent_loop(
        self,
        sampling_params: dict[str, Any],
        trajectory: dict[str, Any],
        *,
        agent_name: str,
        **kwargs,
    ) -> list[_InternalAgentLoopOutput]:
        with rollout_trace_attr(
            step=trajectory["step"],
            sample_index=trajectory["sample_index"],
            rollout_n=trajectory["rollout_n"],
            validate=trajectory["validate"],
            name="agent_loop",
        ):
            assert agent_name in _agent_loop_registry, (
                f"Agent loop {agent_name} not registered, registered agent loops: {_agent_loop_registry.keys()}"
            )

            agent_loop_config = _agent_loop_registry[agent_name]
            agent_loop = hydra.utils.instantiate(
                config=agent_loop_config,
                trainer_config=_DummyConfig(config=self.config),
                server_manager=self.server_manager,
                tokenizer=self.tokenizer,
                processor=self.processor,
            )

            enable_tree = bool(
                getattr(
                    self.config.actor_rollout_ref.rollout.agent,
                    "enable_tree_rollout",
                    False,
                )
            )

            key = (trajectory["step"], trajectory["sample_index"])
            r_n = trajectory["rollout_n"]
            logger.info(
                f"[AgentLoopWorker] step={trajectory['step']} "
                f"sample_index={trajectory['sample_index']} rollout_n={r_n} "
                f"cache_hit={key in self._tree_cache}"
            )

            async def _is_success_fn(
                output: AgentLoopOutput, kwargs_local: dict
            ) -> bool:
                try:
                    # 1) Adjust RM to calculate the score
                    result = await self.reward_manager_worker.compute_score.remote(
                        output, kwargs_local
                    )
                    reward_score = float(result.get("reward_score", 0.0))
                    reward_extra_info = result.get("reward_extra_info", {})

                    # 2) Write the reward back to this leaf node; it will be removed immediately after this tree rollout concludes.
                    output.reward_score = reward_score
                    output.extra_fields["reward_extra_info"] = reward_extra_info

                    # 3) Determine whether it is correct based on the information returned by RM.
                    if "is_correct" in reward_extra_info:
                        return bool(reward_extra_info["is_correct"])
                    return reward_score > 0.0
                except Exception as e:
                    logger.warning(f"is_success_fn failed: {e}")
                    return False

            # ---------------- Core: In tree mode, directly retrieve all leaves from run_tree. ----------------
            raw_outputs: list[AgentLoopOutput] = []

            if enable_tree and hasattr(agent_loop, "run_tree"):
                logger.info(
                    f"[tree] build tree for step={trajectory['step']} sample_index={trajectory['sample_index']}"
                )
                leaves: list[AgentLoopOutput] = await agent_loop.run_tree(
                    sampling_params, is_success_fn=_is_success_fn, **kwargs
                )
                if not leaves:
                    # Fallback: If tree encounters an exception, revert to single-leaf mode.
                    single = await agent_loop.run(sampling_params, **kwargs)
                    raw_outputs.append(single)
                else:
                    raw_outputs.extend(leaves)
            else:
                # Non-tree mode: Behavior remains unchanged, but is also wrapped as a list.
                single = await agent_loop.run(sampling_params, **kwargs)
                raw_outputs.append(single)

            # Calculate/reuse reward & perform padding for each leaf -> _InternalAgentLoopOutput
            internal_outputs: list[_InternalAgentLoopOutput] = []

            for out in raw_outputs:
                # 1) If the reward has already been computed during the is_success_fn phase of the tree rollout, reuse it directly.
                if out.reward_score is None:
                    result = await self.reward_manager_worker.compute_score.remote(
                        out, kwargs
                    )
                    out.reward_score = result["reward_score"]
                    out.extra_fields["reward_extra_info"] = result["reward_extra_info"]

                # 2) Regardless of where the reward comes from, convert it uniformly to the internal format.
                internal_outputs.append(self._to_internal_output(out))

            return internal_outputs

    def _postprocess(self, inputs: list[_InternalAgentLoopOutput]) -> DataProto:
        prompt_ids = torch.cat([input.prompt_ids for input in inputs], dim=0)
        response_ids = torch.cat([input.response_ids for input in inputs], dim=0)
        response_mask = torch.cat([input.response_mask for input in inputs], dim=0)
        attention_mask = torch.cat(
            [input.attention_mask for input in inputs], dim=0
        )
        input_ids = torch.cat([input.input_ids for input in inputs], dim=0)
        position_ids = torch.cat(
            [input.position_ids for input in inputs], dim=0
        )
        optional_outputs = {}
        if inputs[0].response_logprobs is not None:
            optional_outputs["rollout_log_probs"] = torch.cat(
                [input.response_logprobs for input in inputs], dim=0
            )

        batch = TensorDict(
            {
                "prompts": prompt_ids,
                "responses": response_ids,
                "response_mask": response_mask,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                **optional_outputs,
            },
            batch_size=len(inputs),
        )

        scores = [input.reward_score for input in inputs]
        if all(score is not None for score in scores):
            prompt_length = prompt_ids.size(1)
            response_length = (
                attention_mask[:, prompt_length:].sum(dim=1) - 1
            )
            rm_scores = torch.zeros_like(
                response_mask, dtype=torch.float32
            )
            rm_scores[
                torch.arange(response_mask.size(0)), response_length
            ] = torch.tensor(scores, dtype=torch.float32)
            batch["rm_scores"] = rm_scores

        non_tensor_batch: dict[str, np.ndarray] = {
            "__num_turns__": np.array(
                [input.num_turns for input in inputs], dtype=np.int32
            ),
        }

        small_keys = {
            "tree/tree_id",
            "tree/leaf_idx",
            "tree/node_path",
            "tree/nodes_compact",
            "tree/first_wrong_leaf_idx",
            "tree/first_wrong_step",
            "tree/full_dump",          
        }
        for key in small_keys:
            values = []
            for inp in inputs:
                values.append(inp.extra_fields.get(key, None))
            non_tensor_batch[key] = np.array(values, dtype=object)

        reward_extra_infos = [
            input.extra_fields.get("reward_extra_info", {}) for input in inputs
        ]
        if reward_extra_infos and reward_extra_infos[0]:
            reward_extra_keys = list(reward_extra_infos[0].keys())
            for key in reward_extra_keys:
                non_tensor_batch[key] = np.array(
                    [info.get(key, None) for info in reward_extra_infos],
                    dtype=object,  
                )
        else:
            reward_extra_keys = []

        multi_modal_inputs_list = [input.multi_modal_inputs for input in inputs]
        if any(mmi is not None for mmi in multi_modal_inputs_list):
            non_tensor_batch["multi_modal_inputs"] = np.array(
                [mmi if mmi is not None else {} for mmi in multi_modal_inputs_list],
                dtype=object,
            )  # type: ignore

        metrics = [input.metrics.model_dump() for input in inputs]
        return DataProto(
            batch=batch,
            non_tensor_batch=non_tensor_batch,
            meta_info={
                "metrics": metrics,
                "reward_extra_keys": reward_extra_keys,
            },
        )


async def get_trajectory_info(step, index, validate):
    trajectory_info = []
    counter = {}  # key: sample_index

    for idx in index:
        r_n = counter.get(idx, 0)
        trajectory_info.append(
            {
                "step": step,
                "sample_index": idx,
                "rollout_n": r_n,
                "validate": validate,
            }
        )
        counter[idx] = r_n + 1

    return trajectory_info


class AgentLoopManager:
    """Agent loop manager that manages a group of agent loop workers."""

    def __init__(self, config: DictConfig, worker_group: RayWorkerGroup):
        self.config = config
        self.worker_group = worker_group

        self._initialize_llm_servers()
        self._init_agent_loop_workers()

        # Initially we're in sleep mode.
        self.sleep()

    def _initialize_llm_servers(self):
        self.rollout_tp_size = (
            self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
        )
        self.rollout_dp_size = (
            self.worker_group.world_size // self.rollout_tp_size
        )

        workers_info = ray.get(
            [
                worker.__ray_call__.remote(
                    lambda self: ray.get_runtime_context().get_node_id()
                )
                for worker in self.worker_group.workers
            ]
        )
        assert len(workers_info) == self.worker_group.world_size

        self.async_llm_servers = [None] * self.rollout_dp_size
        self.server_addresses = [None] * self.rollout_dp_size

        if self.config.actor_rollout_ref.rollout.agent.custom_async_server:
            server_class = async_server_class(
                rollout_backend=self.config.actor_rollout_ref.rollout.name,
                rollout_backend_module=self.config.actor_rollout_ref.rollout.agent.custom_async_server.path,
                rollout_backend_class=self.config.actor_rollout_ref.rollout.agent.custom_async_server.name,
            )
        else:
            server_class = async_server_class(
                rollout_backend=self.config.actor_rollout_ref.rollout.name
            )

        # Start all server instances, restart if address already in use.
        unready_dp_ranks = set(range(self.rollout_dp_size))
        while len(unready_dp_ranks) > 0:
            servers = {
                rollout_dp_rank: server_class.options(
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=workers_info[
                            rollout_dp_rank * self.rollout_tp_size
                        ],
                        soft=False,
                    ),
                    name=f"async_llm_server_{rollout_dp_rank}",
                ).remote(
                    self.config,
                    self.rollout_dp_size,
                    rollout_dp_rank,
                    self.worker_group.name_prefix,
                )
                for rollout_dp_rank in unready_dp_ranks
            }

            for rollout_dp_rank, server in servers.items():
                try:
                    address = ray.get(server.get_server_address.remote())
                    self.server_addresses[rollout_dp_rank] = address
                    self.async_llm_servers[rollout_dp_rank] = server
                    unready_dp_ranks.remove(rollout_dp_rank)
                except Exception:
                    ray.kill(server)
                    print(
                        f"rollout server {rollout_dp_rank} failed, maybe address already in use, restarting..."
                    )

        ray.get([server.init_engine.remote() for server in self.async_llm_servers])

    def _init_agent_loop_workers(self):
        self.agent_loop_workers = []
        num_workers = self.config.actor_rollout_ref.rollout.agent.num_workers

        node_ids = [
            node["NodeID"]
            for node in ray.nodes()
            if node["Alive"] and node["Resources"].get("CPU", 0) > 0
        ]
        for i in range(num_workers):
            node_id = node_ids[i % len(node_ids)]
            self.agent_loop_workers.append(
                AgentLoopWorker.options(
                    name=f"agent_loop_worker_{i}",
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=True
                    ),
                ).remote(self.config, self.async_llm_servers)
            )

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.wake_up()
        chunkes = prompts.chunk(len(self.agent_loop_workers))
        outputs = ray.get(
            [
                worker.generate_sequences.remote(chunk)
                for worker, chunk in zip(self.agent_loop_workers, chunkes, strict=True)
            ]
        )
        output = DataProto.concat(outputs)
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.sleep()

        metrics = [output.meta_info.pop("metrics") for output in outputs]
        timing = self._performance_metrics(metrics, output)

        output.meta_info = {"timing": timing, **outputs[0].meta_info}
        return output

    def _performance_metrics(
        self, metrics: list[list[dict[str, str]]], output: DataProto
    ) -> dict[str, float]:
        timing = {}
        t_generate_sequences = np.array(
            [metric["generate_sequences"] for chunk in metrics for metric in chunk]
        )
        t_tool_calls = np.array(
            [metric["tool_calls"] for chunk in metrics for metric in chunk]
        )
        timing["agent_loop/generate_sequences/min"] = t_generate_sequences.min()
        timing["agent_loop/generate_sequences/max"] = t_generate_sequences.max()
        timing["agent_loop/generate_sequences/mean"] = t_generate_sequences.mean()
        timing["agent_loop/tool_calls/min"] = t_tool_calls.min()
        timing["agent_loop/tool_calls/max"] = t_tool_calls.max()
        timing["agent_loop/tool_calls/mean"] = t_tool_calls.mean()

        slowest = np.argmax(t_generate_sequences + t_tool_calls)
        attention_mask = output.batch["attention_mask"][slowest]
        prompt_length = output.batch["prompts"].shape[1]
        timing["agent_loop/slowest/generate_sequences"] = t_generate_sequences[slowest]
        timing["agent_loop/slowest/tool_calls"] = t_tool_calls[slowest]
        timing["agent_loop/slowest/prompt_length"] = (
            attention_mask[:prompt_length].sum().item()
        )
        timing["agent_loop/slowest/response_length"] = (
            attention_mask[prompt_length:].sum().item()
        )

        return timing

    def wake_up(self):
        ray.get([server.wake_up.remote() for server in self.async_llm_servers])

    def sleep(self):
        ray.get([server.sleep.remote() for server in self.async_llm_servers])


class AgentLoopManagerVal:
    def __init__(self, config, worker_group, async_llm_servers, server_addresses):
        self.config = config
        self.config.actor_rollout_ref.rollout.agent.name = "tool_agent"
        self.worker_group = worker_group
        self.async_llm_servers = async_llm_servers
        self.server_addresses = server_addresses
        self._init_agent_loop_workers()
        self.sleep()

    def _initialize_llm_servers(self):
        self.rollout_tp_size = self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
        self.rollout_dp_size = self.worker_group.world_size // self.rollout_tp_size

        workers_info = ray.get(
            [
                worker.__ray_call__.remote(lambda self: ray.get_runtime_context().get_node_id())
                for worker in self.worker_group.workers
            ]
        )
        assert len(workers_info) == self.worker_group.world_size

        self.async_llm_servers = [None] * self.rollout_dp_size
        self.server_addresses = [None] * self.rollout_dp_size

        if self.config.actor_rollout_ref.rollout.agent.custom_async_server:
            server_class = async_server_class(
                rollout_backend=self.config.actor_rollout_ref.rollout.name,
                rollout_backend_module=self.config.actor_rollout_ref.rollout.agent.custom_async_server.path,
                rollout_backend_class=self.config.actor_rollout_ref.rollout.agent.custom_async_server.name,
            )
        else:
            server_class = async_server_class(rollout_backend=self.config.actor_rollout_ref.rollout.name)

        # Start all server instances, restart if address already in use.
        unready_dp_ranks = set(range(self.rollout_dp_size))
        while len(unready_dp_ranks) > 0:
            servers = {
                rollout_dp_rank: server_class.options(
                    # make sure AsyncvLLMServer colocates with its corresponding workers
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=workers_info[rollout_dp_rank * self.rollout_tp_size],
                        soft=False,
                    ),
                    name=f"async_llm_server_{rollout_dp_rank}",
                ).remote(self.config, self.rollout_dp_size, rollout_dp_rank, self.worker_group.name_prefix)
                for rollout_dp_rank in unready_dp_ranks
            }

            for rollout_dp_rank, server in servers.items():
                try:
                    address = ray.get(server.get_server_address.remote())
                    self.server_addresses[rollout_dp_rank] = address
                    self.async_llm_servers[rollout_dp_rank] = server
                    unready_dp_ranks.remove(rollout_dp_rank)
                except Exception:
                    ray.kill(server)
                    print(f"rollout server {rollout_dp_rank} failed, maybe address already in use, restarting...")

        # All server instances are ready, init AsyncLLM engine.
        ray.get([server.init_engine.remote() for server in self.async_llm_servers])

    def _init_agent_loop_workers(self):
        self.agent_loop_workers = []
        num_workers = self.config.actor_rollout_ref.rollout.agent.num_workers

        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        for i in range(num_workers):
            # Round-robin scheduling over the all nodes
            node_id = node_ids[i % len(node_ids)]
            self.agent_loop_workers.append(
                AgentLoopWorker.options(
                    name=f"agent_loop_worker_val_{i}",  
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=True
                    ),
                ).remote(self.config, self.async_llm_servers)
            )

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Split input batch and dispatch to agent loop workers.

        Args:
            prompts (DataProto): Input batch.

        Returns:
            DataProto: Output batch.
        """
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.wake_up()
        chunkes = prompts.chunk(len(self.agent_loop_workers))
        outputs = ray.get(
            [
                worker.generate_sequences.remote(chunk)
                for worker, chunk in zip(self.agent_loop_workers, chunkes, strict=True)
            ]
        )
        output = DataProto.concat(outputs)
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.sleep()

        # calculate performance metrics
        metrics = [output.meta_info.pop("metrics") for output in outputs]  # List[List[Dict[str, str]]]
        timing = self._performance_metrics(metrics, output)

        output.meta_info = {"timing": timing, **outputs[0].meta_info}
        return output

    def _performance_metrics(self, metrics: list[list[dict[str, str]]], output: DataProto) -> dict[str, float]:
        timing = {}
        t_generate_sequences = np.array([metric["generate_sequences"] for chunk in metrics for metric in chunk])
        t_tool_calls = np.array([metric["tool_calls"] for chunk in metrics for metric in chunk])
        timing["agent_loop/generate_sequences/min"] = t_generate_sequences.min()
        timing["agent_loop/generate_sequences/max"] = t_generate_sequences.max()
        timing["agent_loop/generate_sequences/mean"] = t_generate_sequences.mean()
        timing["agent_loop/tool_calls/min"] = t_tool_calls.min()
        timing["agent_loop/tool_calls/max"] = t_tool_calls.max()
        timing["agent_loop/tool_calls/mean"] = t_tool_calls.mean()

        # batch sequence generation is bounded by the slowest sample
        slowest = np.argmax(t_generate_sequences + t_tool_calls)
        attention_mask = output.batch["attention_mask"][slowest]
        prompt_length = output.batch["prompts"].shape[1]
        timing["agent_loop/slowest/generate_sequences"] = t_generate_sequences[slowest]
        timing["agent_loop/slowest/tool_calls"] = t_tool_calls[slowest]
        timing["agent_loop/slowest/prompt_length"] = attention_mask[:prompt_length].sum().item()
        timing["agent_loop/slowest/response_length"] = attention_mask[prompt_length:].sum().item()

        return timing

    def wake_up(self):
        """Wake up all rollout server instances."""
        ray.get([server.wake_up.remote() for server in self.async_llm_servers])

    def sleep(self):
        """Sleep all rollout server instances."""
        ray.get([server.sleep.remote() for server in self.async_llm_servers])