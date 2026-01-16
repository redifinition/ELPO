# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pprint import pprint
from typing import Optional
import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
import json, os, math
from typing import Any
import numpy as np
import torch

def _json_default(obj: Any):
    """Fallback for json.dumps(default=...)"""
    # Torch tensor -> Python primitive / nested list
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    # NumPy scalar (e.g., np.bool_, np.int64, np.float32) -> Python scalar
    if isinstance(obj, np.generic):
        return obj.item()
    # NumPy array -> Python list
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # set/tuple -> list
    if isinstance(obj, (set, tuple)):
        return list(obj)
    # bytes -> utf-8 string (best-effort decoding)
    if isinstance(obj, (bytes, bytearray)):
        try:
            return obj.decode("utf-8", errors="ignore")
        except Exception:
            return str(obj)
    # Handle NaN/Inf floats (optional: avoid downstream parsing issues)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    # Fallback for other non-standard objects: stringify
    return str(obj)


def _normalize_series(x, n: int):
    """Normalize x into a Python list of length n (broadcast or skip if needed)."""
    # torch.Tensor / np.ndarray -> list
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().tolist()
    elif isinstance(x, np.ndarray):
        x = x.tolist()

    # Scalar (including NumPy scalar) -> broadcast
    if not hasattr(x, "__len__") or isinstance(x, (str, bytes)):
        # Note: strings are treated as meaningful scalars and are also broadcast
        return [x] * n

    # len == n -> return as-is; len == 1 -> broadcast; otherwise -> None to indicate skip
    if len(x) == n:
        return list(x)
    if len(x) == 1:
        return [x[0]] * n
    return None  # Mismatched length; will be skipped later

@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        """Create Ray resource pools for distributed training.

        Initializes resource pools based on the resource pool specification,
        with each pool managing GPU resources across multiple nodes.
        For FSDP backend, uses max_colocate_count=1 to merge WorkerGroups.
        For Megatron backend, uses max_colocate_count>1 for different models.
        """
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {
            node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0)
            for node, node_info in node_available_resources.items()
        }

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum(
            [n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes]
        )
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(
                    f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}"
                    + "cannot be satisfied in this ray cluster"
                )


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def _assistant_spans(mask_row: torch.Tensor):
    """    Given a response_mask string, return all [start, end) intervals for the assistant segments."""
    spans = []
    n = mask_row.numel()
    in_run = False
    run_start = 0
    for t in range(n):
        v = mask_row[t].item()
        if v == 1 and not in_run:
            in_run = True
            run_start = t
        elif v == 0 and in_run:
            in_run = False
            spans.append((run_start, t))
    if in_run:
        spans.append((run_start, n))
    return spans

def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.ELPO:
        elpo_mask = data.batch["response_mask"]
        advantages, returns = core_algos.compute_elpo_tree_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=elpo_mask,
            index=data.non_tensor_batch["uid"],        # 与 GRPO 对齐
            non_tensor_batch=data.non_tensor_batch,    # ★ 必须：树信息
            config=config,                              # ★ 关键：直接传当前 AlgoConfig
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, vLLM, and SGLang integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            reward_fn: Function for computing rewards during training.
            val_reward_fn: Function for computing rewards during validation.
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.role_worker_mapping)
        self.use_rm = need_reward_model(self.role_worker_mapping)
        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files, self.config.data, self.tokenizer, self.processor
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files, self.config.data, self.tokenizer, self.processor
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        num_workers = self.config.data["dataloader_num_workers"]

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    # def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
    #     """Dump rollout/validation samples as JSONL."""
    #     os.makedirs(dump_path, exist_ok=True)
    #     filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

    #     n = len(inputs)
    #     base_data = {
    #         "input": inputs,
    #         "output": outputs,
    #         "gts": gts,
    #         "score": scores,
    #         "step": [self.global_steps] * n,
    #     }

    #     for k, v in reward_extra_infos_dict.items():
    #         if len(v) == n:
    #             base_data[k] = v

    #     lines = []
    #     for i in range(n):
    #         entry = {k: v[i] for k, v in base_data.items()}
    #         lines.append(json.dumps(entry, ensure_ascii=False))

    #     with open(filename, "w") as f:
    #         f.write("\n".join(lines) + "\n")

    #     print(f"Dumped generations to {filename}")
    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL（更鲁棒版）."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [int(self.global_steps)] * n,  # 确保是 Python int
        }

        if reward_extra_infos_dict:
            for k, v in reward_extra_infos_dict.items():
                norm = _normalize_series(v, n)
                if norm is not None:
                    base_data[k] = norm
                else:
                    pass

        lines = []
        for i in range(n):
            entry = {k: base_data[k][i] for k in base_data.keys()}
            lines.append(json.dumps(entry, ensure_ascii=False, default=_json_default))

        with open(filename, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _dump_elpo_tree_batch(self, batch: DataProto):
        """
        After supplementing the full_dump of each tree in the current batch with ELPO statistics, write it to jsonl with “one tree per line”.
        """

        elpo_cfg = getattr(self.config.algorithm, "elpo", None)
        dump_dir = getattr(elpo_cfg, "debug_dump_dir", "tree_debug") if elpo_cfg is not None else "tree_debug"
        os.makedirs(dump_dir, exist_ok=True)
        dump_path = os.path.join(dump_dir, "elpo_step_stats.jsonl")

        rewards = batch.batch["token_level_rewards"]      # (B, T)
        advs    = batch.batch["advantages"]               # (B, T)
        resp_ms = batch.batch["response_mask"]            # (B, T)
        B, T = rewards.shape

        ntb = batch.non_tensor_batch
        branch_adv_mat = ntb.get("elpo_branch_adv", None)
        traj_adv_mat   = ntb.get("elpo_traj_adv",   None)
        total_adv_mat  = ntb.get("elpo_total_adv",  None)

        if isinstance(branch_adv_mat, torch.Tensor):
            branch_adv_mat = branch_adv_mat.detach().cpu().numpy()
        if isinstance(traj_adv_mat, torch.Tensor):
            traj_adv_mat = traj_adv_mat.detach().cpu().numpy()
        if isinstance(total_adv_mat, torch.Tensor):
            total_adv_mat = total_adv_mat.detach().cpu().numpy()

        if total_adv_mat is None:
            total_adv_mat = advs.detach().cpu().numpy()
        # ========= 0.  First, calculate the sequence reward for each leaf (equivalent to the outcome reward). =========
        with torch.no_grad():
            leaf_scores = rewards.sum(dim=-1)    # (B,)

        tree_ids    = ntb.get("tree/tree_id",   [None] * B)
        leaf_idxs   = ntb.get("tree/leaf_idx",  list(range(B)))
        node_paths  = ntb.get("tree/node_path", [None] * B)
        is_success  = ntb.get("tree/is_success", [None] * B)
        full_dumps  = ntb.get("tree/full_dump", [None] * B)
        nodes_compact_list = ntb.get("tree/nodes_compact", [None] * B)

        def _to_list(x, fill):
            if isinstance(x, (list, tuple)):
                return list(x)
            if isinstance(x, np.ndarray):
                return list(x)
            return [x] * B if x is not None else [fill] * B

        tree_ids          = _to_list(tree_ids, None)
        leaf_idxs         = _to_list(leaf_idxs, 0)
        node_paths        = _to_list(node_paths, None)
        is_success        = _to_list(is_success, None)
        full_dumps        = _to_list(full_dumps, None)
        nodes_compact_list = _to_list(nodes_compact_list, None)

        # ========= 1. Construct the child nodes/leaf nodes of each tree =========
        # nodes_info[tree_id] = {
        #   "children": {nid -> [child_id, ...]},
        #   "node_leaves": {nid -> set(leaf_idx)},   
        # }
        nodes_info: dict[Any, dict] = {}

        for i in range(B):
            tid = tree_ids[i]
            if tid is None:
                continue
            if tid in nodes_info:
                continue

            nc = nodes_compact_list[i]
            if nc is None:
                continue

            children: dict[int, list[int]] = {}
            node_leaves: dict[int, set[int]] = {}

            for n in nc:
                nid = int(n["node_id"])

                ch_list = n.get("children", [])
                children[nid] = [int(c) for c in ch_list] if ch_list is not None else []

                leafs = n.get("leaf_indices", [])
                if leafs:
                    node_leaves[nid] = set(int(x) for x in leafs)

            nodes_info[tid] = {
                "children": children,
                "node_leaves": node_leaves,
            }

        # ========= 2. First obtain the “leaf trace reward”: (tree_id, leaf_idx) -> R_leaf =========
        leaf_reward: dict[tuple[Any, int], torch.Tensor] = {}
        for i in range(B):
            tid = tree_ids[i]
            if tid is None:
                continue
            lf = int(leaf_idxs[i])
            leaf_reward[(tid, lf)] = leaf_scores[i]

        # ========= 3. Recursively compute the step-wise reward for a node: node_step_reward[(tree_id, node_id)] =========
        # Definition：
        #   - If the node is a leaf: r_t = the average of R_leaf for all leaves covered by this node (in your case, there is typically only one leaf)
        #   - If it is an intermediate node: r_t = the average of r_child for all “direct child nodes”
        node_step_reward: dict[tuple[Any, int], torch.Tensor] = {}

        for tid, info in nodes_info.items():
            children    = info["children"]
            node_leaves = info["node_leaves"]

            memo: dict[int, Optional[torch.Tensor]] = {}

            def get_node_reward(nid: int) -> Optional[torch.Tensor]:
                if nid in memo:
                    return memo[nid]

                ch = children.get(nid, [])
                if not ch:
                    leaf_set = node_leaves.get(nid, set())
                    vals: list[torch.Tensor] = []
                    for lf in leaf_set:
                        v = leaf_reward.get((tid, lf), None)
                        if v is not None:
                            vals.append(v)
                    if not vals:
                        memo[nid] = None
                        return None
                    r = torch.stack(vals).mean()
                    memo[nid] = r
                    node_step_reward[(tid, nid)] = r
                    return r

                child_vals: list[torch.Tensor] = []
                for c in ch:
                    r_c = get_node_reward(int(c))
                    if r_c is not None:
                        child_vals.append(r_c)

                if not child_vals:
                    memo[nid] = None
                    return None

                r = torch.stack(child_vals).mean()
                memo[nid] = r
                node_step_reward[(tid, nid)] = r
                return r

            all_nodes = set(children.keys()) | set(node_leaves.keys())
            for nid in all_nodes:
                get_node_reward(int(nid))

        # ========= 4. Iterate through each sample normally, writing step-wise information back to full_dump. =========

        # Each tree_id should be written on a single line: tree_id -> full_dump(dict)
        treeid2fulldump: dict[str, dict] = {}

        for i in range(B):
            tid  = tree_ids[i]
            path = node_paths[i]
            fd   = full_dumps[i]

            # Skip samples that are not trees or lack full_dump
            if tid is None or path is None or fd is None:
                continue
            # node_path may be a numpy array; convert it to a regular list.
            if isinstance(path, np.ndarray):
                path = path.tolist()

            # Unify leaf_idx to int
            li = int(leaf_idxs[i])

            # full_dump should be a dict (constructed within TreeToolAgent.run_tree)
            if not isinstance(fd, dict):
                try:
                    if isinstance(fd, np.ndarray) and fd.shape == ():
                        fd = fd.item()
                    else:
                        continue
                except Exception:
                    continue

            # Establish a mapping from tree_id to full_dump (to prevent the same tree from being dumped multiple times within a batch).
            if tid not in treeid2fulldump:
                treeid2fulldump[tid] = fd
            else:
                fd = treeid2fulldump[tid]

            # Retrieve the leaf_dump for the corresponding leaf (in TreeToolAgent, it is written by index).
            leaves_list = fd.get("leaves", [])
            if not (0 <= li < len(leaves_list)):
                # Try searching once by the leaf_idx field.
                leaf_dump = None
                for l in leaves_list:
                    if isinstance(l, dict) and int(l.get("leaf_idx", -1)) == li:
                        leaf_dump = l
                        break
                if leaf_dump is None:
                    continue
            else:
                leaf_dump = leaves_list[li]

            # ============= Calculate the ELPO statistics for this leaf node. =============
            mask_row = resp_ms[i]
            spans = _assistant_spans(mask_row)

            # ---- seq-level reward: prioritize leaf_reward[(tree, leaf)] ----
            key_leaf = (tid, li)
            if key_leaf in leaf_reward:
                seq_reward = float(leaf_reward[key_leaf].item())
            else:
                mask_bool = (mask_row > 0)
                seq_reward = rewards[i][mask_bool].sum().item()

            mask_bool = (mask_row > 0)
            if mask_bool.any():
                seq_adv_mean = advs[i][mask_bool].mean().item()
            else:
                seq_adv_mean = 0.0

            steps = []
            tool_rounds = leaf_dump.get("tool_rounds", [])

            if len(path) >= len(spans):
                relevant_nodes = list(path[-len(spans):])
            else:
                relevant_nodes = list(path)

            max_steps = min(len(spans), len(relevant_nodes))

            for k in range(max_steps):
                s, e = spans[k]
                node_id = int(relevant_nodes[k])

                # ---- step_reward: Use the propagated r_t from the tree instead of accumulating token rewards. ----
                rt = node_step_reward.get((tid, node_id), None)
                if rt is not None:
                    step_reward = float(rt.item())
                else:
                    step_reward = rewards[i, s:e].sum().item()

                if e > s:
                    # total / final adv
                    step_adv_total = float(advs[i, s:e].mean().item())

                    # branch-level adv
                    if branch_adv_mat is not None:
                        step_adv_branch = float(branch_adv_mat[i, s:e].mean())
                    else:
                        step_adv_branch = None

                    # traj-level / group adv
                    if traj_adv_mat is not None:
                        step_adv_traj = float(traj_adv_mat[i, s:e].mean())
                    else:
                        step_adv_traj = None
                else:
                    step_adv_total  = 0.0
                    step_adv_branch = None
                    step_adv_traj   = None

                step_rec = {
                    "step_idx": int(k),
                    "node_id": node_id,
                    "token_span": [int(s), int(e)],
                    "step_reward": float(step_reward),
                    "step_adv": float(step_adv_total),
                    "step_adv_total":  float(step_adv_total),
                    "step_adv_branch": step_adv_branch,
                    "step_adv_traj":   step_adv_traj,
                }

                if isinstance(tool_rounds, list) and k < len(tool_rounds):
                    tr = tool_rounds[k]
                    if isinstance(tr, dict):
                        step_rec.update(
                            {
                                "assistant_text": tr.get("assistant_text"),
                                "tool_calls": tr.get("tool_calls"),
                                "tool_responses": tr.get("tool_responses"),
                            }
                        )

                steps.append(step_rec)

            leaf_elpo = {
                "seq_reward": float(seq_reward),
                "seq_adv_mean": float(seq_adv_mean),
                "is_success": (
                    bool(is_success[i]) if is_success[i] is not None else None
                ),
                "steps": steps,
            }
            leaf_dump["elpo"] = leaf_elpo
            fws = ntb.get("tree/self_first_wrong_step", None)
            if fws is not None:
                k = fws[i]
                leaf_dump["self_first_wrong_step"] = None if k is None else int(k)

                if k is not None:
                    kk = int(k)
                    if 1 <= kk <= len(steps):
                        leaf_dump["self_first_wrong_node_id"] = int(steps[kk - 1]["node_id"])
                    else:
                        leaf_dump["self_first_wrong_node_id"] = None

        if treeid2fulldump:
            with open(dump_path, "a", encoding="utf-8") as f:
                for tid, fd in treeid2fulldump.items():
                    line = json.dumps(fd, ensure_ascii=False, default=_json_default)
                    f.write(line + "\n")
        print("[ELPO][dump] writing to:", os.path.abspath(dump_path))


    def _log_elpo_tree_metrics(self, batch: DataProto, metrics: dict):
        """
        Write some monitoring metrics related to trees and ELPO to metrics (which will be displayed in TensorBoard).
        This simultaneously handles:
        1) Overall reward/advantage statistics at the token level
        2) Existing fields like tree/is_success, first_wrong_step
        3) Scalar + histogram data from non_tensor_batch[“elpo_log”] written into compute_elpo_tree_advantage
        """
        if "advantages" not in batch.batch or "token_level_rewards" not in batch.batch:
            return

        advs    = batch.batch["advantages"]
        rewards = batch.batch["token_level_rewards"]
        resp_ms = batch.batch["response_mask"]

        # ====== 1. Overall token statistics ======
        mask = (resp_ms > 0)
        if mask.any():
            adv_vals = advs[mask]
            rew_vals = rewards[mask]

            metrics["elpo/adv/mean"] = float(adv_vals.mean().item())
            metrics["elpo/adv/std"]  = float(adv_vals.std(unbiased=False).item())
            metrics["elpo/reward/mean"] = float(rew_vals.mean().item())
            metrics["elpo/reward/std"]  = float(rew_vals.std(unbiased=False).item())

        ntb = batch.non_tensor_batch

        # ====== 2. success rate / first_wrong_step ======
        if "tree/is_success" in ntb:
            is_succ = ntb["tree/is_success"]
            if not isinstance(is_succ, (list, tuple, np.ndarray)):
                is_succ = list(is_succ)
            succ_arr = np.array([bool(x) for x in is_succ], dtype=np.bool_)
            metrics["elpo/tree/success_rate"] = float(succ_arr.mean())

        # per-trajectory first wrong step
        if "tree/self_first_wrong_step" in ntb:
            fws = list(ntb["tree/self_first_wrong_step"])
            is_succ = list(ntb.get("tree/is_success", [None]*len(fws)))

            fws_vals = [
                float(s) for s, ok in zip(fws, is_succ)
                if (s is not None) and (ok is False)   # 只统计失败轨迹
            ]
            if fws_vals:
                arr = np.array(fws_vals, dtype=np.float32)
                metrics["elpo/tree/self_first_wrong_step/mean"] = float(arr.mean())
                metrics["elpo/tree/self_first_wrong_step/min"]  = float(arr.min())
                metrics["elpo/tree/self_first_wrong_step/max"]  = float(arr.max())

        # ====== 3. Read the elpo_log written by compute_elpo_tree_advantage ======
        elpo_log = ntb.get("elpo_log", None)

        if isinstance(elpo_log, np.ndarray) and elpo_log.dtype == object and elpo_log.size > 0:
            if isinstance(elpo_log[0], dict):
                elpo_log = elpo_log[0]

        if isinstance(elpo_log, dict):
            for k, v in elpo_log.items():
                # *_values is histogram data; the rest are scalars.
                if k.endswith("_values"):
                    arr = np.asarray(v, dtype=np.float32)
                    if arr.size == 0:
                        continue
                    metrics[f"elpo/hist/{k}"] = arr
                else:
                    if isinstance(v, (int, float, np.generic)):
                        metrics[f"elpo/{k}"] = float(v)
                    else:
                        metrics[f"elpo/{k}"] = v

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_model_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # Additionally retain the index as the grouping key
        keep_keys = reward_model_keys | {"index"}

        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - keep_keys

        gen_batch = batch.pop(
            batch_keys=["input_ids", "attention_mask", "position_ids"],
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        if self.async_rollout_mode:
            # Only reward_model_keys and index need to be passed along.
            gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _validate(self):
        print("validate")
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                test_output_gen_batch_padded = self.async_rollout_manager_eval.generate_sequences(
                    test_gen_batch_padded
                )

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # evaluate using reward_function
            if self.val_reward_fn is None:
                raise ValueError("val_reward_fn must be provided for validation.")
            # 保证 test_batch.non_tensor_batch 里一定有 'score'
            if "score" not in test_batch.non_tensor_batch:
                n = len(test_batch.batch)
                # 如果你暂时不在意这个字段，就给个 0 吧
                test_batch.non_tensor_batch["score"] = np.zeros(n, dtype=np.float32)
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            print(f"len reward_extra_infos_dict['reward']: {len(reward_extra_infos_dict['reward'])}")
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)
                    print(f"len reward_extra_infos_dict['{key}']: {len(reward_extra_infos_dict[key])}")

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cfg = omega_conf_to_dataclass(self.config.critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            from verl.experimental.agent_loop import AgentLoopManager, AgentLoopManagerVal


            self.async_rollout_mode = True
            self.async_rollout_manager = AgentLoopManager(
                config=self.config,
                worker_group=self.actor_rollout_wg,
            )

            self.async_rollout_manager_eval = AgentLoopManagerVal(
                config=self.config,
                worker_group=self.actor_rollout_wg,
                async_llm_servers=self.async_rollout_manager.async_llm_servers,
                server_addresses=self.async_rollout_manager.server_addresses,
            )

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)
            if self.use_rm:
                self.rm_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()
            if self.use_rm:
                self.rm_wg.stop_profile()

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            if val_metrics:  # 只有在返回非空 dict 时才 log
                pprint(f"Initial validation metrics: {val_metrics}")
                logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )

                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )
                # 加一个稳定的 index（或者直接用 dataset 提供的 index，如果有的话）
                if "index" not in batch.non_tensor_batch:
                    batch.non_tensor_batch["index"] = np.arange(len(batch.batch), dtype=np.int32)
                gen_batch = self._get_gen_batch(batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                # gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=False) # 在树rollout中不再需要repeat

                is_last_step = self.global_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        if self.reward_fn is None:
                            raise ValueError("A reward_fn is required for REMAX advantage estimation.")

                        with marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            if not self.async_rollout_mode:
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                            else:
                                gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    # TODO: Decouple the DP balancing and mini-batching.
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                used_rollout_reward = False      # 👈 放在 reward/adv 两段外面，adv 里还要用
                reward_extra_infos_dict = {}     # 确保后面 dump / logging 都有这个变量

                with marked_timer("reward", timing_raw, color="yellow"):
                    if "rm_scores" in batch.batch:
                        # ✅ 直接把 rm_scores 当成 token-level reward 用
                        # 要求：rm_scores 的 shape 是 [B, T_resp]，且“只有最后一个有效 token 是非 0”
                        used_rollout_reward = True
                        reward_tensor = batch.batch["rm_scores"]
                        reward_extra_infos_dict = {}  # 如果你在 AgentLoop 里有额外 info，可以在这里填
                    else:
                        # 原来的 PPO 路径不动
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(data=batch, reward_fn=self.reward_fn)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            from verl.utils.debug.metrics import calculate_debug_metrics

                            metrics.update(calculate_debug_metrics(batch))

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref", timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                # compute values
                if self.use_critic:
                    with marked_timer("values", timing_raw, color="cyan"):
                        values = self.critic_wg.compute_values(batch)
                        batch = batch.union(values)

                with marked_timer("adv", timing_raw, color="brown"):
                    if not used_rollout_reward:
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)

                    # ✅ 无论是 rm_scores 还是 reward_fn，都统一到 token_level_scores 上
                    batch.batch["token_level_scores"] = reward_tensor

                    if reward_extra_infos_dict:
                        batch.non_tensor_batch.update(
                            {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                        )

                    if self.config.algorithm.use_kl_in_reward:
                        batch, kl_metrics = apply_kl_penalty(
                            batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                        )
                        metrics.update(kl_metrics)
                    else:
                        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                    norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                    batch = compute_advantage(
                        batch,
                        adv_estimator=self.config.algorithm.adv_estimator,
                        gamma=self.config.algorithm.gamma,
                        lam=self.config.algorithm.lam,
                        num_repeat=self.config.actor_rollout_ref.rollout.n,
                        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        config=self.config.algorithm,
                    )
                    # ========= Dynamic Sampling (DAPO-style + 全对/全错过滤) =========
                    if getattr(self.config.algorithm, "filter_groups", None) is not None \
                    and self.config.algorithm.filter_groups.enable:

                        metric_name = self.config.algorithm.filter_groups.metric
                        # 1) 先根据 metric_name 取每条轨迹的“序列指标”（一条 response → 一个标量）
                        if metric_name == "seq_final_reward":
                            # 用最终 reward（token_level_rewards 之和）
                            metric_vec = batch.batch["token_level_rewards"].sum(dim=-1).detach().cpu().numpy()
                        elif metric_name == "seq_reward":
                            # 用原始 score（token_level_scores 之和）
                            metric_vec = batch.batch["token_level_scores"].sum(dim=-1).detach().cpu().numpy()
                        else:
                            # 例如你现在配置的是 metric="acc"，假设 reward_fn 已经把 acc 写到 non_tensor_batch 里
                            if metric_name not in batch.non_tensor_batch:
                                raise ValueError(
                                    f"filter_groups.metric={metric_name} not found in non_tensor_batch. "
                                    f"Available keys: {list(batch.non_tensor_batch.keys())}"
                                )
                            metric_vec = np.array(batch.non_tensor_batch[metric_name], dtype=float)

                        uids = batch.non_tensor_batch["uid"]

                        # 2) 按 prompt 分组：同一个 uid 的多条 rollout 放在一起
                        prompt_uid2vals: dict[str, list[float]] = defaultdict(list)
                        prompt_uid2idxs: dict[str, list[int]] = defaultdict(list)
                        for i, (uid, val) in enumerate(zip(uids, metric_vec, strict=False)):
                            prompt_uid2vals[uid].append(float(val))
                            prompt_uid2idxs[uid].append(i)

                        kept_uids: list[str] = []
                        dropped_info: list[tuple[str, str, list[float]]] = []

                        for uid, vals in prompt_uid2vals.items():
                            arr = np.asarray(vals, dtype=float)

                            all_correct = np.all(arr >= 1.0 - 1e-6)
                            all_wrong   = np.all(arr <= 0.0 + 1e-6)
                            std = float(np.std(arr))

                            if all_correct:
                                dropped_info.append((uid, "all_correct", arr.tolist()))
                                continue
                            if all_wrong:
                                dropped_info.append((uid, "all_wrong", arr.tolist()))
                                continue
                            if std < 1e-6 and len(arr) > 1:
                                dropped_info.append((uid, "std_zero", arr.tolist()))
                                continue

                            kept_uids.append(uid)

                        kept_indices: list[int] = []
                        for uid in kept_uids:
                            kept_indices.extend(prompt_uid2idxs[uid])

                        total_groups = len(prompt_uid2vals)
                        num_kept     = len(kept_uids)
                        num_dropped  = total_groups - num_kept

                        metrics["elpo/filter/num_prompt_groups"]   = float(total_groups)
                        metrics["elpo/filter/num_prompt_kept"]     = float(num_kept)
                        metrics["elpo/filter/num_prompt_dropped"]  = float(num_dropped)
                        metrics["elpo/filter/drop_all_correct"] = float(
                            sum(1 for _, reason, _ in dropped_info if reason == "all_correct")
                        )
                        metrics["elpo/filter/drop_all_wrong"] = float(
                            sum(1 for _, reason, _ in dropped_info if reason == "all_wrong")
                        )
                        metrics["elpo/filter/drop_std_zero"] = float(
                            sum(1 for _, reason, _ in dropped_info if reason == "std_zero")
                        )

                        if self.global_steps <= 50:
                            print(f"[DynamicSampling] step={self.global_steps} "
                                f"groups={total_groups}, kept={num_kept}, dropped={num_dropped}")
                            for uid, reason, vals in dropped_info[:10]:  # 最多打印前 10 条
                                print(f"  drop uid={uid}, reason={reason}, vals={vals}")

                        if len(kept_indices) == 0:
                            metrics["elpo/filter/skip_update_all_dropped"] = 1.0
                            logger.log(data=metrics, step=self.global_steps)
                            progress_bar.update(1)
                            self.global_steps += 1
                            continue
                        else:
                            batch = batch[kept_indices]

                if self.config.algorithm.adv_estimator == AdvantageEstimator.ELPO:

                    self._log_elpo_tree_metrics(batch, metrics)

                    elpo_cfg = getattr(self.config.algorithm, "elpo", None)
                    if elpo_cfg is not None and getattr(elpo_cfg, "debug_dump_tree_stats", False):
                        with marked_timer("elpo_dump", timing_raw, color="magenta"):
                            self._dump_elpo_tree_batch(batch)
                # update critic
                if self.use_critic:
                    with marked_timer("update_critic", timing_raw, color="pink"):
                        critic_output = self.critic_wg.update_critic(batch)
                    critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                    metrics.update(critic_output_metrics)

                # implement critic warmup
                if self.config.trainer.critic_warmup <= self.global_steps:
                    # update actor
                    with marked_timer("update_actor", timing_raw, color="red"):
                        batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                        actor_output = self.actor_rollout_wg.update_actor(batch)
                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    metrics.update(actor_output_metrics)

                # Log rollout generations if enabled
                rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                if rollout_data_dir:
                    with marked_timer("dump_rollout_generations", timing_raw, color="green"):
                        inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                        outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                        scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                        sample_gts = [
                            item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None)
                            for item in batch
                        ]

                        if "request_id" in batch.non_tensor_batch:
                            reward_extra_infos_dict.setdefault(
                                "request_id",
                                batch.non_tensor_batch["request_id"].tolist(),
                            )

                        self._dump_generations(
                            inputs=inputs,
                            outputs=outputs,
                            gts=sample_gts,
                            scores=scores,
                            reward_extra_infos_dict=reward_extra_infos_dict,
                            dump_path=rollout_data_dir,
                        )

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                # Check if the conditions for saving a checkpoint are met.
                # The conditions include a mandatory condition (1) and
                # one of the following optional conditions (2/3/4):
                # 1. The save frequency is set to a positive value.
                # 2. It's the last training step.
                # 3. The current step number is a multiple of the save frequency.
                # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
