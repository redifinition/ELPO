#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2024 Bytedance
# Licensed under the Apache License, Version 2.0

import asyncio
import copy
import json
import logging
import os
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    AgentLoopMetrics,
    register,
)
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.tools.schemas import ToolResponse
from verl.tools.utils.tool_registry import initialize_tools_from_config
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

# ---------------------------------------------------------------------
# Lightweight tree header (no full trajectory; used for training/credit)
# ---------------------------------------------------------------------
@dataclass
class _TreeLeafLite:
    leaf_idx: int
    tool_calls: int
    is_success: bool
    avg_entropy: float
    reward: Optional[float] = None


@dataclass
class _TreeHeaderLite:
    tree_id: str
    num_leaves: int
    leaves: List[_TreeLeafLite] = field(default_factory=list)
    # Extra attribution info: representative wrong leaf / wrong tool step
    first_wrong_leaf_idx: Optional[int] = None
    first_wrong_step: Optional[int] = None
    first_wrong_node_id: Optional[int] = None

    def to_json(self) -> Dict[str, Any]:
        data = {
            "tree_id": self.tree_id,
            "num_leaves": self.num_leaves,
            "leaves": [
                {
                    "leaf_idx": l.leaf_idx,
                    "tool_calls": l.tool_calls,
                    "is_success": l.is_success,
                    "avg_entropy": l.avg_entropy,
                }
                for l in self.leaves
            ],
        }
        if self.first_wrong_leaf_idx is not None:
            data["first_wrong_leaf_idx"] = self.first_wrong_leaf_idx
        if self.first_wrong_step is not None:
            data["first_wrong_step"] = self.first_wrong_step
        if self.first_wrong_node_id is not None:
            data["first_wrong_node_id"] = self.first_wrong_node_id
        return data


# =========================================================
# TreeToolAgent: align ToolAgentLoop tool flow + tree policy
# =========================================================
@register("tree_tool_agent")
class TreeToolAgent(AgentLoopBase):
    @classmethod
    def init_class(cls, config, tokenizer, processor, **kwargs):
        if getattr(cls, "_class_initialized", False):
            return
        cls._class_initialized = True
        logger.info("Performing class-level TreeToolAgent initialization")

        # Same initialization as ToolAgentLoop
        cls.tokenizer = tokenizer
        cls.processor = processor

        mt = config.actor_rollout_ref.rollout.multi_turn
        cls.max_user_turns = mt.max_user_turns
        cls.max_assistant_turns = mt.max_assistant_turns
        cls.max_parallel_calls = mt.max_parallel_calls
        cls.max_tool_response_length = mt.max_tool_response_length
        cls.tool_response_truncate_side = mt.tool_response_truncate_side

        ag = config.actor_rollout_ref.rollout.agent

        tool_config_path = mt.tool_config_path
        tool_list = initialize_tools_from_config(tool_config_path) if tool_config_path else []
        cls.tools = {tool.name: tool for tool in tool_list}
        cls.tool_schemas = [
            tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list
        ]
        cls.tool_parser = ToolParser.get_tool_parser(mt.format, cls.tokenizer)

        cls.apply_chat_template_kwargs = config.data.get("apply_chat_template_kwargs", {})
        cls.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        cls.response_length = config.actor_rollout_ref.rollout.response_length
        cls.system_prompt = tokenizer.apply_chat_template(
            [{}], add_generation_prompt=False, tokenize=True, **cls.apply_chat_template_kwargs
        )

        # Tree hyperparameters
        cls.tree_N_total = int(getattr(ag, "tree_N_total", 16))
        cls.tree_N_initial = int(getattr(ag, "tree_N_initial", 4))
        cls.tree_X_min = int(getattr(ag, "tree_X_min", 2))
        cls.tree_X_max = int(getattr(ag, "tree_X_max", 6))
        cls.tree_beta = float(getattr(ag, "tree_beta", 5.0))
        cls.tree_N_initial_mode = str(getattr(ag, "tree_N_initial_mode", "until_first_wrong"))
        cls.tree_early_stop_on_first_success = bool(getattr(ag, "tree_early_stop_on_first_success", False))
        cls.tree_max_branches_per_pivot = int(getattr(ag, "tree_max_branches_per_pivot", 5))
        # Compatibility: head_k / tree_head_k; top_logprobs / tree_top_logprobs
        cls.tree_head_k = int(getattr(ag, "head_k", getattr(ag, "tree_head_k", 16)))
        cls.tree_top_logprobs = int(getattr(ag, "top_logprobs", getattr(ag, "tree_top_logprobs", 0)))
        cls.debug_dump_tree = bool(getattr(config.algorithm.elpo, "debug_dump_tree_stats", False))

    # ------------------------------------------------------
    # Tool execution (mostly identical to ToolAgentLoop)
    # ------------------------------------------------------
    async def _call_tool(self, tool_call: FunctionCall, tools_kwargs: dict[str, Any]) -> ToolResponse:
        tool, instance_id = None, None
        try:
            tool_name = tool_call.name
            tool_args = json.loads(tool_call.arguments)
            tool = self.tools[tool_name]
            kwargs = tools_kwargs.get(tool_name, {})
            instance_id, _ = await tool.create(create_kwargs=kwargs.get("create_kwargs", {}))
            tool_execution_response, _, _ = await tool.execute(instance_id, tool_args)
        except Exception as e:
            logger.warning(f"Error when executing tool: {e}")
            return ToolResponse(text=f"Error when executing tool: {e}")
        finally:
            if tool and instance_id:
                await tool.release(instance_id)

        tool_response_text = getattr(tool_execution_response, "text", None)
        if tool_response_text and len(tool_response_text) > self.max_tool_response_length:
            if self.tool_response_truncate_side == "left":
                tool_response_text = tool_response_text[: self.max_tool_response_length] + "...(truncated)"
            elif self.tool_response_truncate_side == "right":
                tool_response_text = "(truncated)..." + tool_response_text[-self.max_tool_response_length:]
            else:
                half = self.max_tool_response_length // 2
                tool_response_text = (
                    tool_response_text[:half]
                    + "...(truncated)..."
                    + tool_response_text[-half:]
                )

        tool_response_kwargs = {"text": tool_response_text}
        for attr in ["image", "video"]:
            if hasattr(tool_execution_response, attr):
                val = getattr(tool_execution_response, attr)
                if val is not None:
                    tool_response_kwargs[attr] = val
        return ToolResponse(**tool_response_kwargs)

    # ------------------------------------------------------
    # Single-leaf rollout: keep behavior aligned with ToolAgentLoop.run
    # ------------------------------------------------------
    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        out, stats, _ = await self._rollout_once(sampling_params, **kwargs)
        # Tag some fields even in single-leaf mode
        out.extra_fields["tree/tree_id"] = uuid4().hex
        out.extra_fields["tree/leaf_idx"] = 0
        out.extra_fields["tree/tool_calls"] = int(stats.get("tool_calls_total", stats["tool_calls"]))
        out.extra_fields["tree/avg_entropy_overall"] = float(stats["avg_entropy"])
        return out

    # ------------------------------------------------------
    # Tree rollout main logic
    # ------------------------------------------------------
    @rollout_trace_op
    async def run_tree(
        self,
        sampling_params: dict[str, Any],
        is_success_fn,
        **kwargs,
    ) -> List[AgentLoopOutput]:
        tree_id = uuid4().hex
        N_total = int(self.tree_N_total)

        leaves: List[AgentLoopOutput] = []
        header = _TreeHeaderLite(tree_id=tree_id, num_leaves=N_total)
        leaf_stats: Dict[int, Dict[str, Any]] = {}
        leaf_traces: Dict[int, Dict[str, Any]] = {}
        tree_nodes: List[Dict[str, Any]] = []
        root_id = 0
        tree_nodes.append({
            "node_id": root_id,
            "parent_id": None,
            "round_idx": None,
            "assistant_text": None,
            "tool_calls": [],
            "tool_responses": [],
            "leaf_indices": [],
        })
        leaf_paths: Dict[int, List[int]] = {}
        # (root leaf idx, round_idx in root leaf) -> node_id
        root_leaf_round_to_node: Dict[Tuple[int, int], int] = {}

        used = 0
        H_q: Optional[float] = None  # Reference entropy (H_root of the first valid rollout)

        # NEW: buffer 3 irrecoverable failures, then choose 1 for tree search; clear buffer after choosing
        failed_buffer: List[Tuple[int, AgentLoopOutput, Dict[str, Any], Dict[str, Any]]] = []
        buffer_size = 3

        while used < N_total:
            pivot_pack: Optional[Tuple[int, AgentLoopOutput, Dict[str, Any], Dict[str, Any]]] = None

            # Root stage: run full rollouts until we select a pivot or exhaust budget
            while used < N_total:
                out, stats, trace = await self._rollout_once(sampling_params, **kwargs)
                is_ok = await self._is_success_safe(is_success_fn, out, kwargs)

                idx = used
                leaf_stats[idx] = stats
                leaf_traces[idx] = trace
                total_calls = int(stats.get("tool_calls_total", stats["tool_calls"]))
                avg_H = float(stats["avg_entropy"])

                # Set H_q once from the first valid rollout's H_root (fallback to avg_entropy)
                if H_q is None and not stats.get("hit_limit", False):
                    H_root_val = stats.get("H_root", None)
                    if H_root_val is not None:
                        H_q = float(H_root_val)
                    else:
                        H_q = float(stats["avg_entropy"])
                        logger.warning(
                            f"[tree] H_root missing, fallback H_q to avg_entropy={H_q:.6f}"
                        )

                header.leaves.append(
                    _TreeLeafLite(
                        leaf_idx=idx,
                        tool_calls=total_calls,
                        is_success=is_ok,
                        avg_entropy=avg_H,
                        reward=float(out.reward_score) if out.reward_score is not None else None,
                    )
                )
                self._annotate_tree_tags(out, tree_id, idx, stats, is_ok)
                leaves.append(out)
                used += 1

                node_path = self._integrate_leaf_nodes(
                    leaf_idx=idx,
                    trace=trace,
                    tree_nodes=tree_nodes,
                    base_parent_id=root_id,
                    base_path=[root_id],
                    record_root_rounds=True,
                    root_leaf_round_to_node=root_leaf_round_to_node,
                )
                leaf_paths[idx] = node_path
                leaves[-1].extra_fields["tree/node_path"] = node_path

                # Buffer irrecoverable failures (non-hit_limit), and only pivot when buffer is full
                if not is_ok:
                    hit_limit = bool(stats.get("hit_limit", False))
                    if not hit_limit:
                        failed_buffer.append((idx, out, stats, trace))

                        # Select pivot when buffer has 3 failures, choose by max ΔH
                        if len(failed_buffer) >= buffer_size:
                            def _delta_h(item):
                                _, _, s, _ = item
                                return float(s["avg_entropy"]) - float(s["H_root"])

                            pivot_pack = max(failed_buffer, key=_delta_h)
                            failed_buffer.clear()

                            # Record representative wrong leaf as the selected pivot (if not set)
                            if header.first_wrong_leaf_idx is None:
                                header.first_wrong_leaf_idx = pivot_pack[0]
                            break

                    # hit_limit failures are recorded as leaves but never used as pivots
                    continue

                continue

            if used >= N_total:
                break

            if pivot_pack is None:
                continue

            # Bisect stage: binary search tool rounds in pivot leaf to find first all-wrong node
            pivot_idx, pivot_out, pivot_stats, pivot_trace = pivot_pack
            splits = pivot_trace.get("splits", [])
            K_rounds = len(splits)

            if K_rounds == 0:
                continue

            L, R = 1, K_rounds
            first_wrong_step_local: Optional[int] = None

            # Pivot-level branch budget and hard cut flag
            max_branches = self.tree_max_branches_per_pivot
            pivot_new_leaf_cnt = 0
            pivot_seen_success = False
            hard_cut = False

            while L <= R and used < N_total:
                m = (L + R) // 2

                # Compute prefix turns to respect global turn limits
                prounds = pivot_trace.get("tool_rounds", []) or []
                prefix_assistant_turns = min(m, len(prounds))
                prefix_user_turns = 0
                for j in range(min(m, len(prounds))):
                    if prounds[j].get("tool_len", 0) > 0:
                        prefix_user_turns += 1

                (
                    pref_prompt_ids,
                    pref_img,
                    pref_used_tools,
                    pref_resp_mask,
                    pref_resp_lps,
                ) = splits[m - 1]

                # Find the node id on pivot leaf for round m-1, as the prefix node
                prefix_node_id = root_leaf_round_to_node.get((pivot_idx, m - 1), root_id)
                prefix_path = leaf_paths.get(pivot_idx, [root_id])
                if prefix_node_id in prefix_path:
                    cut_pos = prefix_path.index(prefix_node_id)
                    prefix_path = prefix_path[: cut_pos + 1]
                else:
                    prefix_path = [root_id]

                prounds = pivot_trace["tool_rounds"]
                assert len(prounds) >= m, f"pivot leaf has only {len(prounds)} rounds, but m={m}"
                round_m = prounds[m - 1]

                # Require entropy_per_step
                ent_m = round_m.get("entropy_per_step", None)
                assert ent_m is not None and len(ent_m) > 0, f"missing entropy_per_step at m={m}"
                H_m = float(sum(ent_m) / len(ent_m))

                # H_q must be set from H_root before bisect stage
                assert H_q is not None, "H_q should have been set from H_root before bisect stage"
                Hq_val = float(H_q)

                X_raw = self._x_from_entropy(
                    H=H_m,
                    X_min=self.tree_X_min,
                    X_max=self.tree_X_max,
                    beta=self.tree_beta,
                    H_q=Hq_val,
                )
                remaining_budget = N_total - used
                X_m = min(X_raw, remaining_budget)

                if X_m <= 0:
                    break

                any_success = False

                # If configured, keep serial semantics
                if self.tree_early_stop_on_first_success:
                    for _ in range(X_m):
                        out_b, stats_b, trace_b = await self._rollout_once(
                            sampling_params,
                            start_prompt_ids=pref_prompt_ids,
                            start_image_data=pref_img,
                            prefix_tool_calls=int(pref_used_tools),
                            prefix_user_turns=prefix_user_turns,
                            prefix_assistant_turns=prefix_assistant_turns,
                            start_response_mask=pref_resp_mask,
                            start_response_logprobs=pref_resp_lps,
                            **kwargs,
                        )
                        is_ok_b = await self._is_success_safe(is_success_fn, out_b, kwargs)

                        idx_b = used
                        leaf_stats[idx_b] = stats_b
                        leaf_traces[idx_b] = trace_b
                        total_calls_b = int(stats_b.get("tool_calls_total", stats_b["tool_calls"]))
                        avg_H_b = float(stats_b["avg_entropy"])

                        header.leaves.append(
                            _TreeLeafLite(
                                leaf_idx=idx_b,
                                tool_calls=total_calls_b,
                                is_success=is_ok_b,
                                avg_entropy=avg_H_b,
                                reward=float(out_b.reward_score) if out_b.reward_score is not None else None,
                            )
                        )
                        self._annotate_tree_tags(out_b, tree_id, idx_b, stats_b, is_ok_b)
                        leaves.append(out_b)
                        used += 1

                        node_path_b = self._integrate_leaf_nodes(
                            leaf_idx=idx_b,
                            trace=trace_b,
                            tree_nodes=tree_nodes,
                            base_parent_id=prefix_node_id,
                            base_path=prefix_path,
                            record_root_rounds=False,
                            root_leaf_round_to_node=None,
                        )
                        leaf_paths[idx_b] = node_path_b
                        leaves[-1].extra_fields["tree/node_path"] = node_path_b

                        pivot_new_leaf_cnt += 1
                        if is_ok_b:
                            pivot_seen_success = True

                        if (
                            max_branches > 0
                            and pivot_new_leaf_cnt >= max_branches
                            and not pivot_seen_success
                        ):
                            hard_cut = True

                        if is_ok_b:
                            any_success = True
                            if self.tree_early_stop_on_first_success:
                                break

                        if used >= N_total or hard_cut:
                            break

                    if hard_cut:
                        break

                # Otherwise run X_m rollouts in parallel
                else:
                    tasks = []
                    for _ in range(X_m):
                        tasks.append(
                            asyncio.create_task(
                                self._rollout_once(
                                    sampling_params,
                                    start_prompt_ids=pref_prompt_ids,
                                    start_image_data=pref_img,
                                    prefix_tool_calls=int(pref_used_tools),
                                    prefix_user_turns=prefix_user_turns,
                                    prefix_assistant_turns=prefix_assistant_turns,
                                    start_response_mask=pref_resp_mask,
                                    start_response_logprobs=pref_resp_lps,
                                    **kwargs,
                                )
                            )
                        )

                    results = await asyncio.gather(*tasks, return_exceptions=False)

                    for out_b, stats_b, trace_b in results:
                        is_ok_b = await self._is_success_safe(is_success_fn, out_b, kwargs)

                        idx_b = used
                        leaf_stats[idx_b] = stats_b
                        leaf_traces[idx_b] = trace_b
                        total_calls_b = int(stats_b.get("tool_calls_total", stats_b["tool_calls"]))
                        avg_H_b = float(stats_b["avg_entropy"])

                        header.leaves.append(_TreeLeafLite(idx_b, total_calls_b, is_ok_b, avg_H_b))
                        self._annotate_tree_tags(out_b, tree_id, idx_b, stats_b, is_ok_b)
                        leaves.append(out_b)
                        used += 1

                        node_path_b = self._integrate_leaf_nodes(
                            leaf_idx=idx_b,
                            trace=trace_b,
                            tree_nodes=tree_nodes,
                            base_parent_id=prefix_node_id,
                            base_path=prefix_path,
                            record_root_rounds=False,
                            root_leaf_round_to_node=None,
                        )
                        leaf_paths[idx_b] = node_path_b
                        leaves[-1].extra_fields["tree/node_path"] = node_path_b

                        pivot_new_leaf_cnt += 1
                        if is_ok_b:
                            pivot_seen_success = True
                        if (
                            max_branches > 0
                            and pivot_new_leaf_cnt >= max_branches
                            and not pivot_seen_success
                        ):
                            hard_cut = True

                        if is_ok_b:
                            any_success = True

                        if used >= N_total or hard_cut:
                            break

                    if hard_cut:
                        break

                # any_success=False means all leaves expanded from anchor m are wrong.
                if any_success:
                    L = m + 1
                else:
                    first_wrong_step_local = m
                    R = m - 1

            # If hard-cut triggered, abandon searching first_wrong_step on this pivot and return to root stage
            if hard_cut:
                continue

        # Build compact node structure (always computed, low overhead)
        parent_map: Dict[int, Optional[int]] = {}
        for node in tree_nodes:
            nid = node["node_id"]
            pid = node.get("parent_id")
            parent_map[nid] = pid if pid is not None else None

        children_map: Dict[Optional[int], List[int]] = defaultdict(list)
        for nid, pid in parent_map.items():
            children_map[pid].append(nid)

        depth_map: Dict[int, int] = {}
        q: deque[Tuple[int, int]] = deque()
        for nid, pid in parent_map.items():
            if pid is None:
                depth_map[nid] = 0
                q.append((nid, 0))

        while q:
            u, d = q.popleft()
            for v in children_map.get(u, []):
                if v in depth_map:
                    continue
                depth_map[v] = d + 1
                q.append((v, d + 1))

        branch_group_root: Dict[int, Optional[int]] = {}

        def dfs_assign(node_id: int, current_group_root: Optional[int]):
            branch_group_root[node_id] = current_group_root
            childs = children_map.get(node_id, [])
            if len(childs) > 1:
                for c in childs:
                    dfs_assign(c, c)
            else:
                for c in childs:
                    dfs_assign(c, current_group_root)

        for nid, pid in parent_map.items():
            if pid is None:
                dfs_assign(nid, None)

        compact_nodes = []
        for node in tree_nodes:
            nid = node["node_id"]
            compact_nodes.append(
                {
                    "node_id": nid,
                    "parent_id": node["parent_id"],
                    "leaf_indices": node.get("leaf_indices", []),
                    "children": children_map.get(nid, []),
                    "depth": depth_map.get(nid, 0),
                    "branch_group_root": branch_group_root.get(nid, None),
                }
            )

        # Refine first_wrong_step using global outcomes
        node_succ: Dict[int, int] = defaultdict(int)
        node_fail: Dict[int, int] = defaultdict(int)

        any_success_global = False
        any_fail_global = False

        for idx, out in enumerate(leaves):
            is_ok = out.extra_fields.get("tree/is_success")
            if is_ok is None:
                continue
            path = leaf_paths.get(idx)
            if path is None:
                continue

            if is_ok:
                any_success_global = True
            else:
                any_fail_global = True

            for nid in path:
                if is_ok:
                    node_succ[nid] += 1
                else:
                    node_fail[nid] += 1

        # For each failed leaf, find its own first-wrong node
        leaf_first_wrong_step: Dict[int, Optional[int]] = {}
        leaf_first_wrong_node: Dict[int, Optional[int]] = {}

        if any_fail_global:
            for leaf_idx, out in enumerate(leaves):
                is_ok = out.extra_fields.get("tree/is_success")
                if is_ok is None or is_ok:
                    leaf_first_wrong_step[leaf_idx] = None
                    leaf_first_wrong_node[leaf_idx] = None
                    continue

                path = leaf_paths.get(leaf_idx)
                if path is None or len(path) <= 1:
                    leaf_first_wrong_step[leaf_idx] = None
                    leaf_first_wrong_node[leaf_idx] = None
                    continue

                fw_step = None
                fw_node = None

                if any_success_global:
                    # Normal case: there exist success leaves
                    for step_idx in range(1, len(path)):  # skip root
                        nid = path[step_idx]
                        fails = node_fail.get(nid, 0)
                        succs = node_succ.get(nid, 0)
                        if fails == 0 or succs > 0:
                            continue

                        parent = parent_map.get(nid, None)
                        if parent is None:
                            continue
                        parent_succs = node_succ.get(parent, 0)
                        if parent_succs == 0:
                            continue

                        fw_step = step_idx
                        fw_node = nid
                        break
                else:
                    # Special case: all leaves are failures
                    for step_idx in range(1, len(path)):  # skip root
                        nid = path[step_idx]
                        fails = node_fail.get(nid, 0)
                        succs = node_succ.get(nid, 0)
                        if fails == 0:
                            continue
                        if succs > 0:
                            continue
                        if len(children_map.get(nid, [])) < 2:
                            continue

                        fw_step = step_idx
                        fw_node = nid
                        break

                leaf_first_wrong_step[leaf_idx] = fw_step
                leaf_first_wrong_node[leaf_idx] = fw_node

        # Write representative first_wrong_* into header
        rep_leaf = header.first_wrong_leaf_idx
        if rep_leaf is not None:
            header.first_wrong_step = leaf_first_wrong_step.get(rep_leaf)
            header.first_wrong_node_id = leaf_first_wrong_node.get(rep_leaf)
        else:
            rep_leaf = None
            for idx, out in enumerate(leaves):
                is_ok = out.extra_fields.get("tree/is_success")
                if is_ok is False:
                    rep_leaf = idx
                    break
            if rep_leaf is not None:
                header.first_wrong_leaf_idx = rep_leaf
                header.first_wrong_step = leaf_first_wrong_step.get(rep_leaf)
                header.first_wrong_node_id = leaf_first_wrong_node.get(rep_leaf)

        header_json = header.to_json()
        if leaves:
            leaves[0].extra_fields["tree/header"] = header_json
            leaves[0].extra_fields["tree/first_wrong_leaf_idx"] = header.first_wrong_leaf_idx
            leaves[0].extra_fields["tree/first_wrong_step"] = header.first_wrong_step
            leaves[0].extra_fields["tree/first_wrong_node_id"] = header.first_wrong_node_id
            leaves[0].extra_fields["tree/nodes_compact"] = compact_nodes

        for leaf_idx, out in enumerate(leaves):
            out.extra_fields["tree/first_wrong_leaf_idx"] = header.first_wrong_leaf_idx
            out.extra_fields["tree/first_wrong_step"] = header.first_wrong_step
            out.extra_fields["tree/first_wrong_node_id"] = header.first_wrong_node_id

            # Per-leaf first wrong info (used by ELC)
            out.extra_fields["tree/self_first_wrong_step"] = leaf_first_wrong_step.get(leaf_idx)
            out.extra_fields["tree/self_first_wrong_node_id"] = leaf_first_wrong_node.get(leaf_idx)

        # Full dump in debug mode, otherwise compact dump
        if self.debug_dump_tree:
            full_dump = {
                "tree_id": header.tree_id,
                "header": header_json,
                "nodes": tree_nodes,
                "leaves": [
                    self._build_leaf_dump(
                        leaf_idx=i,
                        out=leaves[i],
                        stats=leaf_stats.get(i, {}),
                        trace=leaf_traces.get(i, {}),
                        is_success=leaves[i].extra_fields.get("tree/is_success"),
                        node_path=leaf_paths.get(i),
                    )
                    for i in range(len(leaves))
                ],
            }
            for out in leaves:
                out.extra_fields["tree/full_dump"] = full_dump
        else:
            compact_dump = {
                "tree_id": header.tree_id,
                "header": header_json,
                "nodes_compact": compact_nodes,
            }
            for out in leaves:
                out.extra_fields["tree/full_dump"] = compact_dump

        return leaves

    # ======================================================
    # Internal rollout helpers
    # ======================================================
    async def _is_success_safe(self, is_success_fn, out: AgentLoopOutput, kwargs: Dict[str, Any]) -> bool:
        try:
            return bool(await is_success_fn(out, kwargs))
        except Exception as e:
            logger.warning(f"is_success_fn failed: {e}")
            return False

    def _x_from_entropy(self, H: float, X_min: int, X_max: int, beta: float, H_q: float = 0.0) -> int:
        import math as _m
        sig = 1 / (1 + _m.exp(-beta * (H - H_q)))
        return int(round(X_min + (X_max - X_min) * sig))

    # ------------------------------------------------------
    # One rollout
    # ------------------------------------------------------
    async def _rollout_once(
        self,
        sampling_params: dict[str, Any],
        *,
        start_prompt_ids: Optional[List[int]] = None,
        start_image_data: Optional[List[Any]] = None,
        prefix_tool_calls: int = 0,
        prefix_user_turns: int = 0,
        prefix_assistant_turns: int = 0,
        **kwargs,
    ) -> Tuple[AgentLoopOutput, Dict[str, Any], Dict[str, Any]]:
        messages = list(kwargs["raw_prompt"])
        image_data = copy.deepcopy(kwargs.get("multi_modal_data", {}).get("image", None))
        if start_image_data is not None:
            image_data = copy.deepcopy(start_image_data)

        metrics: Dict[str, float] = {}
        request_id = uuid4().hex

        processor = self.processor
        tokenizer = self.tokenizer
        tool_parser = self.tool_parser
        server_generate = self.server_manager.generate
        max_user_turns = self.max_user_turns
        max_assistant_turns = self.max_assistant_turns
        response_length = self.response_length
        system_prompt_len = len(self.system_prompt)
        tree_top_logprobs = self.tree_top_logprobs if getattr(self, "tree_top_logprobs", 0) else 0

        # Build/continue prompt_ids
        if start_prompt_ids is not None:
            prompt_ids = list(start_prompt_ids)
        else:
            if processor is not None:
                raw_prompt = await self.loop.run_in_executor(
                    None,
                    lambda: processor.apply_chat_template(
                        messages,
                        tools=self.tool_schemas,
                        add_generation_prompt=True,
                        tokenize=False,
                        **self.apply_chat_template_kwargs,
                    ),
                )
                model_inputs = processor(text=[raw_prompt], images=image_data, return_tensors="pt")
                prompt_ids = model_inputs.pop("input_ids").squeeze(0).tolist()
            else:
                prompt_ids = await self.loop.run_in_executor(
                    None,
                    lambda: tokenizer.apply_chat_template(
                        messages,
                        tools=self.tool_schemas,
                        add_generation_prompt=True,
                        tokenize=True,
                        **self.apply_chat_template_kwargs,
                    ),
                )

        # If continuing from a middle node, accept existing response_mask / response_logprobs
        start_response_mask = kwargs.get("start_response_mask")
        start_response_logprobs = kwargs.get("start_response_logprobs")

        if start_response_mask is not None:
            response_mask: List[int] = list(start_response_mask)
        else:
            response_mask = []

        if start_response_logprobs is not None:
            response_logprobs: List[float] = list(start_response_logprobs)
        else:
            response_logprobs = []

        tools_kwargs = kwargs.get("tools_kwargs", {})
        user_turns, assistant_turns = 0, 0
        tool_calls_total_new = 0
        splits = []
        tool_rounds: List[Dict[str, Any]] = []

        # Only the root full rollout records splits for later bisect
        building_splits = (start_prompt_ids is None)

        hit_limit = False  # Whether we stop due to any limit

        while True:
            if max_assistant_turns and (prefix_assistant_turns + assistant_turns) >= max_assistant_turns:
                hit_limit = True
                break
            if max_user_turns and (prefix_user_turns + user_turns) >= max_user_turns:
                hit_limit = True
                break

            # 1) Generate LLM tokens (request logprobs if configured)
            with simple_timer("generate_sequences", metrics):
                sp = dict(sampling_params)

                # Remove top_logprobs to avoid passing into SamplingParams
                if "top_logprobs" in sp:
                    sp.pop("top_logprobs")

                # If tree_top_logprobs is set, request token-level logprobs
                if tree_top_logprobs > 0:
                    sp["logprobs"] = int(tree_top_logprobs)

                output = await server_generate(
                    request_id=request_id,
                    prompt_ids=prompt_ids,
                    sampling_params=sp,
                    image_data=image_data,
                )

            entropies_step = output.entropies
            response_ids_step = output.token_ids
            step_len = len(response_ids_step)

            prompt_ids.extend(response_ids_step)
            response_mask.extend([1] * step_len)
            if output.log_probs:
                response_logprobs.extend(output.log_probs)
            assistant_turns += 1

            # Decode assistant text only for debug dumping
            if self.debug_dump_tree:
                try:
                    assistant_text = tokenizer.decode(response_ids_step, skip_special_tokens=False)
                except Exception:
                    assistant_text = ""
            else:
                assistant_text = None

            assistant_len = len(response_ids_step)

            # Reach response length limit
            if len(response_mask) >= response_length:
                hit_limit = True
                break

            # 2) Parse tool calls
            _, tool_calls = await tool_parser.extract_tool_calls(response_ids_step)
            if not tool_calls:
                avg_entropy_step = float(sum(entropies_step) / max(len(entropies_step), 1))
                round_info = {
                    "round_idx": len(tool_rounds),
                    "assistant_tokens": response_ids_step,
                    "assistant_text": assistant_text,
                    "assistant_len": assistant_len,
                    "assistant_logprobs": (output.log_probs or []),
                    "entropy_per_step": entropies_step or [],
                    "avg_entropy_step": avg_entropy_step,
                    "tool_calls": [],
                    "tool_responses": [],
                    "tool_response_ids": [],
                    "tool_len": 0,
                }
                tool_rounds.append(round_info)
                break

            # 3) Execute tools (subject to parallel limit)
            execable = tool_calls[: self.max_parallel_calls]
            tasks = [self._call_tool(tc, tools_kwargs) for tc in execable]

            with simple_timer("tool_calls", metrics):
                tool_responses = await asyncio.gather(*tasks)
                if len(execable) == 0 or len(tool_responses) == 0:
                    avg_entropy_step = float(sum(entropies_step) / max(len(entropies_step), 1))
                    round_info = {
                        "round_idx": len(tool_rounds),
                        "assistant_tokens": response_ids_step,
                        "assistant_text": assistant_text if self.debug_dump_tree else None,
                        "assistant_len": assistant_len,
                        "assistant_logprobs": (output.log_probs or []),
                        "entropy_per_step": entropies_step or [],
                        "avg_entropy_step": avg_entropy_step,
                        "tool_calls": [],
                        "tool_responses": [],
                        "tool_response_ids": [],
                        "tool_len": 0,
                    }
                    tool_rounds.append(round_info)
                    break

            if any(isinstance(item, Exception) for item in tool_responses):
                hit_limit = True
                break

            tool_calls_total_new += len(tool_responses)

            # Serialize tool calls/responses for JSON dumping
            tool_calls_serialized = [{"name": tc.name, "arguments": tc.arguments} for tc in execable]

            tool_responses_serialized = []
            for tr in tool_responses:
                if isinstance(tr, ToolResponse):
                    tool_responses_serialized.append(
                        {
                            "text": tr.text,
                            "has_image": bool(getattr(tr, "image", None)),
                            "has_video": bool(getattr(tr, "video", None)),
                        }
                    )
                else:
                    tool_responses_serialized.append(str(tr))

            avg_entropy_step = float(sum(entropies_step) / max(len(entropies_step), 1))

            round_info = {
                "round_idx": len(tool_rounds),
                "assistant_tokens": response_ids_step,
                "assistant_text": assistant_text,
                "assistant_len": assistant_len,
                "assistant_logprobs": (output.log_probs or []),
                "entropy_per_step": entropies_step or [],
                "avg_entropy_step": avg_entropy_step,
                "tool_calls": tool_calls_serialized,
                "tool_responses": tool_responses_serialized,
            }

            # 4) Inject tool responses (mask=0, logprob=0)
            tool_messages = []
            new_images_this_turn = []
            for resp in tool_responses:
                if resp.image or resp.video:
                    content = []
                    if resp.image:
                        content.append({"type": "image"})
                    if resp.video:
                        content.append({"type": "video"})
                    if resp.text:
                        content.append({"type": "text", "text": resp.text})
                    message = {"role": "tool", "content": content}
                else:
                    message = {"role": "tool", "content": resp.text or ""}
                tool_messages.append(message)

                if resp.image:
                    if image_data is None:
                        image_data = []
                    elif not isinstance(image_data, list):
                        image_data = [image_data]
                    if isinstance(resp.image, list):
                        image_data.extend(resp.image)
                        new_images_this_turn.extend(resp.image)
                    else:
                        image_data.append(resp.image)
                        new_images_this_turn.append(resp.image)

                if resp.video:
                    logger.warning("Video is not supported currently.")
                    raise NotImplementedError("Only 'image' is supported.")

            if processor is not None:
                raw_tool_response = await self.loop.run_in_executor(
                    None,
                    lambda messages=tool_messages: processor.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=False,
                        **self.apply_chat_template_kwargs,
                    ),
                )
                model_inputs = processor(
                    text=[raw_tool_response],
                    images=(new_images_this_turn if new_images_this_turn else None),
                    return_tensors="pt",
                )
                tool_response_ids = model_inputs.pop("input_ids").squeeze(0).tolist()
            else:
                tool_response_ids = await self.loop.run_in_executor(
                    None,
                    lambda messages=tool_messages: tokenizer.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        **self.apply_chat_template_kwargs,
                    ),
                )

            tool_response_ids = tool_response_ids[system_prompt_len:]
            round_info["tool_response_ids"] = tool_response_ids
            round_info["tool_len"] = len(tool_response_ids)
            tool_rounds.append(round_info)

            if len(response_mask) + len(tool_response_ids) >= response_length:
                hit_limit = True
                break

            prompt_ids.extend(tool_response_ids)
            response_mask.extend([0] * len(tool_response_ids))
            if response_logprobs:
                response_logprobs.extend([0.0] * len(tool_response_ids))
            user_turns += 1

            if building_splits:
                if isinstance(image_data, list):
                    img_snapshot = list(image_data)
                else:
                    img_snapshot = image_data
                splits.append(
                    (
                        prompt_ids.copy(),                         # full prefix
                        img_snapshot,                              # shallow image snapshot
                        prefix_tool_calls + tool_calls_total_new,  # used tool calls
                        response_mask.copy(),                      # response_mask snapshot
                        None,                                      # no longer saving logprobs
                    )
                )

        # Split prompt/response by response_mask
        if response_mask:
            response_ids = prompt_ids[-len(response_mask):]
            prompt_only_ids = prompt_ids[:-len(response_mask)]
        else:
            response_ids = []
            prompt_only_ids = prompt_ids

        multi_modal_data = {"image": image_data} if image_data is not None else {}
        output = AgentLoopOutput(
            prompt_ids=prompt_only_ids,
            response_ids=response_ids[: response_length],
            response_mask=response_mask[: response_length],
            multi_modal_data=multi_modal_data,
            response_logprobs=(response_logprobs[: response_length] if response_logprobs else None),
            num_turns=user_turns + assistant_turns + 1,
            metrics=AgentLoopMetrics(
                generate_sequences=float(metrics.get("generate_sequences", 0.0)),
                tool_calls=float(metrics.get("tool_calls", 0.0)),
            ),
        )

        # H_root: prefer entropy of first assistant turn; fallback to -logp; else 0
        H_root: float
        if tool_rounds:
            ent_list = tool_rounds[0].get("entropy_per_step") or []
            if ent_list:
                H_root = float(sum(ent_list) / len(ent_list))
            elif response_logprobs:
                H_root = float(sum(-lp for lp in response_logprobs) / max(len(response_logprobs), 1))
            else:
                H_root = 0.0
                logger.warning(
                    "H_root fallback to 0.0: empty entropy_per_step and no response_logprobs"
                )
        else:
            if response_logprobs:
                H_root = float(sum(-lp for lp in response_logprobs) / max(len(response_logprobs), 1))
            else:
                H_root = 0.0
                logger.warning("H_root fallback to 0.0: no tool_rounds and no response_logprobs")

        # Compute overall avg entropy from all rounds; fallback to -logp; else H_root
        all_entropies: List[float] = []
        for r in tool_rounds:
            es = r.get("entropy_per_step", [])
            if es:
                all_entropies.extend(es)

        if all_entropies:
            avg_entropy_overall = float(sum(all_entropies) / len(all_entropies))
        elif response_logprobs:
            avg_entropy_overall = float(sum(-lp for lp in response_logprobs) / max(len(response_logprobs), 1))
        else:
            avg_entropy_overall = H_root

        total_calls = int(prefix_tool_calls) + int(tool_calls_total_new)
        stats: Dict[str, Any] = {
            "tool_calls": int(tool_calls_total_new),
            "tool_calls_total": total_calls,
            "hit_limit": bool(hit_limit),
            "H_root": H_root,
            "avg_entropy": avg_entropy_overall,
        }
        trace: Dict[str, Any] = {
            "splits": splits,
            "tool_rounds": tool_rounds,
        }

        return output, stats, trace

    def _annotate_tree_tags(
        self,
        out: AgentLoopOutput,
        tree_id: str,
        leaf_idx: int,
        stats: Dict[str, Any],
        is_success: Optional[bool] = None,
    ):
        out.extra_fields["tree/tree_id"] = tree_id
        out.extra_fields["tree/leaf_idx"] = int(leaf_idx)
        out.extra_fields["tree/tool_calls_total"] = int(
            stats.get("tool_calls_total", stats["tool_calls"])
        )
        out.extra_fields["tree/avg_entropy_overall"] = float(stats["avg_entropy"])
        if is_success is not None:
            out.extra_fields["tree/is_success"] = bool(is_success)

    # ------------------------------------------------------
    # Integrate "step = node" information into the global tree structure
    # ------------------------------------------------------
    def _integrate_leaf_nodes(
        self,
        leaf_idx: int,
        trace: Dict[str, Any],
        tree_nodes: List[Dict[str, Any]],
        base_parent_id: int,
        base_path: List[int],
        record_root_rounds: bool = False,
        root_leaf_round_to_node: Optional[Dict[Tuple[int, int], int]] = None,
    ) -> List[int]:
        """Map one leaf's tool_rounds into a node chain starting from base_parent_id."""
        # Mark this leaf on all nodes along the prefix path (both lite/debug)
        for nid in base_path:
            if "leaf_indices" not in tree_nodes[nid]:
                tree_nodes[nid]["leaf_indices"] = []
            if leaf_idx not in tree_nodes[nid]["leaf_indices"]:
                tree_nodes[nid]["leaf_indices"].append(leaf_idx)

        if not self.debug_dump_tree:
            parent_id = base_parent_id
            node_ids: List[int] = []
            tool_rounds = trace.get("tool_rounds", [])
            for _ in tool_rounds:
                node_id = len(tree_nodes)
                tree_nodes.append(
                    {
                        "node_id": node_id,
                        "parent_id": parent_id,
                        "leaf_indices": [leaf_idx],
                    }
                )
                parent_id = node_id
                node_ids.append(node_id)
            return list(base_path) + node_ids

        # Debug mode: include round details
        parent_id = base_parent_id
        node_ids: List[int] = []
        tool_rounds: List[Dict[str, Any]] = trace.get("tool_rounds", [])

        for local_idx, round_info in enumerate(tool_rounds):
            node_id = len(tree_nodes)
            node = {
                "node_id": node_id,
                "parent_id": parent_id,
                "round_idx": round_info.get("round_idx", local_idx),
                "assistant_text": round_info.get("assistant_text"),
                "tool_calls": round_info.get("tool_calls", []),
                "tool_responses": round_info.get("tool_responses", []),
                "leaf_indices": [leaf_idx],
            }
            tree_nodes.append(node)
            parent_id = node_id
            node_ids.append(node_id)

            if record_root_rounds and root_leaf_round_to_node is not None:
                root_leaf_round_to_node[(leaf_idx, local_idx)] = node_id

        return list(base_path) + node_ids

    # ------------------------------------------------------
    # Leaf detailed dump (final answer text/tool trace/node path)
    # ------------------------------------------------------
    def _build_leaf_dump(
        self,
        leaf_idx: int,
        out: AgentLoopOutput,
        stats: Dict[str, Any],
        trace: Dict[str, Any],
        is_success: Optional[bool],
        node_path: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        # Prompt/response text is lazy-decoded by trainer to avoid rollout overhead
        leaf_dump: Dict[str, Any] = {
            "leaf_idx": leaf_idx,
            "tool_calls_total": int(stats.get("tool_calls_total", stats["tool_calls"])),
            "is_success": bool(is_success),
            "avg_entropy": float(stats["avg_entropy"]),
            "prompt_ids": out.prompt_ids,
            "response_ids": out.response_ids,
            "response_mask": out.response_mask,
            "tool_rounds": trace.get("tool_rounds", []),
        }
        # Trainer fills: per-step reward + advantage
        leaf_dump["elpo"] = {}
        # Tell trainer to lazy decode for visualization
        leaf_dump["_lazy_decode"] = True
        if node_path is not None:
            leaf_dump["node_path"] = node_path
        # Write each trajectory's own first-wrong info (for visualization/ELC)
        ef = getattr(out, "extra_fields", {}) or {}
        leaf_dump["self_first_wrong_step"] = ef.get("tree/self_first_wrong_step")
        leaf_dump["self_first_wrong_node_id"] = ef.get("tree/self_first_wrong_node_id")
        return leaf_dump