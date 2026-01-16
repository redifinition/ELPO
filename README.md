<div align="center">
   <img src="./figs/image.jpg" width="250">
   <h3>Learning from the Irrecoverable: Error-Localized Policy Optimization for  Tool-Integrated LLM Reasoning </h3>
</div>

## Introduction

<table class="center">
  <tr>
    <td width="100%" style="border: none; text-align: center;">
      <img src="figs/overview.png" style="width:60%">
    </td>
  </tr>
  <tr>
    <td width="100%" style="border: none; text-align: center; word-wrap: break-word">
      An overview of our method ELPO on agentic RL.
    </td>
  </tr>
</table>

Training LLM agents with tools is hard — a single early mistake can silently doom the entire trajectory, while outcome-only rewards provide no clue about *where things went wrong*.

We propose **Error-Localized Policy Optimization (ELPO)**, a reinforcement learning framework that teaches agents to learn **from their first irrecoverable error**, not just the final outcome.

ELPO works by:

* Efficiently **localizing the first irrecoverable step** via binary-search rollouts;
* Turning localized errors into **fine-grained learning signals** through hierarchical advantage attribution;
* Applying **error-localized adaptive clipping** to enable strong yet stable corrective updates.

Across long-horizon tool-integrated reasoning (TIR) tasks in math, science, and code execution, ELPO consistently outperforms strong agentic RL baselines under the same rollout budget.

## 🚀 Get Started

### Cold-Start SFT

We follow the **cold-start supervised fine-tuning (SFT)** pipeline from the [Open-AgentRL](https://github.com/Gen-Verse/Open-AgentRL) repository to initialize tool-use capabilities before RL training.

You can either **reproduce the SFT stage yourself** using their scripts and data, or **directly use the released SFT checkpoints** from Open-AgentRL as the starting point for ELPO.

### ELPO Training

After obtaining the SFT models , you can start Agentic RL with our ELPO recipe.

First, download the [30K Agentic RL Data](https://huggingface.co/datasets/Gen-Verse/Open-AgentRL-30K) and the [evaluation datasets](https://huggingface.co/datasets/Gen-Verse/Open-AgentRL-Eval).

Then, configure the [SandboxFusion](https://github.com/bytedance/SandboxFusion) environment for code execution.

There are two ways to create a sandbox:

1. **Local Deployment**: Deploy SandboxFusion locally by referring to [the SandboxFusion deployment documentation](https://bytedance.github.io/SandboxFusion/docs/docs/get-started#local-deployment)
2. **Cloud Service**: Use Volcano Engine Cloud FaaS service by referring to [Volcano Engine Code Sandbox](https://www.volcengine.com/docs/6662/1539235)

Using either method, obtain an API endpoint (something like `https://<ip-address-or-domain-name>/run_code`), and configure it in **`recipe/demystify/sandbox_fusion_tool_config.yaml`** and **the function check_correctness in`verl/utils/reward_score/livecodebench/code_math.py`**.

Next, configure the ELPO Agentic RL training script [run_elpo.sh](recipe/elpo/run_elpo.sh). You mainly need to set the dataset paths, model checkpoint path, evaluation benchmarks, and the checkpoint/log directory.

- **open_agent_rl**: Path to the Agentic RL training dataset .parquet (e.g., Open-AgentRL-30K.parquet)
- **model_path**: Path to the initialization model checkpoint (either the base model or the cold-start SFT model)
- **aime_2024 / aime_2025**: Benchmark .parquet files used for periodic evaluation (evaluated every **10** training steps via trainer.test_freq=10). You can add more benchmarks (e.g., GPQA-Diamond) by appending them to **test_files**
- **tool_config_path**: Tool environment config used for tool-integrated rollouts (default: recipe/elpo/sandbox_fusion_tool_config.yaml)
- **default_local_dir**: Directory to save RL checkpoints, logs, and rollout/validation dumps (we also save rollout/validation data under this directory)

In our script, the training and evaluation files are assembled as:

- `train_files="['$open_agent_rl']"`
- `test_files="['$aime_2025', '$aime_2024']"`

After setting the absolute paths, simply run:

```bash
bash recipe/elpo/run_elpo.sh
```

**Notes.**

- ELPO tree rollout is enabled by default: enable_tree_rollout=true, with a fixed rollout budget tree_N_total=16 (aligned with common baseline settings).
- Error-Localized Clipping (ELC) is enabled by default: enable_elc=true.
- Checkpoints and logs are saved to default_local_dir, and rollout/validation artifacts are written to:
  - `${default_local_dir}/rollout`
  - `${default_local_dir}/validation`

You can observe the training dynamics and evaluation results in tensorboard.

## **📊 Evaluation**

This repo provides lightweight evaluation scripts for TIR tasks.

You can evaluate either a trained ELPO checkpoint or any compatible initialization model (base / SFT).

### **AIME2024/2025 & GPQA-Diamond**

We provide backbone-specific evaluation entrypoints:

- `recipe/elpo/eval/eval_qwen2_7b_aime_gpqa.sh`
- `recipe/elpo/eval/eval_qwen3_4b_aime_gpqa.sh`

To run them, set:

- **model_path** (or the checkpoint directory you want to evaluate)
- absolute paths to the benchmark .parquet files (AIME2024 / AIME2025 / GPQA-Diamond)

Then launch evaluation (example for Qwen3-4B):

```
bash recipe/elpo/eval/eval_qwen3_4b_aime_gpqa.sh
```

The scripts report **avg@32 / pass@32 / maj@32** to your experiment logger (e.g., Weights & Biases), so you can track sampling-based performance over time.

### **LiveCodeBench-v6**

LiveCodeBench evaluation is a two-stage process: **generate rollouts first**, then run the **official scorer**.

1. Run inference to produce validation rollouts:

```
bash recipe/elpo/eval/eval_qwen3_4b_livecodebench.sh
```

1. The generated rollouts are saved under **VAL_SAVE_PATH** (configured in the script).

   After rollout generation, follow the official evaluation instructions from LiveCodeBench to compute local scores:

   [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench)

## **🙏 Acknowledgements**

This project explores more efficient and reliable training paradigms for **Agentic RL** and **tool-integrated reasoning**. Our implementation is built on top of several excellent open-source codebases, including [VeRL](https://github.com/volcengine/verl)and [ReTool](https://github.com/ReTool-RL/ReTool), which provide strong foundations for scalable RL training and tool-augmented agent learning.

We also thank the authors of [Open-AgentRL](https://github.com/Gen-Verse/Open-AgentRL). We directly follow their cold-start SFT pipeline and data setup for initializing tool-use behaviors, and their release has greatly improved the reproducibility and accessibility of agentic RL research.

We sincerely appreciate these projects for their high-quality implementations and valuable insights that made this work possible.

