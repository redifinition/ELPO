set -x

export VLLM_USE_V1=1
# ================= data/model/tool =================
open_agent_rl=/path/to/your/data/Open-AgentRL-30K.parquet
aime_2024=/path/to/your/data/aime_2024_problems.parquet
aime_2025=/path/to/your/data/aime_2025_problems.parquet
model_path=/path/to/your/model # qwen2.5-7b-instruct, qwen3-4b-instruct, or sft model

train_files="['$open_agent_rl']"
test_files="['$aime_2025', '$aime_2024']"

# tool
tool_config_path=recipe/elpo/sandbox_fusion_tool_config.yaml

# ================= tree log =================
debug_dump_tree=False # whether to save the metadata of tree rollout
debug_dump_dir=/path/to/your/logs
enable_adv_histogram=False # whether to plot the advantage histogram in tensorboard
# ================= tree rollout =================
enable_tree_rollout=true # enable elpo tree rollout
tree_N_total=16 # rollout number, same as other baseline models
tree_N_initial_mode=until_first_wrong # unused
tree_N_initial_fixed=8 # unused
tree_X_min=1 # Minimum number of branches per node
tree_X_max=3 # Maximum number of branches per node 
tree_max_branches_per_pivot=5 # Maximum number of additional branches per error trajectory
tree_beta=5.0 # beta 
tree_early_stop_on_first_success=false # unused
tree_top_logprobs=20 # unused 

# ELC: Error-Localized Clipping
enable_elc=true                 # whether to enble  ELC
elc_clip_ratio_low=0.315        

# tensorboard
project_name=your-project-name
experiment_name=your-experiment-name
default_local_dir=/path/to/your/logs/$experiment_name

# ================= algorithm =================
# adv_estimator=grpo
adv_estimator=elpo
lambda_tree=0.5           # λ_tree
gamma_step=1.0            # Step-Level Discount γ (Default 1.0)
norm_eps=1e-6             # Normalization Stabilization Term

# remove KL divergence 
use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

# clip higher 
clip_ratio_low=0.2
clip_ratio_high=0.315

# loss agg 
loss_agg_mode="token-mean"

# Dynamic Sampling
enable_filter_groups=False
filter_groups_metric=acc          # acc / score / seq_reward / seq_final_reward ...
max_num_gen_batches=1            

#Overlong Reward Shaping 
reward_manager=dapo
enable_overlong_buffer=True
overlong_buffer_len=$((1024 * 4))
overlong_penalty_factor=1.0


max_turns=16
max_prompt_length=2560
max_response_length=20480
actor_lr=1e-6

train_batch_size=64
ppo_mini_batch_size=16
n_resp_per_prompt=16
n_resp_per_prompt_val=32

# ================= perfomance =================
infer_tp=4 # vllm
train_sp=4 # train
offload=True

actor_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 1 ))
log_prob_max_token_len_per_gpu=$(( actor_max_token_len_per_gpu * 4 ))

# ================= save rollouts =================
ROLLOUT_SAVE_PATH="${default_local_dir}/rollout"
VAL_SAVE_PATH="${default_local_dir}/validation"

# Create rollout save directory
if [ ! -d "$ROLLOUT_SAVE_PATH" ]; then
    mkdir -p $ROLLOUT_SAVE_PATH
fi
# Create validation save directory
if [ ! -d "$VAL_SAVE_PATH" ]; then
    mkdir -p $VAL_SAVE_PATH
fi


python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$adv_estimator \
    +algorithm.elpo.lambda_tree=$lambda_tree \
    +algorithm.elpo.gamma_step=$gamma_step \
    +algorithm.elpo.norm_eps=$norm_eps \
    +algorithm.elpo.debug_dump_tree_stats=$debug_dump_tree \
    +algorithm.elpo.debug_dump_dir=$debug_dump_dir \
    +algorithm.elpo.enable_histogram=$enable_adv_histogram \
    +algorithm.elpo.enable_elc=${enable_elc} \
    +algorithm.elpo.elc_clip_ratio_low=${elc_clip_ratio_low} \
    algorithm.use_kl_in_reward=$use_kl_in_reward \
    algorithm.kl_ctrl.kl_coef=$kl_coef \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.return_raw_chat=True \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.prompt_key=prompt \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.custom_cls.path=recipe/elpo/reward.py \
    data.custom_cls.name=CustomRLHFDataset \
    custom_reward_function.path=recipe/elpo/reward.py \
    custom_reward_function.name=compute_score \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.use_kl_loss=$use_kl_loss \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.clip_ratio_low=$clip_ratio_low \
    actor_rollout_ref.actor.clip_ratio_high=$clip_ratio_high \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$actor_max_token_len_per_gpu \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$train_sp \
    actor_rollout_ref.actor.fsdp_config.param_offload=$offload \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$offload \
    +actor_rollout_ref.actor.enable_elc=${enable_elc} \
    +actor_rollout_ref.actor.elc_clip_ratio_low=${elc_clip_ratio_low} \
    +actor_rollout_ref.actor.elc_clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$log_prob_max_token_len_per_gpu \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$tool_config_path \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
    actor_rollout_ref.rollout.n=$n_resp_per_prompt \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$n_resp_per_prompt_val \
    actor_rollout_ref.rollout.prompt_length=$max_prompt_length \
    actor_rollout_ref.rollout.response_length=$max_response_length \
    reward_model.reward_manager=${reward_manager} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.log=false \
    +reward_model.reward_kwargs.max_resp_len=${max_response_length} \
    trainer.logger=['console','tensorboard'] \
    trainer.validation_data_dir=$VAL_SAVE_PATH \
    trainer.rollout_data_dir=$ROLLOUT_SAVE_PATH \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=8 \
    trainer.val_before_train=True \
    trainer.log_val_generations=10 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.default_local_dir=$default_local_dir \
    trainer.test_freq=10 \
    trainer.total_epochs=1 $@ \
    +algorithm.filter_groups.enable=${enable_filter_groups} \
    +algorithm.filter_groups.metric=${filter_groups_metric} \
    +algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
    +actor_rollout_ref.rollout.agent.enable_tree_rollout=${enable_tree_rollout} \
    +actor_rollout_ref.rollout.agent.tree_N_total=${tree_N_total} \
    +actor_rollout_ref.rollout.agent.tree_N_initial_mode=${tree_N_initial_mode} \
    +actor_rollout_ref.rollout.agent.tree_N_initial_fixed=${tree_N_initial_fixed} \
    +actor_rollout_ref.rollout.agent.tree_X_min=${tree_X_min} \
    +actor_rollout_ref.rollout.agent.tree_X_max=${tree_X_max} \
    +actor_rollout_ref.rollout.agent.tree_beta=${tree_beta} \
    +actor_rollout_ref.rollout.agent.tree_max_branches_per_pivot=${tree_max_branches_per_pivot} \
    +actor_rollout_ref.rollout.agent.tree_early_stop_on_first_success=${tree_early_stop_on_first_success} \
    +actor_rollout_ref.rollout.agent.top_logprobs=${tree_top_logprobs} \
    +actor_rollout_ref.rollout.agent.max_tool_calls=${global_max_tool_calls} \
    +actor_rollout_ref.rollout.agent.name=tree_tool_agent \

