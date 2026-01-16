# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
A unified tracking interface that supports logging data to different backends
"""

import dataclasses
import os
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any


def flatten_dict(d, parent_key='', sep='-'):
    """
    Recursively flatten a nested dictionary into a single-level dictionary,
    concatenating nested keys using `sep`.

    Args:
        d (dict): Input nested dictionary.
        parent_key (str): Parent key at the current recursion level.
        sep (str): Separator between concatenated keys.

    Returns:
        dict: A flattened dictionary.
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            # If the value is a dictionary, recurse
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            # Otherwise, directly add to results
            items.append((new_key, v))
    return dict(items)


def process_hparams(config):
    """
    Process configuration by keeping only supported data types
    and flattening nested dictionaries.
    """
    # First flatten nested dictionaries
    flattened = flatten_dict(config)

    processed = {}
    for k, v in flattened.items():
        # Only keep basic data types
        if isinstance(v, (int, float, str, bool)):
            processed[k] = v
        # Optionally convert list/tuple to string
        elif isinstance(v, (list, tuple)):
            processed[k] = str(v)
        else:
            processed[k] = v
    return processed


class Tracking:
    """A unified tracking interface for logging experiment data to multiple backends.

    This class provides a centralized way to log experiment metrics, parameters,
    and artifacts to various tracking backends including WandB, MLflow, SwanLab,
    TensorBoard, and console.

    Attributes:
        supported_backend: List of supported tracking backends.
        logger: Dictionary of initialized logger instances for each backend.
    """

    supported_backend = [
        "wandb",
        "mlflow",
        "swanlab",
        "vemlp_wandb",
        "tensorboard",
        "console",
        "clearml",
        "trackio",
    ]

    def __init__(self, project_name, experiment_name, default_backend: str | list[str] = "console", config=None):
        if isinstance(default_backend, str):
            default_backend = [default_backend]
        for backend in default_backend:
            if backend == "tracking":
                import warnings
                warnings.warn(
                    "`tracking` logger is deprecated. Use `wandb` instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            else:
                assert backend in self.supported_backend, f"{backend} is not supported"

        self.logger = {}

        if "tracking" in default_backend or "wandb" in default_backend:
            import wandb

            settings = None
            if config and config["trainer"].get("wandb_proxy", None):
                settings = wandb.Settings(https_proxy=config["trainer"]["wandb_proxy"])
            wandb.init(project=project_name, name=experiment_name, config=config, settings=settings)
            self.logger["wandb"] = wandb

        if "trackio" in default_backend:
            import trackio
            trackio.init(project=project_name, name=experiment_name, config=config)
            self.logger["trackio"] = trackio

        if "mlflow" in default_backend:
            import mlflow

            MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////tmp/mlruns.db")
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

            # project_name corresponds to experiment_name in MLflow
            experiment = mlflow.set_experiment(project_name)
            mlflow.start_run(experiment_id=experiment.experiment_id, run_name=experiment_name)
            mlflow.log_params(_compute_mlflow_params_from_objects(config))
            self.logger["mlflow"] = _MlflowLoggingAdapter()

        if "swanlab" in default_backend:
            import swanlab

            SWANLAB_API_KEY = os.environ.get("SWANLAB_API_KEY", None)
            SWANLAB_LOG_DIR = os.environ.get("SWANLAB_LOG_DIR", "swanlog")
            SWANLAB_MODE = os.environ.get("SWANLAB_MODE", "cloud")
            if SWANLAB_API_KEY:
                # Previous login information will be overwritten
                swanlab.login(SWANLAB_API_KEY)

            if config is None:
                config = {}
            swanlab.init(
                project=project_name,
                experiment_name=experiment_name,
                config={"FRAMEWORK": "verl", **config},
                logdir=SWANLAB_LOG_DIR,
                mode=SWANLAB_MODE,
            )
            self.logger["swanlab"] = swanlab

        if "vemlp_wandb" in default_backend:
            import volcengine_ml_platform
            from volcengine_ml_platform import wandb as vemlp_wandb

            volcengine_ml_platform.init(
                ak=os.environ["VOLC_ACCESS_KEY_ID"],
                sk=os.environ["VOLC_SECRET_ACCESS_KEY"],
                region=os.environ["MLP_TRACKING_REGION"],
            )

            vemlp_wandb.init(
                project=project_name,
                name=experiment_name,
                config=config,
                sync_tensorboard=True,
            )
            self.logger["vemlp_wandb"] = vemlp_wandb

        if "tensorboard" in default_backend:
            from torch.utils.tensorboard import SummaryWriter
            import datetime

            # Basic format: YYYYMMDD_HHMMSS
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            log_dir = os.path.join(
                config["trainer"]["default_local_dir"],
                "runs",
                project_name + "-" + experiment_name + "-" + timestamp,
            )
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)
            print(f"Tensorboard log dir: {log_dir}")
            self.logger["tensorboard"] = SummaryWriter(log_dir=log_dir)

            if config:
                # Log hyperparameters to tensorboard
                param_dir = os.path.join(log_dir, "param.json")
                import json
                with open(param_dir, "w", encoding="utf-8") as f:
                    json.dump(process_hparams(config), f, ensure_ascii=False, indent=4)

        if "console" in default_backend:
            from verl.utils.logger import LocalLogger
            self.console_logger = LocalLogger(print_to_console=True)
            self.logger["console"] = self.console_logger

        if "clearml" in default_backend:
            self.logger["clearml"] = ClearMLLogger(project_name, experiment_name, config)

    def log(self, data, step, backend=None):
        for default_backend, logger_instance in self.logger.items():
            if backend is None or default_backend in backend:
                if default_backend == "tensorboard":
                    import numpy as np
                    import torch

                    for key, value in data.items():
                        # 1. Torch tensor
                        if isinstance(value, torch.Tensor):
                            if value.ndim == 0:
                                # Scalar tensor
                                logger_instance.add_scalar(key, value.item(), step)
                            else:
                                # Multi-dimensional tensor as histogram
                                logger_instance.add_histogram(key, value, step)
                        # 2. NumPy array / scalar
                        elif isinstance(value, np.ndarray):
                            if value.ndim == 0:
                                logger_instance.add_scalar(key, float(value.item()), step)
                            else:
                                logger_instance.add_histogram(key, value, step)
                        # 3. Python scalar
                        elif isinstance(value, (int, float, np.integer, np.floating)):
                            logger_instance.add_scalar(key, float(value), step)
                        # 4. list / tuple: scalar if length 1, else histogram
                        elif isinstance(value, (list, tuple)):
                            if len(value) == 1 and isinstance(
                                value[0], (int, float, np.integer, np.floating)
                            ):
                                logger_instance.add_scalar(key, float(value[0]), step)
                            else:
                                logger_instance.add_histogram(key, value, step)
                        else:
                            # Other types (e.g., string, dict) are skipped
                            continue
                else:
                    # Other loggers use their own log method
                    logger_instance.log(data=data, step=step)

    def __del__(self):
        if "wandb" in self.logger:
            self.logger["wandb"].finish(exit_code=0)
        if "swanlab" in self.logger:
            self.logger["swanlab"].finish()
        if "vemlp_wandb" in self.logger:
            self.logger["vemlp_wandb"].finish(exit_code=0)
        if "tensorboard" in self.logger:
            self.logger["tensorboard"].close()
        if "clearnml" in self.logger:
            self.logger["clearnml"].finish()
        if "trackio" in self.logger:
            self.logger["trackio"].finish()


class ClearMLLogger:
    def __init__(self, project_name: str, experiment_name: str, config):
        self.project_name = project_name
        self.experiment_name = experiment_name

        import clearml

        self._task: clearml.Task = clearml.Task.init(
            task_name=experiment_name,
            project_name=project_name,
            continue_last_task=True,
            output_uri=False,
        )

        self._task.connect_configuration(config, name="Hyperparameters")

    def _get_logger(self):
        return self._task.get_logger()

    def log(self, data, step):
        import numpy as np
        import pandas as pd

        logger = self._get_logger()
        for k, v in data.items():
            title, series = k.split("/", 1)

            if isinstance(v, (int, float, np.floating, np.integer)):
                logger.report_scalar(
                    title=title,
                    series=series,
                    value=v,
                    iteration=step,
                )
            elif isinstance(v, pd.DataFrame):
                logger.report_table(
                    title=title,
                    series=series,
                    table_plot=v,
                    iteration=step,
                )
            else:
                logger.warning(
                    f'Trainer attempted to log value "{v}" of type {type(v)} for key "{k}". '
                    "This ClearML logging call is invalid and was dropped."
                )

    def finish(self):
        self._task.mark_completed()


class _TensorboardAdapter:
    def __init__(self, project_name, experiment_name):
        from torch.utils.tensorboard import SummaryWriter

        tensorboard_dir = os.environ.get(
            "TENSORBOARD_DIR",
            f"tensorboard_log/{project_name}/{experiment_name}",
        )
        os.makedirs(tensorboard_dir, exist_ok=True)
        print(f"Saving tensorboard log to {tensorboard_dir}.")
        self.writer = SummaryWriter(tensorboard_dir)

    def log(self, data, step):
        for key in data:
            self.writer.add_scalar(key, data[key], step)

    def finish(self):
        self.writer.close()


class _MlflowLoggingAdapter:
    def log(self, data, step):
        import mlflow

        results = {k.replace("@", "_at_"): v for k, v in data.items()}
        mlflow.log_metrics(metrics=results, step=step)


def _compute_mlflow_params_from_objects(params) -> dict[str, Any]:
    if params is None:
        return {}
    return _flatten_dict(
        _transform_params_to_json_serializable(params, convert_list_to_dict=True),
        sep="/",
    )


def _transform_params_to_json_serializable(x, convert_list_to_dict: bool):
    _transform = partial(
        _transform_params_to_json_serializable,
        convert_list_to_dict=convert_list_to_dict,
    )

    if dataclasses.is_dataclass(x):
        return _transform(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {k: _transform(v) for k, v in x.items()}
    if isinstance(x, list):
        if convert_list_to_dict:
            return {"list_len": len(x)} | {f"{i}": _transform(v) for i, v in enumerate(x)}
        else:
            return [_transform(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, Enum):
        return x.value

    return x


def _flatten_dict(raw: dict[str, Any], *, sep: str) -> dict[str, Any]:
    import pandas as pd

    ans = pd.json_normalize(raw, sep=sep).to_dict(orient="records")[0]
    assert isinstance(ans, dict)
    return ans


@dataclasses.dataclass
class ValidationGenerationsLogger:
    project_name: str = None
    experiment_name: str = None

    def log(self, loggers, samples, step):
        if "wandb" in loggers:
            self.log_generations_to_wandb(samples, step)
        if "swanlab" in loggers:
            self.log_generations_to_swanlab(samples, step)
        if "mlflow" in loggers:
            self.log_generations_to_mlflow(samples, step)
        if "clearml" in loggers:
            self.log_generations_to_clearml(samples, step)
        if "tensorboard" in loggers:
            self.log_generations_to_tensorboard(samples, step)
        if "vemlp_wandb" in loggers:
            self.log_generations_to_vemlp_wandb(samples, step)

    def log_generations_to_vemlp_wandb(self, samples, step):
        from volcengine_ml_platform import wandb as vemlp_wandb
        self._log_generations_to_wandb(samples, step, vemlp_wandb)

    def log_generations_to_wandb(self, samples, step):
        import wandb
        self._log_generations_to_wandb(samples, step, wandb)

    def _log_generations_to_wandb(self, samples, step, wandb):
        """Log samples to wandb as a table."""
        columns = ["step"] + sum(
            [[f"input_{i + 1}", f"output_{i + 1}", f"score_{i + 1}"] for i in range(len(samples))],
            [],
        )

        if not hasattr(self, "validation_table"):
            self.validation_table = wandb.Table(columns=columns)

        # Workaround for wandb table update issue
        new_table = wandb.Table(columns=columns, data=self.validation_table.data)

        row_data = [step]
        for sample in samples:
            row_data.extend(sample)

        new_table.add_data(*row_data)
        wandb.log({"val/generations": new_table}, step=step)
        self.validation_table = new_table

    def log_generations_to_swanlab(self, samples, step):
        """Log samples to swanlab as text."""
        import swanlab

        swanlab_table = swanlab.echarts.Table()
        headers = ["step", "input", "output", "score"]
        swanlab_row_list = [[step, *sample] for sample in samples]
        swanlab_table.add(headers=headers, rows=swanlab_row_list)
        swanlab.log({"val/generations": swanlab_table}, step=step)

    def log_generations_to_mlflow(self, samples, step):
        """Log validation generations to mlflow as artifacts."""
        import json
        import tempfile
        import mlflow

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                validation_gen_step_file = Path(tmp_dir, f"val_step{step}.json")
                row_data = []
                for sample in samples:
                    row_data.append(
                        {"input": sample[0], "output": sample[1], "score": sample[2]}
                    )
                with open(validation_gen_step_file, "w") as file:
                    json.dump(row_data, file)
                mlflow.log_artifact(validation_gen_step_file)
        except Exception as e:
            print(f"WARNING: Failed to save validation generations to mlflow: {e}")

    def log_generations_to_clearml(self, samples, step):
        """Log validation generations to clearml as a table."""
        import clearml
        import pandas as pd

        task: clearml.Task | None = clearml.Task.current_task()
        if task is None:
            return

        table = [
            {"step": step, "input": sample[0], "output": sample[1], "score": sample[2]}
            for sample in samples
        ]

        logger = task.get_logger()
        logger.report_table(
            series="Validation generations",
            title="Validation",
            table_plot=pd.DataFrame.from_records(table),
            iteration=step,
        )

    def log_generations_to_tensorboard(self, samples, step):
        """Log samples to tensorboard as text."""
        if not hasattr(self, "writer"):
            from torch.utils.tensorboard import SummaryWriter
            tensorboard_dir = os.environ.get("TENSORBOARD_DIR", "tensorboard_log")
            os.makedirs(tensorboard_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=tensorboard_dir)

        text_content = f"**Generation Results - Step {step}**\n\n"
        for i, sample in enumerate(samples):
            text_content += f"### Sample {i + 1}\n"
            if len(sample) >= 3:
                input_text, output_text, score = sample[0], sample[1], sample[2]
                text_content += f"**Input:** {input_text}\n\n"
                text_content += f"**Output:** {output_text}\n\n"
                text_content += f"**Score:** {score}\n\n"
            else:
                text_content += f"**Data:** {sample}\n\n"
            text_content += "---\n\n"

        self.writer.add_text("val/generations", text_content, step)
        self.writer.flush()