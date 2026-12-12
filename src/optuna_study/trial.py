from datetime import datetime

import submitit
from hydra import compose

from src.constants import OPTUNAPATH
from src.train import train_copper
from src.utils import configs  # noqa: F401


def generate_trial(study, search_space, overrides):
    trial = study.ask()
    for key, space in search_space.items():
        if space.type == "categorical":
            val = trial.suggest_categorical(key, space.choices)
        else:
            suggester = (
                trial.suggest_float if space.type == "float" else trial.suggest_int
            )
            val = suggester(key, space.low, space.high, log=space.get("log", False))
        overrides.append(f"{key}={val}")
    return trial, overrides


def launch_trial(cfg, study):
    trial, overrides = generate_trial(study, cfg.search_space, cfg.overrides.copy())
    trial_cfg = compose("config", overrides=overrides)
    trial_name = f"{study.study_name}-{trial.number}"
    trial_cfg["experiment_name"] = trial_name
    trial_cfg["group_name"] = study.study_name
    trial_info = {
        "study_name": study.study_name,
        "trial_id": trial.number,
        "target_metric": cfg.target_metric,
    }
    executor = submitit.AutoExecutor(folder=OPTUNAPATH / "logs" / "%j")
    executor.update_parameters(name=trial_name, **cfg.slurm)
    job_id = executor.submit(train_copper, trial_cfg, trial_info=trial_info).job_id
    print(f"submitted {trial_name}, jobid {job_id} at {datetime.now()}")
    return job_id
