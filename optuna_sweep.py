from omegaconf import OmegaConf
import subprocess
import time

import hydra
import optuna
from hydra.utils import instantiate

from src.constants import CONFIGPATH
from src.optuna_study.optuna_callback import get_storage
from src.optuna_study.trial import launch_trial


def keepalive(job_ids):
    if job_ids:
        result = subprocess.run(
            ["squeue", "-h", "-j", ",".join(job_ids), "-o", "%i"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            # return only jobs still in queue
            return set(result.stdout.split())
    return set()


@hydra.main(version_base=None, config_path=str(CONFIGPATH), config_name="optuna/optuna")
def run_study(cfg):
    study = optuna.create_study(
        storage=get_storage(cfg.study_args.study_name),
        **cfg.study_args,
        sampler=instantiate(cfg.sampler),
        pruner=instantiate(cfg.pruner),
    )
    for trial_cfg in cfg.enqueued.trials:
        study.enqueue_trial(OmegaConf.to_container(trial_cfg), skip_if_exists=True)  # ty: ignore[invalid-argument-type]
    active_jobs = set()
    while len(study.trials) < cfg.n_trials:
        active_jobs = keepalive(active_jobs)
        if len(active_jobs) < cfg.max_concurrent:
            # enqueued first
            active_jobs.add(launch_trial(cfg, study))
        time.sleep(cfg.poll_timeout)

    # wait for final jobs to finish
    while len(keepalive(active_jobs)) > 0:
        time.sleep(cfg.poll_timeout)

    print("study complete.\n best trial:")
    print(study.best_trial.number)
    print("best loss:")
    print(study.best_value)
    print("best params")
    print(study.best_params)


if __name__ == "__main__":
    run_study()
