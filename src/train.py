from src.optuna_study.optuna_callback import OptunaCallback
from src.metrics.plots import plot_ecdf
from src.metrics.sysrev_metrics import compute_sysrev_metrics
import os

import lightning as L
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    TQDMProgressBar,
    EarlyStopping,
)
from lightning.pytorch.loggers import WandbLogger

import wandb
from src.constants import ROOT
from src.data.pubmeddata import PubMedDatamodule
from src.models.copper import CoPPeR
from src.utils.configs import ExperimentConfig, as_dict


def train_copper(cfg: ExperimentConfig, trial=None):
    # prepare dirs
    EXPERIMENT_DIR = ROOT / "experiments" / cfg.experiment_name
    os.makedirs(EXPERIMENT_DIR, exist_ok=True)

    # start trainer
    run = wandb.init(
        name=cfg.experiment_name,
        group=cfg.group_name,
        config=as_dict(cfg),
        project=cfg.logger.project,
        mode=cfg.logger.mode,  # ty:ignore[invalid-argument-type]
        resume="allow",
    )

    checkpoint = ModelCheckpoint(
        monitor=cfg.monitor,
        mode="min",
        dirpath=EXPERIMENT_DIR / "checkpoints",
        save_top_k=1,
        save_on_exception=True,
    )

    callbacks = [
        checkpoint,
        EarlyStopping(cfg.monitor, patience=6, min_delta=0.05),
        TQDMProgressBar(),
    ]
    if trial is not None:
        optuna_callback = OptunaCallback(trial, cfg.monitor)
        callbacks.append(optuna_callback)

    model = CoPPeR(cfg.model)
    datamodule = PubMedDatamodule(cfg.data)
    trainer = L.Trainer(
        **as_dict(cfg.trainer),
        logger=WandbLogger(save_dir=EXPERIMENT_DIR, experiment=run),
        default_root_dir=EXPERIMENT_DIR,
        callbacks=callbacks,  # ty: ignore[invalid-argument-type]
    )

    # train
    trainer.fit(model, datamodule, ckpt_path=cfg.model.ckpt_path, weights_only=False)

    if trial is not None:
        optuna_callback.finish(checkpoint.best_model_score)

    # compute final metrics
    MAP, MRR, ranks = compute_sysrev_metrics(model)
    model.logger.experiment.log({"ecdf": plot_ecdf(ranks)})  # ty: ignore[unresolved-attribute]
    model.logger.experiment.log({"MAP": MAP, "MRR": MRR})  # ty: ignore[unresolved-attribute]

    # cleanup (necessary for multirun)
    wandb.finish()
    del model
    del trainer
    del datamodule
