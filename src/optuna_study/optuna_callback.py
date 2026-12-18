import lightning.pytorch as pl
from optuna.trial import TrialState
import optuna
from optuna.storages import JournalStorage, journal

from src.constants import OPTUNAPATH


def get_storage(study_name):
    return JournalStorage(
        journal.JournalFileBackend(str(OPTUNAPATH / f"journal_{study_name}.log"))
    )


class OptunaCallback(pl.Callback):
    def __init__(self, trial, monitor):
        self.trial = trial
        self.monitor = monitor
        self.val_counter = 0
        self.min_val = 8
        self.pruned = False

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        self.val_counter += 1
        self.trial.report(trainer.callback_metrics[self.monitor], trainer.global_step)
        if self.val_counter > self.min_val and self.trial.should_prune():
            self.pruned = True
            trainer.should_stop = True

    def on_exception(self, trainer, pl_module, exception):
        self.tell(state=TrialState.FAIL)

    def tell(self, state, values=None):
        self.trial.study.tell(
            self.trial, skip_if_finished=True, state=state, values=values
        )

    def finish(self, value):
        if self.pruned:
            self.tell(TrialState.PRUNED)
            return
        self.tell(TrialState.COMPLETE, values=value)
