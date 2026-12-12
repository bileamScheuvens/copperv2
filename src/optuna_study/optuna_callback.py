import lightning.pytorch as pl
from optuna.trial import TrialState
import optuna
from optuna.storages import JournalStorage, journal

from src.constants import OPTUNAPATH


def get_storage():
    return JournalStorage(journal.JournalFileBackend(str(OPTUNAPATH / "journal.log")))


class OptunaCallback(pl.Callback):
    def __init__(self, study_name, trial_id, target_metric):
        study = optuna.load_study(study_name=study_name, storage=get_storage())
        self.trial = optuna.trial.Trial(study, trial_id)
        self.metric = target_metric

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        self.trial.report(trainer.callback_metrics[self.metric], trainer.current_step)
        if self.trial.should_prune():
            self.pruned = True
            trainer.should_stop = True

    def on_exception(self, trainer, pl_module, exception):
        self.tell(state=TrialState.FAIL)

    def tell(self, state, values=None):
        self.trial.study.tell(
            self.trial.number, skip_if_finished=True, state=state, values=values
        )

    def finish(self, value):
        if self.pruned:
            self.tell(TrialState.PRUNED)
            return
        self.tell(TrialState.COMPLETE, values=value)
