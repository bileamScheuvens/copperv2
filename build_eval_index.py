import hydra
from omegaconf import DictConfig

from src.constants import CONFIGPATH
from src.data.indexing import build_eval_index
from src.models.copper import CoPPeR


@hydra.main(version_base=None, config_path=str(CONFIGPATH), config_name="eval")
def index_shard(cfg: DictConfig):
    model = CoPPeR.load_from_checkpoint(
        cfg.model.ckpt_path, weights_only=False, strict=False
    )
    model.eval()
    build_eval_index(model, cfg.index_name)


if __name__ == "__main__":
    index_shard()
