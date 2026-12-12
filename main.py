import hydra
from omegaconf import DictConfig

from src.constants import CONFIGPATH
from src.train import train_copper
from src.utils.configs import set_wandb_names

# allow interpolation at resolve time
# no idea where this came from, now errors
# OmegaConf.register_new_resolver("eval", eval)


@hydra.main(version_base=None, config_path=str(CONFIGPATH), config_name="config")
def main(cfg: DictConfig):
    set_wandb_names(cfg)
    train_copper(cfg)  # ty:ignore[invalid-argument-type]


if __name__ == "__main__":
    main()
