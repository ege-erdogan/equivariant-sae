import torch


class TrainLogger:
    def __init__(self, wandb=None):
        self.logs: dict[str, list] = {}
        self.wandb = wandb

    def log(self, key: str, val: float | torch.Tensor):
        try:
            self.logs[key].append(val)
        except KeyError:
            self.logs[key] = [val]

        if self.wandb is not None:
            self.wandb.log(key, val)
