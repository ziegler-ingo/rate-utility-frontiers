import copy
import os
import random

import numpy as np
import torch
import torch.nn as nn


def unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def deepcopy_state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return an independent CPU copy of a possibly compiled model's state."""
    state_dict = copy.deepcopy(unwrap_model(model).state_dict())
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}
