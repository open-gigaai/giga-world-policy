# GWP06 modification: load distributed launch and tester modules on demand.
__version__ = '1.0.0'

from .configs import Config, load_config
from .modules import ModuleDict
from .optimizers import OPTIMIZERS, build_optimizer
from .registry import Registry, build_module, merge_params
from .samplers import SAMPLERS, ParallelBatchSampler, build_sampler
from .schedulers import SCHEDULERS, build_scheduler
from .strategies import EMAModel, module_auto_wrap_policy
from .trainers import Trainer
from .transforms import TRANSFORMS, build_transform
from .utils import setup_environment


def __getattr__(name):
    from importlib import import_module
    modules = {"Launcher": ".distributed", "launch_from_config": ".distributed",
               "ssh_copy_id": ".distributed", "Tester": ".testers"}
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
