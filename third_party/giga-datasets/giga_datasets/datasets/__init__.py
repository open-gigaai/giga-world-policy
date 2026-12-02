# GWP06 modification: load dataset implementations on demand.
"""Lazy public imports; optional dataset and metric packages are loaded on use."""
from importlib import import_module

__version__ = "1.0.0"
_EXPORTS = {'is_lerobot_available': ('..utils', 'is_lerobot_available'), 'BaseDataset': ('.base_dataset', 'BaseDataset'), 'BaseProcessor': ('.base_dataset', 'BaseProcessor'), 'ConcatDataset': ('.dataset', 'ConcatDataset'), 'Dataset': ('.dataset', 'Dataset'), 'WeightedConcatDataset': ('.dataset', 'WeightedConcatDataset'), 'load_config': ('.dataset', 'load_config'), 'load_dataset': ('.dataset', 'load_dataset'), 'register_dataset': ('.dataset', 'register_dataset'), 'FileDataset': ('.file_dataset', 'FileDataset'), 'FileWriter': ('.file_dataset', 'FileWriter'), 'LmdbDataset': ('.lmdb_dataset', 'LmdbDataset'), 'LmdbWriter': ('.lmdb_dataset', 'LmdbWriter'), 'PklDataset': ('.pkl_dataset', 'PklDataset'), 'PklWriter': ('.pkl_dataset', 'PklWriter'), 'LeRobotDataset': ('.lerobot_dataset', 'LeRobotDataset'), 'LeRobotVQADataset': ('.lerobot_vqa_dataset', 'LeRobotVQADataset')}
__all__ = list(_EXPORTS)

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value
