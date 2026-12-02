"""Portable config and input preparation shared by training entry points."""
from __future__ import annotations

import copy
import importlib
import json
import math
import os
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]



def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def repo_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_recipe(path):
    path = repo_path(path)
    config = runpy.run_path(str(path))["config"] if path.suffix == ".py" else json.loads(path.read_text())
    config = copy.deepcopy(config)
    if "model_config" in config:
        config["models"] = json.loads(repo_path(config.pop("model_config")).read_text())
        config["models"].pop("wan", None)
    config.get("models", {}).update(config.pop("model_overrides", {}))
    validate_seed_policy(config)
    return config


def validate_seed_policy(config):
    if config.get("train", {}).get("seed_policy") != "rank_step_v1":
        raise ValueError("GWP06 requires train.seed_policy='rank_step_v1'")


def register(config):
    for module in config.get("preparation", {}).get("registration_modules", []):
        importlib.import_module(module)


def prepare(config, data_dir, weights, output, attempt, world_size, base_model_dir,
            *, features_dir=None):
    """Resolve a recipe without importing any benchmark adapter."""
    validate_seed_policy(config)
    handler = config.get('preparation', {}).get('handler')
    if handler:
        module, name = handler.rsplit('.', 1)
        return getattr(importlib.import_module(module), name)(
            config, data_dir, weights, output, attempt, world_size, base_model_dir,
            features_dir=features_dir)
    if features_dir is not None:
        raise ValueError('Use a dataset preparation handler for --features-dir')
    from world_action_model.models.weights import read_transformer_config
    from giga_datasets import load_dataset
    from giga_train import build_sampler

    register(config)
    config = copy.deepcopy(config)
    read_transformer_config(weights)
    config['project_dir'] = str(output)
    config['models'].update(pretrained_dir=str(weights), base_model_dir=str(base_model_dir)
                            if base_model_dir else None)
    loader, train = config['dataloaders']['train'], config['train']
    data = loader['data_or_config']
    data['source'] = str(data_dir)
    dataset = load_dataset(data)
    try:
        if not len(dataset):
            raise ValueError('Training dataset is empty')
        if getattr(dataset, 'manifest_sha256', None):
            data['manifest_sha256'] = dataset.manifest_sha256
        batch = loader['batch_size_per_gpu'] * world_size * train['gradient_accumulation_steps']
        sampler = build_sampler(loader.get('sampler', {'type': 'DefaultSampler'}),
                                dataset=dataset, batch_size=batch)
        if (train.get('max_epochs', 0) > 0) == (train.get('max_steps', 0) > 0):
            raise ValueError('Choose positive max_epochs or max_steps, not both')
        train['finite_epoch_loader'] = not getattr(sampler, 'infinite', False)
        epoch_steps = math.ceil(len(sampler) / batch)
        total_steps = train.get('max_steps', 0) or train['max_epochs'] * epoch_steps
        if epoch_steps < 1 or total_steps < 1:
            raise ValueError('Training schedule must contain at least one update')
        ratio = config.get('preparation', {}).get('warmup_ratio')
        if ratio is not None:
            if not 0 < ratio < 1 or config['schedulers'].get('type') != 'WarmupCosineScheduler':
                raise ValueError('warmup_ratio requires WarmupCosineScheduler and a ratio in (0,1)')
            config['schedulers'].update(warmup_steps=max(1, math.ceil(total_steps * ratio)),
                                        decay_steps=total_steps)
        recipe_loader = copy.deepcopy(loader)
        model_settings = {key: copy.deepcopy(value) for key, value in config['models'].items()
                          if key not in ('pretrained_dir', 'base_model_dir')}
        config['input_contract'] = {
            'dataset': getattr(dataset, 'input_contract', {'source': str(data_dir), 'windows': len(dataset)}),
            'world_size': world_size,
            'recipe': {'dataloader': recipe_loader, 'models': model_settings,
                       'optimizers': config['optimizers'], 'schedulers': config['schedulers'],
                       'train': {key: value for key, value in train.items() if key != 'resume'}},
        }
        return config, {'windows': len(dataset), 'samples_per_epoch': len(sampler),
                        'global_batch': batch, 'updates_per_epoch': epoch_steps,
                        'total_updates': total_steps}
    finally:
        if hasattr(dataset, 'close'):
            dataset.close()
