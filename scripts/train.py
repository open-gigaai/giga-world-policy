#!/usr/bin/env python3
"""Launch GWP training once per node with Accelerate and DeepSpeed."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / 'third_party', *(ROOT / 'third_party' / name for name in ('giga-train', 'giga-datasets', 'giga-models'))):
    sys.path.insert(0, str(folder))

from prepare import atomic_json, load_recipe, prepare, register


def data_location(value):
    from world_action_model.datasets.storage import local_directory
    return str(local_directory(value))


def topology(args):
    def env(*names, default=None):
        return next((os.environ[name] for name in names if os.environ.get(name)), default)
    nodes = args.nodes if args.nodes is not None else int(env('MLP_WORKER_NUM', 'NNODES', default='1'))
    gpus = args.gpus_per_node if args.gpus_per_node is not None else env('MLP_WORKER_GPU', 'GPUS_PER_NODE', 'NPROC_PER_NODE')
    if gpus is None:
        if 'CUDA_VISIBLE_DEVICES' in os.environ:
            gpus = len([x for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x.strip() and x.strip() != '-1'])
        else:
            try:
                result = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], check=True, text=True, capture_output=True)
            except (OSError, subprocess.CalledProcessError) as error:
                raise ValueError('Cannot detect GPU count. Set --gpus-per-node N or GPUS_PER_NODE to the intended training GPU count for CPU-only --dry-run/--prepare-only.') from error
            gpus = len(result.stdout.splitlines())
    gpus = int(gpus)
    if gpus < 1:
        raise ValueError('GPU count must be positive. For CPU-only --dry-run/--prepare-only, set --gpus-per-node N or GPUS_PER_NODE to the intended training GPU count.')
    rank = args.node_rank if args.node_rank is not None else int(env('MLP_ROLE_INDEX', 'NODE_RANK', default='0'))
    master = args.master_addr or env('MLP_WORKER_0_HOST', 'MASTER_ADDR')
    if not master and nodes > 1:
        raise ValueError('Multiple nodes require MASTER_ADDR or --master-addr')
    port = args.master_port if args.master_port is not None else int(env('MLP_WORKER_0_PORT', 'MASTER_PORT', default='29541').split(',')[0])
    if nodes < 1 or not 0 <= rank < nodes or not 1 <= port <= 65535:
        raise ValueError('Invalid node count, GPU count, rank or master port')
    return dict(nodes=nodes, gpus_per_node=gpus, world_size=nodes*gpus, node_rank=rank, master_addr=master or '127.0.0.1', master_port=port)


def model_reference(value, directory):
    """Publish a pinned Hub reference instead of a node-local cache path."""
    if Path(value).expanduser().is_dir():
        return str(directory), None
    for candidate in (directory, *directory.parents):
        if candidate.parent.name == 'snapshots' and re.fullmatch(r'[0-9a-f]{40}', candidate.name):
            return str(value), candidate.name
    raise ValueError(f'Cannot identify the downloaded Hub revision for {value}')


def prepared_config(args, world_size):
    from world_action_model.models.weights import resolve_model_directory
    output = args.output_dir.expanduser().resolve()
    if not args.resume and (output / 'config.json').exists():
        raise FileExistsError('This output already contains a training run; use --resume or another output directory')
    recipe = load_recipe(args.config)
    saved = None
    if args.resume:
        import torch
        checkpoint = args.resume.expanduser().resolve()
        state_path = checkpoint / 'custom_checkpoint_0.pkl'
        if not state_path.is_file():
            raise FileNotFoundError('Resume requires a training checkpoint with saved optimizer and trainer state')
        step = torch.load(state_path, map_location='cpu', weights_only=True)['step']
        if type(step) is not int or step < 0:
            raise ValueError('Checkpoint trainer step must be a non-negative integer')
        saved_path = checkpoint / 'training_config.json'
        if saved_path.is_file():
            saved = json.loads(saved_path.read_text())
        train = recipe['train']
        model_dir = Path(train['checkpoint_root']) / output.name if train.get('checkpoint_root') else output / 'models'
        model_dir = Path(train.get('checkpoint_dir') or model_dir)
        for existing_checkpoint in model_dir.glob('checkpoint_epoch_*_step_*'):
            suffix = existing_checkpoint.name.rsplit('_', 1)[-1]
            if existing_checkpoint.is_dir() and suffix.isdigit() and int(suffix) > step:
                raise FileExistsError('The output already contains a later checkpoint; resume the latest or use another output directory')
    saved_models = saved.get('models', {}) if saved is not None else {}
    weight_revision = (saved_models.get('pretrained_revision')
                       if saved_models.get('pretrained_dir') == args.weights else None)
    base_revision = (saved_models.get('base_model_revision')
                     if saved_models.get('base_model_dir') == args.base_model else None)
    weights = resolve_model_directory(args.weights, revision=weight_revision)
    cached = recipe['models'].get('precomputed_video_latents', False)
    if not args.base_model and not cached:
        raise ValueError('Online feature encoding requires --base-model')
    base = (resolve_model_directory(args.base_model, base_model=True, revision=base_revision)
            if args.base_model else None)
    data = data_location(args.data_dir)
    features = args.features_dir.expanduser().resolve() if args.features_dir else None
    local_data = Path(data)
    if output == ROOT or any(output == p or output.is_relative_to(p) for p in (weights, base, local_data, features) if p is not None):
        raise ValueError('Output must be separate from code, weights and data')
    config, reader = prepare(recipe, data, weights, output, output / 'preparation', world_size, base,
                             features_dir=features)
    source, revision = model_reference(args.weights, weights)
    config['models']['pretrained_dir'] = source
    config['models']['pretrained_revision'] = revision
    if base is not None:
        source, revision = model_reference(args.base_model, base)
        config['models']['base_model_dir'] = source
        config['models']['base_model_revision'] = revision
    if args.resume and 'input_contract' in config:
        if saved is None:
            raise FileNotFoundError(checkpoint / 'training_config.json')
        if saved.get('input_contract') != config['input_contract']:
            raise ValueError('Checkpoint data, topology or training recipe differs from this run')
    config['train']['resume'] = args.resume is not None
    if args.resume:
        config['resume_checkpoint'] = str(checkpoint)
    path = output / 'preparation/config.json'
    atomic_json(path, config)
    print(json.dumps(reader, indent=2), flush=True)
    return config, path


def train_worker(args):
    from accelerate import PartialState
    from accelerate.utils import broadcast_object_list, gather_object
    state = PartialState()
    request = dict(config=load_recipe(args.config), weights=args.weights, base_model=args.base_model,
                   data=data_location(args.data_dir), output=str(args.output_dir.resolve()),
                   features=str(args.features_dir.resolve()) if args.features_dir else None,
                   resume=str(args.resume.resolve()) if args.resume else None)
    requests = gather_object([request])
    publication = [None]
    if state.is_main_process:
        try:
            if any(item != request for item in requests):
                raise ValueError('Nodes supplied different training settings')
            config, path = prepared_config(args, state.num_processes)
            publication[0] = dict(config=config, path=str(path))
        except Exception as error:
            publication[0] = dict(error=f'{type(error).__name__}: {error}')
    broadcast_object_list(publication)
    if 'error' in publication[0]:
        raise RuntimeError(publication[0]['error'])
    config, path = publication[0]['config'], Path(publication[0]['path'])
    register(config)
    from world_action_model.trainer.gwp_trainer import GWPTrainer
    runners = config.get('runners', ['world_action_model.trainer.gwp_trainer.GWPTrainer'])
    if len(runners) != 1:
        raise ValueError('Select one training runner')
    module, name = runners[0].rsplit('.', 1)
    runner = getattr(importlib.import_module(module), name)
    if not issubclass(runner, GWPTrainer):
        raise ValueError('Training runners must use GWPTrainer')
    trainer = runner.load(config)
    trainer.set_startup_context(config, path)
    if args.resume:
        trainer.resume(config['resume_checkpoint'])
    trainer.save_config(config)
    trainer.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/train.json')
    parser.add_argument('--weights', required=True)
    parser.add_argument('--base-model', help='Wan frozen components for online feature encoding')
    parser.add_argument('--data-dir', required=True, help='Local dataset directory')
    parser.add_argument('--features-dir', type=Path, help='Precomputed feature directory, when required by the recipe')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--resume', type=Path, help='Complete checkpoint; restore optimizer, schedule, RNG and data position')
    parser.add_argument('--nodes', type=int)
    parser.add_argument('--gpus-per-node', type=int, help='Training GPUs per node; specify the intended count for CPU-only preparation or launch previews')
    parser.add_argument('--node-rank', type=int)
    parser.add_argument('--master-addr')
    parser.add_argument('--master-port', type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='Print the launch command without loading data or using GPUs')
    modes.add_argument('--prepare-only', action='store_true', help='Prepare data and configuration on CPU')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return train_worker(args)
    if any(name in os.environ for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')):
        raise ValueError('Run train.sh once per node, outside an existing distributed worker')
    try:
        layout = topology(args)
    except ValueError as error:
        parser.error(str(error))
    recipe = load_recipe(args.config)
    if type(recipe["train"]["gradient_accumulation_steps"]) is not int or recipe["train"]["gradient_accumulation_steps"] < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    if args.prepare_only:
        if layout['node_rank'] != 0:
            raise ValueError('Run --prepare-only only on node zero')
        prepared_config(args, layout['world_size'])
        return
    command = [sys.executable, '-m', 'accelerate.commands.launch',
               '--config_file', str(ROOT / 'configs/accelerate.json'),
               '--use_deepspeed', '--deepspeed_config_file', str(ROOT / 'configs/zero2.json'),
               '--deepspeed_multinode_launcher', 'standard', '--num_processes', str(layout['world_size']),
               '--num_machines', str(layout['nodes']), '--machine_rank', str(layout['node_rank']),
               '--main_process_ip', layout['master_addr'], '--main_process_port', str(layout['master_port']),
               '--mixed_precision', recipe['train']['mixed_precision'],
               '--gradient_accumulation_steps', str(recipe['train']['gradient_accumulation_steps']), str(Path(__file__).resolve()),
               '--worker', '--config', str(args.config), '--weights', args.weights,
               '--data-dir', str(args.data_dir), '--output-dir', str(args.output_dir)]
    if args.base_model:
        command += ['--base-model', args.base_model]
    if args.features_dir:
        command += ['--features-dir', str(args.features_dir)]
    if args.resume:
        command += ['--resume', str(args.resume)]
    print(json.dumps(layout), flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.update(PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
