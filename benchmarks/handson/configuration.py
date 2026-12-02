"""Resolve HandsOn features and training phases for the shared GWP trainer."""
import copy
import hashlib
import json
from pathlib import Path


def prepare(config, data_dir, weights, output, attempt, world_size, base_model_dir,
            *, features_dir=None):
    from world_action_model.models.weights import read_transformer_config
    from .features import FeatureDataset
    from .sampling import WindowBatches

    if features_dir is None:
        raise ValueError('HandsOn requires --features-dir with completed VAE/T5 features')
    config = copy.deepcopy(config)
    read_transformer_config(weights)
    loader, train = config['dataloaders']['train'], config['train']
    if train['gradient_accumulation_steps'] != 1:
        raise ValueError('The HandsOn window schedule uses gradient_accumulation_steps=1')
    for name in ('checkpoint_interval', 'export_interval', 'log_interval', 'seed'):
        if type(train[name]) is not int or train[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name in ('batch_size_per_gpu', 'epochs', 'extra_epochs', 'num_workers'):
        value = loader[name]
        minimum = 0 if name in ('extra_epochs', 'num_workers') else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    prepared, features = Path(data_dir).resolve(), Path(features_dir).resolve()
    dataset = FeatureDataset(prepared, features, seed=train['seed'])
    size = len(dataset)
    batch = loader['batch_size_per_gpu'] * world_size
    plan = WindowBatches(size, batch, 0, 1, loader['epochs'], loader['extra_epochs'], train['seed'])
    # Bind resumes to the recipe and input inventories, not to a server directory name.
    config['input_contract'] = {
        'benchmark': 'handson', 'world_size': world_size, 'windows': size,
        'prepared': hashlib.sha256((prepared / 'READY.json').read_bytes()).hexdigest(),
        'features': hashlib.sha256((features / 'READY.json').read_bytes()).hexdigest(),
        'recipe': copy.deepcopy({key: config[key] for key in
                                ('dataloaders', 'optimizers', 'schedulers', 'train', 'models')}),
    }
    config['project_dir'] = str(output)
    loader.update(prepared_dir=str(prepared), features_dir=str(features))
    train.update(max_steps=plan.steps, checkpoint_steps=[plan.first_steps, plan.steps])
    config['models'].update(pretrained_dir=str(weights),
                            base_model_dir=str(base_model_dir) if base_model_dir else None,
                            precomputed_video_latents=True, precomputed_text_embeddings=True,
                            enable_gradient_checkpointing=False)
    return config, {'windows': size, 'global_batch': batch,
                    'epochs': loader['epochs'] + loader['extra_epochs'],
                    'phase_updates': [plan.first_steps, plan.steps - plan.first_steps],
                    'total_updates': plan.steps}
