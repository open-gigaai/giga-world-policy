"""HandsOn data and schedule hooks for the shared GWP training loop."""
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from world_action_model.trainer.gwp_trainer import GWPTrainer
from world_action_model.trainer.reproducibility import dataloader_generator, worker_init_fn
from .features import FeatureDataset, collate_features
from .sampling import GlobalWindowBatches


class WeightedWindows(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, key):
        index, draw, weight = key
        return dict(self.features[index, draw], sample_weight=np.float32(weight))


class HandsOnSchedule:
    def __init__(self, first_steps, *, warmup_steps, cosine_end_step, peak_lr, min_lr,
                 hold_end_step, hold_lr, ramp_steps, final_lr, extra_phase_multiplier):
        if not (0 < warmup_steps < cosine_end_step <= hold_end_step and ramp_steps > 1):
            raise ValueError('Invalid HandsOn schedule step boundaries')
        if not (0 < min_lr <= peak_lr and 0 < hold_lr <= final_lr and extra_phase_multiplier > 0):
            raise ValueError('Invalid HandsOn learning rates')
        self.first_steps = first_steps
        self.warmup_steps, self.cosine_end_step = warmup_steps, cosine_end_step
        self.peak_lr, self.min_lr = peak_lr, min_lr
        self.hold_end_step, self.hold_lr = hold_end_step, hold_lr
        self.ramp_steps, self.final_lr = ramp_steps, final_lr
        self.extra_phase_multiplier = extra_phase_multiplier

    def first_phase(self, step):
        if step <= self.warmup_steps:
            return self.peak_lr * step / self.warmup_steps
        if step <= self.cosine_end_step:
            progress = (step - self.warmup_steps) / (self.cosine_end_step - self.warmup_steps)
            return self.min_lr + (self.peak_lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2
        if step <= self.hold_end_step:
            return self.hold_lr
        progress = min((step - self.hold_end_step - 1) / (self.ramp_steps - 1), 1.0)
        return self.hold_lr + (self.final_lr - self.hold_lr) * progress

    def __call__(self, completed_steps):
        # LambdaLR initializes at zero; this is the rate for the next update.
        step = completed_steps + 1
        lr = (self.first_phase(step) if step <= self.first_steps else
              self.extra_phase_multiplier * self.first_phase(self.first_steps))
        return lr / self.peak_lr


class HandsOnTrainer(GWPTrainer):
    def get_dataloaders(self, config):
        if self.gradient_accumulation_steps != 1:
            raise ValueError('HandsOn requires gradient_accumulation_steps=1')
        self._handson_prepared = Path(config.prepared_dir)
        features = FeatureDataset(config.prepared_dir, config.features_dir, seed=self.seed)
        self._prompt_bank = features.prompt_bank.to(self.device)
        sampler = GlobalWindowBatches(len(features), config.batch_size_per_gpu,
                                     self.num_processes, config.epochs, config.extra_epochs, self.seed)
        self._window_plan = sampler.stream
        if self.max_steps != self._window_plan.steps:
            raise ValueError('Prepared HandsOn schedule and dataset size differ')
        if self.accelerator.state.deepspeed_plugin is not None:
            self.accelerator.state.deepspeed_plugin.deepspeed_config[
                'train_micro_batch_size_per_gpu'] = config.batch_size_per_gpu
        return DataLoader(WeightedWindows(features), batch_sampler=sampler,
                          collate_fn=collate_features, num_workers=config.num_workers,
                          pin_memory=config.get('pin_memory', True),
                          generator=dataloader_generator(self.seed, self.process_index),
                          worker_init_fn=worker_init_fn)

    def get_schedulers(self, config):
        options = dict(config)
        if options.pop('type') != 'HandsOnSchedule':
            raise ValueError('Expected HandsOnSchedule')
        schedule = HandsOnSchedule(self._window_plan.first_steps, **options)
        if any(group['lr'] != schedule.peak_lr for group in self.optimizers[0].param_groups):
            raise ValueError('Optimizer lr must equal schedule peak_lr')
        return [torch.optim.lr_scheduler.LambdaLR(self.optimizers[0], schedule)]

    @property
    def cur_epoch(self):
        return math.ceil(self._window_plan.samples_seen(self.cur_step) / self._window_plan.size)

    def forward_step(self, batch_dict):
        batch = dict(batch_dict)
        batch.update(self._prompt_bank.gather(batch.pop('prompt_id'), batch.pop('token_count')))
        return super().forward_step(batch)

    def save_checkpoint_step(self):
        interval = self.checkpoint_interval
        if self.cur_step % int(self.kwargs.get('export_interval', 5000)) == 0:
            self.checkpoint_interval = self.cur_step
        try:
            return super().save_checkpoint_step()
        finally:
            self.checkpoint_interval = interval

    def checkpoint_metadata(self, folder):
        # Keep the benchmark's own decode statistics beside every exported transformer.
        shutil.copyfile(self._handson_prepared / 'normalization.json', folder / 'normalization.json')
        interval = int(self.kwargs.get('export_interval', 5000))
        if interval < 1:
            raise ValueError('export_interval must be positive')
        if self.cur_step % interval == 0 or self.cur_step in (
                self._window_plan.first_steps, self._window_plan.steps):
            exports = Path(self.project_dir) / 'exports'
            exports.mkdir(exist_ok=True)
            target = exports / f'step_{self.cur_step:07d}'
            if target.exists():
                raise FileExistsError(target)
            staging = Path(tempfile.mkdtemp(prefix=f'.{target.name}-', dir=exports))
            try:
                shutil.copytree(folder / 'transformer', staging / 'transformer')
                for name in ('normalization.json', 'training_config.json'):
                    shutil.copyfile(folder / name, staging / name)
                staging.rename(target)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
