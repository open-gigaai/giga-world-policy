"""GWP06 trainer for canonical94 inputs supplied by dataset adapters."""
from pathlib import Path
import json
import shutil
import torch
from giga_train import Trainer


class GWPTrainer(Trainer):
    def __init__(self, *args, checkpoint_root=None, checkpoint_dir=None, **kwargs):
        if kwargs.get("seed_policy") != "rank_step_v1":
            raise ValueError("GWP06 requires seed_policy='rank_step_v1'")
        for value in (checkpoint_root, checkpoint_dir):
            if value and not Path(value).is_absolute():
                raise ValueError("Checkpoint storage must use an absolute path")
        self._checkpoint_root = Path(checkpoint_root) if checkpoint_root else None
        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        super().__init__(*args, **kwargs)


    @property
    def model_dir(self):
        if self._checkpoint_dir is not None:
            return str(self._checkpoint_dir)
        if self._checkpoint_root is not None:
            return str(self._checkpoint_root / Path(self.project_dir).name)
        return super().model_dir


    def get_schedulers(self, schedulers):
        # Base prepare() builds schedulers BEFORE Accelerate shards the loader.
        # Count global optimizer updates, not the unsharded microbatch stream.
        if isinstance(schedulers, dict):
            from giga_train import build_scheduler
            batches = len(self.dataloader)
            quantum = self.num_processes * self.gradient_accumulation_steps
            if batches % quantum:
                raise ValueError("The loader must pad complete global update batches")
            epoch_size = batches // quantum
            self._schedule_steps = (self._max_epochs * epoch_size
                                    if self._by_epoch else self._max_steps)
            return [build_scheduler(schedulers, optimizer=self.optimizers[0],
                    epoch_size=epoch_size, max_epochs=self._max_epochs,
                    max_steps=self._schedule_steps)]
        return super().get_schedulers(schedulers)


    def get_models(self, model_config):
        from world_action_model.models.weights import load_models
        return load_models(self, model_config)


    def _forward_batch(self, batch):
        from .runtime import forward_batch
        return forward_batch(self, batch)


    def _encode_video(self, images):
        from .runtime import encode_video
        return encode_video(self, images)


    def print_before_train(self):
        if hasattr(self, "_schedule_steps") and self._schedule_steps != self.max_steps:
            raise ValueError("Prepared dataloader and LR schedule disagree on total optimizer updates")
        super().print_before_train()


    def forward_step(self, batch_dict):
        return self._forward_batch(batch_dict)


    def forward_vae(self, images):
        return self._encode_video(images)


    def set_startup_context(self, config, config_path=None):
        self._training_config = config


    def save_checkpoint_step(self):
        first_step = int(self.kwargs.get('first_checkpoint_step', 0))
        explicit_step = ((first_step > 0 and self.cur_step == first_step)
                         or self.cur_step in self.kwargs.get('checkpoint_steps', []))
        result = super().save_checkpoint_step(force=explicit_step)
        interval = (int(self.checkpoint_interval * self.epoch_size)
                    if self._by_epoch and self.checkpoint_interval < self.max_epochs
                    else int(self.checkpoint_interval))
        if (explicit_step or self.cur_step % interval == 0 or self.cur_step == self.max_steps):
            self.accelerator.wait_for_everyone()
            status = [None]
            if self.is_main_process and hasattr(self, '_training_config'):
                try:
                    folder = Path(self.model_dir) / f'checkpoint_epoch_{self.cur_epoch}_step_{self.cur_step}'
                    config = self._training_config
                    (folder / 'training_config.json').write_text(json.dumps(config, indent=2) + '\n')
                    model_config_path = folder / 'transformer/config.json'
                    if model_config_path.is_file():
                        model_config = json.loads(model_config_path.read_text())
                        transform = config.get('dataloaders', {}).get('train', {}).get('transform') or {}
                        model_config['_gwp06'] = dict(
                            format_version=1, action_dim=94, action_horizon=32,
                            action_representation=transform.get('action_mode', 'relative_eef_or_joint'),
                            relative_norm_mode=transform.get('relative_norm_mode', 'empirical'),
                            normalization=transform.get('normalization', 'robot_quantile'),
                            include_auxiliary_arm_joints=transform.get('include_auxiliary_arm_joints', False))
                        model_config_path.write_text(json.dumps(model_config, indent=2) + '\n')
                    self.checkpoint_metadata(folder)
                    limit = self.checkpoint_total_limit
                    if limit > 0 and self.kwargs.get('checkpoint_cleanup_after_success', False):
                        checkpoints = sorted(Path(self.model_dir).glob('checkpoint_epoch_*_step_*'),
                                             key=lambda p: int(p.name.rsplit('_', 1)[1]))
                        retained = set(self.checkpoint_keeps or [])
                        removable = [p for p in checkpoints if int(p.name.split('_')[-3 if self._by_epoch else -1]) not in retained]
                        for old in removable[:-limit]:
                            shutil.rmtree(old)
                except Exception as error:
                    status[0] = f'{type(error).__name__}: {error}'
            if self.num_processes > 1:
                from accelerate.utils import broadcast_object_list
                broadcast_object_list(status)
            if status[0]:
                raise RuntimeError(f'Could not save checkpoint metadata: {status[0]}')
        return result

    def checkpoint_metadata(self, folder):
        """Add benchmark-specific resources after the shared checkpoint is complete."""


    def get_timestep_and_sigma(self, batch_size, ndim, flow_shift):
        sigma = torch.rand(batch_size).to(self.device)
        sigma = flow_shift * sigma / (1 + (flow_shift - 1) * sigma)
        timestep = torch.round(sigma * 1000).long()
        sigma = timestep.float() / 1000
        while len(sigma.shape) < ndim:
            sigma = sigma.unsqueeze(-1)
        return timestep, sigma
