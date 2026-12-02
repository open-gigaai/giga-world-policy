"""Bench2Dex camera94 fine-tuning: official prompts and task-balanced epochs."""
import json
import math
from pathlib import Path

from giga_datasets import register_dataset
from giga_train import SAMPLERS, SCHEDULERS
from giga_train.schedulers.schedulers import BaseScheduler
from world_action_model.datasets.lerobot_v21_dataset import LeRobotV21Dataset
from benchmarks.bench2dex.sampler import TaskBalancedSampler
TASKS = tuple('03 06 07 08 09 12 21 22 24 26 27 32 34 42 43 44 51 60 61 62 64 67 73 76 79 80'.split())


@register_dataset
class Bench2DexCamera94Dataset(LeRobotV21Dataset):
    def __init__(self, prompt_contract, **kwargs):
        self.prompt_contract = json.loads(Path(prompt_contract).read_text())
        super().__init__(**kwargs)
        task_ids = [meta['path'].name.removeprefix('task_') for meta in self._metas]
        if tuple(task_ids) != TASKS:
            raise ValueError('Require all 26 Bench2Dex tasks in registry order')
        self.task_sizes = [0] * len(self._metas)
        for meta_index, _, windows, _ in self._records:
            self.task_sizes[meta_index] += windows
        self._official_prompts = {}
        for meta in self._metas:
            task_id = meta['path'].name.removeprefix('task_')
            prompt = self.prompt_contract[task_id]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f'Expected a nonempty task prompt: {task_id}')
            for episode in meta['episodes']:
                if episode['tasks'] != [prompt]:
                    raise ValueError(f'Non-official episode prompt: {task_id}/{episode["episode_index"]}')
            self._official_prompts[str(meta['path'])] = prompt

    def _get_data(self, index):
        sample = super()._get_data(index)
        if sample['task'] != self._official_prompts[sample['data_path']]:
            raise ValueError('Unexpected runtime instruction')
        return sample


SAMPLERS.register(TaskBalancedSampler)


@SCHEDULERS.register
class BenchWarmupCosineScheduler(BaseScheduler):
    def __init__(self, warmup_ratio=0.05, **kwargs):
        super().__init__(**kwargs)
        if not 0 < warmup_ratio < 1:
            raise ValueError('warmup_ratio must be between 0 and 1')
        self.warmup_steps = max(1, math.ceil(self.max_steps * warmup_ratio))

    def get_factor(self, num_update):
        if num_update <= self.warmup_steps:
            # Initial optimizer LR is nonzero; one scheduler step per update.
            return max(1, num_update) / self.warmup_steps, 0
        progress = (num_update-self.warmup_steps)/(self.max_steps-self.warmup_steps)
        factor = (1+math.cos(math.pi*min(1., progress)))/2
        return factor, 1-factor
