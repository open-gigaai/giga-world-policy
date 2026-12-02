"""Distributed epoch permutations for window-level fine-tuning."""

import math

import numpy as np


class WindowBatches:
    """Shard each global batch across ranks, carrying the prompt draw and loss weight.

    Each training phase ends at an exact epoch. Only its last update may need
    padding. Padded windows have zero loss; active windows are scaled so that
    the distributed mean still divides by the number of real windows.
    """

    def __init__(self, size, local_batch, rank, world_size, epochs, extra_epochs, seed, start=0):
        if size < 1 or local_batch < 1 or not 0 <= rank < world_size or epochs < 1 or extra_epochs < 0:
            raise ValueError("Invalid dataset, batch, rank or epoch count")
        self.size = size
        self.local_batch = local_batch
        self.rank = rank
        self.width = local_batch * world_size
        self.first_samples = size * epochs
        self.total_samples = size * (epochs + extra_epochs)
        self.first_steps = math.ceil(self.first_samples / self.width)
        self.steps = self.first_steps + math.ceil(size * extra_epochs / self.width)
        self.seed = seed
        self.start = start
        if not 0 <= start <= self.steps:
            raise ValueError("Checkpoint step falls outside the run")

    def __len__(self):
        return self.steps - self.start

    def samples_seen(self, completed):
        if completed <= self.first_steps:
            return min(completed * self.width, self.first_samples)
        return min(self.first_samples + (completed - self.first_steps) * self.width, self.total_samples)

    def __iter__(self):
        previous_epoch = -1
        for step in range(self.start, self.steps):
            first = self.samples_seen(step)
            last = self.samples_seen(step + 1)
            weight = self.width / (last - first)
            start = first + self.rank * self.local_batch
            batch = []
            for position in range(start, start + self.local_batch):
                if position >= last:
                    batch.append((0, position, 0.0))
                    continue
                epoch, offset = divmod(position, self.size)
                if epoch != previous_epoch:
                    rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
                    permutation = rng.permutation(self.size)
                    previous_epoch = epoch
                batch.append((int(permutation[offset]), position, weight))
            yield batch


class GlobalWindowBatches:
    """Yield unsharded microbatches; Accelerate assigns one to each rank."""

    def __init__(self, size, batch_size, world_size, epochs, extra_epochs, seed):
        self.batch_size = batch_size
        self.drop_last = False
        self.world_size = world_size
        self.stream = WindowBatches(size, batch_size * world_size, 0, 1,
                                    epochs, extra_epochs, seed)

    def __len__(self):
        return len(self.stream) * self.world_size

    def __iter__(self):
        for batch in self.stream:
            for start in range(0, len(batch), self.batch_size):
                yield batch[start:start + self.batch_size]
