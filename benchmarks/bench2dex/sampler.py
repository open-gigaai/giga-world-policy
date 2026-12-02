"""Deterministic task-balanced global stream; Accelerate shards its microbatches."""
import math
import numpy as np
import torch
SAMPLING_POLICY = 'uniform_task_shuffled_window_cycles_v2'

class TaskBalancedSampler(torch.utils.data.Sampler):
    def __init__(self,dataset,batch_size,seed=6666,infinite=True):
        self.task_sizes=list(dataset.task_sizes)
        if len(self.task_sizes)!=26 or any(n<=0 for n in self.task_sizes):
            raise ValueError('Expected all26 nonempty task window inventories')
        if int(batch_size)!=batch_size or batch_size<=0:
            raise ValueError('Expected a positive global batch size')
        self.offsets=np.cumsum([0]+self.task_sizes).tolist()
        period=math.lcm(int(batch_size),26)
        self.total_size=math.ceil(len(dataset)/period)*period
        self.seed,self.infinite,self.epoch=int(seed),bool(infinite),0
        self.global_batch=int(batch_size)
        self.start_step=None

    def set_epoch(self,epoch):
        if int(epoch)!=epoch or epoch<0:
            raise ValueError('Invalid epoch')
        self.epoch=int(epoch)

    def set_start_step(self,step):
        if int(step)!=step or step<0:
            raise ValueError("Invalid resume step")
        self.start_step=int(step)

    def __len__(self):
        return self.total_size

    def signature(self):
        return dict(version=SAMPLING_POLICY,seed=self.seed,global_batch=self.global_batch,
                    task_sizes=self.task_sizes,total_size=self.total_size)

    def __iter__(self):
        absolute=(self.epoch*self.total_size if self.start_step is None
                  else self.start_step*self.global_batch)
        end=(absolute//self.total_size+1)*self.total_size
        permutations={}
        while self.infinite or absolute<end:
            round_id,skip=divmod(absolute,26)
            # Separate random streams keep each task's cycle independent of routing.
            order=np.random.default_rng(np.random.SeedSequence([self.seed,0,round_id])).permutation(26)
            for task in order[skip:]:
                task=int(task)
                # Every complete routing round consumes exactly one window per task.
                cycle,position=divmod(round_id,self.task_sizes[task])
                cached=permutations.get(task)
                if cached is None or cached[0]!=cycle:
                    rng=np.random.default_rng(np.random.SeedSequence([self.seed,1,task,cycle]))
                    cached=(cycle,rng.permutation(self.task_sizes[task]))
                    permutations[task]=cached
                yield self.offsets[task]+int(cached[1][position])
                absolute+=1
                if absolute%self.total_size==0:
                    self.epoch=absolute//self.total_size
                if not self.infinite and absolute>=end:
                    return
