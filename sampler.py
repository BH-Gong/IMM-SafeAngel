import torch
from torch.utils.data import Sampler

class DistributedEvalSampler(Sampler):
    def __init__(self, dataset, rank=None, world_size=None):
        self.dataset = dataset
        self.rank = torch.distributed.get_rank() if rank is None else rank
        self.world_size = torch.distributed.get_world_size() if world_size is None else world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        return len(range(self.rank, len(self.dataset), self.world_size))
