from torch.utils.data.sampler import Sampler
from data_classes.BaseSimDataset import BaseSimDataset
import torch
import logging

class DepthSampler(Sampler):
    def __init__(self, ds: BaseSimDataset, batch_size: int, depth: float = 0) -> None:
        super().__init__()
        self.depth = depth
        self.batch_size = batch_size
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __iter__(self):
        # implement logic of sampling here
        batch = []
        indexes = list(range(len(self.ds)))

        indexes.sort(key=lambda x: abs(self.ds[x][2] - self.depth))

        for i in indexes:
            batch.append(i)

            if len(batch) == self.batch_size:
                yield batch
                batch = []
        yield batch


class PercSampler(Sampler):
    def __init__(self, ds: BaseSimDataset, batch_size: int) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __iter__(self):
        # implement logic of sampling here
        batch = []
        indexes = list(range(len(self.ds)))
        indexes = [
            x for _, x in sorted(zip(self.ds.output_intensities, indexes), reverse=True)
        ]

        for i in indexes:
            batch.append(i)

            if len(batch) == self.batch_size:
                yield batch
                batch = []
        yield batch
