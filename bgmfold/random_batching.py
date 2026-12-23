"""Random batches without length sorting or sampling with replacement."""

import random


class RandomFixedBatchSampler:
    def __init__(
        self,
        dataset_size,
        batch_size=8,
        seed=0,
        shuffle=True,
        *,
        lengths=None,
        long_rna_threshold=None,
    ):
        if dataset_size < 0 or batch_size < 1:
            raise ValueError("Invalid dataset size or batch size")
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        self._batch_counts = {}
        if long_rna_threshold is not None and (
            batch_size < 2
            or lengths is None
            or len(lengths) != dataset_size
            or long_rna_threshold < 1
        ):
            raise ValueError(
                "Length cap requires batch size >=2, positive threshold, and dataset lengths"
            )
        self.is_long = (
            None
            if long_rna_threshold is None
            else tuple(length > long_rna_threshold for length in lengths)
        )

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        indices = list(range(self.dataset_size))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(indices)
        if self.is_long is None:
            for start in range(0, self.dataset_size, self.batch_size):
                yield indices[start : start + self.batch_size]
            return

        start = 0
        while start < self.dataset_size:
            stop = min(start + self.batch_size, self.dataset_size)
            if stop - start == self.batch_size:
                last = stop - 1
                if any(self.is_long[i] for i in indices[start:last]):
                    stop = last
                elif self.is_long[indices[last]]:
                    # Keep the long RNA in the smaller batch; carry one short
                    # RNA into the next batch rather than creating a short-only triplet.
                    indices[last - 1], indices[last] = indices[last], indices[last - 1]
                    stop = last
            yield indices[start:stop]
            start = stop

    def __len__(self):
        if self.is_long is not None:
            if self.epoch not in self._batch_counts:
                self._batch_counts[self.epoch] = sum(1 for _ in self)
            return self._batch_counts[self.epoch]
        return (self.dataset_size + self.batch_size - 1) // self.batch_size
