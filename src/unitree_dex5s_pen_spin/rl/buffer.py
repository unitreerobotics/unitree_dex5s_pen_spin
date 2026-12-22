"""Device-resident transition columns indexed by logical time and world."""

import torch


class ReplayBuffer:
    def __init__(self, capacity, num_envs, device, holdout_fraction=0.1):
        if capacity < 1 or num_envs < 1 or not 0 <= holdout_fraction <= 1:
            raise ValueError("Invalid replay dimensions or split")
        reserved = max(int(num_envs * holdout_fraction), 1) if holdout_fraction else 0
        self.train_end = max(num_envs - reserved, 1)
        self.capacity = capacity
        self.device = device
        self.num_envs = num_envs
        self.data = {}
        self.ptr = self.size = 0
        self._pools = {}

    @torch.no_grad()
    def add(self, transition):
        if self.data and self.data.keys() != transition.keys():
            raise ValueError("Replay columns changed during collection")
        for name, value in transition.items():
            if name not in self.data:
                self.data[name] = value.new_empty((self.capacity, *value.shape), device=self.device)
            slot = self.data[name][self.ptr]
            slot.copy_(value)
            if slot.is_floating_point():
                slot.nan_to_num_()
        self.size = min(self.size + 1, self.capacity)
        self.ptr = (1 + self.ptr) % self.capacity
        self._pools.clear()

    def _rows(self, logical):
        return (logical + (self.ptr - self.size)).remainder(self.capacity)

    def starts(self, count):
        """Draw valid states from the entire ring for actor imagination."""
        if not self.size:
            raise RuntimeError("Cannot draw starts from empty replay")
        frames = self._rows(torch.arange(self.size, device=self.device))
        candidates = self.data["valid"].index_select(0, frames).nonzero()
        if not len(candidates):
            raise RuntimeError("No valid policy starts")
        choice = torch.randint(len(candidates), (count,), device=self.device)
        time, world = candidates[choice].unbind(-1)
        rows = frames[time]
        return dict(env=world, **{k: v[rows, world] for k, v in self.data.items()})

    def _failures(self, starts, first, last, horizon):
        key = (starts, first, last, horizon)
        if key not in self._pools:
            clock = torch.arange(self.size, device=self.device)
            flags = self.data["terminated"][:, first:last].index_select(0, self._rows(clock))
            # Count failures in each half-open lookahead interval, truncating at the newest row.
            prefix = torch.cat([torch.zeros_like(flags[:1]), flags]).cumsum(dim=0)
            stop = (clock[:starts] + horizon).clamp_max(self.size)
            positive = (prefix[stop] > prefix[:starts]).reshape(-1)
            self._pools[key] = positive, positive.nonzero().flatten()
        return self._pools[key]

    def sample(self, batch, window=1, holdout=False, generator=None, failure_frac=0.0, failure_horizon=16):
        first = self.train_end if holdout else 0
        last = self.num_envs if holdout else self.train_end
        width = last - first
        starts = 1 + self.size - window
        if min(batch, window, starts, width) < 1 or not 0 <= failure_frac <= 1 or failure_horizon < 1:
            raise ValueError("Empty replay partition or invalid sampling request")
        options = dict(device=self.device, generator=generator)
        total = starts * width
        picks = torch.randint(total, (batch,), **options)
        biased = int(failure_frac * batch)
        if failure_frac:
            positive, pool = self._failures(starts, first, last, failure_horizon)
            if biased and pool.numel():
                picks[:biased] = pool[torch.randint(len(pool), (biased,), **options)]
            # The permutation also consumes RNG state when the pool is empty.
            picks = picks[torch.randperm(batch, **options)]
            ratio = biased / batch if pool.numel() else 0.0
            probability = (1 - ratio) / total + ratio * positive[picks].float() / max(1, pool.numel())
            weights = (total * probability).reciprocal()
        else:
            weights = torch.ones(batch, device=self.device)
        worlds = picks.remainder(width) + first
        time = picks.div(width, rounding_mode="floor").unsqueeze(1)
        rows = self._rows(time + torch.arange(window, device=self.device))
        result = {k: v[rows, worlds.unsqueeze(1)] for k, v in self.data.items()}
        # A terminal step is usable. An invalid step is already outside the prefix.
        usable = result["valid"].bool().clone()
        usable[:, 1:] &= result["done"][:, :-1].logical_not()
        result["mask"] = usable.float().cumprod(dim=1)
        result["importance"] = weights.unsqueeze(1).expand_as(usable)
        result["env"] = worlds
        return result
