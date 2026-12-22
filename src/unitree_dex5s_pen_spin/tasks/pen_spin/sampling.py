"""Sample starts from fixed-duration windows within each motion clip."""

import math

import torch


def _mixed_distribution(scores, mix, floor):
    total = scores.sum()
    uniform = 1.0 / scores.numel()
    weighted = scores / total.clamp_min(floor)
    return torch.where(total > 0, (1 - mix) * weighted + mix * uniform, uniform)


class StartSampler:
    """Track failures per visited window, including windows crossed after the start."""

    metric_names = (
        "sampling_probability",
        "bin_failure_score",
        "sampling_entropy",
        "sampling_top1_prob",
        "sampling_top1_bin",
    )

    def __init__(self, lengths, frame_dt, cfg):
        self.decay = cfg.adaptive_sampling_ema_decay
        self.mix = cfg.adaptive_sampling_uniform_mix
        self.interval = cfg.adaptive_sampling_update_steps
        seconds = cfg.adaptive_sampling_bin_seconds
        size = cfg.adaptive_sampling_kernel_size
        factor = cfg.adaptive_sampling_kernel_decay
        if not 0 <= self.decay < 1:
            raise ValueError("adaptive_sampling_ema_decay must be in [0, 1)")
        if not 0 <= self.mix <= 1 or not 0 <= factor <= 1:
            raise ValueError("Uniform mix and kernel decay must be in [0, 1]")
        if not 0 < seconds < math.inf or self.interval < 1:
            raise ValueError("Sampling requires a positive bin duration and update interval")
        if type(size) is not int or size < 1:
            raise ValueError("adaptive_sampling_kernel_size must be a positive integer")

        device = lengths.device
        self.stride = max(1, round(seconds / frame_dt))
        # A start normally needs a successor frame. A singleton clip has just one start.
        self.slots = (lengths.long() - 1).clamp_min(1)
        counts = (self.slots + self.stride - 1) // self.stride
        ends = counts.cumsum(0)
        self.first = ends - counts
        self.clips = torch.arange(len(counts), device=device).repeat_interleave(counts)
        bins = torch.arange(len(self.clips), device=device)
        self.starts = (bins - self.first[self.clips]) * self.stride
        self.widths = (self.slots[self.clips] - self.starts).clamp_max(self.stride)

        offsets = torch.arange(size, device=device)
        self.neighbors = (bins[:, None] + offsets).minimum(ends[self.clips, None] - 1)
        weights = factor ** offsets.float()
        self.weights = weights / weights.sum()
        self.steps = 0
        self.scores = torch.zeros(len(bins), dtype=torch.float32, device=device)
        self.pending = self.scores.new_zeros(2, len(bins))

    def bin_ids(self, clips, steps):
        local = steps.clamp_min(0).minimum(self.slots[clips] - 1)
        return self.first[clips] + local // self.stride

    def record(self, clips, start_steps, end_steps, failed):
        if not len(clips):
            return
        begin = self.bin_ids(clips, start_steps)
        last = self.bin_ids(clips, end_steps)
        # Range increments count long episodes without materializing an episode-by-bin matrix.
        delta = self.scores.new_zeros(len(self.scores) + 1)
        ones = self.scores.new_ones(len(clips))
        delta.scatter_add_(0, begin, ones)
        delta.scatter_add_(0, last + 1, -ones)
        self.pending[0].add_(delta[:-1].cumsum(0))
        self.pending[1].scatter_add_(0, last, failed.float())

    def tick(self):
        self.steps += 1
        if self.steps < self.interval:
            return
        trials, failures = self.pending
        # Zero trials gives retention 1, leaving the old estimate unchanged.
        retention = self.decay**trials
        observed = failures / trials.clamp_min(1)
        self.scores.mul_(retention).add_((1 - retention) * observed)
        self.pending.zero_()
        self.steps = 0

    def probabilities(self):
        smoothed = (self.scores[self.neighbors] * self.weights).sum(dim=1)
        return _mixed_distribution(smoothed, self.mix, torch.finfo(smoothed.dtype).eps)

    def sample(self, count):
        probs = self.probabilities()
        bins = torch.multinomial(probs, count, replacement=True)
        offsets = torch.rand(count, device=probs.device) * self.widths[bins]
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
        peak, index = probs.max(dim=0)
        stats = {
            "sampling_probability": probs[bins],
            "bin_failure_score": self.scores[bins],
            "sampling_entropy": entropy / math.log(len(probs)) if len(probs) > 1 else probs.new_tensor(1.0),
            "sampling_top1_prob": peak,
            "sampling_top1_bin": index.float() / len(probs),
        }
        return self.clips[bins], self.starts[bins] + offsets.long(), stats
