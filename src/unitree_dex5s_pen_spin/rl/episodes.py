"""Statistics over one shared window of completed pen-spin episodes."""

import torch

# Each weighted reward belongs to exactly one contribution to the episode return.
REWARD_GROUPS = {
    "pen_position": ("object_pos",),
    "pen_rotation": ("object_rot",),
    "link_position": ("link_pos",),
    "joint_position": ("joint_pos",),
    "contact": ("reference_contact", "reference_contact_axial", "reference_contact_surface"),
    "smoothness": ("action_rate", "action_accel"),
    "energy": ("torque", "torque_excess", "mech_power"),
    "collision": ("finger_collision",),
}
TRACKING = {
    "position_error_cm": "pen_pos_err_cm",
    "tilt_error_deg": "pen_tilt_err_deg",
    "torque_saturation": "torque_sat_ratio",
}
TERMINATIONS = ("dropped", "pen_pos_limit", "pen_tilt_limit", "unstable", "time_out")


class EpisodeWindow:
    """Capture per-environment totals before Isaac Lab resets its managers."""

    def __init__(self, capacity, env):
        if capacity < 1:
            raise ValueError("episode window must hold at least one episode")
        self.env = env
        self.capacity = capacity
        self.ptr = self.size = 0
        terms = list(env.reward_manager.active_terms)
        self.columns = {name: [terms.index(term) for term in group] for name, group in REWARD_GROUPS.items()}
        if sorted(sum(self.columns.values(), [])) != list(range(len(terms))):
            raise ValueError("Reward groups must cover each active reward exactly once")
        self.keys = [
            "episode/length_steps",
            "episode/completion_rate",
            *(f"termination/{name}" for name in TERMINATIONS),
            *(f"tracking/{name}" for name in TRACKING),
        ]
        self.values = torch.zeros((capacity, len(self.keys) + len(terms)), device=env.device)

    def complete(self, ids):
        count = ids.numel()
        if not count:
            return
        env = self.env
        kept = ids[-self.capacity :]
        slot = (
            self.ptr + count - kept.numel() + torch.arange(kept.numel(), device=ids.device)
        ) % self.capacity
        length = env.episode_length_buf[kept].float()
        terms = env.termination_manager
        completed = terms.get_term("clip_completed")[kept] & ~terms.terminated[kept]
        stats = torch.stack(
            [
                length,
                completed,
                *(terms.get_term(name)[kept] for name in TERMINATIONS),
                *(env.metrics_manager.sums[name][kept] / length.clamp_min(1) for name in TRACKING.values()),
            ],
            dim=1,
        )
        # Isaac Lab stores weighted, time-integrated rewards in active_terms order.
        rewards = env.reward_manager._episode_sum_buf[kept]
        self.values[slot] = torch.cat((stats, rewards), dim=1)
        self.ptr = (self.ptr + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def summary(self):
        if not self.size:
            return {}
        rows = self.values[: self.size]
        means = rows.masked_fill(~rows.isfinite(), torch.nan).nanmean(dim=0).tolist()
        result = dict(zip(self.keys, means[: len(self.keys)], strict=True))
        rewards = means[len(self.keys) :]
        result["episode/return"] = sum(rewards)
        for name, indices in self.columns.items():
            result[f"reward/{name}"] = sum(rewards[i] for i in indices)
        return result
