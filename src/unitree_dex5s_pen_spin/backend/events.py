"""Environment selection and simulator health checks."""

import torch


def resolve_env_ids(env, env_ids):
    if env_ids is None or isinstance(env_ids, slice):
        rows = torch.arange(env.num_envs, device=env.device)
        return rows if env_ids is None else rows[env_ids]
    return torch.as_tensor(env_ids, dtype=torch.long, device=env.device)


class NanGuard:
    @staticmethod
    def detect_nans(data):
        fields = (data.qpos, data.qvel, data.qacc, data.qacc_warmstart, data.sensordata)
        finite = torch.stack([torch.isfinite(value).flatten(1).all(dim=1) for value in fields])
        return ~finite.all(dim=0)
