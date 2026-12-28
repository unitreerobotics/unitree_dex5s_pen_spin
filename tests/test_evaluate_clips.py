"""Exercise the evaluation loop without starting a simulator."""

from types import SimpleNamespace

import pytest
import torch

from evaluate import evaluate_clips


@pytest.mark.parametrize("unstable", [False, True])
def test_evaluation_releases_only_its_own_callback(unstable):
    motion = SimpleNamespace(clip_ids=["demo"], time_steps=torch.zeros(1), trajectory_lengths=[8])

    def original(ids):
        pass

    callbacks = [original]

    def step(action):
        motion.time_steps.fill_(4)
        for callback in callbacks:
            callback([0])
        motion.time_steps.zero_()
        return {}, None, torch.tensor([True]), torch.tensor([False]), {}

    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: motion),
        termination_manager=SimpleNamespace(get_term=lambda name: torch.tensor([name == "unstable" and unstable])),
        pre_reset_callbacks=callbacks,
        reset=lambda: ({"policy": None}, {}),
        step=step,
        device="cpu",
        num_envs=1,
    )
    for _ in range(2):
        if unstable:
            with pytest.raises(RuntimeError, match="No stable trials"):
                evaluate_clips(env, lambda obs: obs)
        else:
            results = evaluate_clips(env, lambda obs: obs)
            assert results[0]["survived_fraction"] == 0.5
        assert callbacks == [original]
