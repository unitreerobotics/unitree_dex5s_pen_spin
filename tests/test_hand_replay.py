"""Replay sampling and hand kinematics regression tests."""

import mujoco
import torch

from unitree_dex5s_pen_spin.rl.buffer import ReplayBuffer
from unitree_dex5s_pen_spin.rl.kinematics import HandKinematics
from unitree_dex5s_pen_spin.rl.state import difference, integrate, pack


def test_window_cannot_cross_reset_or_bad_state():
    ring = ReplayBuffer(4, 2, "cpu", holdout_fraction=0.5)
    for time in range(7):
        ring.add(
            dict(
                tick=torch.full((2,), time),
                valid=torch.tensor([True, time != 4]),
                done=torch.tensor([time == 4, False]),
                terminated=torch.tensor([time == 4, False]),
            )
        )
    for held, expected in ((False, [1, 1, 0, 0]), (True, [1, 0, 0, 0])):
        result = ring.sample(1, window=4, holdout=held)
        assert result["env"].item() == int(held)
        assert result["tick"].tolist() == [[3, 4, 5, 6]]
        assert result["mask"].tolist() == [expected]


def test_failure_pool_expires_on_overwrite():
    buffer = ReplayBuffer(3, 1, "cpu", 0)

    def append(failed):
        buffer.add(
            dict(terminated=torch.tensor([failed]), done=torch.tensor([failed]), valid=torch.tensor([True]))
        )

    def draw():
        return buffer.sample(
            12, failure_frac=1.0, failure_horizon=1, generator=torch.Generator().manual_seed(1)
        )

    append(True)
    append(False)
    append(False)
    first = draw()
    assert first["terminated"].all()
    torch.testing.assert_close(first["importance"], torch.full((12, 1), 1 / 3))
    append(False)
    assert not draw()["terminated"].any()
    assert draw()["importance"].eq(1).all()


def test_site_with_offset_hinge_and_fixed_child():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body name="palm">
      <body pos=".2 0 0"><joint axis="0 0 1" pos=".05 0 0"/>
        <geom type="sphere" size=".02"/>
        <body pos=".1 0 0"><site pos=".01 .02 0"/></body>
      </body>
    </body></worldbody></mujoco>""")
    fk = HandKinematics(model, [1, 3, 2], [0], "cpu", site_bodies=[3], site_offsets=model.site_pos)
    q = torch.tensor([[0.6]], requires_grad=True)
    qd = torch.tensor([[1.3]])
    pos, vel = fk.tips(fk.forward(q, qd))
    data = mujoco.MjData(model)
    data.qpos[0] = q.item()
    mujoco.mj_forward(model, data)
    torch.testing.assert_close(pos[0, 0], torch.as_tensor(data.site_xpos[0]).float())
    deriv = torch.autograd.functional.jvp(lambda angle: fk.tips(fk.forward(angle, qd))[0], q, qd)[1]
    torch.testing.assert_close(deriv, vel)


def test_imagination_starts_after_wraparound():
    ring = ReplayBuffer(2, 2, "cpu", holdout_fraction=0.5)
    for step in range(3):
        ring.add(dict(valid=torch.tensor([step == 0, step == 1]), tick=torch.full((2,), step)))
    result = ring.starts(8)
    assert result["env"].eq(1).all() and result["tick"].eq(1).all()


def test_local_rotation_deltas_round_trip():
    q = torch.zeros(2, 22)
    p = torch.zeros(2, 3)
    origin = pack(q, q, p, torch.eye(3).repeat(2, 1, 1), p, p)
    change = torch.linspace(-0.1, 0.1, 56).expand(2, -1)
    start = integrate(origin, change.flip(-1))
    torch.testing.assert_close(difference(start, integrate(start, change)), change)


def test_no_failures_still_consumes_permutation_draw():
    # A different RNG offset here changes the next policy's exploration noise.
    ring = ReplayBuffer(1, 4, "cpu", holdout_fraction=0)
    done = torch.zeros(4, dtype=torch.bool)
    ring.add({"done": done, "terminated": done, "valid": ~done})
    expected = torch.Generator().manual_seed(12)
    draws = torch.randint(4, (8,), generator=expected)
    worlds = draws[torch.randperm(8, generator=expected)]
    actual = torch.Generator().manual_seed(12)
    sample = ring.sample(8, generator=actual, failure_frac=0.25)
    assert torch.equal(sample["env"], worlds)
    assert torch.equal(actual.get_state(), expected.get_state())
