"""Joint action bases: targets written to the actuators exclude the simulated encoder bias."""

from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    JointPositionActionCfg as IsaacJointPositionActionCfg,
)
from isaaclab.envs.mdp.actions.joint_actions import JointAction
from isaaclab.envs.mdp.actions.joint_actions import (
    JointPositionAction as IsaacJointPositionAction,
)
from isaaclab.utils import configclass


@configclass
class JointPositionActionCfg(IsaacJointPositionActionCfg):
    asset_name: str = "robot"
    joint_names: list = [".*"]


class JointPositionAction(IsaacJointPositionAction):
    def apply_actions(self):
        target = self._processed_actions - self._env.encoder_bias[:, self._joint_ids]
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)


@configclass
class BaseActionCfg(JointActionCfg):
    asset_name: str = "robot"
    joint_names: list = [".*"]
    offset: float = 0.0


BaseAction = JointAction
