"""Clean-room real-robot deployment for the Dex5s pen-spin policy."""

from importlib import import_module

_EXPORTS = {
    "AxisSignResolver": ".pose",
    "ClipClock": ".reference",
    "ClipReference": ".reference",
    "COMMAND_DIM": ".config",
    "CTRL_DT": ".config",
    "CTRL_HZ": ".config",
    "DEX5S_JOINT_ORDER": ".config",
    "Dex5sDdsHand": ".hand",
    "DeploymentConfig": ".config",
    "DeploymentLoop": ".loop",
    "DeploymentState": ".loop",
    "HandFault": ".hand",
    "HandState": ".hand",
    "HandTimeout": ".hand",
    "LoopOverrun": ".safety",
    "LoopResult": ".loop",
    "OBS_DIM": ".config",
    "OnnxPolicy": ".policy",
    "PlacementGate": ".pose",
    "PlacementResult": ".pose",
    "PoseAdapter": ".pose",
    "PoseFault": ".pose",
    "PoseSample": ".pose",
    "PoseTimeout": ".pose",
    "ResidualActionFilter": ".action",
    "SafetyFault": ".safety",
    "SignalGuard": ".safety",
    "TakeoverFault": ".safety",
    "TargetGuard": ".hand",
    "TorchPolicy": ".policy",
    "build_policy_observation": ".obs",
    "compute_reference_signature": ".reference",
    "encode_pen_position_axis_6d": ".obs",
    "encode_pen_pose_6d": ".obs",
    "export_onnx": ".policy",
    "is_lfs_pointer": ".policy",
    "load_checkpoint_actor": ".policy",
    "load_clip_reference": ".reference",
    "load_command_limits": ".config",
    "load_joint_parameters": ".config",
    "reference_tips": ".kinematics",
    "smoothstep_ramp": ".safety",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
