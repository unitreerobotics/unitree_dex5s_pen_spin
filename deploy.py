#!/usr/bin/env python3
"""Real-robot deployment CLI for the Dex5s pen-spin policy."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

PROBE_MAX_AMPLITUDE_RAD = 0.2
PROBE_EASE_S = 1.0


def _load_reference_tables(parameters_path=None):
    """Load every clip, verify the training reference signature, and hash params."""
    from unitree_dex5s_pen_spin.deploy.config import DEX5S_JOINT_ORDER
    from unitree_dex5s_pen_spin.deploy.reference import (
        DEFAULT_CLIPS_ROOT,
        DEFAULT_RECIPE_PATH,
        REPO_ROOT,
        compute_reference_signature,
        load_clip_reference,
    )
    from unitree_dex5s_pen_spin.hand.profiles import PRODUCTION_DEX5S
    from unitree_dex5s_pen_spin.tasks.pen_spin.dataset import load_dataset

    dataset = load_dataset(DEFAULT_RECIPE_PATH, root=DEFAULT_CLIPS_ROOT, verify=False)
    kwargs = {} if parameters_path is None else {"parameters_path": parameters_path}
    clips = [load_clip_reference(clip.path.stem, **kwargs) for clip in dataset.clips]
    signature = compute_reference_signature(clips)
    starts_path = REPO_ROOT / "data" / "starts.json"
    starts = json.loads(starts_path.read_text(encoding="utf-8"))
    if starts.get("joint_names") != list(DEX5S_JOINT_ORDER):
        raise ValueError(f"{starts_path} joint_names do not match DEX5S_JOINT_ORDER")
    if starts.get("reference_signature") != signature:
        raise ValueError(
            f"Reference signature {signature} does not match {starts_path} "
            f"({starts.get('reference_signature')})"
        )
    parameters_file = (
        Path(parameters_path)
        if parameters_path is not None
        else PRODUCTION_DEX5S.parameters_path
    )
    parameters_sha256 = hashlib.sha256(parameters_file.read_bytes()).hexdigest()
    return clips, signature, parameters_sha256


def _reference_bundle(clip_id, parameters_path=None):
    clips, signature, parameters_sha256 = _load_reference_tables(parameters_path)
    wanted = str(clip_id).split("/")[-1]
    selected = next((clip for clip in clips if clip.clip_id == wanted), None)
    if selected is None:
        raise ValueError(f"Unknown clip {clip_id!r}. Use a name such as clip_002.")
    return selected, signature, parameters_sha256


def command_check(args, parser):
    from unitree_dex5s_pen_spin.deploy.config import (
        COMMAND_DIM,
        DEX5S_JOINT_ORDER,
        OBS_DIM,
        DeploymentConfig,
        load_command_limits,
    )
    from unitree_dex5s_pen_spin.deploy.policy import load_checkpoint_actor
    from unitree_dex5s_pen_spin.deploy.pose import (
        AxisSignResolver,
        PlacementGate,
        PoseAdapter,
        PoseTimeout,
    )

    selected, signature, parameters_sha256 = _reference_bundle(
        args.clip, args.parameters_path
    )
    limits = load_command_limits(args.parameters_path)
    load_checkpoint_actor(
        args.checkpoint,
        expected_parameters_sha256=parameters_sha256,
        expected_reference_signature=signature,
        allow_asset_mismatch=args.allow_checkpoint_asset_mismatch,
    )
    joint_count = len(DEX5S_JOINT_ORDER)
    print(f"checkpoint: {args.checkpoint} actor={OBS_DIM}->{joint_count}")
    print(
        f"reference: clip={selected.clip_id} frames={len(selected.joint_pos)} "
        f"signature={signature} parameters_sha256={parameters_sha256}"
    )
    print(
        f"obs_dim={OBS_DIM} slices motion={COMMAND_DIM} joint_pos={joint_count} "
        f"joint_vel={joint_count} object_pose=6 last_action={joint_count}"
    )
    print(
        f"command_limits: lower_min={limits[:, 0].min():.3f} "
        f"upper_max={limits[:, 1].max():.3f}"
    )
    if args.pose_endpoint:
        config = DeploymentConfig()
        adapter = PoseAdapter(
            args.pose_endpoint,
            clip=None,
            max_age=config.pose_max_age_s,
            startup_timeout_s=config.startup_timeout_s,
        )
        try:
            adapter.connect()
            deadline = time.monotonic() + config.startup_timeout_s
            while True:
                try:
                    now = time.time()
                    sample = adapter.poll(now=now, mono=time.monotonic())
                    break
                except PoseTimeout:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise
                    time.sleep(min(adapter.max_age, 0.05, remaining))
            pose_age_ms = (now - sample.timestamp) * 1000.0
            resolver = AxisSignResolver()
            resolved = resolver.resolve_sample(
                sample,
                reference_axis=selected.pen_features[0, 3:6],
                stamp=sample.received,
            )
            gate = PlacementGate(
                config.placement_max_pos_m, config.placement_max_shaft_deg
            )
            result = gate.check(resolved, selected.object_pose[0])
            print(f"{result.message} pose_age_ms={pose_age_ms:.0f}ms")
            if not result.passed:
                return 1
        finally:
            adapter.close()
    print("check: OK")
    return 0


def _validate_probe_args(parser, args):
    from unitree_dex5s_pen_spin.deploy.config import DEX5S_JOINT_ORDER

    motion_requested = args.joint is not None or args.amplitude is not None
    if args.read_only and motion_requested:
        parser.error("--read-only cannot be combined with --joint or --amplitude")
    if not motion_requested:
        if args.confirm:
            parser.error("--confirm only applies to a --joint/--amplitude probe")
        return
    if not args.confirm:
        parser.error("Motion probe requires --confirm")
    if args.joint is None or args.amplitude is None:
        parser.error("Motion probe requires both --joint and --amplitude")
    if args.joint not in DEX5S_JOINT_ORDER:
        parser.error(f"Unknown joint {args.joint!r}")
    if not math.isfinite(args.amplitude) or not (
        0.0 < args.amplitude <= PROBE_MAX_AMPLITUDE_RAD
    ):
        parser.error(
            f"--amplitude must be finite and in (0, {PROBE_MAX_AMPLITUDE_RAD}] rad"
        )


def command_probe(args, parser):
    from unitree_dex5s_pen_spin.deploy.config import (
        CTRL_DT,
        CTRL_HZ,
        DEX5S_JOINT_ORDER,
        JOINT_TO_WIRE_INDEX,
        DeploymentConfig,
        load_command_limits,
    )
    from unitree_dex5s_pen_spin.deploy.hand import Dex5sDdsHand, TargetGuard
    from unitree_dex5s_pen_spin.deploy.safety import (
        LoopOverrun,
        SignalGuard,
        TakeoverFault,
        smoothstep_ramp,
    )
    import numpy as np

    _validate_probe_args(parser, args)
    config = DeploymentConfig()
    read_only = args.joint is None or args.read_only
    hand = Dex5sDdsHand(
        interface=args.dds_interface,
        domain_id=args.domain_id,
        sdk_path=args.sdk_path,
        temperature_limit_c=config.temperature_limit_c,
        state_timeout_s=config.state_timeout_s,
        read_only=read_only,
    )
    signal_guard = SignalGuard()
    energized = False
    with signal_guard:
        try:
            hand.connect(startup_timeout=config.startup_timeout_s)
            state = hand.read_fresh(timeout=config.state_timeout_s)
            mode = "read-only" if args.joint is None else f"move {args.joint}"
            print(
                f"probe: {mode}; 22 motors on interface {args.dds_interface} "
                f"domain {args.domain_id} seq={state.seq} "
                f"max_temp={state.max_temperature_c:.1f}C"
            )
            for index, name in enumerate(DEX5S_JOINT_ORDER):
                wire_index = int(JOINT_TO_WIRE_INDEX[index])
                temperatures = state.temperatures_wire[wire_index]
                print(
                    f"  {name} wire[{wire_index}] q={state.q[index]:+.4f} "
                    f"dq={state.dq[index]:+.4f} "
                    f"temp={temperatures[0]:.1f}/{temperatures[1]:.1f}C"
                )
            print("probe: no motorstate or hand error faults")
            if args.joint is None:
                return 0

            limits = load_command_limits()
            measured_q = np.asarray(state.q, dtype=np.float64)
            outside = np.flatnonzero(
                (measured_q < limits[:, 0]) | (measured_q > limits[:, 1])
            )
            if outside.size:
                details = ", ".join(
                    f"{DEX5S_JOINT_ORDER[int(index)]}={measured_q[index]:+.3f} "
                    f"(limits {limits[index, 0]:+.3f}..{limits[index, 1]:+.3f})"
                    for index in outside
                )
                raise TakeoverFault(
                    f"Probe refused: measured joints outside command limits: {details}"
                )
            guard = TargetGuard(
                limits[:, 0],
                limits[:, 1],
                max_speed_rad_s=config.max_target_speed_rad_s,
                dt=CTRL_DT,
                takeover_tolerance_rad=config.takeover_tolerance_rad,
            )
            start = guard.check_takeover(measured_q)
            index = DEX5S_JOINT_ORDER.index(args.joint)
            peak_q = float(measured_q[index]) + float(args.amplitude)
            if peak_q < limits[index, 0] or peak_q > limits[index, 1]:
                parser.error(
                    f"Probe target for {args.joint} at {peak_q:+.3f} rad exceeds "
                    f"command limits ({limits[index, 0]:+.3f}..{limits[index, 1]:+.3f})"
                )
            target = start.copy()
            target[index] = peak_q
            last_seq = state.seq
            pending_state = state

            def stop_due(signal_guard, stop_on_request):
                if signal_guard.immediate:
                    return True
                return stop_on_request and signal_guard.requested

            def run_ramp(end, *, stop_on_request):
                nonlocal last_seq, energized, pending_state
                deadline = time.monotonic()
                last_send_time = None
                for sample in smoothstep_ramp(
                    guard.last_target.copy(), end, PROBE_EASE_S, CTRL_HZ
                ):
                    if stop_due(signal_guard, stop_on_request):
                        return False
                    if pending_state is not None:
                        current = pending_state
                        pending_state = None
                    else:
                        current = hand.read_fresh(
                            last_seq=last_seq, timeout=config.state_timeout_s
                        )
                    last_seq = current.seq
                    if stop_due(signal_guard, stop_on_request):
                        return False
                    now = time.monotonic()
                    lateness = now - deadline
                    if lateness > config.max_loop_overrun_s:
                        raise LoopOverrun(
                            f"Probe loop missed its {CTRL_DT:.2f} s deadline by "
                            f"{lateness:.3f} s"
                        )
                    elapsed = (
                        None if last_send_time is None else now - last_send_time
                    )
                    sent = guard.apply(sample, dt=elapsed)
                    if stop_due(signal_guard, stop_on_request):
                        return False
                    lateness = time.monotonic() - deadline
                    if lateness > config.max_loop_overrun_s:
                        raise LoopOverrun(
                            f"Probe loop missed its {CTRL_DT:.2f} s deadline by "
                            f"{lateness:.3f} s"
                        )
                    try:
                        hand.send(sent, kp=config.kp, kd=config.kd)
                    except BaseException:
                        if getattr(hand, "commanded", False):
                            energized = True
                        raise
                    energized = True
                    after = time.monotonic()
                    last_send_time = after
                    lateness = after - deadline
                    if lateness > config.max_loop_overrun_s:
                        raise LoopOverrun(
                            f"Probe loop missed its {CTRL_DT:.2f} s deadline by "
                            f"{lateness:.3f} s"
                        )
                    next_deadline = deadline + CTRL_DT
                    if next_deadline <= after:
                        next_deadline = after + CTRL_DT
                    deadline = next_deadline
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        time.sleep(remaining)
                return not signal_guard.immediate

            print(
                f"probe: easing {args.joint} by {args.amplitude:+.3f} rad "
                f"over {PROBE_EASE_S:.1f} s"
            )
            run_ramp(target, stop_on_request=True)
            if energized and not signal_guard.immediate:
                run_ramp(start, stop_on_request=False)
        finally:
            try:
                if energized and not read_only:
                    hand.release()
            finally:
                hand.close()
    if signal_guard.immediate:
        print("probe: immediate release requested")
        return 1
    if signal_guard.requested:
        print("probe: signal received; returned to start")
        return 1
    print("probe: returned to start")
    return 0


def _validate_run_args(parser, args):
    for flag, value in (
        ("--kp", args.kp),
        ("--kd", args.kd),
        ("--large-kp", args.large_kp),
        ("--large-kd", args.large_kd),
        ("--roll1-kp", args.roll1_kp),
        ("--roll1-kd", args.roll1_kd),
        ("--hold-ramp-seconds", args.hold_ramp_seconds),
        ("--max-tracking-lead", args.max_tracking_lead),
    ):
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"{flag} must be finite and non-negative")
    for name in (
        "move_seconds",
        "ease_seconds",
        "temperature_limit",
        "pose_max_age",
        "hold_seconds",
        "hold_max_speed",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            flag = "--" + name.replace("_", "-")
            parser.error(f"{flag} must be finite and positive")
    if args.domain_id < 0:
        parser.error("--domain-id must be non-negative")
    from unitree_dex5s_pen_spin.deploy.config import MAX_TEMPERATURE_LIMIT_C

    if args.temperature_limit > MAX_TEMPERATURE_LIMIT_C:
        parser.error(
            f"--temperature-limit must be in (0, {MAX_TEMPERATURE_LIMIT_C:.1f}]"
        )


def command_run(args, parser):
    _validate_run_args(parser, args)
    started = time.monotonic()

    def stage(message):
        elapsed_ms = (time.monotonic() - started) * 1000.0
        print(f"startup: +{elapsed_ms:.0f} ms {message}", flush=True)

    stage(f"loading reference and policy clip={args.clip} engine={args.engine}")
    from unitree_dex5s_pen_spin.deploy.config import (
        DeploymentConfig,
        load_command_limits,
    )
    from unitree_dex5s_pen_spin.deploy.hand import Dex5sDdsHand
    from unitree_dex5s_pen_spin.deploy.loop import DeploymentLoop, DeploymentState
    from unitree_dex5s_pen_spin.deploy.policy import (
        OnnxPolicy,
        TorchPolicy,
        export_onnx,
    )
    from unitree_dex5s_pen_spin.deploy.pose import PoseAdapter

    config = DeploymentConfig(
        clip=args.clip,
        pose_endpoint=args.pose_endpoint,
        frame_endpoint=args.frame_endpoint,
        dds_interface=args.dds_interface,
        domain_id=args.domain_id,
        kp=args.kp,
        kd=args.kd,
        large_kp=args.large_kp,
        large_kd=args.large_kd,
        roll1_kp=args.roll1_kp,
        roll1_kd=args.roll1_kd,
        pose_max_age_s=args.pose_max_age,
        temperature_limit_c=args.temperature_limit,
        move_ease_s=args.move_seconds,
        neutral_ease_s=args.ease_seconds,
        hold_s=args.hold_seconds,
        hold_ramp_s=args.hold_ramp_seconds,
        hold_max_speed_rad_s=args.hold_max_speed,
        max_tracking_lead_rad=args.max_tracking_lead,
        wait_for_confirmation=not args.no_wait,
        return_to_neutral=args.return_neutral,
        log_path=args.log,
    )
    selected, signature, parameters_sha256 = _reference_bundle(
        args.clip, args.parameters_path
    )
    limits = load_command_limits(args.parameters_path)
    with contextlib.ExitStack() as stack:
        if args.engine == "onnx":
            temporary = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="dex5s_deploy_onnx_")
            )
            onnx_path = Path(temporary) / "policy.onnx"
            export_onnx(
                args.checkpoint,
                onnx_path,
                expected_parameters_sha256=parameters_sha256,
                expected_reference_signature=signature,
                allow_asset_mismatch=args.allow_checkpoint_asset_mismatch,
            )
            policy = OnnxPolicy(onnx_path)
        else:
            policy = TorchPolicy.from_checkpoint(
                args.checkpoint,
                expected_parameters_sha256=parameters_sha256,
                expected_reference_signature=signature,
                allow_asset_mismatch=args.allow_checkpoint_asset_mismatch,
            )
        stage("reference and policy ready")
        pose = PoseAdapter(
            config.pose_endpoint,
            clip=None,
            max_age=config.pose_max_age_s,
            startup_timeout_s=config.startup_timeout_s,
        )
        hand = Dex5sDdsHand(
            interface=config.dds_interface,
            domain_id=config.domain_id,
            sdk_path=args.sdk_path,
            temperature_limit_c=config.temperature_limit_c,
            state_timeout_s=config.state_timeout_s,
        )
        loop = DeploymentLoop(
            config,
            selected,
            limits,
            policy,
            hand,
            pose,
        )
        result = loop.run()
    if result.fault is not None:
        print(f"aborted: {result.reason}", file=sys.stderr)
        return 1
    if result.state is not DeploymentState.DONE:
        print(f"stopped: {result.reason}", file=sys.stderr)
        return 1
    print(f"done: {result.reason} policy_ticks={result.policy_ticks}")
    return 0


def command_export_onnx(args, parser):
    from unitree_dex5s_pen_spin.deploy.policy import export_onnx

    _, signature, parameters_sha256 = _load_reference_tables(args.parameters_path)
    max_difference = export_onnx(
        args.checkpoint,
        args.output,
        expected_parameters_sha256=parameters_sha256,
        expected_reference_signature=signature,
        allow_asset_mismatch=args.allow_checkpoint_asset_mismatch,
    )
    print(f"exported {args.output} max_abs_difference={max_difference:.3e}")
    return 0


def build_parser():
    from unitree_dex5s_pen_spin.deploy.config import (
        DEFAULT_HOLD_MAX_SPEED_RAD_S,
        DEFAULT_HOLD_RAMP_S,
        DEFAULT_HOLD_S,
        DEFAULT_KD,
        DEFAULT_KP,
        DEFAULT_MAX_TRACKING_LEAD_RAD,
        MAX_TEMPERATURE_LIMIT_C,
        POSE_MAX_AGE_S,
        TEMPERATURE_LIMIT_C,
    )

    parser = argparse.ArgumentParser(
        prog="deploy.py",
        description="Real-robot deployment for the Dex5s pen-spin policy.",
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser(
        "check",
        help="Validate checkpoint provenance, reference tables, and pose.",
        allow_abbrev=False,
    )
    check.add_argument("--checkpoint", type=Path, required=True)
    check.add_argument("--clip", default="clip_002")
    check.add_argument("--pose-endpoint", default=None)
    check.add_argument("--parameters-path", type=Path, default=None)
    check.add_argument("--allow-checkpoint-asset-mismatch", action="store_true")
    check.set_defaults(handler=command_check)

    probe = subparsers.add_parser(
        "probe",
        help="Hardware bring-up: read hand state or ease one joint.",
        allow_abbrev=False,
    )
    probe.add_argument("--dds-interface", default="lo")
    probe.add_argument("--domain-id", type=int, default=0)
    probe.add_argument("--sdk-path", default=None)
    probe.add_argument(
        "--read-only",
        action="store_true",
        help="Read hand state without sending commands (the default).",
    )
    probe.add_argument("--joint", default=None)
    probe.add_argument("--amplitude", type=float, default=None)
    probe.add_argument("--confirm", action="store_true")
    probe.set_defaults(handler=command_probe)

    run = subparsers.add_parser(
        "run",
        help="Run the 50 Hz ramp, hold, and tracking state machine.",
        allow_abbrev=False,
    )
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--clip", default="clip_002")
    run.add_argument("--pose-endpoint", default="tcp://127.0.0.1:5565")
    run.add_argument("--frame-endpoint", default=None)
    run.add_argument("--dds-interface", default="lo")
    run.add_argument("--domain-id", type=int, default=0)
    run.add_argument("--sdk-path", default=None)
    run.add_argument("--kp", type=float, default=DEFAULT_KP)
    run.add_argument("--kd", type=float, default=DEFAULT_KD)
    run.add_argument(
        "--large-kp",
        type=float,
        default=None,
        help="Optional kp for the eight large proximal joints.",
    )
    run.add_argument(
        "--large-kd",
        type=float,
        default=None,
        help="Optional kd for the eight large proximal joints.",
    )
    run.add_argument(
        "--roll1-kp",
        type=float,
        default=None,
        help=(
            "Optional kp for the four finger roll1 joints; overrides --large-kp."
        ),
    )
    run.add_argument(
        "--roll1-kd",
        type=float,
        default=None,
        help=(
            "Optional kd for the four finger roll1 joints; overrides --large-kd."
        ),
    )
    run.add_argument(
        "--return-neutral",
        action="store_true",
        help=(
            "Smoothly ramp joints back to neutral pose on stop/completion "
            "instead of releasing in place."
        ),
    )
    run.add_argument("--engine", choices=("torch", "onnx"), default="torch")
    run.add_argument("--move-seconds", type=float, default=2.0)
    run.add_argument("--ease-seconds", type=float, default=2.0)
    run.add_argument(
        "--hold-seconds",
        type=float,
        default=DEFAULT_HOLD_S,
        help="Policy warm-up hold on reference frame 0 before tracking.",
    )
    run.add_argument(
        "--hold-ramp-seconds",
        type=float,
        default=DEFAULT_HOLD_RAMP_S,
        help="Smoothstep ramp duration for the policy raw action during HOLD.",
    )
    run.add_argument(
        "--hold-max-speed",
        type=float,
        default=DEFAULT_HOLD_MAX_SPEED_RAD_S,
        help="Target slew rate limit (rad/s) during HOLD.",
    )
    run.add_argument(
        "--max-tracking-lead",
        type=float,
        default=DEFAULT_MAX_TRACKING_LEAD_RAD,
        help=(
            "Maximum target lead (rad) beyond measured q on finger roll1 joints; "
            "0 disables."
        ),
    )
    run.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional .npz file or output directory for per-tick telemetry.",
    )
    run.add_argument(
        "--temperature-limit",
        type=float,
        default=TEMPERATURE_LIMIT_C,
        help=(
            f"Motor temperature fault threshold in Celsius, in "
            f"(0, {MAX_TEMPERATURE_LIMIT_C:.1f}]."
        ),
    )
    run.add_argument("--pose-max-age", type=float, default=POSE_MAX_AGE_S)
    run.add_argument("--parameters-path", type=Path, default=None)
    run.add_argument("--allow-checkpoint-asset-mismatch", action="store_true")
    run.add_argument("--no-wait", action="store_true")
    run.set_defaults(handler=command_run)

    export = subparsers.add_parser(
        "export-onnx",
        help="Export and verify the checkpoint actor as ONNX.",
        allow_abbrev=False,
    )
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--parameters-path", type=Path, default=None)
    export.add_argument("--allow-checkpoint-asset-mismatch", action="store_true")
    export.set_defaults(handler=command_export_onnx)

    return parser


def main(argv=None):
    from unitree_dex5s_pen_spin.deploy.safety import SafetyFault

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args, parser)
    except (ValueError, RuntimeError, OSError, ImportError, SafetyFault) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
