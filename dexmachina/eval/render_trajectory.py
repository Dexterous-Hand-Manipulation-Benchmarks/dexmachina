"""Render a saved evaluation trajectory to an mp4: the scored episode, replayed from its recorded states.

No policy and no physics step: each frame sets the object and both hands to the states the recorder saved for that
step (the pre-reset state the ADD was computed on), so the video shows exactly what was scored, for any method. With
the demo panel, the same env is then set to the paired demo frame (demo object state, retargeted hand joints) and
rendered again, side by side.

    python -m dexmachina.eval.render_trajectory --trajectory <run>/trajectory.npz --run-dir <run>
"""

import argparse
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
from dexmachina.envs.evaluation import NEVER_NAN, NOT_STORED, FloatArray, Trajectory, load_trajectory
from dexmachina.envs.run_spec import RunSpec, current_dexmachina_state, load_run_spec

# Genesis (also through dexmachina.envs.factory), cv2 and imageio are imported where they are used: frame_states needs
# none of them, and dexmachina does not declare cv2 or imageio (every method's environment has them).
if TYPE_CHECKING:
    from dexmachina.envs.base_env import BaseEnv

CM_PER_M = 100.0
SIDES = ("left", "right")
# The object's demo state per frame: root position (3), root quaternion (4), then the joint positions.
DEMO_ROOT_POS = slice(0, 3)
DEMO_ROOT_QUAT = slice(3, 7)
DEMO_JOINTS_START = 7
# H.264 in yuv420p needs even frame sides; imageio would otherwise rescale to a multiple of 16.
MACRO_BLOCK_SIZE = 2
VIDEO_SUFFIX = ".mp4"
TEXT_COLOR = (255, 255, 255)
ALERT_COLOR = (255, 60, 60)
TEXT_SCALE = 0.5
TEXT_LINE_PX = 20


@dataclass(frozen=True, eq=False)
class FrameState:
    """What one video frame shows: the recorded states of one step of one env, and its labels."""

    object_root_pos: FloatArray  # (3,)
    object_root_quat: FloatArray  # (4,)
    object_joint_pos: FloatArray  # (num_joints,)
    left_hand_dof_pos: FloatArray  # (left hand's num_dofs,)
    right_hand_dof_pos: FloatArray  # (right hand's num_dofs,)
    demo_frame: int
    add_mean_cm: float  # mean over the ADD parts; NaN in NaN frames
    dropped: bool
    # None, or the env's first NaN step once the frame is at or past it; the states are then those of the step before.
    nan_since: int | None


def frame_states(trajectory: Trajectory, env_index: int) -> list[FrameState]:
    num_steps, num_envs = trajectory.demo_frame.shape
    _check_env_index(env_index, num_envs)
    nan_from = int(trajectory.nan_from[env_index])
    if nan_from == 0:
        raise ValueError(
            f"env {env_index} of the {trajectory.hand}/{trajectory.clip} trajectory is NaN from step 0, so it has no "
            "finite state to show. Its score counts every frame as a miss; there is nothing to render for this env."
        )
    states: list[FrameState] = []
    for step in range(num_steps):
        nan_since = None if nan_from == NEVER_NAN or step < nan_from else nan_from
        shown = step if nan_since is None else nan_from - 1
        states.append(
            FrameState(
                object_root_pos=trajectory.object_root_pos[shown, env_index],
                object_root_quat=trajectory.object_root_quat[shown, env_index],
                object_joint_pos=trajectory.object_joint_pos[shown, env_index],
                left_hand_dof_pos=trajectory.left_hand_dof_pos[shown, env_index],
                right_hand_dof_pos=trajectory.right_hand_dof_pos[shown, env_index],
                demo_frame=int(trajectory.demo_frame[step, env_index]),
                add_mean_cm=float(np.mean(trajectory.add[step, env_index])) * CM_PER_M,
                dropped=bool(trajectory.dropped[step, env_index]),
                nan_since=nan_since,
            )
        )
    return states


def check_replayable(trajectory: Trajectory, run_spec: RunSpec, output: Path, env_index: int) -> None:
    """Refuses what would render a different task or overwrite a video; warns if the env code moved since."""
    from dexmachina.envs.factory import task_hash

    if sys.platform == "darwin":
        raise RuntimeError(
            "dexmachina cannot render on macOS (BaseEnv refuses record_video there). Render the trajectory on Linux."
        )
    if trajectory.spec_hash == NOT_STORED:
        raise ValueError(
            f"the {trajectory.hand}/{trajectory.clip} trajectory carries no spec hash, so nothing shows which task it "
            "was recorded on. Only trajectories saved by an evaluation (with the run's task hash) can be rendered."
        )
    spec = run_spec.spec
    # Hand and clip are part of the task hash too; checked first for the clearer message.
    if (trajectory.hand, trajectory.clip) != (spec.hand, spec.clip):
        raise ValueError(
            f"the trajectory is {trajectory.hand}/{trajectory.clip} but the run spec is {spec.hand}/{spec.clip}, so "
            "the scene would show another hand or object. Pass the run directory the trajectory was evaluated from."
        )
    if task_hash(spec) != trajectory.spec_hash:
        raise ValueError(
            f"the trajectory was recorded on task {trajectory.spec_hash}, but the run spec describes task "
            f"{task_hash(spec)}, so the replayed scene would differ from the scored one. Pass the run directory the "
            "trajectory was evaluated from."
        )
    _check_env_index(env_index, trajectory.demo_frame.shape[1])
    if output.exists():
        raise FileExistsError(
            f"{output} exists already. Render into a new path (--out), or delete the file if it is stale."
        )
    if output.suffix != VIDEO_SUFFIX or not output.parent.is_dir():
        raise ValueError(
            f"{output} is not an {VIDEO_SUFFIX} path in an existing directory, and the video is written as H.264 "
            f"{VIDEO_SUFFIX}. Pass an --out ending in {VIDEO_SUFFIX} whose directory exists."
        )
    current_sha = current_dexmachina_state().sha
    if current_sha != trajectory.dexmachina_sha:
        warnings.warn(
            f"the trajectory was recorded with dexmachina {trajectory.dexmachina_sha[:12]}, this checkout is "
            f"{current_sha[:12]}. The states are the recorded ones, but changed assets or kinematics would draw them "
            "differently. Render with the recording commit checked out if the video looks wrong.",
            stacklevel=2,
        )


def build_render_env(run_spec: RunSpec, camera: str = "front") -> "BaseEnv":
    """The run's eval env (one env, protocol settings) with a camera; needs `gs.init` first."""
    import genesis as gs
    from dexmachina.envs.factory import make_eval_env, task_hash

    render_spec = replace(run_spec.spec, record_video=True, render_camera=camera)
    if task_hash(render_spec) != task_hash(run_spec.spec):
        raise ValueError(
            "switching on the camera changed the task hash, so a display field is counted as part of the task. "
            "Add record_video and render_camera to NOT_IN_TASK_HASH in dexmachina/envs/factory.py."
        )
    env = make_eval_env(render_spec, str(gs.device))
    if camera not in env.cameras:
        raise ValueError(f"the env has no camera {camera!r}; it has {sorted(env.cameras)}.")
    return env


def set_frame_state(env: "BaseEnv", state: FrameState) -> None:
    """Sets the object and both hands of env 0 to a recorded state, without a physics step."""
    _set_object(env, state.object_root_pos, state.object_root_quat, state.object_joint_pos)
    _set_hands(env, {"left": state.left_hand_dof_pos, "right": state.right_hand_dof_pos}, "recorded")


def set_demo_state(env: "BaseEnv", demo_frame: int) -> None:
    """Sets env 0 to the demo's object state and the retargeted hand joints of one demo frame."""
    obj = env.object
    assert obj is not None and obj.demo_states is not None, "make_eval_env refuses envs without a demo"
    demo = obj.demo_states[demo_frame].detach().cpu().numpy()
    _set_object(env, demo[DEMO_ROOT_POS], demo[DEMO_ROOT_QUAT], demo[DEMO_JOINTS_START:])
    hands: dict[str, FloatArray] = {}
    for side in SIDES:
        residual_qpos = env.robots[side].residual_qpos
        if residual_qpos is None:
            raise ValueError(
                f"the {side} hand has no retargeted joint positions (no residual_qpos in its retarget data), so there "
                "is no demo hand to show. Render with --no-demo."
            )
        hands[side] = residual_qpos[demo_frame].detach().cpu().numpy()
    _set_hands(env, hands, "retargeted demo")


def render_trajectory(
    trajectory: Trajectory,
    run_spec: RunSpec,
    output: Path,
    *,
    env_index: int = 0,
    show_demo: bool = True,
    show_text: bool = True,
    camera: str = "front",
    fps: int | None = None,
) -> Path:
    """Writes the video of one env of the trajectory to `output` and returns it; the caller has called `gs.init`."""
    check_replayable(trajectory, run_spec, output, env_index)
    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}. Leave it out for real time (one frame per env step).")
    states = frame_states(trajectory, env_index)
    try:
        import imageio.v2 as imageio
    except ImportError as error:
        raise ImportError(
            "rendering needs imageio with its ffmpeg plugin to write the video. Install imageio and imageio-ffmpeg."
        ) from error
    if show_text:
        try:
            import cv2  # noqa: F401  (the labels need it; fail before the slow scene build)
        except ImportError as error:
            raise ImportError("the labels need opencv. Install opencv-python, or render with --no-text.") from error
    env = build_render_env(run_spec, camera)
    frame_rate = fps if fps is not None else round(1.0 / env.dt)
    writer: Any = imageio.get_writer(str(output), fps=frame_rate, codec="libx264", macro_block_size=MACRO_BLOCK_SIZE)
    try:
        for step, state in enumerate(states):
            set_frame_state(env, state)
            image = _render(env, camera)
            if show_text:
                _label_policy(image, step, len(states), state)
            if show_demo:
                set_demo_state(env, state.demo_frame)
                demo_image = _render(env, camera)
                if show_text:
                    _put_lines(demo_image, [(f"demo frame {state.demo_frame}", TEXT_COLOR)])
                image = np.concatenate([image, demo_image], axis=1)
            writer.append_data(image)
        writer.close()
    except BaseException:
        # A partial video would block the next attempt (an existing output is refused) and look like a result.
        # imageio's close is a no-op the second time, also after a failed first close.
        try:
            writer.close()
        finally:
            output.unlink(missing_ok=True)
        raise
    return output


def _check_env_index(env_index: int, num_envs: int) -> None:
    if not 0 <= env_index < num_envs:
        raise ValueError(
            f"env index {env_index} is outside the trajectory's {num_envs} env(s); pick 0 to {num_envs - 1}."
        )


def _as_row(values: FloatArray, env: "BaseEnv") -> torch.Tensor:
    return torch.as_tensor(np.asarray(values, dtype=np.float32), device=env.device)[None]


def _set_object(env: "BaseEnv", root_pos: FloatArray, root_quat: FloatArray, joint_pos: FloatArray) -> None:
    obj = env.object
    assert obj is not None, "make_eval_env refuses envs without an object"
    if len(joint_pos) != obj.num_joints:
        raise ValueError(
            f"the object state has {len(joint_pos)} joint position(s), the env's object has {obj.num_joints}, so the "
            "trajectory was recorded with another object or asset. Render with the recording's dexmachina commit."
        )
    obj.set_object_state(
        root_pos=_as_row(root_pos, env),
        root_quat=_as_row(root_quat, env),
        joint_qpos=_as_row(joint_pos, env),
        env_idxs=torch.tensor([0], device=env.device),
    )


def _set_hands(env: "BaseEnv", dof_pos: dict[str, FloatArray], source: str) -> None:
    for side in SIDES:
        entity = env.robots[side].entity
        if len(dof_pos[side]) != entity.n_dofs:
            raise ValueError(
                f"the {source} {side} hand state has {len(dof_pos[side])} DoF positions, the env's {side} hand has "
                f"{entity.n_dofs}, so they belong to another hand model or asset version. Render with the recording's "
                "dexmachina commit."
            )
        entity.set_dofs_position(
            position=_as_row(dof_pos[side], env), zero_velocity=True, envs_idx=torch.tensor([0], device=env.device)
        )


def _render(env: "BaseEnv", camera: str) -> npt.NDArray[np.uint8]:
    # Genesis refreshes the render poses only when the sim time advanced; setting states does not advance it.
    env.scene.visualizer.reset()
    rgb = env.cameras[camera].render()[0]
    # A copy: the labels are drawn into it, and the next render may reuse the renderer's buffer.
    return np.array(rgb, dtype=np.uint8, order="C")


def _label_policy(image: npt.NDArray[np.uint8], step: int, num_steps: int, state: FrameState) -> None:
    lines = [(f"step {step + 1}/{num_steps}  ADD {state.add_mean_cm:.1f} cm", TEXT_COLOR)]
    if state.dropped:
        lines.append(("DROPPED", ALERT_COLOR))
    if state.nan_since is not None:
        lines.append((f"NaN from step {state.nan_since + 1}: frozen", ALERT_COLOR))
    _put_lines(image, lines)


def _put_lines(image: npt.NDArray[np.uint8], lines: list[tuple[str, tuple[int, int, int]]]) -> None:
    import cv2

    for row, (text, color) in enumerate(lines, start=1):
        cv2.putText(image, text, (8, row * TEXT_LINE_PX), cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, color, 1, cv2.LINE_AA)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trajectory", type=Path, required=True, help="a .npz written by save_trajectory")
    parser.add_argument("--run-dir", type=Path, required=True, help="the directory with the run's env_spec.json")
    parser.add_argument("--out", type=Path, default=None, help="default: the trajectory path with suffix .mp4")
    parser.add_argument("--env-index", type=int, default=0)
    parser.add_argument("--no-demo", action="store_true", help="only the policy, without the demo panel")
    parser.add_argument("--no-text", action="store_true", help="no step, ADD and drop labels")
    parser.add_argument("--camera", default="front", help="a camera of the env (base_env camera_kwargs)")
    parser.add_argument("--fps", type=int, default=None, help="default: real time, one frame per env step")
    args = parser.parse_args(argv)

    import genesis as gs

    gs.init(backend=gs.cpu, logging_level="warning")
    output: Path = args.out if args.out is not None else args.trajectory.with_suffix(".mp4")
    render_trajectory(
        load_trajectory(args.trajectory),
        load_run_spec(args.run_dir),
        output,
        env_index=args.env_index,
        show_demo=not args.no_demo,
        show_text=not args.no_text,
        camera=args.camera,
        fps=args.fps,
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
