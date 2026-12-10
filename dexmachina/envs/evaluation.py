"""Record an evaluation rollout and score it: one recorder and one scorer for every method.

The recorder never reads an env. An adapter builds one `StepRecord` per env step from the env's online ADD, taken
after the step's time counter advanced and before the reset (the state after step t meets demo frame t + 1; the last
step is scored before its reset). The scorer turns the finished `Trajectory` into every eval metric.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import torch

from dexmachina.envs.add_metric import ADD_AUC_THRESHOLDS, ADD_PARTS, compute_auc
from dexmachina.envs.run_spec import DexmachinaState, current_dexmachina_state
from dexmachina.envs.vec_env import POLICY_OBS_KEY

if TYPE_CHECKING:
    from dexmachina.envs.base_env import BaseEnv

# The per-env ADD of a part in `extras["log"]` after a step (base_env.py).
ADD_LOG_KEY = "add_{part}"
SUCCESS_2CM_M = 0.02
SUCCESS_5CM_M = 0.05
# Marks an env whose NaN mask was never set in `Trajectory.nan_from`.
NEVER_NAN = -1
# A trajectory that is scored in memory and never stored carries no spec hash or dexmachina commit.
NOT_STORED = ""
# The shared default seed for the methods' evaluations (FlashSAC's so far), set after the eval env is built so it
# does not depend on the training seed. Nothing random reaches the eval rollout today (one env, no randomisation,
# deterministic actions); a fixed seed keeps it so if something random is added, instead of varying with the training seed.
EVAL_SEED = 0
# Prefix of every benchmark key in W&B. Not "eval/": the methods' in-training evaluations log their own eval/* keys,
# and the two must not share a chart.
BENCHMARK_PREFIX = "benchmark"
# BaseEnv's reset and step with use_rl_games (its default): the observation dict comes first.
EnvReset = Callable[[], "tuple[dict[str, torch.Tensor], dict[str, Any]]"]
EnvStep = Callable[
    ["torch.Tensor"], "tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]"
]

FloatArray = npt.NDArray[np.floating[Any]]
IntArray = npt.NDArray[np.integer[Any]]
BoolArray = npt.NDArray[np.bool_]
# Turns the AUC of each part into one value. `auc_add` (the mean) stays fixed: it is the number methods are
# compared on.
PartAggregation = Callable[[Mapping[str, float]], float]
PART_AGGREGATIONS: Mapping[str, PartAggregation] = {
    "median": lambda auc: float(np.median(list(auc.values()))),
    "min": lambda auc: float(min(auc.values())),
    "max": lambda auc: float(max(auc.values())),
    "std": lambda auc: float(np.std(list(auc.values()))),
}


def paired_demo_frame(step: int, num_demo_frames: int) -> int:
    """The demo frame the env pairs with the state after `step` (0-based): t + 1, clamped like `ADDMetric.compute`.

    A clip of F frames has episode length F, so the last step pairs with frame F - 1 for the second time and frame 0
    is never scored (the team's scoring convention, kept as the env defines it).
    """
    return min(step + 1, num_demo_frames - 1)


@dataclass(frozen=True, eq=False)
class StepRecord:
    """What an adapter reports for one env step; arrays have one row per env."""

    object_root_pos: FloatArray  # (num_envs, 3)
    object_root_quat: FloatArray  # (num_envs, 4)
    object_joint_pos: FloatArray  # (num_envs, num_joints)
    # Every DoF of the hand's entity in its own order, what set_dofs_position takes back: a replay renders from these.
    # Bimanual envs only, like BaseEnv's contact setup: an env without both hands fails here with a KeyError.
    left_hand_dof_pos: FloatArray  # (num_envs, left hand's num_dofs)
    right_hand_dof_pos: FloatArray  # (num_envs, right hand's num_dofs)
    add: FloatArray  # (num_envs, len(ADD_PARTS)), metres, columns in ADD_PARTS order
    nan_mask: BoolArray  # (num_envs,), the env's NaN flag before the step's reset
    reset_mask: BoolArray  # (num_envs,), the env was reset at the end of this step
    dropped: BoolArray  # (num_envs,), object below the table; a record only, it does not reset
    demo_frame: IntArray  # (num_envs,), the demo frame the env paired with this step


@dataclass(frozen=True, eq=False)
class Trajectory:
    """A finished rollout of `num_steps` steps; NaN envs hold NaN from `nan_from` on."""

    hand: str
    clip: str
    spec_hash: str
    dexmachina_sha: str
    object_root_pos: FloatArray  # (num_steps, num_envs, 3)
    object_root_quat: FloatArray  # (num_steps, num_envs, 4)
    object_joint_pos: FloatArray  # (num_steps, num_envs, num_joints)
    left_hand_dof_pos: FloatArray  # (num_steps, num_envs, left hand's num_dofs)
    right_hand_dof_pos: FloatArray  # (num_steps, num_envs, right hand's num_dofs)
    add: FloatArray  # (num_steps, num_envs, len(ADD_PARTS))
    dropped: BoolArray  # (num_steps, num_envs)
    demo_frame: IntArray  # (num_steps, num_envs)
    nan_from: IntArray  # (num_envs,), first NaN step or NEVER_NAN


_TRAJECTORY_TEXT_FIELDS = ("hand", "clip", "spec_hash", "dexmachina_sha")


def save_trajectory(path: Path, trajectory: Trajectory) -> None:
    """Writes the trajectory as one .npz file that `load_trajectory` reads back; an existing file is never replaced."""
    if path.exists():
        raise FileExistsError(
            f"{path} exists already. Replacing it would overwrite the trajectory of an earlier evaluation that its "
            "scores were computed from. Evaluate into a new directory, or delete the file if it is stale."
        )
    np.savez(path, **{f.name: getattr(trajectory, f.name) for f in fields(trajectory)})


def load_trajectory(path: Path) -> Trajectory:
    with np.load(path, allow_pickle=False) as stored:
        values: dict[str, Any] = {name: stored[name] for name in stored.files}
    missing = {f.name for f in fields(Trajectory)} - values.keys()
    if missing:
        raise ValueError(
            f"{path} is not a saved Trajectory: it lacks {sorted(missing)}. It was not written by save_trajectory "
            "or by another version of it. Evaluate again to write it."
        )
    for name in _TRAJECTORY_TEXT_FIELDS:
        values[name] = str(values[name])
    return Trajectory(**values)


class EvalRecorder:
    """Collects `StepRecord`s of one episode of `num_steps` steps and checks they follow the eval protocol."""

    def __init__(self, num_steps: int, num_envs: int, num_demo_frames: int) -> None:
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.num_demo_frames = num_demo_frames
        self._records: list[StepRecord] = []
        self._nan_from: IntArray = np.full(num_envs, NEVER_NAN, dtype=np.int64)

    def record(self, record: StepRecord) -> None:
        step = len(self._records)
        if step >= self.num_steps:
            raise ValueError(
                f"step {step} was recorded but the episode has {self.num_steps} steps. The env did not reset at "
                "the end of the episode, or the recorder was reused: build a new EvalRecorder for each episode."
            )
        record = self._copied(record)
        self._set_nan_from(step, record.nan_mask)
        self._check_reset(step, record.reset_mask)
        self._check_demo_frame(step, record.demo_frame)
        self._records.append(self._without_nan_envs(record))

    def trajectory(self, hand: str, clip: str, spec_hash: str, dexmachina_sha: str) -> Trajectory:
        if len(self._records) != self.num_steps:
            raise ValueError(
                f"{len(self._records)} of {self.num_steps} steps were recorded. Record every step of the episode "
                "before building the trajectory; a shorter one would be scored as if it were a full episode."
            )
        return Trajectory(
            hand=hand,
            clip=clip,
            spec_hash=spec_hash,
            dexmachina_sha=dexmachina_sha,
            object_root_pos=np.stack([r.object_root_pos for r in self._records]),
            object_root_quat=np.stack([r.object_root_quat for r in self._records]),
            object_joint_pos=np.stack([r.object_joint_pos for r in self._records]),
            left_hand_dof_pos=np.stack([r.left_hand_dof_pos for r in self._records]),
            right_hand_dof_pos=np.stack([r.right_hand_dof_pos for r in self._records]),
            add=np.stack([r.add for r in self._records]),
            dropped=np.stack([r.dropped for r in self._records]),
            demo_frame=np.stack([r.demo_frame for r in self._records]),
            nan_from=self._nan_from.copy(),
        )

    def _set_nan_from(self, step: int, nan_mask: BoolArray) -> None:
        self._nan_from[nan_mask & (self._nan_from == NEVER_NAN)] = step

    def _nan_from_before(self, step: int) -> BoolArray:
        """Envs that are not NaN yet or turn NaN at this step; a NaN env's frame counter restarts after its reset."""
        return (self._nan_from == NEVER_NAN) | (self._nan_from == step)

    def _check_reset(self, step: int, reset_mask: BoolArray) -> None:
        expected = step == self.num_steps - 1
        wrong = (reset_mask != expected) & (self._nan_from == NEVER_NAN)
        if wrong.any():
            env = int(np.flatnonzero(wrong)[0])
            raise ValueError(
                f"env {env} had reset={bool(reset_mask[env])} at step {step}, expected {expected} (resets are "
                f"expected only at the last step, {self.num_steps - 1}). Likely cause: the eval env still has "
                "early resets (early_reset_threshold > 0), is_eval is off, or the episode length differs from the "
                "recorder's num_steps."
            )

    def _check_demo_frame(self, step: int, demo_frame: IntArray) -> None:
        expected = paired_demo_frame(step, self.num_demo_frames)
        wrong = (demo_frame != expected) & self._nan_from_before(step)
        if wrong.any():
            env = int(np.flatnonzero(wrong)[0])
            raise ValueError(
                f"env {env} paired demo frame {int(demo_frame[env])} with step {step}, expected {expected} (state "
                "after step t meets frame t + 1). Likely cause: the adapter read the frame counter before the "
                "step instead of after it, or after the reset."
            )

    def _copied(self, record: StepRecord) -> StepRecord:
        """A private copy: dexmachina updates its buffers in place, so stored views would change later."""
        for field in fields(record):
            values: npt.NDArray[Any] = getattr(record, field.name)
            if values.shape[0] != self.num_envs:
                raise ValueError(
                    f"StepRecord.{field.name} has {values.shape[0]} rows, expected one per env ({self.num_envs}). "
                    "Likely cause: the adapter built the record from a different env than the recorder's num_envs."
                )
        return replace(record, **{field.name: getattr(record, field.name).copy() for field in fields(record)})

    def _without_nan_envs(self, record: StepRecord) -> StepRecord:
        """NaN envs hold NaN from their first NaN step on, so a later cleared flag changes nothing."""
        nan_env = self._nan_from != NEVER_NAN
        record.add[nan_env] = np.nan
        record.object_root_pos[nan_env] = np.nan
        record.object_root_quat[nan_env] = np.nan
        record.object_joint_pos[nan_env] = np.nan
        record.left_hand_dof_pos[nan_env] = np.nan
        record.right_hand_dof_pos[nan_env] = np.nan
        return record


def _all_dofs_position(entity: Any) -> FloatArray:
    return entity.get_dofs_position().detach().cpu().numpy().astype(np.float64)


class _PreResetTap:
    """Copies the object and hand state and the env's counters inside a step, before the reset overwrites them.

    `BaseEnv.step` computes the ADD right after `_compute_intermediate_values`, so the state read there is the one
    that was scored.
    """

    def __init__(self, env: "BaseEnv") -> None:
        self.env = env
        self.root_pos: FloatArray = np.empty(0)
        self.root_quat: FloatArray = np.empty(0)
        self.joint_pos: FloatArray = np.empty(0)
        self.left_hand_dof_pos: FloatArray = np.empty(0)
        self.right_hand_dof_pos: FloatArray = np.empty(0)
        self.dropped: BoolArray = np.empty(0, dtype=np.bool_)
        self.episode_length: IntArray = np.empty(0, dtype=np.int64)
        self.nan_mask: BoolArray = np.empty(0, dtype=np.bool_)
        self._compute_intermediate_values: Callable[[], None] = env._compute_intermediate_values  # pyright: ignore[reportPrivateUsage]
        env._compute_intermediate_values = self._tapped  # pyright: ignore[reportPrivateUsage]

    def release(self) -> None:
        self.env._compute_intermediate_values = self._compute_intermediate_values  # pyright: ignore[reportPrivateUsage]

    def _tapped(self) -> None:
        self._compute_intermediate_values()
        obj = self.env.object
        assert obj is not None
        self.root_pos = obj.root_pos.detach().cpu().numpy().astype(np.float64)
        self.root_quat = obj.root_quat.detach().cpu().numpy().astype(np.float64)
        self.joint_pos = obj.dof_pos.detach().cpu().numpy().astype(np.float64)
        self.left_hand_dof_pos = _all_dofs_position(self.env.robots["left"].entity)
        self.right_hand_dof_pos = _all_dofs_position(self.env.robots["right"].entity)
        # The same test as BaseEnv._get_dones; under is_eval it is a record only, not a reset.
        self.dropped = (obj.root_pos[:, 2] < self.env.table_height).detach().cpu().numpy()
        self.episode_length = self.env.episode_length_buf.detach().cpu().numpy().astype(np.int64)
        self.nan_mask = self.env.nan_envs.detach().cpu().numpy().copy()


def rollout_episode(
    env: "BaseEnv",
    next_actions: "Callable[[torch.Tensor], torch.Tensor]",
    hand: str,
    clip: str,
    spec_hash: str,
    dexmachina_sha: str,
) -> Trajectory:
    """Runs one eval episode of an env from `make_eval_env` and records it.

    `next_actions` maps the observation before each step to that step's actions.
    """
    if env.object is None or env.object.demo_states is None:
        raise ValueError(
            f"the env for {hand}/{clip} has no object with a demo trajectory, so there is no ADD to record. "
            "Evaluate a spec with an object and a retargeted clip."
        )
    num_steps: int = env.max_episode_length
    num_demo_frames: int = env.object.demo_states.shape[0]
    recorder = EvalRecorder(num_steps, env.num_envs, num_demo_frames)
    tap = _PreResetTap(env)
    env_step = cast(EnvStep, env.step)
    observations, _ = cast(EnvReset, env.reset)()
    try:
        for _ in range(num_steps):
            observations, _, _, time_outs, extras = env_step(next_actions(observations[POLICY_OBS_KEY]))
            add = np.stack(
                [extras["log"][ADD_LOG_KEY.format(part=part)].detach().cpu().numpy() for part in ADD_PARTS], axis=-1
            )
            recorder.record(
                StepRecord(
                    object_root_pos=tap.root_pos,
                    object_root_quat=tap.root_quat,
                    object_joint_pos=tap.joint_pos,
                    left_hand_dof_pos=tap.left_hand_dof_pos,
                    right_hand_dof_pos=tap.right_hand_dof_pos,
                    add=add.astype(np.float64),
                    nan_mask=tap.nan_mask,
                    reset_mask=time_outs.detach().cpu().numpy().copy(),
                    dropped=tap.dropped,
                    # The env's counter is not clamped to the last demo frame at the last step; ADDMetric clamps it.
                    demo_frame=np.minimum(tap.episode_length, num_demo_frames - 1),
                )
            )
    finally:
        tap.release()
    return recorder.trajectory(hand, clip, spec_hash, dexmachina_sha)


@dataclass(frozen=True)
class EvalScore:
    """Every eval metric of one trajectory. ADD in metres, the rest in [0, 1]; not normalised by the floor."""

    auc_add: float
    auc_add_of_mean: float
    auc_add_part: Mapping[str, float]
    mean_add: float
    success_2cm: float
    success_5cm: float
    nan_rate: float
    drop_rate: float
    # Each of the caller's `part_aggregations` applied to `auc_add_part`, under the caller's name for it.
    auc_add_aggregated: Mapping[str, float] = field(default_factory=dict[str, float])


def score(trajectory: Trajectory, part_aggregations: Mapping[str, PartAggregation] | None = None) -> EvalScore:
    """Score a trajectory over all (env, frame) values; a NaN frame is a miss at every threshold.

    `auc_add` is the paper's definition: AUC over `ADD_AUC_THRESHOLDS` (strict `<`) per part, then the mean over
    parts. `auc_add_of_mean` takes the AUC of the part-averaged ADD instead (REPPO's online definition).
    `mean_add` averages the frames before each env's first NaN. The state after the last step is scored against the
    last demo frame, which the env pairs twice; frame 0 is never scored.
    `part_aggregations` adds more summaries of the per-part AUCs: entries of `PART_AGGREGATIONS` or any function.
    """
    num_steps = trajectory.add.shape[0]
    scored = np.arange(num_steps)[:, None] < _nan_start(trajectory.nan_from, num_steps)[None, :]
    # inf is above every threshold, so an unscored frame counts as a miss in the AUC and the success rates.
    add = np.where(scored[..., None], trajectory.add, np.inf)
    per_part = {part: compute_auc(add[..., i], ADD_AUC_THRESHOLDS) for i, part in enumerate(ADD_PARTS)}
    return EvalScore(
        auc_add=float(np.mean(list(per_part.values()))),
        auc_add_of_mean=compute_auc(add.mean(axis=-1), ADD_AUC_THRESHOLDS),
        auc_add_part=per_part,
        mean_add=float(trajectory.add[scored].mean()) if scored.any() else float("nan"),
        success_2cm=_success_rate(add, SUCCESS_2CM_M),
        success_5cm=_success_rate(add, SUCCESS_5CM_M),
        nan_rate=float((trajectory.nan_from != NEVER_NAN).mean()),
        drop_rate=float((trajectory.dropped & scored).any(axis=0).mean()),
        auc_add_aggregated={name: aggregate(per_part) for name, aggregate in (part_aggregations or {}).items()},
    )


def zero_action_floor(env: "BaseEnv", hand: str, clip: str) -> EvalScore:
    """What the all-zero action scores on `env` (from `make_eval_env`): the level a policy must beat to have learned.

    Run it on the env of the evaluation, before the policy's episode: both episodes then share the env, so the floor
    cannot differ from the protocol the policy is scored on. `rollout_episode` resets the env first.
    """
    zero = torch.zeros((env.num_envs, env.action_dim), device=env.device)
    trajectory = rollout_episode(
        env, lambda _observation: zero, hand, clip, spec_hash=NOT_STORED, dexmachina_sha=NOT_STORED
    )
    return score(trajectory)


def _nan_start(nan_from: IntArray, num_steps: int) -> IntArray:
    return np.where(nan_from == NEVER_NAN, num_steps, nan_from)


def _success_rate(add: FloatArray, threshold: float) -> float:
    return float(np.mean([np.mean(add[..., i] < threshold) for i in range(len(ADD_PARTS))]))


@dataclass(frozen=True)
class BenchmarkEvaluation:
    """One checkpoint scored on the shared eval protocol, with what is needed to compare it across runs and methods."""

    eval_score: EvalScore
    task_hash: str
    saved_state: DexmachinaState
    evaluated_state: DexmachinaState
    floor: EvalScore
    checkpoint_step: int
    env_step: int
    eval_seed: int

    def metrics(self) -> dict[str, float]:
        """What goes into the W&B history; plot it against `benchmark/env_step`."""
        result = self.eval_score
        metrics = {
            "auc_add": result.auc_add,
            "auc_add_of_mean": result.auc_add_of_mean,
            "mean_add": result.mean_add,
            "success_2cm": result.success_2cm,
            "success_5cm": result.success_5cm,
            "nan_rate": result.nan_rate,
            "drop_rate": result.drop_rate,
            "floor/auc_add": self.floor.auc_add,
            "checkpoint_step": float(self.checkpoint_step),
            "env_step": float(self.env_step),
        }
        metrics.update({f"auc_add_part/{part}": value for part, value in result.auc_add_part.items()})
        return {f"{BENCHMARK_PREFIX}/{name}": value for name, value in metrics.items()}

    def provenance(self) -> dict[str, str | bool | int | None]:
        """What goes into the W&B run summary: it identifies the evaluation rather than being plotted."""
        provenance: dict[str, str | bool | int | None] = {
            "task_hash": self.task_hash,
            "eval_seed": self.eval_seed,
            "dexmachina_sha/saved": self.saved_state.sha,
            "dexmachina_sha/evaluated": self.evaluated_state.sha,
            "dexmachina_dirty/saved": self.saved_state.dirty,
            "dexmachina_dirty/evaluated": self.evaluated_state.dirty,
            "dexmachina_diff_sha256/saved": self.saved_state.diff_sha256,
            "dexmachina_diff_sha256/evaluated": self.evaluated_state.diff_sha256,
        }
        return {f"{BENCHMARK_PREFIX}/{name}": value for name, value in provenance.items()}


def checked_dexmachina_state(saved_state: DexmachinaState, allow_dirty_dexmachina: bool) -> DexmachinaState:
    """The dexmachina checkout the evaluation runs on, checked against the one the run trained on.

    A different commit is warned about. A checkout with uncommitted changes, at training or now, is refused unless
    `allow_dirty_dexmachina` (the eval scripts' `--allow-dirty-dexmachina`), since its commit does not say which code
    ran.
    """
    evaluated_state = current_dexmachina_state()
    if evaluated_state.sha != saved_state.sha:
        print(
            f"[WARNING] The run was trained with dexmachina {saved_state.sha[:12]} but is evaluated with "
            f"{evaluated_state.sha[:12]}. The env may behave differently from training, and the score is only "
            "comparable with other evaluations at this commit."
        )
    if saved_state.dirty or evaluated_state.dirty:
        state = (
            f"dexmachina had uncommitted changes (training: {saved_state.dirty}, evaluation: {evaluated_state.dirty}), "
            "so its commit does not say which code ran"
        )
        if not allow_dirty_dexmachina:
            raise RuntimeError(
                f"{state}, and the score could not be reproduced or compared with other runs. Commit or stash the "
                "changes in dexmachina (for training: retrain from a clean checkout), or pass "
                "--allow-dirty-dexmachina for a debugging evaluation whose numbers are not reported."
            )
        print(f"[WARNING] {state}. Not for reported numbers.")
    return evaluated_state
