"""Unified EpisodeRunner supporting all 9 experimental groups (A, B, B', C, D, E, F, G, G+),
Shadow-Teacher evaluation, and component ablations (Algorithm 1 in paper).
"""

from __future__ import annotations

import concurrent.futures
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..baselines.vla_corrector import VLACorrectorMonitor
from ..envs.base import SimEmbodiment
from ..guards.aggregate import aggregate_guards
from ..perception.detector import detect_scene_objects
from ..policies.base import StudentPolicy
from ..safety import SafetyFilter
from ..skills.library import SkillLibrary
from ..teachers.base import TeacherChannelError, TeacherSupervisor
from ..types import (
    CorrectionContext,
    GuardInput,
    NativeOutcome,
    SegmentDecision,
    SimObservation,
    TeacherResponse,
)
from .records import (
    DecisionRecordWriter,
    save_array_artifact,
    save_json_artifact,
    save_observation_artifacts,
)


@dataclass
class GroupConfig:
    group: str = "F"
    name: str = "TOCF (Ours)"
    student_steps: int = 15
    use_guards: bool = True
    use_outcome_guards: bool = True
    use_intent_guards: bool = True
    use_skills: bool = True
    teacher_mode: str = "stateful"                  # none | stateful | stateless
    force_teacher_every_segment: bool = False
    heartbeat_k: Optional[int] = 8
    periodic_k: Optional[int] = None
    no_progress_n: Optional[int] = 3
    uncertainty_n: int = 1
    uncertainty_threshold_m: float = 0.045
    use_vla_corrector: bool = False
    vla_corrector_threshold: float = 0.32
    vla_corrector_call_teacher: bool = False
    tau_fail: float = 0.6
    tau_mis: float = 0.6
    tau_low: float = 0.3
    tau_match: float = 0.6
    max_consecutive_skill_uses: int = 2
    max_consecutive_routing_skill_uses: Optional[int] = None
    max_teacher_recovery_followups: int = 3
    followup_on_short_student: bool = True
    escalate_on_no_skill_match: bool = True
    escalate_on_skill_budget_exhausted: bool = False
    min_consecutive_uncertain: int = 1
    tau_urgent_uncertain: float = 0.58
    min_consecutive_urgent_uncertain: int = 1
    use_event_audit: bool = False
    event_audit_mode: str = "release"               # release | grasp_release
    event_audit_cooldown: int = 3
    skill_library_version: str = "lib.v0"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GroupConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class EpisodeSummary:
    run_id: str
    group: str
    task_id: str
    seed: int
    split: str
    skill_library_version: str
    outcome: NativeOutcome
    segments: int
    steps_executed: int
    teacher_calls: int
    skill_uses: int
    override_steps: int
    total_tokens_input: int
    total_tokens_cached: int
    total_tokens_output: int
    total_tokens_reasoning: int
    llm_wait_s: float
    cost_usd: float
    mean_guard_latency_ms: float
    records_path: str
    episode_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "group": self.group,
            "task_id": self.task_id,
            "seed": self.seed,
            "split": self.split,
            "skill_library_version": self.skill_library_version,
            "complete": self.outcome.complete,
            "valid_for_success_rate": self.outcome.valid_for_success_rate,
            "native_success": self.outcome.native_success,
            "native_score": self.outcome.native_score,
            "status": self.outcome.status,
            "failure_stage": self.outcome.failure_stage,
            "segments": self.segments,
            "steps_executed": self.steps_executed,
            "teacher_calls": self.teacher_calls,
            "skill_uses": self.skill_uses,
            "override_steps": self.override_steps,
            "override_step_ratio": round(self.override_steps / max(1, self.steps_executed), 4),
            "tokens": {
                "input": self.total_tokens_input,
                "cached_input": self.total_tokens_cached,
                "output": self.total_tokens_output,
                "reasoning": self.total_tokens_reasoning,
            },
            "llm_wait_s": round(self.llm_wait_s, 3),
            "cost_usd": round(self.cost_usd, 6),
            "mean_guard_latency_ms": round(self.mean_guard_latency_ms, 3),
            "records_path": self.records_path,
            "episode_dir": self.episode_dir,
        }


def _teacher_to_dict(resp: Optional[TeacherResponse]) -> Optional[dict[str, Any]]:
    if resp is None:
        return None
    return {
        "model": resp.model,
        "response_model": resp.response_model,
        "reasoning_effort": resp.reasoning_effort,
        "stateless": resp.stateless,
        "request_id": resp.request_id,
        "response_raw_path": resp.raw_response_path,
        "assessment": resp.assessment,
        "mode": resp.mode,
        "steps": resp.steps,
        "edit": resp.edit,
        "target": resp.target,
        "reason": resp.reason,
        "tokens": resp.tokens,
        "latency_s": resp.latency_s,
        "cost_usd": resp.cost_usd,
    }


def _detect_grasp_release_event(
    prev_obs: Optional[SimObservation],
    obs: SimObservation,
    proposal_actions: Optional[np.ndarray],
    proposal_fk: Optional[dict[str, np.ndarray]] = None,
    student_steps: int = 15,
    mode: str = "release",
) -> Optional[str]:
    """Task-agnostic proprioceptive phase-boundary detector (strictly sensor-only).

    Detects high-leverage irreversible manipulation boundaries:
      1. `event_release`: an arm is currently grasping (0.08 <= grip <= 0.65) and the
         student's next `student_steps` proposal commands a sustained release
         (end >= 0.85, tail mean >= 0.85, delta >= 0.28) while settling (FK XY travel <= 0.12 m).
      2. `event_grasp` (when mode='grasp_release'): an arm just closed from open (>=0.72)
         to grasping (<=0.65) between the previous and current segment boundaries.
    """
    if obs.states is None or len(obs.states) < 14:
        return None
    prop = None
    if proposal_actions is not None and len(proposal_actions) > 0:
        arr = np.asarray(proposal_actions[: max(1, int(student_steps))], dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 14 and np.isfinite(arr[:, [6, 13]]).all():
            prop = arr

    is_grasp = False
    for col, arm in ((6, "left"), (13, "right")):
        g_cur = float(obs.states[col])
        if not (0.0 <= g_cur <= 1.0):
            continue
        # Prioritize sustained, settling pre-release interception BEFORE irreversible drop occurs
        if prop is not None and 0.08 <= g_cur <= 0.65:
            g_end = float(prop[-1, col])
            g_tail = float(np.mean(prop[-min(3, len(prop)) :, col]))
            if g_end >= 0.85 and g_tail >= 0.85 and (g_end - g_cur) >= 0.28:
                settling = True
                if proposal_fk and arm in proposal_fk:
                    fk_arr = np.asarray(proposal_fk[arm][: max(1, int(student_steps))], dtype=np.float64)
                    if fk_arr.ndim == 2 and len(fk_arr) >= 2 and fk_arr.shape[1] >= 2 and np.isfinite(fk_arr[:, :2]).all():
                        if float(np.linalg.norm(fk_arr[-1, :2] - fk_arr[0, :2])) > 0.12:
                            settling = False
                if settling:
                    return "event_release"
        if (
            mode == "grasp_release"
            and prev_obs is not None
            and prev_obs.states is not None
            and len(prev_obs.states) >= 14
        ):
            g_prev = float(prev_obs.states[col])
            if g_prev >= 0.72 and g_cur <= 0.65:
                is_grasp = True
    return "event_grasp" if is_grasp else None


class EpisodeRunner:
    """Executes one complete seeded episode under any GroupConfig with optional Shadow Teacher."""

    def __init__(
        self,
        *,
        env: SimEmbodiment,
        student: StudentPolicy,
        library: SkillLibrary,
        group_cfg: GroupConfig,
        teacher: Optional[TeacherSupervisor] = None,
        shadow_teacher: Optional[TeacherSupervisor] = None,
        safety: Optional[SafetyFilter] = None,
        store_images: bool = True,
        max_segments: int = 180,
    ) -> None:
        self.env = env
        self.student = student
        self.library = library
        self.cfg = group_cfg
        self.teacher = teacher
        self.shadow_teacher = shadow_teacher
        self.safety = safety or SafetyFilter()
        self.store_images = store_images
        self.max_segments = int(max_segments)
        self.vla_corrector = VLACorrectorMonitor(threshold=group_cfg.vla_corrector_threshold)

    def run(self, *, seed: int, split: str, episode_dir: Path, run_id: Optional[str] = None) -> EpisodeSummary:
        ep_dir = Path(episode_dir)
        ep_dir.mkdir(parents=True, exist_ok=True)
        rid = run_id or f"{self.cfg.group}_{self.env.task_id}_s{seed}_{uuid.uuid4().hex[:6]}"

        self.library.reset_episode_counters()
        if hasattr(self.student, "reset_for_episode"):
            self.student.reset_for_episode(seed, self.env.task_id)

        obs = self.env.reset(seed)
        if self.teacher is not None:
            self.teacher.reset_episode(task_id=self.env.task_id, instruction=obs.instruction, episode_dir=ep_dir)
        if self.shadow_teacher is not None:
            self.shadow_teacher.reset_episode(task_id=self.env.task_id, instruction=obs.instruction, episode_dir=ep_dir)

        writer = DecisionRecordWriter(
            ep_dir,
            run_id=rid,
            group=self.cfg.group,
            task_id=self.env.task_id,
            task_instruction=obs.instruction,
            seed=seed,
            split=split,
            max_episode_steps=self.env.max_episode_steps,
            skill_library_version=self.library.version,
        )

        progress: dict[str, Any] = {
            "verified_completed": [],
            "currently_attempting": "start",
            "remaining": [],
        }
        prev_obs: Optional[SimObservation] = None
        last_executed_actions: Optional[np.ndarray] = None
        last_segment_meta: dict[str, Any] = {
            "mode": "none",
            "source": "none",
            "skill_id": None,
            "executed_actions_path": None,
            "steps": 0,
        }
        history_compact: list[dict[str, Any]] = []

        seg = 0
        since_teacher = 0
        no_progress_count = 0
        teacher_recovery_streak = 0
        recovery_root_reason: Optional[str] = None
        uncertain_streak = 0
        teacher_calls = 0
        skill_uses = 0
        override_steps = 0
        tok_in = tok_cache = tok_out = tok_reas = 0
        llm_wait_s = 0.0
        cost_usd = 0.0
        guard_latencies: list[float] = []
        done = False
        finish_reason = "terminal"
        channel_fault = False

        parallel_exec = concurrent.futures.ThreadPoolExecutor(max_workers=2) if self.cfg.use_guards else None
        try:
          while not done and seg < self.max_segments:
            ep_step_before = obs.step_id
            obs_before_art = save_observation_artifacts(
                ep_dir, seg, "before", obs, store_images=self.store_images
            )

            # 1 & 2. Run Student pi0.5 proposal + Sensor-only RGB-D perception in parallel when guards are enabled
            # (zero data dependency between student.infer(obs) on GPU 2 and Grounding DINO on GPU 3!)
            t_par0 = time.monotonic()
            if self.cfg.use_guards and parallel_exec is not None:
                fut_prop = parallel_exec.submit(
                    self.student.infer, obs, self.env, num_samples=self.cfg.uncertainty_n
                )
                t_perc0 = time.monotonic()
                fut_perc = parallel_exec.submit(detect_scene_objects, obs, task_id=self.env.task_id)
                proposal = fut_prop.result()
                perception = fut_perc.result()
                perc_wall_ms = round((time.monotonic() - t_perc0) * 1000.0, 2)
                par_wall_ms = round((time.monotonic() - t_par0) * 1000.0, 2)
                perception.setdefault("client_wall_ms", perc_wall_ms)
                perc_path = save_json_artifact(ep_dir, "perception", f"seg_{seg:04d}", perception)
            else:
                proposal = self.student.infer(obs, self.env, num_samples=self.cfg.uncertainty_n)
                par_wall_ms = round((time.monotonic() - t_par0) * 1000.0, 2)
                perception = {"detector_version": "skipped_lazy", "table_z_m": 0.765}
                perc_path = None
            prop_path = save_array_artifact(
                ep_dir, "proposals", f"seg_{seg:04d}_{proposal.proposal_id}", actions=proposal.actions
            )
            fk_path = save_array_artifact(
                ep_dir,
                "fk",
                f"seg_{seg:04d}_{proposal.proposal_id}",
                left=proposal.fk_trajectory["left"],
                right=proposal.fk_trajectory["right"],
            )

            # 3. Tier 1: Compiled Outcome & Intent Guards
            gripper_cmds = None
            if last_executed_actions is not None and len(last_executed_actions) > 0:
                gripper_cmds = last_executed_actions[:, [6, 13]]
            guard_input = GuardInput(
                task_id=self.env.task_id,
                task_instruction=obs.instruction,
                progress=progress,
                obs_before=prev_obs.eef_dict() if prev_obs else {},
                obs_after=obs.eef_dict(),
                executed_actions=last_executed_actions,
                gripper_cmds=gripper_cmds,
                proposal=proposal.actions,
                proposal_fk=proposal.fk_trajectory,
                perception=perception,
                history=tuple(history_compact),
            )
            o_guards = self.library.outcome_guards if (self.cfg.use_guards and self.cfg.use_outcome_guards) else ()
            i_guards = self.library.intent_guards if (self.cfg.use_guards and self.cfg.use_intent_guards) else ()
            g_res = aggregate_guards(
                guard_input,
                outcome_guards=o_guards,
                intent_guards=i_guards,
                tau_fail=self.cfg.tau_fail,
                tau_mis=self.cfg.tau_mis,
                tau_low=self.cfg.tau_low,
            )
            pi05_ms = round(float(proposal.inference_s) * 1000.0, 2)
            tier1_total_parallel_ms = round(par_wall_ms + float(g_res["latency_ms"]), 2)
            g_res["tier1_parallel_wall_ms"] = tier1_total_parallel_ms
            g_res["tier1_overhead_over_vla_ms"] = round(max(0.0, tier1_total_parallel_ms - pi05_ms), 2)
            g_res["perception_latency_ms"] = float(perception.get("latency_ms", 0.0))
            guard_latencies.append(float(g_res["latency_ms"]))

            # 4. Routing decision across all 9 experimental groups
            call_teacher = False
            trigger_reason = "none"
            decision: Optional[SegmentDecision] = None

            if self.cfg.force_teacher_every_segment:
                call_teacher, trigger_reason = True, "forced_all"
            elif self.cfg.periodic_k is not None:
                if seg % int(self.cfg.periodic_k) == 0:
                    call_teacher, trigger_reason = True, "budget_schedule"
                else:
                    decision = SegmentDecision(
                        mode="student", source="student", steps=self.cfg.student_steps, reason="periodic pass"
                    )
            elif self.cfg.uncertainty_n > 1:
                if proposal.uncertainty_std_m >= self.cfg.uncertainty_threshold_m:
                    call_teacher, trigger_reason = True, "uncertainty_high"
                else:
                    decision = SegmentDecision(
                        mode="student",
                        source="student",
                        steps=self.cfg.student_steps,
                        reason=f"uncertainty ok ({proposal.uncertainty_std_m:.4f}m)",
                    )
            elif self.cfg.use_vla_corrector:
                vla_out = self.vla_corrector.evaluate(prev_obs, obs, last_executed_actions, proposal.fk_trajectory)
                if vla_out.should_intervene:
                    if self.cfg.vla_corrector_call_teacher and self.teacher is not None:
                        call_teacher, trigger_reason = True, "vla_corrector_alarm"
                    else:
                        # Group G: OGG re-plan without LLM
                        proposal = self.student.infer(obs, self.env, num_samples=1, replan_hint="ogg_replan")
                        decision = SegmentDecision(
                            mode="student",
                            source="vla_corrector",
                            steps=min(8, self.cfg.student_steps),
                            reason=f"OGG replan ({vla_out.reason})",
                        )
                else:
                    decision = SegmentDecision(
                        mode="student", source="student", steps=self.cfg.student_steps, reason=vla_out.reason
                    )
            elif self.cfg.use_guards:
                out_lbl = g_res["outcome"]["label"]
                int_lbl = g_res["intent"]["label"]
                has_teacher = self.teacher is not None and self.cfg.teacher_mode != "none"

                # Strict Tier 1 -> Tier 2 -> Tier 3 hierarchy:
                # 1) Ongoing closed-loop Tier 3 recovery follow-up after an edit/eef takeover
                if has_teacher and teacher_recovery_streak > 0:
                    call_teacher, trigger_reason = True, "recovery_followup"
                # 2) Tier 1 hard alarm -> try Tier 2 compiled local skill FIRST (0 LLM calls!)
                elif out_lbl == "failed" or int_lbl == "misaligned":
                    ctx = CorrectionContext(
                        guard_result=g_res,
                        obs=obs.eef_dict(),
                        eef_pose=obs.eef_dict(),
                        proposal=proposal.actions,
                        perception=perception,
                        progress=progress,
                        task_id=self.env.task_id,
                        history=tuple(history_compact),
                    )
                    skill = None
                    if self.cfg.use_skills:
                        skill, _ = self.library.best_match(
                            ctx,
                            threshold=self.cfg.tau_match,
                            max_consecutive_override=self.cfg.max_consecutive_skill_uses,
                            max_routing_override=self.cfg.max_consecutive_routing_skill_uses,
                        )
                    if skill is not None:
                        corr = skill.act(ctx)
                        self.safety.validate_correction(corr)
                        ftype = self.library.failure_type(ctx) or "unknown"
                        self.library.record_use(ftype)
                        skill_uses += 1
                        decision = SegmentDecision(
                            mode=corr.mode,
                            source="guard_skill",
                            steps=corr.steps,
                            skill_id=skill.skill_id,
                            skill_params={"failure_type": ftype},
                            edit=corr.edit,
                            target=corr.target,
                            reason=f"compiled skill {skill.skill_id}: {corr.expected_effect}",
                        )
                    elif (
                        has_teacher
                        and self.cfg.escalate_on_skill_budget_exhausted
                        and self.cfg.use_skills
                        and self.library.is_budget_exhausted(
                            ctx,
                            threshold=self.cfg.tau_match,
                            max_consecutive_override=self.cfg.max_consecutive_skill_uses,
                            max_routing_override=self.cfg.max_consecutive_routing_skill_uses,
                        )
                    ):
                        self.library.reset_episode_counters()
                        call_teacher, trigger_reason = True, "skill_budget_exhausted"
                    elif has_teacher and self.cfg.escalate_on_no_skill_match:
                        call_teacher, trigger_reason = True, "no_skill_match"
                    else:
                        decision = SegmentDecision(
                            mode="student", source="student", steps=self.cfg.student_steps,
                            reason="alarm but no skill/teacher" if not has_teacher else "alarm with no skill match (escalation disabled)",
                        )
                # 3) Tier 1 uncertain -> fast escalation for urgent missing cues, debounced for borderline jitter
                elif out_lbl == "uncertain" or int_lbl == "uncertain":
                    uncertain_streak += 1
                    u_conf = max(
                        float(g_res["outcome"]["confidence"]) if out_lbl == "uncertain" else 0.0,
                        float(g_res["intent"]["confidence"]) if int_lbl == "uncertain" else 0.0,
                    )
                    req_unc = (
                        int(self.cfg.min_consecutive_urgent_uncertain)
                        if u_conf >= float(self.cfg.tau_urgent_uncertain)
                        else int(self.cfg.min_consecutive_uncertain)
                    )
                    if has_teacher and uncertain_streak >= req_unc:
                        call_teacher, trigger_reason = True, "guard_unsure_urgent" if u_conf >= float(self.cfg.tau_urgent_uncertain) else "guard_unsure"
                        uncertain_streak = 0
                    else:
                        decision = SegmentDecision(
                            mode="student",
                            source="student",
                            steps=self.cfg.student_steps,
                            reason=(
                                f"transient guard_unsure debounced ({uncertain_streak}/{req_unc})"
                                if has_teacher
                                else "guard unsure (no teacher)"
                            ),
                        )
                # 4) Tier 3 safety nets (no_progress / periodic heartbeat) only when Tier 1/2 passed
                elif self.cfg.no_progress_n is not None and no_progress_count >= int(self.cfg.no_progress_n):
                    uncertain_streak = 0
                    # Try Tier 2 compiled retreat skill FIRST on stall/no-progress (0 LLM calls!)
                    np_skill = None
                    if self.cfg.use_skills:
                        np_g_res = {
                            "outcome": {**g_res["outcome"], "label": "failed", "type": "no_progress"},
                            "intent": g_res["intent"],
                            "latency_ms": g_res["latency_ms"],
                        }
                        np_ctx = CorrectionContext(
                            guard_result=np_g_res,
                            obs=obs.eef_dict(),
                            eef_pose=obs.eef_dict(),
                            proposal=proposal.actions,
                            perception=perception,
                            progress=progress,
                            task_id=self.env.task_id,
                            history=tuple(history_compact),
                        )
                        np_skill, _ = self.library.best_match(
                            np_ctx,
                            threshold=self.cfg.tau_match,
                            max_consecutive_override=self.cfg.max_consecutive_skill_uses,
                        )
                    if np_skill is not None:
                        corr = np_skill.act(np_ctx)
                        self.safety.validate_correction(corr)
                        self.library.record_use("no_progress")
                        skill_uses += 1
                        no_progress_count = 0
                        decision = SegmentDecision(
                            mode=corr.mode,
                            source="guard_skill",
                            steps=corr.steps,
                            skill_id=np_skill.skill_id,
                            skill_params={"failure_type": "no_progress"},
                            edit=corr.edit,
                            target=corr.target,
                            reason=f"compiled stall-recovery skill {np_skill.skill_id}: {corr.expected_effect}",
                        )
                    elif has_teacher:
                        call_teacher, trigger_reason = True, "no_progress"
                    else:
                        decision = SegmentDecision(
                            mode="student", source="student", steps=self.cfg.student_steps, reason="no_progress (no teacher)"
                        )
                elif (
                    has_teacher
                    and self.cfg.use_event_audit
                    and since_teacher >= int(self.cfg.event_audit_cooldown)
                    and (
                        _ev := _detect_grasp_release_event(
                            prev_obs,
                            obs,
                            proposal.actions,
                            proposal_fk=proposal.fk_trajectory,
                            student_steps=self.cfg.student_steps,
                            mode=self.cfg.event_audit_mode,
                        )
                    )
                    is not None
                ):
                    uncertain_streak = 0
                    call_teacher, trigger_reason = True, _ev
                elif has_teacher and self.cfg.heartbeat_k is not None and since_teacher >= int(self.cfg.heartbeat_k):
                    uncertain_streak = 0
                    call_teacher, trigger_reason = True, "heartbeat"
                else:
                    uncertain_streak = 0
                    self.library.reset_episode_counters()
                    decision = SegmentDecision(
                        mode="student", source="student", steps=self.cfg.student_steps, reason="guard pass"
                    )
            else:
                # Group A: pure student
                decision = SegmentDecision(
                    mode="student", source="student", steps=self.cfg.student_steps, reason="pure student"
                )

            # 5. Tier 3: Conditional LLM Teacher Invocation
            if (call_teacher or self.shadow_teacher is not None) and perc_path is None:
                perception = detect_scene_objects(obs, task_id=self.env.task_id)
                perc_path = save_json_artifact(ep_dir, "perception", f"seg_{seg:04d}", perception)
            teacher_resp: Optional[TeacherResponse] = None
            if call_teacher:
                if self.teacher is None:
                    raise RuntimeError(f"Group {self.cfg.group} requested teacher ({trigger_reason}) but teacher=None")
                req_id = f"req_{seg:04d}_{uuid.uuid4().hex[:6]}"
                try:
                    teacher_resp = self.teacher.review(
                        request_id=req_id,
                        task_id=self.env.task_id,
                        obs=obs,
                        obs_before=prev_obs,
                        proposal=proposal,
                        perception=perception,
                        progress=progress,
                        history=history_compact,
                        trigger_reason=trigger_reason,
                        episode_dir=ep_dir,
                        segment_index=seg,
                    )
                except TeacherChannelError as exc:
                    channel_fault = True
                    finish_reason = f"channel_fault: {str(exc)[:160]}"
                    print(f"[WARN] TeacherChannelError at seg={seg}: {exc}", flush=True)
                    break

                teacher_calls += 1
                since_teacher = 0
                ass_now = teacher_resp.assessment or {}
                # Preserve pi0.5's 15-step rhythm on routine heartbeat passes when teacher approves student
                eff_steps = teacher_resp.steps
                if (
                    trigger_reason == "heartbeat"
                    and teacher_resp.mode == "student"
                    and ass_now.get("execution_status") in ("not_started", "progressing", "recovered")
                    and ass_now.get("intent_status") == "aligned"
                ):
                    eff_steps = self.cfg.student_steps
                # Only enter close-watch follow-up when the teacher actively intervened (edit/eef)
                # or truncated the student horizon (steps < student_steps); full 15-step student
                # approvals return immediately to the fast Tier-1 guard loop.
                wants_close_watch = (
                    teacher_resp.mode in ("edit", "eef")
                    or (
                        self.cfg.followup_on_short_student
                        and teacher_resp.mode == "student"
                        and int(eff_steps) < int(self.cfg.student_steps)
                    )
                )
                if wants_close_watch and teacher_recovery_streak < int(self.cfg.max_teacher_recovery_followups):
                    if teacher_recovery_streak == 0:
                        recovery_root_reason = trigger_reason
                    teacher_recovery_streak += 1
                else:
                    teacher_recovery_streak = 0
                    recovery_root_reason = None
                tok_in += int(teacher_resp.tokens.get("input", 0))
                tok_cache += int(teacher_resp.tokens.get("cached_input", 0))
                tok_out += int(teacher_resp.tokens.get("output", 0))
                tok_reas += int(teacher_resp.tokens.get("reasoning", 0))
                llm_wait_s += float(teacher_resp.latency_s)
                cost_usd += float(teacher_resp.cost_usd)
                progress = ass_now.get("task_progress") or progress
                decision = SegmentDecision(
                    mode=teacher_resp.mode,
                    source="teacher",
                    steps=eff_steps,
                    edit=teacher_resp.edit if teacher_resp.mode == "edit" else None,
                    target=teacher_resp.target if teacher_resp.mode == "eef" else None,
                    reason=teacher_resp.reason,
                )
            else:
                since_teacher += 1

            # 6. Optional Shadow Teacher (scores guard accuracy on D_eval without executing!)
            shadow_resp: Optional[TeacherResponse] = None
            if self.shadow_teacher is not None:
                if teacher_resp is not None:
                    shadow_resp = teacher_resp
                else:
                    s_req = f"sh_{seg:04d}_{uuid.uuid4().hex[:6]}"
                    try:
                        shadow_resp = self.shadow_teacher.review(
                            request_id=s_req,
                            task_id=self.env.task_id,
                            obs=obs,
                            obs_before=prev_obs,
                            proposal=proposal,
                            perception=perception,
                            progress=progress,
                            history=history_compact,
                            trigger_reason="shadow_audit",
                            episode_dir=ep_dir,
                            segment_index=seg,
                        )
                    except TeacherChannelError as exc:
                        print(f"[WARN] Shadow TeacherChannelError at seg={seg} (non-fatal): {exc}", flush=True)
                        shadow_resp = None

            assert decision is not None
            if decision.mode == "stop":
                finish_reason = "teacher_stop"
                done = True
                obs_next = obs
                exec_actions = np.zeros((0, 14), dtype=np.float32)
                exec_path = None
            else:
                # 7. Materialize action chunk + pass through unified SafetyFilter
                remaining = max(1, obs.remaining_steps)
                steps = min(int(decision.steps), remaining)
                if decision.mode == "student":
                    raw_seq = proposal.actions[:steps]
                    filtered_seq = self.safety.filter_joint_chunk(raw_seq, obs.states)
                    obs_next, done = self.env.step_chunk(filtered_seq, source=decision.source)
                elif decision.mode == "edit":
                    clipped_edit = self.safety.clip_edit(decision.edit or {})
                    obs_next, done, filtered_seq = self.env.step_correction(
                        mode="edit",
                        proposal=proposal.actions,
                        fk_traj=proposal.fk_trajectory,
                        edit=clipped_edit,
                        target=None,
                        steps=steps,
                        current_state=obs.states,
                        safety=self.safety,
                        source=decision.source,
                    )
                elif decision.mode == "eef":
                    clipped_target = self.safety.clip_eef_target(decision.target or {}, obs.eef_dict())
                    obs_next, done, filtered_seq = self.env.step_correction(
                        mode="eef",
                        proposal=proposal.actions,
                        fk_traj=proposal.fk_trajectory,
                        edit=None,
                        target=clipped_target,
                        steps=steps,
                        current_state=obs.states,
                        safety=self.safety,
                        source=decision.source,
                    )
                else:
                    raise ValueError(f"Unsupported decision mode: {decision.mode}")

                if decision.source in ("guard_skill", "teacher") and decision.mode in ("edit", "eef"):
                    override_steps += len(filtered_seq)
                elif decision.source == "vla_corrector":
                    override_steps += len(filtered_seq)

                exec_actions = filtered_seq
                exec_path = save_array_artifact(ep_dir, "executed", f"seg_{seg:04d}", actions=filtered_seq)

                # Update no_progress counter strictly from sensor EEF displacement
                # (exempt arms parked cleanly open at home/settle height waiting for native termination)
                eef_disp = float(np.linalg.norm(obs_next.eef_positions - obs.eef_positions))
                table_z = float(perception.get("table_z_m", 0.0))
                parked_open_home = (
                    table_z >= 0.5
                    and float(obs_next.states[6]) >= 0.90
                    and float(obs_next.states[13]) >= 0.90
                    and float(obs_next.eef_positions[0, 2]) >= table_z + 0.14
                    and float(obs_next.eef_positions[1, 2]) >= table_z + 0.14
                )
                if eef_disp < 0.008 and not parked_open_home:
                    no_progress_count += 1
                else:
                    no_progress_count = 0

                if not call_teacher and self.teacher is not None:
                    self.teacher.note_unreviewed_segment(
                        {
                            "segment_index": seg,
                            "source": decision.source,
                            "mode": decision.mode,
                            "steps": len(filtered_seq),
                            "skill_id": decision.skill_id,
                            "eef_after": obs_next.eef_dict(),
                        }
                    )

            obs_after_art = save_observation_artifacts(
                ep_dir, seg, "after", obs_next, store_images=self.store_images
            )

            rec = writer.append(
                episode_step=ep_step_before,
                segment_index=seg,
                obs_before=obs_before_art,
                obs_after=obs_after_art,
                last_segment=last_segment_meta,
                proposal_info={
                    "proposal_id": proposal.proposal_id,
                    "proposal_path": prop_path,
                    "fk_traj_path": fk_path,
                    "horizon": int(proposal.actions.shape[0]),
                    "inference_s": round(float(proposal.inference_s), 4),
                    "uncertainty_std_m": round(float(proposal.uncertainty_std_m), 5),
                },
                perception_info={
                    "detections_path": perc_path,
                    "detector_version": perception.get("detector_version"),
                    "summary": perception,
                },
                guards_info=g_res,
                trigger_info={
                    "teacher_called": bool(call_teacher),
                    "reason": trigger_reason,
                    "root_reason": (
                        recovery_root_reason
                        if trigger_reason == "recovery_followup" and recovery_root_reason
                        else trigger_reason
                    ),
                },
                teacher_info=_teacher_to_dict(teacher_resp),
                shadow_teacher_info=_teacher_to_dict(shadow_resp),
                final_decision={
                    "mode": decision.mode,
                    "source": decision.source,
                    "skill_id": decision.skill_id,
                    "skill_params": decision.skill_params,
                    "steps": int(len(exec_actions)),
                    "reason": decision.reason,
                },
            )

            history_compact.append(
                {
                    "segment_index": seg,
                    "obs_before": {"gripper_cmd": obs.gripper_dict(), "eef_pose": obs.eef_dict()},
                    "perception": perception,
                    "guards": g_res,
                    "final_decision": rec["final_decision"],
                }
            )
            last_segment_meta = {
                "mode": decision.mode,
                "source": decision.source,
                "skill_id": decision.skill_id,
                "executed_actions_path": exec_path,
                "steps": int(len(exec_actions)),
            }
            last_executed_actions = exec_actions
            prev_obs = obs
            obs = obs_next
            seg += 1
        finally:
            if parallel_exec is not None:
                parallel_exec.shutdown(wait=False)

        if channel_fault:
            outcome = NativeOutcome(
                complete=False,
                valid_for_success_rate=False,
                native_success=None,
                native_score=None,
                status="channel_fault",
                steps_executed=obs.step_id,
                max_episode_steps=self.env.max_episode_steps,
                failure_stage="channel_fault",
            )
        else:
            if not done and seg >= self.max_segments:
                finish_reason = "decision_budget"
            outcome = self.env.finalize(reason=finish_reason)

        records_path = writer.finalize(outcome)
        summary = EpisodeSummary(
            run_id=rid,
            group=self.cfg.group,
            task_id=self.env.task_id,
            seed=seed,
            split=split,
            skill_library_version=self.library.version,
            outcome=outcome,
            segments=seg,
            steps_executed=outcome.steps_executed,
            teacher_calls=teacher_calls,
            skill_uses=skill_uses,
            override_steps=override_steps,
            total_tokens_input=tok_in,
            total_tokens_cached=tok_cache,
            total_tokens_output=tok_out,
            total_tokens_reasoning=tok_reas,
            llm_wait_s=llm_wait_s,
            cost_usd=cost_usd,
            mean_guard_latency_ms=float(np.mean(guard_latencies)) if guard_latencies else 0.0,
            records_path=str(records_path),
            episode_dir=str(ep_dir),
        )
        save_json_artifact(ep_dir, ".", "episode_summary", summary.to_dict())
        return summary
