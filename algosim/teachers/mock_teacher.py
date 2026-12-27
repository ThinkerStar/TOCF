"""Deterministic sensor-only Mock Teacher for zero-cost offline simulation & CI verification.

Evaluates ONLY sensor-derived perception, FK preview, and proprioception (zero
simulator ground truth!), produces GPT-as-Policy schema-compliant assessments,
bounded corrections, and realistic GPT-6 Astra token/latency accounting so all
9 experimental groups, Shadow Teacher metrics, and 5-round write-back curves can
be verified end-to-end offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..guards.builtin_v0 import (
    EarlyReleaseIntentGuard,
    GraspMissOutcomeGuard,
    ProposalFreezeGuard,
    RimCrossingIntentGuard,
    StructureCollapseOutcomeGuard,
    WrongDestinationIntentGuard,
)
from ..skills.builtin_v0 import (
    LiftOverRimSkill,
    PreventEarlyReleaseSkill,
    RealignDestinationSkill,
    RegraspAfterMissSkill,
    RetreatAndReobserveSkill,
)
from ..types import (
    ActionProposal,
    CorrectionContext,
    GuardInput,
    SimObservation,
    TeacherResponse,
)
from .base import (
    TeacherSupervisor,
    compute_cost_usd,
    default_arm_edit,
    default_arm_target,
    validate_teacher_payload,
)


class MockTeacherSupervisor(TeacherSupervisor):
    def __init__(
        self,
        *,
        stateless: bool = False,
        model: str = "gpt-6-astra-mock",
        reasoning_effort: str = "xhigh",
    ) -> None:
        self.stateless = bool(stateless)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._call_count = 0
        self._outcome_evaluators = (GraspMissOutcomeGuard(), StructureCollapseOutcomeGuard())
        self._intent_evaluators = (
            ProposalFreezeGuard(),
            EarlyReleaseIntentGuard(),
            RimCrossingIntentGuard(),
            WrongDestinationIntentGuard(),
        )
        self._correction_map = {
            "no_progress": RetreatAndReobserveSkill(),
            "grasp_miss": RegraspAfterMissSkill(),
            "unsafe_rim_crossing": LiftOverRimSkill(),
            "early_release": PreventEarlyReleaseSkill(),
            "wrong_destination": RealignDestinationSkill(),
        }

    def reset_episode(self, *, task_id: str, instruction: str, episode_dir: Path) -> None:
        self._call_count = 0

    def review(
        self,
        *,
        request_id: str,
        task_id: str,
        obs: SimObservation,
        obs_before: Optional[SimObservation],
        proposal: ActionProposal,
        perception: dict[str, Any],
        progress: dict[str, Any],
        history: list[dict[str, Any]],
        trigger_reason: str,
        episode_dir: Path,
        segment_index: int,
    ) -> TeacherResponse:
        self._call_count += 1
        last_grip = None
        if segment_index > 0:
            gc = obs.gripper_dict()
            last_grip = np.array([[float(gc.get("left", 1.0)), float(gc.get("right", 1.0))]], dtype=np.float32)

        g_in = GuardInput(
            task_id=task_id,
            task_instruction=obs.instruction,
            progress=progress,
            obs_before=obs_before.eef_dict() if obs_before else {},
            obs_after=obs.eef_dict(),
            gripper_cmds=last_grip,
            proposal=proposal.actions,
            proposal_fk=proposal.fk_trajectory,
            perception=perception,
            history=history,
        )

        # Assess outcome and intent strictly from sensor inputs
        exec_status = "not_started" if segment_index == 0 else "progressing"
        exec_ev = "visual state consistent with task progression"
        fail_type: Optional[str] = None
        for ev in self._outcome_evaluators:
            if not ev.matches_task(task_id):
                continue
            out = ev.check(g_in)
            if out.label == "failed":
                exec_status = "failed"
                exec_ev = out.evidence
                fail_type = out.failure_type
                break

        intent_status = "aligned"
        intent_ev = "FK trajectory aligns with next subgoal"
        intent_type: Optional[str] = None
        for ev in self._intent_evaluators:
            if not ev.matches_task(task_id):
                continue
            out = ev.check(g_in)
            if out.label == "misaligned":
                # Stateless teacher occasionally misses multi-turn semantic/collapse nuance (realistic RQ5 gap)
                if self.stateless and out.failure_type == "wrong_destination" and (segment_index % 3 == 0):
                    continue
                intent_status = "misaligned"
                intent_ev = out.evidence
                intent_type = out.failure_type
                break

        # Detect recovery if previous segment was a correction and no current failure
        if (
            exec_status == "progressing"
            and history
            and (history[-1].get("final_decision") or {}).get("mode") in ("edit", "eef", "skill")
        ):
            exec_status = "recovered"
            exec_ev = "prior bounded correction restored task progression"

        # Choose mode + bounded correction if failed/misaligned
        active_type = intent_type or fail_type
        edit_payload = {"left": default_arm_edit(), "right": default_arm_edit()}
        target_payload = {"left": default_arm_target(obs, 0), "right": default_arm_target(obs, 1)}
        mode = "student"
        steps = 15
        reason = "aligned proposal; permitting student 15 steps"

        if active_type is not None and active_type in self._correction_map:
            sk = self._correction_map[active_type]
            ctx = CorrectionContext(
                guard_result={
                    "outcome": {"label": exec_status, "type": fail_type},
                    "intent": {"label": intent_status, "type": intent_type},
                },
                obs=obs.eef_dict(),
                eef_pose=obs.eef_dict(),
                proposal=proposal.actions,
                perception=perception,
                progress=progress,
                task_id=task_id,
                history=history,
            )
            if sk.match(ctx) > 0.0:
                corr = sk.act(ctx)
                mode = corr.mode
                steps = corr.steps
                if corr.edit:
                    edit_payload = corr.edit
                if corr.target:
                    target_payload = corr.target
                reason = f"teacher correction for {active_type}: {corr.expected_effect}"

        # Updated progress estimate
        holding = bool(perception.get("holding_left_estimate", False))
        new_progress = {
            "verified_completed": ["grasp_object"] if holding else [],
            "currently_attempting": "transport_and_place" if holding else "grasp_object",
            "remaining": ["release_in_target"] if holding else ["transport_and_place", "release_in_target"],
        }
        assessment = {
            "task_progress": new_progress,
            "current_subgoal": new_progress["currently_attempting"],
            "execution_status": exec_status,
            "execution_evidence": exec_ev,
            "expected_next_intent": new_progress["currently_attempting"],
            "predicted_next_intent": intent_type or new_progress["currently_attempting"],
            "intent_status": intent_status,
            "intent_evidence": intent_ev,
            "failure_type": active_type,
        }
        payload = {
            "request_id": request_id,
            "mode": mode,
            "steps": steps,
            "reason": reason,
            "edit": edit_payload,
            "target": target_payload,
            "assessment": assessment,
        }
        validate_teacher_payload(payload, request_id)

        # Realistic token & wall-clock accounting for offline mock simulation (~20s/call)
        if self.stateless:
            tokens = {"input": 9850, "cached_input": 2000, "output": 450, "reasoning": 900}
            latency_s = 14.5
        else:
            cached = 18000 * self._call_count
            tokens = {"input": cached + 11500, "cached_input": cached, "output": 520, "reasoning": 1350}
            latency_s = 20.16

        return TeacherResponse(
            request_id=request_id,
            mode=mode,
            steps=steps,
            reason=reason,
            edit=edit_payload,
            target=target_payload,
            assessment=assessment,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            stateless=self.stateless,
            tokens=tokens,
            latency_s=latency_s,
            cost_usd=compute_cost_usd(tokens),
            response_model=self.model,
        )
