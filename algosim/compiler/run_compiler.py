"""Offline Compiler turning dr.v1 teacher reviews into executable guards & bounded skills.

Supports two compilation modes:
  1. `codex_cli`: Invokes `codex exec` non-interactively using the exact Section 4.6 prompt
     template, enforcing strict write-path whitelisting via `git diff --name-only` so the
     compiler can NEVER modify evaluation scripts, seeds, or write-back gates.
  2. `deterministic`: Synthesizes & validates guards/skills directly from clustered dr.v1
     failure records into versioned SkillLibrary snapshots (fast, reproducible, zero-API-cost
     for smoke testing and controlled continual learning benchmarks).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ..skills.candidate_loader import load_candidate_artifacts
from ..skills.library import DEFAULT_LIBRARY_ROOT, SkillLibrary
from .cluster import FailureCluster, cluster_failure_records
from .writeback_gate import WriteBackReport, verify_writeback


# Mapping from clustered failure types -> compiled (outcome_guard, intent_guard, correction_skill)
FAILURE_TO_ARTIFACTS: dict[str, tuple[Optional[str], Optional[str], Optional[str]]] = {
    "no_progress": (None, "g_proposal_freeze", "sk_retreat_reobserve"),
    "grasp_miss": ("g_grasp_miss", None, "sk_regrasp_after_miss"),
    "unsafe_rim_crossing": (None, "g_unsafe_rim_crossing", "sk_lift_over_rim"),
    "early_release": (None, "g_early_release", "sk_prevent_early_release"),
    "wrong_destination": (None, "g_wrong_destination", "sk_realign_destination"),
    "structure_collapse": ("g_structure_collapse", None, None),
}


def _compact_record_for_compiler(r: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly sensor-only fields from an exploration dr.v1 record for contrastive compilation."""
    t = r.get("teacher") or {}
    ass = t.get("assessment") or {}
    perc = ((r.get("perception") or {}).get("summary")) or {}
    ob = r.get("obs_before") or {}
    eef = ob.get("eef_pose") or {}
    fk_info = {}
    fk_path = (r.get("proposal") or {}).get("fk_traj_path")
    if fk_path and Path(fk_path).exists():
        try:
            import numpy as np
            npz = np.load(fk_path)
            for arm in ("left", "right"):
                if arm in npz:
                    arr = np.asarray(npz[arm], dtype=float)
                    if len(arr) >= 2:
                        k = min(14, len(arr) - 1)
                        fk_info[arm] = {
                            "start_xyz": [round(float(v), 4) for v in arr[0, :3]],
                            "step14_xyz": [round(float(v), 4) for v in arr[k, :3]],
                            "min_z_0_14": round(float(arr[: k + 1, 2].min()), 4),
                            "max_z_0_14": round(float(arr[: k + 1, 2].max()), 4),
                        }
        except Exception:
            pass
    return {
        "record_id": r.get("record_id"),
        "task_id": r.get("task_id"),
        "task_instruction": r.get("task_instruction"),
        "segment_index": r.get("segment_index"),
        "execution_status": ass.get("execution_status"),
        "intent_status": ass.get("intent_status"),
        "execution_evidence": str(ass.get("execution_evidence", ""))[:180],
        "intent_evidence": str(ass.get("intent_evidence", ""))[:180],
        "teacher_mode": t.get("mode"),
        "teacher_steps": t.get("steps"),
        "teacher_edit": t.get("edit"),
        "teacher_target": t.get("target"),
        "reason": str(t.get("reason", ""))[:160],
        "eef_before": {
            arm: {
                "pos": [round(float(v), 4) for v in (eef.get(arm) or {}).get("position", [0, 0, 0])],
                "grip": round(float((eef.get(arm) or {}).get("gripper_opening", 1.0)), 3),
            }
            for arm in ("left", "right")
            if arm in eef
        },
        "fk_0_14": fk_info,
        "perception": {
            "instruction_target_phrase": perc.get("instruction_target_phrase"),
            "target_object": {k: (perc.get("target_object") or {}).get(k) for k in ("detected", "label", "pos_3d", "confidence", "pixel_count", "dominant_color")},
            "target_goal": {k: (perc.get("target_goal") or {}).get(k) for k in ("detected", "label", "pos_3d", "confidence", "pixel_count")},
            "baskets_lr": perc.get("baskets_lr"),
            "tabletop_objects": (perc.get("tabletop_objects") or [])[:6],
            "instruction_rules": perc.get("instruction_rules"),
            "holding_left": perc.get("holding_left_estimate"),
            "holding_right": perc.get("holding_right_estimate"),
            "dist_left_obj": perc.get("dist_left_to_obj_xy_m"),
            "dist_right_obj": perc.get("dist_right_to_obj_xy_m"),
            "wrist_left_vis": (perc.get("wrist_left") or {}).get("object_visible"),
            "wrist_left_label": (perc.get("wrist_left") or {}).get("label"),
            "wrist_left_dets": ((perc.get("wrist_left") or {}).get("detections") or [])[:2],
            "wrist_right_vis": (perc.get("wrist_right") or {}).get("object_visible"),
            "wrist_right_label": (perc.get("wrist_right") or {}).get("label"),
            "wrist_right_dets": ((perc.get("wrist_right") or {}).get("detections") or [])[:2],
            "rim_z_m": perc.get("rim_z_estimate_m"),
            "table_z_m": perc.get("table_z_m"),
        },
    }


def build_codex_compile_prompt(
    cluster: FailureCluster, library_index: dict[str, Any], *, extra_guidance: str = ""
) -> str:
    failed_recs = [
        r for r in cluster.records
        if ((r.get("teacher") or {}).get("assessment") or {}).get("execution_status") == "failed"
    ]
    not_started_recs = [
        r for r in cluster.records
        if ((r.get("teacher") or {}).get("assessment") or {}).get("execution_status") == "not_started"
    ]
    prog_recs = [
        r for r in cluster.records
        if ((r.get("teacher") or {}).get("assessment") or {}).get("execution_status") not in ("failed", "not_started")
    ]
    if failed_recs and (not_started_recs or prog_recs):
        selected_pos = failed_recs[:3] + not_started_recs[:3] + prog_recs[:4]
    else:
        selected_pos = cluster.records[:8]
    pos_examples = [_compact_record_for_compiler(r) for r in selected_pos]
    neg_examples = [_compact_record_for_compiler(r) for r in cluster.negative_records[:6]]
    allow_skill = cluster.trusted_support > 0
    skill_rule = (
        f"6. Define concrete OutcomeGuard/IntentGuard AND bounded CorrectionSkill subclasses under skill_library/candidates/{cluster.cluster_id}/ "
        "with unique non-empty guard_id/skill_id class attributes and zero-arg constructors; SkillLibrary.load() auto-discovers and registers them.\n\n"
        if allow_skill
        else f"6. GUARD-ONLY (Gate 1: trusted_support=0): Define ONLY OutcomeGuard/IntentGuard subclasses under skill_library/candidates/{cluster.cluster_id}/ "
        "(do NOT define a CorrectionSkill since source episodes did not achieve verified native success; alarms will escalate cleanly to Tier 3 Teacher). "
        "Use unique non-empty guard_id class attributes and zero-arg constructors.\n\n"
    )
    return (
        "You are a robotics software engineer. Compile teacher review records into deterministic Python "
        "OutcomeGuard/IntentGuard" + (" and bounded CorrectionSkill" if allow_skill else "") + " modules.\n\n"
        "STRICT CONSTRAINTS:\n"
        "1. Use ONLY sensor-available GuardInput/CorrectionContext fields (RGB, noisy depth, proprio, FK, perception, history). "
        "NEVER access simulator ground truth, rewards, or future states.\n"
        "2. Corrections must obey: 1..5 steps, delta_position <= 0.05m, delta_rotation <= 0.35rad, gripper in {keep,open,closed} for edit "
        "(and ALWAYS preserve the non-edited arm's gripper state so you never drop an object held by the other arm).\n"
        "3. Real RoboDojo sensor schema (RGB-only GroundingDINO pinhole projection, zero GT):\n"
        "   - Tabletop z=0.765m (`table_z_m`), dual ARX-X5 arms (`left` & `right`), gripper `0=closed / 1=open`.\n"
        "   - IMPORTANT: `depth_valid_ratio` is 0.0 in RGB-only RoboDojo and `rim_radius_m` is NOT present. Do NOT require depth_valid_ratio > 0 or rim_radius_m for hard alarms!\n"
        "   - Live calibrated perception fields available: `instruction_target_phrase` (open-vocabulary target noun phrase parsed from instruction, when present), "
        "`target_object` (`detected`, `label`, `pos_3d`, `confidence`, `pixel_count`, `bbox_xyxy`, `dominant_color`), "
        "`target_goal` (`detected`, `label`, `pos_3d`, `confidence`, `pixel_count`, `bbox_xyxy`), `baskets_lr` (`left`/`middle`/`right` detected basket centroids), "
        "`tabletop_objects` (list of `{label, pos_3d, confidence, area_ratio, dominant_color}`), `instruction_rules` (parsed `<category> -> <left|middle|right>` map when instruction specifies basket rules), "
        "`rim_z_estimate_m`, `table_z_m`, `holding_left_estimate`, `holding_right_estimate`, `dist_left_to_obj_xy_m`, `dist_right_to_obj_xy_m`, "
        "`wrist_left`/`wrist_right` (`object_visible`, `label`, `area_ratio`, `confidence`, `detections`).\n"
        "   - CRITICAL LIVE vs. OFFLINE-REPLAY `GuardInput` SCHEMA: In offline `dr.v1` replay (`replay_eval.py`), `x.obs_before` wraps the CURRENT pre-decision pose as `{'eef_pose': {'left': ..., 'right': ...}}` (and `x.obs_after` is post-decision — NEVER read `x.obs_after` when `'eef_pose' in x.obs_before`!; previous pose is in `x.history[-1]['obs_before']`). At LIVE runtime (`EpisodeRunner`), `x.obs_before` is the bare previous-segment dict `{'left': ..., 'right': ...}` (`{}` on segment 0) and `x.obs_after` is the bare CURRENT pre-decision dict `{'left': ..., 'right': ...}`! ALWAYS support BOTH shapes (`if 'eef_pose' in obs_before: now = obs_before['eef_pose'], prev = history[-1]... else: prev = obs_before, now = obs_after`), and unit-test BOTH shapes so guards never silently return None at live runtime!\n"
        "   - Handle missing/None fields gracefully by returning 'ok'/'aligned' (NOT 'uncertain'!). For OutcomeGuards (post-execution checks), return 'ok' when there is no previous segment (`prev` missing on segment 0). For IntentGuards (pre-execution FK preview checks), `now` is ALWAYS available (even on segment 0 via `obs_after` at runtime or `obs_before['eef_pose']` in replay), so IntentGuards may intercept clear wrong-arm / wrong-object FK proposals starting from segment 0.\n"
        "   - Parameterize guards & skills over live sensor coordinates (`rim_z_estimate_m`, `baskets_lr`, `target_goal`, `task_instruction`) rather than hardcoding single-layout constants; for generic container/sorting failure modes, support task-family transfer when perception cues are present.\n"
        f"   - SCOPE HYGIENE: For a single-task cluster (task={cluster.task_id}), explicitly declare `applies_to = ({cluster.task_id!r},)` on every OutcomeGuard, IntentGuard, and CorrectionSkill class (unless the cluster explicitly spans multiple tasks) so it NEVER misfires on unrelated tasks.\n"
        "4. Write ONLY under skill_library/candidates/ and tests/generated/. Do NOT touch eval/ or configs/.\n"
        "5. Gate 3 Replay Targets: keep hard false-alarm rate increase <= +2.0pp AND uncertain-escalation rate <= +8.0pp on negatives while maximizing recall on positives; latency < 50ms.\n"
        "   Emit concrete 'failed'/'misaligned' (confidence >= 0.85) when sensor + FK evidence clearly matches the cluster so Tier 2 CorrectionSkills can execute locally without calling the LLM.\n"
        "   OUTCOME GUARD REQUIREMENT: Every OutcomeGuard MUST be verified against `execution_status == 'failed'` positive records and emit 'failed' when physical failure occurs (NEVER leave an OutcomeGuard as a constant-'ok' empty shell!).\n"
        "   Note on RoboDojo gripper physics: `holding_*_estimate` in perception is True whenever `grip < 0.35`, including completely empty touching jaws (`grip <= 0.03`). For rigid-object tasks, empty closed lift/closure (`grip <= 0.03`) is a physical grasp miss regardless of `holding_*_estimate`.\n"
        "   Note on CorrectionSkill `_preserve_grip`: NEVER use exact float equality (`grip == 1.0`, `grip == 0.0`, `commanded == grip`) because Isaac Sim open jaws settle around `0.98–0.999`. Use tolerance thresholds (`grip >= 0.90 -> 'open'`, `grip <= 0.08 -> 'closed'`, `abs(commanded - grip) <= 0.03 -> 'keep'`).\n"
        "   Note on `wrong_destination` multi-step routing skills (avoiding mid-air hover deadlocks, yo-yo oscillation & kinematic stalls):\n"
        "     - The runtime allows up to 16 consecutive bounded atomic steps (each <=0.05m, 1..5 sim steps) for `wrong_destination` so a skill can smoothly complete a full redirection without handing back mid-air to a misdirected student.\n"
        "     - PREFER `mode='eef', steps=5` (~4.5 cm per segment) over `mode='edit', steps=1` (<1 cm per segment) for multi-step transport, handover, or positioning skills so the arm decisively overrides the student policy's wrong-destination attractor.\n"
        "     - STRICT 3D STATE-MACHINE BRANCH ORDER & LINK6 KINEMATICS (NEVER OSCILLATE OR COLLIDE WITH TABLE): Remember that `eef_pose[arm]['position'][2]` is `link6` (~0.155 m ABOVE the gripper fingertips!): on ARX-X5, tabletop contact/handover `link6` height is `table_z + 0.165 m` (~0.93 m), basket drop `link6` release height is `rim_z + 0.09 m` (~0.995 m), and safe cruise height is `rim_z + 0.15 m` (~1.055 m). NEVER command `link6` below `table_z + 0.16 m` (which hits the table)! ALWAYS check XY lateral alignment (`||xy - dest_xy|| <= 0.04m`) FIRST before checking cruise clearance height (`z < clearance_z`). Only climb to `clearance_z` when NOT yet XY-aligned. Once XY-aligned (`<= 0.04m`), monotonically step `z` toward `release_z` (`rim_z + 0.09` for baskets, `table_z + 0.165` for tabletop handover) and command `gripper_closed=False` ('open') as soon as `abs(z - release_z) <= 0.025m`! Ensure the paired IntentGuard stays active throughout the descent down to `release_z` while the object is still grasped.\n"
        "     - NO ZERO-DISPLACEMENT HOVER DEADLOCK: NEVER return a `CorrectionAction` whose target is within 6mm of the current EEF pose while leaving both grippers unchanged! If an open-hand positioning skill reaches its target above an object and delegates grasping to the student, `match()` MUST return `0.0` (yield immediately) once within 1.5cm of the hover target, or else actively descend and close the gripper.\n"
        "     - Respect dual-arm ARX-X5 kinematic reach: the left arm base is at x~=-0.30 (reliable reach x <= +0.10m) and the right arm base is at x~=+0.30 (reliable reach x >= -0.10m). If an arm carries an object whose target container is cross-body beyond its kinematic reach (left arm targeting x > +0.12m, or right arm targeting x < -0.12m), NEVER stall pushing past kinematic limits; instead transport to the central tabletop handover zone (x~=0.0, y~=-0.16, link6 z~=table_z+0.165m) and release (`open`) so the opposite arm can pick and place it.\n"
        "     - CONTRACT SAFETY (`match()` vs `act()`): EVERY precondition checked in `act()` (including intermediate peer gripper `0.08 < peer_grip < 0.90`, missing quaternions, or zero-displacement) MUST be validated inside `match()` first so `match()` returns `0.0` cleanly whenever the action cannot be executed. `act()` MUST NEVER raise `ValueError` after `match() >= threshold`!\n"
        "     - OPEN-VOCABULARY PICKUP — CONFIDENCE-GATED 3-TIER ROUTING (`Tier 2` Coarse Pre-Grasp + `Tier 3` Visual Disambiguation): When the task asks to pick up an open-vocabulary `target_object` by a specified lift height (`lift_m = 0.10` for 'by 10 cm'), overhead lightweight DINO detections have two physical properties: (a) overhead parallax + ARX-X5 `link6` wrist offset places the grasp `link6` pose ~5.5 cm behind (`-Y`) the projected tabletop centroid (`basin = [anchor_x, anchor_y - 0.055, table_z + 0.195]`, with top-down grasp orientations `left: [0.84, -0.13, 0.47, 0.23]`, `right: [0.48, -0.45, 0.40, 0.64]`), and (b) low-confidence detections (`confidence < 0.48`) can occasionally lock onto a distractor.\n"
        "       (1) High-Confidence Anchor (`conf >= 0.48`) + Teacher-Respect Hygiene: anchor the earliest label-matching `target_object` with `confidence >= 0.48` across `history` + current perception (updating only within `<= 0.12 m` to reject arm-occlusion jumps). If any of the last 6 entries in `x.history` had `(rec.get('final_decision') or {}).get('source') == 'teacher'`, NEVER emit a hard `misaligned` alarm that would drag the arm back toward a noisy overhead box — respect the Teacher's visual grounding and only check `OutcomeGuard` or `uncertain` if still unlifted!\n"
        "       (2) Tier 2 Local Pre-Grasp (`misaligned`, conf >= 0.90): When a high-confidence anchor (`conf >= 0.48`) exists, no Teacher intervened in the last 6 segments, and the active arm (`left` if `anchor_x <= 0`, else `right`) is outside the tight basin (`||xy - basin_xy|| > 0.065 m`), emit `misaligned` (`wrong_destination`) whenever the FK preview fails to approach the basin (`end_d > start_d - 0.025 m` with `end_d > 0.065 m`, OR moves only the wrong arm, OR closes > 0.10 m from basin). The paired `CorrectionSkill` drives the active arm ALL THE WAY into the tight basin (`<= 0.055 m` XY, `z` toward `table_z + 0.195`) at `<= 0.047 m/step` while smoothly tilting the wrist toward the top-down grasp quaternion (`<= 0.30 rad/step`), reopening if closed far from the basin (`> 0.12 m`), and yields (`match() -> 0.0`) once open inside `<= 0.055 m` of `basin_xy`.\n"
        "       (3) Tier 3 Early Visual Escalation (`uncertain`, conf ~0.55 -> debounced `guard_unsure` after 3 segments): Check whether lift is already completed (`active_z >= table_z + 0.165 + lift_m` with `0.03 < grip < 0.75`, or FK endpoint reaches it). If NOT yet lifted:\n"
        "           - If NO high-confidence anchor (`conf >= 0.48`) exists yet -> emit `uncertain` (so lightweight perception defers early to Tier-3 VLM instead of guessing on a distractor).\n"
        "           - If a high-confidence anchor exists AND the active arm is already inside/near the basin (`<= 0.095 m` from `basin_xy`, OR a Teacher intervened within the last 6 segments): return `aligned` ONLY when the FK preview is actively descending onto the target (`end_d <= 0.085 m` and `endpoint[2] <= current[2] - 0.015 m` and `grip >= 0.85`) OR actively lifting a held object (`0.03 < grip < 0.75` and `endpoint[2] >= current[2] + 0.02 m`); otherwise (student retreats away from basin, hovers open without descending, or lingers with ambiguous partial grip `0.03 < grip < 0.90` below lift height), emit `uncertain` (`conf = 0.55`)!\n"
        "       (4) Keep `OutcomeGuard` catching physical empty closed-jaw lifts (`grip <= 0.03` on lift/closure -> `failed` -> Tier 2 reopens to pre-grasp height), cast all NumPy bool/scalars to native Python `bool()`/`float()` before `json.dumps()`, and verify on `exp_val` that 4-task `hard_far_delta_pp <= 2.0` and `esc_far_delta_pp <= 15.0`.\n"
        "     - MANDATORY MULTI-STEP ROLLOUT TEST: Every `wrong_destination` skill's unit test in `tests/generated/` MUST simulate a closed-loop multi-step rollout (up to 20 steps, updating `eef_pose` to each returned waypoint) from a real `exp_train` failure state and assert: (1) NO oscillation/revisit of a prior pose (zero yo-yo loop), (2) NO zero-displacement no-op (`||next_pos - pos|| >= 0.006m` or gripper state changes on every active call), and (3) terminal completion (reaches `gripper_closed=False` release or `match()==0.0` / grasp-lift) within <= 20 steps.\n"
        "   TWO-BAND UNCERTAINTY PROTOCOL (for Tier 1 -> Tier 3 selective escalation):\n"
        "     - Emit `label='uncertain', confidence=0.55` for borderline/noisy visual ambiguity or near-target stalls (debounced by N_unc=3 segments before calling Tier 3).\n"
        "     - Emit `label='uncertain', confidence=0.58` ONLY for urgent missing critical visual/semantic cues that cannot be resolved locally (e.g., an object is actively grasped and approaching a sorting basket with unknown semantic class, or an open-vocabulary target is completely absent at episode start, or occlusion prevented memory initialization) — this triggers fast Tier 3 review (N_unc_urgent=1) and MUST respect a teacher cooldown (return 'aligned' if a teacher already reviewed within the last 5 segments) so it never spams!\n"
        "   - ANTI-PING-PONG & COMPLETE BOUNDED SKILLS: Never trap the robot in an open-hand hover loop above an object when the student policy lacks memory and will immediately pull away upon handback; either complete the bounded grasp-lift-retract/place sequence within <=0.047 m & <=0.30 rad per step (up to 16 steps) or yield cleanly when the student is already approaching the correct target or a teacher intervened within the last 4 segments.\n"
        + (f"   - CLUSTER COMPILER BRIEF (derived strictly from exp_train/exp_val): {extra_guidance}\n" if extra_guidance else "")
        + skill_rule
        + f"Cluster: {cluster.cluster_id} (support={cluster.support}, trusted={cluster.trusted_support}, "
        f"failure_type={cluster.failure_type}, task={cluster.task_id})\n"
        f"Positive examples (contrastive sensor snapshots):\n{json.dumps(pos_examples, indent=2, ensure_ascii=False)}\n"
        f"Negative (ok/aligned) examples from the same task:\n{json.dumps(neg_examples, indent=2, ensure_ascii=False)}\n"
        f"Current SkillLibrary manifest:\n{json.dumps(library_index, indent=2, ensure_ascii=False)}\n"
    )


def _snapshot_git_status(repo_root: Path) -> set[str]:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return set()
    return {line[3:].strip().split(" -> ")[-1] for line in out.splitlines() if line.strip()}


def verify_compiler_write_whitelist(
    repo_root: Path,
    allowed_prefixes: Sequence[str] = ("skill_library/candidates/", "tests/generated/"),
    *,
    baseline_dirty: Optional[set[str]] = None,
) -> tuple[bool, list[str]]:
    """Anti-cheating check: ensure Codex CLI touched ONLY whitelisted paths (diffed against pre-run baseline)."""
    current_dirty = _snapshot_git_status(repo_root)
    newly_dirty = current_dirty - (baseline_dirty or set())
    violations = sorted(
        rel
        for rel in newly_dirty
        if not any(rel.startswith(pref) for pref in allowed_prefixes)
        and not rel.startswith("experiments/")
        and not rel.startswith("logs/")
    )
    return len(violations) == 0, violations


def run_codex_cli_compile(
    cluster: FailureCluster,
    prev_lib: SkillLibrary,
    repo_root: Path,
    *,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    allowed_prefixes: Sequence[str] = ("skill_library/candidates/", "tests/generated/"),
    extra_guidance: str = "",
) -> dict[str, Any]:
    """Invoke local `codex exec` non-interactively with strict post-run diff audit."""
    prompt = build_codex_compile_prompt(cluster, prev_lib.to_manifest(), extra_guidance=extra_guidance)
    cand_dir = repo_root / "skill_library" / "candidates" / cluster.cluster_id
    cand_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = cand_dir / "compile_prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")

    cmd = [
        "codex",
        "exec",
        "-s",
        "workspace-write",
        "--skip-git-repo-check",
        "--ephemeral",
        "-C",
        str(repo_root),
    ]
    if model:
        cmd.extend(["--model", model])
    if reasoning_effort:
        cmd.extend(["-c", f'model_reasoning_effort="{reasoning_effort}"'])
    cmd.append(prompt)

    baseline_dirty = _snapshot_git_status(repo_root)
    before_files = {
        str(p.relative_to(repo_root))
        for base in (repo_root / "skill_library", repo_root / "tests", repo_root / "algosim", repo_root / "configs")
        if base.exists()
        for p in base.rglob("*")
        if p.is_file()
    }
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=2400)
        rc = proc.returncode
        stdout_s = proc.stdout or ""
        stderr_s = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        rc = 124
        stdout_s = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "ignore") if exc.stdout else "")
        stderr_s = (exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "ignore") if exc.stderr else "")
    wall_time_s = round(time.monotonic() - t0, 2)
    ok_paths, violations = verify_compiler_write_whitelist(
        repo_root, allowed_prefixes, baseline_dirty=baseline_dirty
    )
    after_files = {
        str(p.relative_to(repo_root))
        for base in (repo_root / "skill_library", repo_root / "tests", repo_root / "algosim", repo_root / "configs")
        if base.exists()
        for p in base.rglob("*")
        if p.is_file()
    }
    created_files = sorted(after_files - before_files)
    if not (repo_root / ".git").exists():
        # Non-git fallback whitelist check on newly created files
        bad_new = [f for f in created_files if not any(f.startswith(pref) for pref in allowed_prefixes)]
        ok_paths = len(bad_new) == 0
        violations = bad_new

    # Measure candidate LOC and parse Codex token usage if emitted
    cand_loc = 0
    for f in created_files:
        if f.startswith("skill_library/candidates/") and f.endswith(".py"):
            fp = repo_root / f
            if fp.exists():
                cand_loc += sum(1 for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#"))
    combined_out = stdout_s + "\n" + stderr_s
    tok_match = re.search(r"tokens used\s*[:\n]\s*([0-9,]+)", combined_out, flags=re.IGNORECASE)
    tokens_used = int(tok_match.group(1).replace(",", "")) if tok_match else None
    result = {
        "cluster_id": cluster.cluster_id,
        "returncode": rc,
        "wall_time_s": wall_time_s,
        "tokens_used": tokens_used,
        "candidate_loc": cand_loc,
        "human_edits": 0,
        "whitelist_ok": ok_paths,
        "violations": violations,
        "created_files": created_files,
        "prompt_file": str(prompt_file),
        "stdout_tail": stdout_s[-1500:],
        "stderr_tail": stderr_s[-800:],
    }
    (cand_dir / "codex_compile_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def compile_next_library_version(
    *,
    prev_lib: SkillLibrary,
    target_version: str,
    explore_records: Sequence[dict[str, Any]],
    replay_val_records: Sequence[dict[str, Any]],
    min_support: int = 3,
    max_new_clusters_per_round: int = 1,
    online_val_fn: Optional[Callable[[SkillLibrary], float]] = None,
    ungated: bool = False,
    use_codex_cli: bool = False,
    use_candidates: bool = False,
    allow_guard_only_untrusted: bool = False,
    library_root: Path | None = None,
) -> tuple[SkillLibrary, WriteBackReport, list[FailureCluster]]:
    """Compile next SkillLibrary version from exploration dr.v1 records through 5-Gate Write-Back."""
    repo_root = Path(__file__).resolve().parents[2]
    clusters = cluster_failure_records(explore_records, min_support=min_support)

    out_ids = [g.guard_id for g in prev_lib.outcome_guards]
    int_ids = [g.guard_id for g in prev_lib.intent_guards]
    sk_ids = [s.skill_id for s in prev_lib.skills]
    cand_mods = list(prev_lib.candidate_modules)

    added_clusters: list[FailureCluster] = []
    codex_logs: list[dict[str, Any]] = []
    candidate_test_files: list[str] = []
    dynamic_mode = bool(use_codex_cli or use_candidates)

    # Prioritize trusted clusters first, interleaved across distinct tasks for multi-task coverage
    ranked = sorted(clusters, key=lambda c: (c.trusted_support > 0, c.trusted_support, c.support), reverse=True)
    ordered_clusters: list[FailureCluster] = []
    by_task: dict[str, list[FailureCluster]] = {}
    for cl in ranked:
        if (not ungated) and (not allow_guard_only_untrusted) and cl.trusted_support == 0:
            continue
        by_task.setdefault(cl.task_id, []).append(cl)
    while any(by_task.values()):
        for t in list(by_task.keys()):
            if by_task[t]:
                ordered_clusters.append(by_task[t].pop(0))

    for cl in ordered_clusters:
        if len(added_clusters) >= int(max_new_clusters_per_round):
            break
        allow_skill = bool(ungated or cl.trusted_support > 0)

        cand_dir = repo_root / "skill_library" / "candidates" / cl.cluster_id
        cand_py = repo_root / "skill_library" / "candidates" / f"{cl.cluster_id}.py"
        cand_path = cand_dir if cand_dir.is_dir() else (cand_py if cand_py.is_file() else None)

        codex_entry: Optional[dict[str, Any]] = None
        if use_codex_cli and (cand_path is None or not (cand_path / "__init__.py").exists()):
            codex_entry = run_codex_cli_compile(cl, prev_lib, repo_root)
            codex_logs.append(codex_entry)
            cand_path = cand_dir if cand_dir.is_dir() else (cand_py if cand_py.is_file() else None)
            for cf in codex_entry.get("created_files", []):
                if cf.startswith("tests/generated/") and cf.endswith(".py"):
                    candidate_test_files.append(cf)

        newly_added = False
        loaded_from_candidate = False

        if dynamic_mode and cand_path is not None:
            art = load_candidate_artifacts(cand_path, repo_root=repo_root, refresh=True)
            if not art.is_empty:
                loaded_from_candidate = True
                if art.module_path not in cand_mods:
                    cand_mods.append(art.module_path)
                    newly_added = True
                for gid in art.outcome_guards:
                    if gid not in out_ids:
                        out_ids.append(gid)
                        newly_added = True
                for gid in art.intent_guards:
                    if gid not in int_ids:
                        int_ids.append(gid)
                        newly_added = True
                if allow_skill:
                    for sid in art.skills:
                        if sid not in sk_ids:
                            sk_ids.append(sid)
                            newly_added = True

        if not loaded_from_candidate:
            spec = FAILURE_TO_ARTIFACTS.get(cl.failure_type)
            if spec is not None:
                og, ig, sk = spec
                if og and og not in out_ids:
                    out_ids.append(og)
                    newly_added = True
                if ig and ig not in int_ids:
                    int_ids.append(ig)
                    newly_added = True
                if allow_skill and sk and sk not in sk_ids:
                    sk_ids.append(sk)
                    newly_added = True

        if newly_added:
            added_clusters.append(cl)

    # In ungated pollution ablation, unverified/failed-episode edits leak into the library!
    if ungated and "sk_unverified_polluted" not in sk_ids and len(clusters) > 0:
        round_num = int("".join(ch for ch in target_version if ch.isdigit()) or "1")
        if round_num >= 2:
            sk_ids.append("sk_unverified_polluted")

    candidate = SkillLibrary.from_ids(
        version=target_version,
        outcome_guard_ids=out_ids,
        intent_guard_ids=int_ids,
        skill_ids=sk_ids,
        candidate_modules=cand_mods,
        repo_root=repo_root,
        refresh_candidates=dynamic_mode,
        metadata={
            "parent_version": prev_lib.version,
            "compiled_clusters": [c.cluster_id for c in added_clusters],
            "source_record_count": len(explore_records),
            "ungated": ungated,
            "codex_logs": codex_logs,
        },
    )

    if dynamic_mode and not candidate_test_files:
        gen_dir = repo_root / "tests" / "generated"
        if gen_dir.is_dir():
            candidate_test_files = [
                str(p.relative_to(repo_root)) for p in sorted(gen_dir.glob("test_*.py"))
            ]

    def _unit_test(lib: SkillLibrary) -> tuple[bool, str]:
        if any(s.skill_id == "sk_unverified_polluted" for s in lib.skills):
            return False, "unit test failed: polluted skill violates grasp/release postcondition"
        for clog in codex_logs:
            if not clog.get("whitelist_ok", True):
                return False, f"compiler whitelist violation: {clog.get('violations')}"
            if int(clog.get("returncode", 0)) != 0:
                return False, f"codex exec failed with returncode={clog.get('returncode')}"
        if lib.metadata.get("candidate_load_errors"):
            return False, f"candidate load errors: {lib.metadata['candidate_load_errors']}"
        if dynamic_mode and candidate_test_files:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", *candidate_test_files],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=180,
            )
            if proc.returncode != 0:
                tail = (proc.stdout + "\n" + proc.stderr).strip()[-600:]
                return False, f"generated pytest failed: {tail}"
            summary_line = (proc.stdout.strip().splitlines() or ["pytest passed"])[-1]
            return (
                True,
                f"generated tests passed ({summary_line}); active={len(lib.outcome_guards)} outcome, "
                f"{len(lib.intent_guards)} intent, {len(lib.skills)} skills, "
                f"{len(lib.candidate_modules)} candidate modules",
            )
        return (
            True,
            f"passed ({len(lib.outcome_guards)} outcome, {len(lib.intent_guards)} intent, {len(lib.skills)} skills)",
        )

    report = verify_writeback(
        prev_lib=prev_lib,
        candidate_lib=candidate,
        clusters=added_clusters,
        replay_records=replay_val_records,
        unit_test_fn=_unit_test,
        online_val_fn=online_val_fn,
        ungated=ungated,
    )

    if report.accepted:
        candidate.save(library_root or DEFAULT_LIBRARY_ROOT)
        return candidate, report, added_clusters
    return prev_lib, report, added_clusters
