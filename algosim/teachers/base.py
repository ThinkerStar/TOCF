"""TeacherSupervisor protocol, GPT-as-Policy schema validation, and cost accounting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from ..types import ActionProposal, SimObservation, TeacherResponse

TASK_CONTEXT_NOTES: dict[str, dict[str, Any]] = {
    "fold_clothes": {
        "process": "Fold the sleeves inward and the lower garment upward into a neat folded shape.",
        "requires_arm_return": False,
    },
    "put_bottles_into_dustbin": {
        "process": "Put all bottles inside the dustbin, clearing the rim with both object and fingers before moving laterally.",
        "requires_arm_return": False,
    },
    "build_tower": {
        "process": "Build the supported tower layers stably using the wooden blocks and horizontal planks without knocking down earlier layers.",
        "requires_arm_return": False,
    },
    "classify_objects": {
        "process": "Group all objects by category into the three baskets, then return both arms near their start pose.",
        "requires_arm_return": True,
    },
    "make_kong": {
        "process": "Wait for the discard, expose the matching tiles, and finish the tile-handling sequence without disturbing other tiles.",
        "requires_arm_return": False,
    },
    "arrange_largest_number": {
        "process": "Arrange the digits left to right as the largest number, upright on their pads, then return both arms.",
        "requires_arm_return": True,
    },
    "imitate_sorting_sequence": {
        "process": "Observe and remember the demonstration order before placing objects into the basket in the exact same order, then return both arms.",
        "requires_arm_return": True,
    },
    "pack_objects_into_box": {
        "process": "Place every object inside the box facing left, clearing the box rim cleanly, then return both arms.",
        "requires_arm_return": True,
    },
    "classify_objects_by_language": {
        "process": "Follow this episode's language-specified category-to-basket mapping for every object, then return both arms.",
        "requires_arm_return": True,
    },
    "organize_table": {
        "process": "Place the named desk items at their instructed destinations, pull open the drawer, store remaining items inside, and return both arms.",
        "requires_arm_return": True,
    },
    "swap_blocks": {
        "process": "Use the empty mat as a temporary slot to swap the two blocks: (1) move one block to empty mat and press & release the button; (2) move the other block to the freed mat and press & release the button; (3) move the temporary block to the remaining mat, press & release the button, then open both grippers and return both arms to initial pose.",
        "requires_arm_return": True,
    },
    "stack_blocks_by_language": {
        "process": "Read the language instruction for the exact bottom-to-top color order of the three blocks, stack them stably in that exact order on the table, then open both grippers and return both arms to initial pose.",
        "requires_arm_return": True,
    },
    "pour_by_language": {
        "process": "Read the language instruction for the exact ordered bottle-color to bowl-color pairs, pour each bottle into its specified bowl in order without skipping or swapping pairs, set bottles down, then open both grippers and return both arms to initial pose.",
        "requires_arm_return": True,
    },
    "store_tools_in_toolbox": {
        "process": "Pick each tool and place it cleanly inside its matching slot in the toolbox, clearing the toolbox rim before lowering, then open both grippers and return both arms.",
        "requires_arm_return": True,
    },
    "sort_nesting_dolls_by_size": {
        "process": "Arrange all five nesting dolls upright in a left-to-right row ordered strictly from smallest on the left to largest on the right.",
        "requires_arm_return": False,
    },
    "fill_egg_holder": {
        "process": "Pick each of the four eggs from the basket, clear both the basket rim and egg holder rim, seat each egg into an open holder slot, then close the egg holder lid.",
        "requires_arm_return": False,
    },
    "fill_pen_holder": {
        "process": "Stabilize the pen holder with one hand if helpful, insert all pens cleanly above the pen holder rim so they drop upright inside, then release and return arms.",
        "requires_arm_return": True,
    },
    "stack_bowls": {
        "process": "Lift each bowl cleanly above the rim of the target bowl, center it horizontally, and lower it to nest/stack all three bowls together stably.",
        "requires_arm_return": False,
    },
    "stack_blocks": {
        "process": "Pick and stack the three blocks vertically into a single stable column without knocking over placed blocks.",
        "requires_arm_return": False,
    },
    "store_laptop_and_headphones": {
        "process": "Hang the headphones securely on the headphone stand, close the laptop lid cleanly, and place the laptop into its designated stand/slot.",
        "requires_arm_return": False,
    },
    "hang_mugs": {
        "process": "Grasp each mug cleanly, lift its handle over a free hook on the mug rack, and hang all mugs securely without knocking others off.",
        "requires_arm_return": False,
    },
    "make_toast": {
        "process": "Pick up both slices of bread, clear the toaster rim to drop each slice vertically into a toaster slot, then press the toaster lever down.",
        "requires_arm_return": False,
    },
    "sweep_blocks": {
        "process": "Use the brush/sweeper to sweep all tabletop blocks cleanly into the target dustpan/zone without pushing them off the workspace.",
        "requires_arm_return": False,
    },
    "cover_blocks": {
        "process": "Cover each block from left to right while remembering each block's color, then uncover them in the exact instructed color order.",
        "requires_arm_return": False,
    },
    "general_pickup": {
        "process": "Identify the exact instructed target object among tabletop distractors, guide the closer arm cleanly onto the target object (never a distractor), grasp it securely, and lift it at least 10 cm above the tabletop while keeping the gripper closed.",
        "requires_arm_return": False,
    },
}

UNIVERSAL_GATE_SYSTEM_PROMPT = """You are the slow supervisor for a dual-arm ARX-X5 robot VLA policy (pi0.5, already fine-tuned on RoboDojo).
At every segment boundary, assess TWO separate questions using ONLY the provided 3 RGB camera images,
14-DoF robot proprioception (gripper opening: 0=closed, 1=open), and robot-only FK trajectory preview (link6 in environment_origin meters; never assume hidden simulator state):
1) Outcome: What happened during the last executed segment? (not_started|progressing|failed|uncertain|recovered)
2) Intent: Does the next 50-step pi0.5 FK proposal pursue an appropriate subgoal? (aligned|misaligned|uncertain)

Rules:
- pi0.5's broad trajectory is usually useful; approve mode="student" with steps=10..15 whenever progress is reasonable or merely uncertain.
- Takeover with mode="edit" or mode="eef" ONLY when execution_status == "failed" OR intent_status == "misaligned". Never take over for minor aesthetic differences or uncertainty alone.
- edit (1..5 steps): per-arm delta_position <= 0.05m, delta_rotation_vector <= 0.35 rad, gripper in {keep,open,closed}. A zero/keep edit preserves that arm's student trajectory (does NOT freeze it).
- eef (1..5 steps): explicit left/right absolute poses within 0.05m of current_eef using exact keys {"position": [x,y,z], "quaternion_wxyz": [w,x,y,z], "gripper_closed": true|false}. Prefer 4..5 steps so damped IK reaches the target cleanly, then hand back to student promptly.
- Benchmark requires native termination: NEVER output mode="stop". Keep supervising until native completion or timeout.
- Inside "assessment", always include:
  {"execution_status": "...", "intent_status": "...", "execution_evidence": "<concise sensor evidence>", "intent_evidence": "<concise FK/visual evidence>", "failure_type": null | "grasp_miss" | "unsafe_rim_crossing" | "early_release" | "wrong_destination" | "structure_collapse" | "no_progress", "task_progress": {"verified_completed": [...], "currently_attempting": "...", "remaining": [...]}}.
- Respond with STRICT valid JSON matching the required schema and request_id."""


VALID_EXEC_STATUS = {"not_started", "progressing", "failed", "uncertain", "recovered"}
VALID_INTENT_STATUS = {"aligned", "misaligned", "uncertain"}
VALID_MODES = {"student", "edit", "eef", "stop"}


def default_arm_edit() -> dict[str, Any]:
    return {"delta_position": [0.0, 0.0, 0.0], "delta_rotation_vector": [0.0, 0.0, 0.0], "gripper": "keep"}


def default_arm_target(obs: SimObservation, idx: int) -> dict[str, Any]:
    return {
        "position": obs.eef_positions[idx].astype(float).tolist(),
        "quaternion_wxyz": obs.eef_quaternions_wxyz[idx].astype(float).tolist(),
        "gripper_closed": float(obs.states[idx * 7 + 6]) < 0.5,
    }


def compute_cost_usd(tokens: dict[str, int], pricing: Optional[dict[str, float]] = None) -> float:
    p = pricing or {"input": 5.0, "cached_input": 0.5, "output": 15.0, "reasoning": 15.0}
    uncached_in = max(0, int(tokens.get("input", 0)) - int(tokens.get("cached_input", 0)))
    cached_in = int(tokens.get("cached_input", 0))
    out_tok = int(tokens.get("output", 0))
    reas_tok = int(tokens.get("reasoning", 0))
    usd = (
        uncached_in * p.get("input", 5.0)
        + cached_in * p.get("cached_input", 0.5)
        + out_tok * p.get("output", 15.0)
        + reas_tok * p.get("reasoning", 15.0)
    ) / 1_000_000.0
    return round(float(usd), 6)


def validate_teacher_payload(payload: dict[str, Any], expected_request_id: str) -> None:
    if payload.get("request_id") != expected_request_id:
        raise ValueError(f"Teacher request_id mismatch: {payload.get('request_id')} != {expected_request_id}")
    mode = payload.get("mode")
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid teacher mode: {mode!r}")
    steps = int(payload.get("steps", 0))
    if mode == "student" and not (1 <= steps <= 15):
        raise ValueError(f"student steps {steps} outside [1, 15]")
    if mode in ("edit", "eef") and not (1 <= steps <= 5):
        raise ValueError(f"{mode} steps {steps} outside [1, 5]")
    ass = payload.get("assessment") or {}
    if ass.get("execution_status") not in VALID_EXEC_STATUS:
        raise ValueError(f"Invalid execution_status: {ass.get('execution_status')!r}")
    if ass.get("intent_status") not in VALID_INTENT_STATUS:
        raise ValueError(f"Invalid intent_status: {ass.get('intent_status')!r}")
    if mode in ("edit", "eef"):
        if ass.get("execution_status") != "failed" and ass.get("intent_status") != "misaligned":
            raise ValueError("Gate discipline violation: edit/eef requires failed outcome or misaligned intent")


class TeacherChannelError(RuntimeError):
    """Raised when the LLM API relay fails after retries (logged as channel_fault, never robot failure)."""


class TeacherSupervisor(ABC):
    @abstractmethod
    def reset_episode(self, *, task_id: str, instruction: str, episode_dir: Path) -> None: ...

    def note_unreviewed_segment(self, summary: dict[str, Any]) -> None:
        """Keep stateful teachers informed of segments executed locally by student/skills (Section 4.8)."""

    @abstractmethod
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
    ) -> TeacherResponse: ...
