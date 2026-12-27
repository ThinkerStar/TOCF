"""OpenAI-compatible LLM Teacher (supports Stateless B' and Stateful B/F with wire capture).

Reads credentials from environment variables (OPENAI_BASE_URL / OPENAI_API_KEY /
OPENAI_MODEL) or an optional .env / relay.env file, never logs secret keys,
captures raw request/response wire JSON for auditability, records actual
response.model (to catch provider downgrade), and implements prompt-cache-safe
image eviction.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image

from ..types import ActionProposal, CAMERAS, SimObservation, TeacherResponse
from .base import (
    TASK_CONTEXT_NOTES,
    UNIVERSAL_GATE_SYSTEM_PROMPT,
    TeacherChannelError,
    TeacherSupervisor,
    compute_cost_usd,
    default_arm_edit,
    default_arm_target,
    validate_teacher_payload,
)


def load_relay_fallbacks(fallbacks_file: str = "~/.config/tocf/relay_fallbacks.json") -> list[dict[str, str]]:
    """Load optional backup relay endpoints from a user-local JSON file (never stored in git)."""
    p = Path(fallbacks_file).expanduser()
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        out: list[dict[str, str]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            url = str(item.get("base_url", "")).strip().rstrip("/")
            key = str(item.get("api_key", "")).strip()
            if url and key:
                out.append({
                    "name": str(item.get("name") or urlparse(url).netloc or "fallback"),
                    "base_url": url,
                    "api_key": key,
                })
        return out
    except Exception:
        return []


def load_relay_env(env_file: Optional[str] = None) -> dict[str, str]:
    """Load key=value pairs from .env or a configured env file without mutating os.environ."""
    out: dict[str, str] = {}
    candidates: list[Path] = []
    if env_file:
        candidates.append(Path(env_file).expanduser())
    if os.environ.get("TOCF_ENV_FILE"):
        candidates.append(Path(os.environ["TOCF_ENV_FILE"]).expanduser())
    candidates.extend([
        Path(__file__).resolve().parents[2] / ".env",
        Path("~/.config/tocf/relay.env").expanduser(),
    ])
    p = next((c for c in candidates if c.exists()), None)
    if p is not None:
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _encode_rgb_b64(img: np.ndarray, max_side: int = 384) -> str:
    pil = Image.fromarray(np.asarray(img, dtype=np.uint8))
    if max(pil.size) > max_side:
        pil.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in model output: {text[:200]}")
    return json.loads(s[start : end + 1])


class RelayTeacherSupervisor(TeacherSupervisor):
    def __init__(
        self,
        *,
        stateless: bool = True,
        env_file: Optional[str] = None,
        fallbacks_file: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        timeout_s: float = 180.0,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        primary_retry_cooldown_s: float = 600.0,
        keep_recent_image_turns: int = 8,
        max_history_turns: int = 8,
        cache_chunk_turns: int = 8,
        capture_raw_wire: bool = True,
        pricing: Optional[dict[str, float]] = None,
    ) -> None:
        file_env = load_relay_env(env_file)

        def pick(*keys: str, default: str = "") -> str:
            for k in keys:
                if os.environ.get(k):
                    return os.environ[k]
                if file_env.get(k):
                    return file_env[k]
            return default

        self.stateless = bool(stateless)
        self.base_url = (base_url or pick("OPENAI_BASE_URL", "RELAY_BASE_URL")).rstrip("/")
        self.api_key = api_key or pick("OPENAI_API_KEY", "RELAY_API_KEY")
        self.model = model or pick("OPENAI_MODEL", "RELAY_MODEL", default="gpt-6.3-astra")
        self.reasoning_effort = reasoning_effort or pick("OPENAI_REASONING_EFFORT", "RELAY_REASONING_EFFORT", default="medium")
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.backoff_base_s = float(backoff_base_s)
        self.primary_retry_cooldown_s = float(primary_retry_cooldown_s)
        self.keep_recent_image_turns = int(keep_recent_image_turns)
        self.max_history_turns = int(max_history_turns)
        self.cache_chunk_turns = max(1, int(cache_chunk_turns))
        self.capture_raw_wire = bool(capture_raw_wire)
        self.pricing = pricing

        # Build ordered endpoint pool: primary first, followed by optional fallbacks.
        # When base_url & api_key are explicitly injected (e.g. unit tests) and no fallbacks_file is passed,
        # keep only the explicit endpoint so tests remain deterministic.
        self._endpoints: list[dict[str, str]] = []
        if self.base_url and self.api_key:
            self._endpoints.append({
                "name": urlparse(self.base_url).netloc or "primary",
                "base_url": self.base_url,
                "api_key": self.api_key,
            })
        fb_path = fallbacks_file or os.environ.get("RELAY_FALLBACKS_FILE")
        if fb_path is None and not (base_url and api_key):
            fb_path = "~/.config/tocf/relay_fallbacks.json"
        if fb_path:
            for ep in load_relay_fallbacks(fb_path):
                if all(ep["base_url"] != e["base_url"] for e in self._endpoints):
                    self._endpoints.append(ep)
        self._active_endpoint_idx: int = 0
        self._primary_cooldown_until: float = 0.0

        self._messages: list[dict[str, Any]] = []
        self._notes_path: Optional[Path] = None
        self._pending_local_summaries: list[dict[str, Any]] = []
        self._turn_recaps: list[str] = []
        self._turns_in_chunk: int = 0

    def reset_episode(self, *, task_id: str, instruction: str, episode_dir: Path) -> None:
        self._messages = [{"role": "system", "content": UNIVERSAL_GATE_SYSTEM_PROMPT}]
        self._pending_local_summaries = []
        self._turn_recaps = []
        self._turns_in_chunk = 0
        if not self.stateless:
            self._notes_path = Path(episode_dir) / "NOTES.md"
            self._notes_path.write_text(
                f"# Episode Notes ({task_id})\nInstruction: {instruction}\n\n", encoding="utf-8"
            )

    def note_unreviewed_segment(self, summary: dict[str, Any]) -> None:
        if not self.stateless:
            self._pending_local_summaries.append(summary)
            if self._notes_path is not None:
                with self._notes_path.open("a", encoding="utf-8") as f:
                    f.write(
                        f"- seg={summary.get('segment_index')} source={summary.get('source')} "
                        f"mode={summary.get('mode')} steps={summary.get('steps')} "
                        f"skill={summary.get('skill_id')}\n"
                    )

    def _evict_old_images(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Prefix-preserving chunked retention: keep prefix byte-identical within each chunk of N turns."""
        return messages

    def _maybe_roll_chunk(self) -> None:
        """Compact history once every `cache_chunk_turns` turns so prior prefix stays 100% cache-stable in-chunk."""
        if self._turns_in_chunk < self.cache_chunk_turns:
            return
        sys_msgs = [m for m in self._messages if m.get("role") == "system"]
        recap_lines = self._turn_recaps[-24:]
        recap_text = (
            "Summary of prior supervisor reviews in this episode (prior frames omitted after chunk rollover):\n"
            + ("\n".join(recap_lines) if recap_lines else "(none)")
        )
        self._messages = sys_msgs + [
            {"role": "user", "content": recap_text},
            {"role": "assistant", "content": '{"acknowledged": true, "note": "continuing episode supervision"}'},
        ]
        self._turns_in_chunk = 0

    @staticmethod
    def _compact_perception(perception: dict[str, Any]) -> dict[str, Any]:
        """Strip bulky per-bbox arrays so LLM context stays compact and fast."""
        def _slot(s: Any) -> Any:
            if not isinstance(s, dict):
                return s
            return {
                "detected": s.get("detected"),
                "label": s.get("label"),
                "pos_3d": s.get("pos_3d"),
                "confidence": s.get("confidence"),
            }
        return {
            "target_object": _slot(perception.get("target_object")),
            "target_goal": _slot(perception.get("target_goal")),
            "object_count": perception.get("object_count"),
            "holding_left": perception.get("holding_left_estimate"),
            "holding_right": perception.get("holding_right_estimate"),
            "wrist_left_vis": (perception.get("wrist_left") or {}).get("object_visible"),
            "wrist_right_vis": (perception.get("wrist_right") or {}).get("object_visible"),
            "rim_z_m": perception.get("rim_z_estimate_m"),
        }

    @staticmethod
    def _compact_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for h in history[-3:]:
            out.append({
                "seg": h.get("segment_index"),
                "mode": h.get("mode"),
                "source": h.get("source"),
                "steps": h.get("steps"),
                "skill_id": h.get("skill_id"),
                "reason": str(h.get("reason", ""))[:120],
            })
        return out

    def _build_user_content(
        self,
        *,
        request_id: str,
        task_id: str,
        obs: SimObservation,
        proposal: ActionProposal,
        perception: dict[str, Any],
        progress: dict[str, Any],
        history: list[dict[str, Any]],
        trigger_reason: str,
    ) -> list[dict[str, Any]]:
        fk_summary = {}
        for arm in ("left", "right"):
            traj = proposal.fk_trajectory[arm]
            fk_summary[arm] = {
                "start_xyz": [round(float(v), 4) for v in traj[0, :3]],
                "step15_xyz": [round(float(v), 4) for v in traj[min(14, len(traj) - 1), :3]],
                "end_xyz": [round(float(v), 4) for v in traj[-1, :3]],
            }
        trigger_guidance = ""
        if trigger_reason == "heartbeat":
            trigger_guidance = (
                "Routine periodic heartbeat audit: approve mode='student' with steps=15 if pi0.5 is making safe, "
                "aligned visual progress toward the task goal. Take over with mode='eef' or mode='edit' if you see "
                "a physical failure (missed/dropped grasp, jammed contact, rim collision, collapsed structure), "
                "a semantic/intent failure (wrong destination/basket/mat, wrong object category, wrong swap sequence), "
                "or prematurely parked/stalled arms while objects remain unfinished."
            )
        elif trigger_reason in ("no_skill_match", "guard_unsure"):
            trigger_guidance = (
                f"Local guard review ({trigger_reason}): a compiled sensor guard flagged a potential failure. "
                "Inspect all three camera views carefully: approve mode='student' with steps=15 if pi0.5 is actually "
                "aligned and making safe progress. If you confirm a semantic/intent failure (wrong basket/mat/slot, "
                "wrong object, wrong swap order) or physical failure (missed grasp, early release, rim collision, stall), "
                "take over with mode='eef' or mode='edit' to resolve it cleanly."
            )
        elif trigger_reason == "no_progress":
            trigger_guidance = (
                "Low-progress check: the robot showed limited motion over recent segments. "
                "If it is genuinely jammed, mis-positioned, or stalled with unfinished objects, take over with "
                "mode='edit' or mode='eef' to recover; if it is already aligned or completing the task, return mode='student' with steps=15."
            )
        elif trigger_reason == "event_grasp":
            trigger_guidance = (
                "Grasp-commitment phase audit: a gripper just closed to grasp an object. "
                "Verify from all three camera views whether the grasp physically succeeded on the intended object "
                "(not empty touching fingertips, wrong object category, or wrong swap order). "
                "Approve mode='student' with steps=15 if valid and aligned; otherwise take over with mode='eef' or mode='edit'."
            )
        elif trigger_reason == "event_release":
            trigger_guidance = (
                "Pre-release checkpoint: the student proposal plans to open a grasping gripper in this segment. "
                "Approve mode='student' with steps=15 if the robot is placing into the correct destination, "
                "reopening for a clean regrasp, or completing a valid step. ONLY take over with mode='eef' or mode='edit' "
                "if the robot is clearly about to drop a held object into the WRONG destination/slot/mat or violate the task "
                "sequence; keep interventions brief and return mode='student' with steps=15 as soon as the arm is redirected."
            )
        elif trigger_reason == "recovery_followup":
            trigger_guidance = (
                "Closed-loop recovery follow-up: continue guiding with mode='eef' or mode='edit' until your active "
                "redirection, placement, or recovery maneuver is completed and the task is back on a valid track. "
                "Return mode='student' with steps=15 as soon as the intervention is finished so pi0.5 can resume."
            )
        context_obj = {
            "request_id": request_id,
            "task_id": task_id,
            "instruction": obs.instruction,
            "task_context": TASK_CONTEXT_NOTES.get(task_id, {}),
            "step_id": obs.step_id,
            "remaining_steps": obs.remaining_steps,
            "trigger_reason": trigger_reason,
            "trigger_guidance": trigger_guidance,
            "current_eef": obs.eef_dict(),
            "fk_preview_summary": fk_summary,
            "proposal_gripper_0_14": {
                "left": [round(float(v), 3) for v in proposal.actions[:15:3, 6]],
                "right": [round(float(v), 3) for v in proposal.actions[:15:3, 13]],
            },
            "progress": progress,
            "perception_summary": self._compact_perception(perception),
            "unreviewed_local_segments_since_last_call": self._pending_local_summaries[-6:],
            "recent_history": self._compact_history(history),
        }
        parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Review this segment boundary and return strict JSON with keys: "
                    "request_id, mode, steps, reason, edit{left,right}, target{left,right}, assessment.\n"
                    + json.dumps(context_obj, ensure_ascii=False)
                ),
            }
        ]
        for cam in CAMERAS:
            if cam in obs.images:
                b64 = _encode_rgb_b64(obs.images[cam])
                parts.append({"type": "text", "text": f"Camera {cam}:"})
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        return parts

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
        if not self.base_url or not self.api_key:
            raise TeacherChannelError(
                "Teacher API base_url/api_key missing. Set OPENAI_BASE_URL and OPENAI_API_KEY (or configure .env)."
            )
        user_parts = self._build_user_content(
            request_id=request_id,
            task_id=task_id,
            obs=obs,
            proposal=proposal,
            perception=perception,
            progress=progress,
            history=history,
            trigger_reason=trigger_reason,
        )
        if self.stateless:
            messages = [
                {"role": "system", "content": UNIVERSAL_GATE_SYSTEM_PROMPT},
                {"role": "user", "content": user_parts},
            ]
        else:
            self._maybe_roll_chunk()
            self._messages.append({"role": "user", "content": user_parts})
            messages = self._evict_old_images(self._messages)

        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort

        # Ordered endpoint attempt list: always try primary first unless in cooldown,
        # then fall back through configured backups, and switch back to primary once recovered.
        now = time.monotonic()
        n_eps = len(self._endpoints)
        if n_eps == 0:
            raise TeacherChannelError("No relay endpoints configured.")
        if self._active_endpoint_idx != 0 and now >= self._primary_cooldown_until:
            order = [0] + [i for i in range(1, n_eps)]
        else:
            order = [self._active_endpoint_idx] + [i for i in range(n_eps) if i != self._active_endpoint_idx]

        last_err: Optional[Exception] = None
        raw_resp: Optional[dict[str, Any]] = None
        parsed: Optional[dict[str, Any]] = None
        content: str = ""
        used_ep_name: str = ""
        t0 = time.monotonic()
        per_ep_retries = 2 if n_eps > 1 else self.max_retries
        for ep_idx in order:
            ep = self._endpoints[ep_idx]
            endpoint = f"{ep['base_url']}/chat/completions" if not ep["base_url"].endswith("/chat/completions") else ep["base_url"]
            headers = {"Authorization": f"Bearer {ep['api_key']}", "Content-Type": "application/json"}
            for attempt in range(per_ep_retries):
                try:
                    resp = requests.post(endpoint, headers=headers, json=body, timeout=self.timeout_s)
                    resp.raise_for_status()
                    cand_resp = resp.json()
                    cand_content = ((cand_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                    if not cand_content.strip():
                        raise ValueError("Relay returned empty message content")
                    cand_parsed = _extract_json_object(cand_content)
                    raw_resp = cand_resp
                    content = cand_content
                    parsed = cand_parsed
                    used_ep_name = ep["name"]
                    if ep_idx == 0 and self._active_endpoint_idx != 0:
                        print(f"[relay] Primary endpoint {ep['name']} recovered; switched back.", flush=True)
                    elif ep_idx != self._active_endpoint_idx:
                        print(f"[relay] Switched active endpoint -> {ep['name']} (fallback).", flush=True)
                    self._active_endpoint_idx = ep_idx
                    if ep_idx == 0:
                        self._primary_cooldown_until = 0.0
                    break
                except Exception as exc:
                    last_err = exc
                    # Fast failover on HTTP 429 rate-limit when backup endpoints exist
                    if n_eps > 1 and "429" in str(exc):
                        break
                    if attempt + 1 < per_ep_retries:
                        time.sleep(min(8.0, self.backoff_base_s * (2 ** attempt)))
            if raw_resp is not None:
                break
            if ep_idx == 0 and n_eps > 1:
                self._primary_cooldown_until = time.monotonic() + self.primary_retry_cooldown_s
                print(
                    f"[relay] Primary {ep['name']} failed ({str(last_err)[:100]}); "
                    f"failing over (cooldown {int(self.primary_retry_cooldown_s)}s).",
                    flush=True,
                )
        latency_s = time.monotonic() - t0
        if raw_resp is None or parsed is None:
            raise TeacherChannelError(f"Relay call failed across {n_eps} endpoint(s): {last_err}")

        raw_path: Optional[str] = None
        if self.capture_raw_wire:
            wdir = Path(episode_dir) / "teacher_wire"
            wdir.mkdir(parents=True, exist_ok=True)
            wp = wdir / f"seg_{segment_index:04d}_{request_id}.json"
            wire_obj = dict(raw_resp)
            wire_obj["_relay_host"] = used_ep_name
            wp.write_text(json.dumps(wire_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            raw_path = str(wp)

        parsed["request_id"] = request_id
        # Normalize minor LLM schema variations safely (never silently hide channel failures)
        mode = str(parsed.get("mode", "student")).strip().lower()
        # Frozen benchmark evaluation requires native termination (never allow premature LLM stop)
        if mode not in ("student", "edit", "eef"):
            mode = "student"
        parsed["mode"] = mode
        ass = parsed.get("assessment") if isinstance(parsed.get("assessment"), dict) else {}
        ex = str(ass.get("execution_status", "progressing")).strip().lower()
        if ex == "ok":
            ex = "progressing"
        if ex not in ("not_started", "progressing", "failed", "uncertain", "recovered"):
            ex = "uncertain"
        it = str(ass.get("intent_status", "aligned")).strip().lower()
        if it not in ("aligned", "misaligned", "uncertain"):
            it = "uncertain"
        ass["execution_status"] = ex
        ass["intent_status"] = it
        parsed["assessment"] = ass
        # Enforce universal gate discipline: edit/eef only on failed outcome or misaligned intent
        if mode in ("edit", "eef") and ex != "failed" and it != "misaligned":
            parsed["mode"] = "student"
            mode = "student"
        raw_steps = int(parsed.get("steps", 10 if mode == "student" else 3))
        if mode == "student":
            parsed["steps"] = max(1, min(15, raw_steps))
        elif mode in ("edit", "eef"):
            parsed["steps"] = max(1, min(5, raw_steps))
        else:
            parsed["steps"] = 0

        raw_edit = parsed.get("edit") if isinstance(parsed.get("edit"), dict) else {}
        norm_edit: dict[str, Any] = {}
        for arm in ("left", "right"):
            base_e = default_arm_edit()
            if isinstance(raw_edit.get(arm), dict):
                base_e.update({k: v for k, v in raw_edit[arm].items() if v is not None})
            # Normalize gripper directive (LLMs occasionally return numeric openings like 0.8 or synonyms like "close")
            g_raw = base_e.get("gripper", "keep")
            if isinstance(g_raw, (int, float)):
                base_e["gripper"] = "open" if float(g_raw) >= 0.7 else ("closed" if float(g_raw) <= 0.3 else "keep")
            else:
                gs = str(g_raw).strip().lower()
                if gs in ("open", "opened", "release"):
                    base_e["gripper"] = "open"
                elif gs in ("closed", "close", "grasp"):
                    base_e["gripper"] = "closed"
                elif gs in ("keep", "hold", "unchanged", "maintain"):
                    base_e["gripper"] = "keep"
                else:
                    try:
                        gv = float(gs)
                        base_e["gripper"] = "open" if gv >= 0.7 else ("closed" if gv <= 0.3 else "keep")
                    except ValueError:
                        base_e["gripper"] = "keep"
            for vec_k in ("delta_position", "delta_rotation_vector"):
                v = base_e.get(vec_k)
                try:
                    if not isinstance(v, (list, tuple)) or len(v) != 3:
                        raise ValueError
                    vals = [float(x) for x in v]
                    if not all(np.isfinite(vals)):
                        raise ValueError
                    base_e[vec_k] = vals
                except (TypeError, ValueError):
                    base_e[vec_k] = [0.0, 0.0, 0.0]
            norm_edit[arm] = base_e
        parsed["edit"] = norm_edit

        raw_target = parsed.get("target") if isinstance(parsed.get("target"), dict) else {}
        norm_target: dict[str, Any] = {}
        for idx, arm in enumerate(("left", "right")):
            base_t = default_arm_target(obs, idx)
            arm_raw = raw_target.get(arm)
            if isinstance(arm_raw, dict):
                pos_raw = arm_raw.get("position")
                try:
                    if isinstance(pos_raw, (list, tuple)) and len(pos_raw) == 3:
                        pos_vals = [float(x) for x in pos_raw]
                        if all(np.isfinite(pos_vals)):
                            base_t["position"] = pos_vals
                except (TypeError, ValueError):
                    pass
                quat_raw = arm_raw.get("quaternion_wxyz")
                try:
                    if isinstance(quat_raw, (list, tuple)) and len(quat_raw) == 4:
                        quat_vals = [float(x) for x in quat_raw]
                        if all(np.isfinite(quat_vals)):
                            base_t["quaternion_wxyz"] = quat_vals
                except (TypeError, ValueError):
                    pass
                # Normalize all common LLM gripper keys in mode="eef": gripper_closed, gripper_opening, gripper
                if "gripper_closed" in arm_raw and arm_raw["gripper_closed"] is not None:
                    gc = arm_raw["gripper_closed"]
                    if isinstance(gc, str):
                        base_t["gripper_closed"] = gc.strip().lower() in ("true", "1", "yes", "closed", "close")
                    else:
                        base_t["gripper_closed"] = bool(gc)
                elif "gripper_opening" in arm_raw and arm_raw["gripper_opening"] is not None:
                    try:
                        base_t["gripper_closed"] = float(arm_raw["gripper_opening"]) < 0.5
                    except (TypeError, ValueError):
                        pass
                elif "gripper" in arm_raw and arm_raw["gripper"] is not None:
                    g_val = arm_raw["gripper"]
                    if isinstance(g_val, (int, float)):
                        base_t["gripper_closed"] = float(g_val) < 0.5
                    else:
                        gs = str(g_val).strip().lower()
                        if gs in ("closed", "close", "grasp", "true"):
                            base_t["gripper_closed"] = True
                        elif gs in ("open", "opened", "release", "false"):
                            base_t["gripper_closed"] = False
            norm_target[arm] = base_t
        parsed["target"] = norm_target

        validate_teacher_payload(parsed, request_id)

        if not self.stateless:
            self._messages.append({"role": "assistant", "content": content})
            self._turns_in_chunk += 1
            self._turn_recaps.append(
                f"seg={segment_index} mode={parsed['mode']} steps={parsed['steps']} "
                f"exec={parsed['assessment']['execution_status']} intent={parsed['assessment']['intent_status']} "
                f"reason={str(parsed.get('reason', ''))[:100]}"
            )
            self._pending_local_summaries.clear()

        usage = raw_resp.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        tokens = {
            "input": int(usage.get("prompt_tokens", 0)),
            "cached_input": int(prompt_details.get("cached_tokens", 0)),
            "output": int(usage.get("completion_tokens", 0)),
            "reasoning": int(comp_details.get("reasoning_tokens", 0)),
        }
        return TeacherResponse(
            request_id=request_id,
            mode=parsed["mode"],
            steps=int(parsed["steps"]),
            reason=str(parsed.get("reason", "")),
            edit=parsed["edit"],
            target=parsed["target"],
            assessment=parsed["assessment"],
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            stateless=self.stateless,
            tokens=tokens,
            latency_s=round(latency_s, 3),
            cost_usd=compute_cost_usd(tokens, self.pricing),
            raw_response_path=raw_path,
            response_model=str(raw_resp.get("model", "")),
        )
