"""Live RoboDojo Isaac Sim 5.1 adapter speaking GPT-as-Policy's exact TCP RPC protocol.

Protocol matches third_party/GPT-as-Policy/hybrid_rollout/robodojo/robodojo_server/
(msgpack + zlib framed TCP packets over loopback). Supports either connecting to
an already-running robodojo_server or spawning a clean per-episode server inside
the dedicated RoboDojo conda environment so GPU VRAM is freed after every episode.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import time
import uuid
import zlib
from pathlib import Path
from typing import Any, Optional

import msgpack
import numpy as np

from ..types import ARMS, CAMERAS, NativeOutcome, SimObservation
from .base import SimEmbodiment
from .depth_noise import apply_realsense_noise

PROTOCOL_VERSION = 1
MAX_BYTES = 128 * 1024 * 1024


def _encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "buif":
            raise TypeError(f"Unsupported array dtype: {value.dtype}")
        arr = np.ascontiguousarray(value)
        return msgpack.ExtType(
            42, msgpack.packb((arr.dtype.str, arr.shape, arr.tobytes()), use_bin_type=True)
        )
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported RPC value: {type(value).__name__}")


def _decode(code: int, payload: bytes) -> Any:
    if code != 42:
        raise ValueError(f"Unknown RPC extension code: {code}")
    dtype_str, shape, data = msgpack.unpackb(payload, raw=False)
    dtype = np.dtype(dtype_str)
    if dtype.kind not in "buif" or len(shape) > 8 or any(x < 0 for x in shape):
        raise ValueError("Invalid RPC array metadata")
    expected = int(np.prod(shape, dtype=object)) * dtype.itemsize
    if expected != len(data) or expected > MAX_BYTES:
        raise ValueError("RPC array size mismatch")
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def _read_exact(sock: socket.socket, length: int) -> bytes:
    buf = bytearray()
    while len(buf) < length:
        chunk = sock.recv(min(length - len(buf), 1024 * 1024))
        if not chunk:
            raise EOFError("RoboDojo RPC connection closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def send_packet(sock: socket.socket, value: Any) -> None:
    raw = msgpack.packb(value, default=_encode, use_bin_type=True)
    payload = zlib.compress(raw, level=1)
    if len(payload) > MAX_BYTES:
        raise ValueError("Compressed RPC message exceeds MAX_BYTES")
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def receive_packet(sock: socket.socket) -> Any:
    (length,) = struct.unpack("!I", _read_exact(sock, 4))
    if not 0 < length <= MAX_BYTES:
        raise ValueError(f"Invalid RPC packet length: {length}")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(_read_exact(sock, length), MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid compressed RPC packet")
    return msgpack.unpackb(raw, raw=False, ext_hook=_decode)


class _LoopbackRPCClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 19113, timeout_s: float = 600.0) -> None:
        self.host = host
        self.port = int(port)
        self.sock = socket.create_connection((self.host, self.port), timeout=timeout_s)
        self.sock.settimeout(timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def call(self, op: str, **args: Any) -> Any:
        req_id = uuid.uuid4().hex
        send_packet(self.sock, {"version": PROTOCOL_VERSION, "request_id": req_id, "op": op, "args": args})
        resp = receive_packet(self.sock)
        if resp.get("request_id") != req_id:
            raise RuntimeError("RoboDojo RPC request_id mismatch")
        if not resp.get("ok"):
            raise RuntimeError(f"RoboDojo RPC error on {op}: {resp.get('error')}")
        return resp["result"]

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class RoboDojoRpcEmbodiment(SimEmbodiment):
    """Connects TOCF directly to official RoboDojo via GPT-as-Policy's robodojo_server."""

    def __init__(
        self,
        task_id: str,
        *,
        host: str = "127.0.0.1",
        port: int = 19113,
        output_dir: Optional[Path] = None,
        spawn_server: bool = False,
        robodojo_conda_env: str = "RoboDojo",
        robodojo_root: Optional[Path] = None,
        gpt_as_policy_root: Optional[Path] = None,
        eval_seed: int = 0,
        gpu_id: int = 0,
        inject_depth_noise: bool = True,
        timeout_s: float = 600.0,
    ) -> None:
        self._task_id = task_id
        self.host = host
        self.port = int(port)
        self.output_dir = Path(output_dir).resolve() if output_dir else Path(f"/tmp/robodojo_ep_{uuid.uuid4().hex[:8]}")
        self.spawn_server = spawn_server
        self.robodojo_conda_env = robodojo_conda_env
        repo_root = Path(__file__).resolve().parents[2]
        self.robodojo_root = Path(robodojo_root or repo_root / "third_party/RoboDojo")
        self.gpt_as_policy_root = Path(gpt_as_policy_root or repo_root / "third_party/GPT-as-Policy")
        self.eval_seed = int(eval_seed)
        self.gpu_id = int(gpu_id)
        self.inject_depth_noise = inject_depth_noise
        self.timeout_s = float(timeout_s)

        self._proc: Optional[subprocess.Popen[str]] = None
        self._rpc: Optional[_LoopbackRPCClient] = None
        self._metadata: dict[str, Any] = {}
        self._episode_id: Optional[str] = None
        self._step_id: int = 0
        self._last_obs: Optional[SimObservation] = None
        self._rng = np.random.default_rng(0)

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def max_episode_steps(self) -> int:
        return int(self._metadata.get("max_episode_steps", 1000))

    @property
    def control_dt(self) -> float:
        return float(self._metadata.get("control_dt", 0.04))

    def _ensure_connected(self) -> None:
        if self._rpc is not None:
            return
        if self.spawn_server:
            self._launch_server_process()
        self._rpc = _LoopbackRPCClient(self.host, self.port, timeout_s=self.timeout_s)
        self._metadata = self._rpc.call("metadata")

    def _launch_server_process(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        env["OMNI_KIT_ACCEPT_EULA"] = "YES"
        env["ACCEPT_EULA"] = "Y"
        env["PYTHONUNBUFFERED"] = "1"
        pythonpath_parts = [
            str(self.robodojo_root),
            str(self.robodojo_root / "XPolicyLab"),
            str(self.gpt_as_policy_root),
        ]
        if env.get("PYTHONPATH"):
            pythonpath_parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = ":".join(pythonpath_parts)

        env_py = os.environ.get("ROBODOJO_PYTHON")
        candidates = [
            Path(env_py).expanduser() if env_py else None,
            Path.home() / "miniconda3/envs" / self.robodojo_conda_env / "bin/python",
            Path.home() / "anaconda3/envs" / self.robodojo_conda_env / "bin/python",
        ]
        conda_py = next((p for p in candidates if p is not None and p.exists()), None)
        if conda_py is None:
            raise FileNotFoundError(
                f"RoboDojo conda python not found for env '{self.robodojo_conda_env}'. "
                "Run scripts/setup_robodojo.sh or set ROBODOJO_PYTHON=/path/to/RoboDojo/bin/python."
            )
        cmd = [
            str(conda_py),
            "-m",
            "hybrid_rollout.robodojo.robodojo_server.server",
            "--task",
            self._task_id,
            "--output",
            str(self.output_dir),
            "--port",
            str(self.port),
            "--eval-seed",
            str(self.eval_seed),
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.robodojo_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        tail_lines: list[str] = []
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                rem = self._proc.stdout.read() if self._proc.stdout else ""
                if rem:
                    tail_lines.append(rem)
                joined = "\n".join(tail_lines)[-3000:]
                raise RuntimeError(f"robodojo_server exited prematurely ({self._proc.returncode}):\n{joined}")
            line = self._proc.stdout.readline() if self._proc.stdout else ""
            if line:
                tail_lines.append(line.rstrip())
                if len(tail_lines) > 80:
                    tail_lines = tail_lines[-80:]
            if line.strip().startswith("{"):
                try:
                    ev = json.loads(line)
                    if ev.get("event") == "ready":
                        return
                except json.JSONDecodeError:
                    pass
        raise TimeoutError(
            f"Timed out waiting for robodojo_server on port {self.port}:\n" + "\n".join(tail_lines[-30:])
        )

    def _wrap_raw_obs(self, raw: dict[str, Any]) -> SimObservation:
        images = {k: np.asarray(raw[k], dtype=np.uint8) for k in CAMERAS if k in raw}
        depths: dict[str, np.ndarray] = {}
        missing: dict[str, float] = {}
        for k in CAMERAS:
            dk = f"{k}_depth"
            if dk in raw and raw[dk] is not None:
                d = np.asarray(raw[dk], dtype=np.float32)
                if self.inject_depth_noise:
                    d, mr = apply_realsense_noise(d, camera_key=k, rng=self._rng)
                else:
                    mr = float(np.mean(d <= 0.0))
                depths[k] = d
                missing[k] = mr
        return SimObservation(
            step_id=self._step_id,
            remaining_steps=int(raw.get("remaining_steps", max(0, self.max_episode_steps - self._step_id))),
            instruction=str(raw.get("instruction", self._metadata.get("instruction", self._task_id))),
            states=np.asarray(raw["states"], dtype=np.float32),
            eef_positions=np.asarray(raw["eef_positions"], dtype=np.float32),
            eef_quaternions_wxyz=np.asarray(raw["eef_quaternions_wxyz"], dtype=np.float32),
            images=images,
            depths=depths,
            depth_missing_ratio=missing,
            metadata={"backend": "robodojo_rpc", "episode_id": self._episode_id},
        )

    @staticmethod
    def resolve_seed_layout(seed: int) -> tuple[int, int]:
        """Map integer split seed -> (eval_seed_group in {0,1,2}, layout_id in 0..99).

        - 0..99   -> eval_seed=0, layout_id=seed        (eval & canonical_5)
        - 100..199 -> eval_seed=1, layout_id=seed-100   (exp_train)
        - 200..299 -> eval_seed=2, layout_id=seed-200   (exp_val)
        """
        s = int(seed)
        if 0 <= s < 300:
            return s // 100, s % 100
        return s % 3, s % 50

    def reset(self, seed: int) -> SimObservation:
        self._rng = np.random.default_rng(int(seed) + 17)
        eval_seed, layout_id = self.resolve_seed_layout(int(seed))
        if self.spawn_server and self._rpc is None:
            self.eval_seed = eval_seed
        self._ensure_connected()
        assert self._rpc is not None
        res = self._rpc.call("reset", seed=int(layout_id), source="student", policy_version="algosim.v1")
        self._episode_id = res["episode_id"]
        self._step_id = int(res["step_id"])
        self._metadata = res.get("metadata", self._metadata)
        return self.observe()

    def observe(self) -> SimObservation:
        assert self._rpc is not None and self._episode_id is not None
        raw = self._rpc.call("teacher_observation", episode_id=self._episode_id, step_id=self._step_id)
        self._last_obs = self._wrap_raw_obs(raw)
        return self._last_obs

    def fk_preview(self, actions: np.ndarray) -> dict[str, np.ndarray]:
        assert self._rpc is not None and self._episode_id is not None
        arr = np.asarray(actions, dtype=np.float32)
        orig_len = len(arr)
        if orig_len < 50:
            pad = np.repeat(arr[-1:], 50 - orig_len, axis=0)
            arr_send = np.concatenate([arr, pad], axis=0)
        else:
            arr_send = arr[:50]
        res = self._rpc.call(
            "fk_preview",
            episode_id=self._episode_id,
            step_id=self._step_id,
            actions=arr_send,
        )
        traj = res["trajectory"][:orig_len]
        out: dict[str, np.ndarray] = {}
        for arm in ARMS:
            rows = []
            for p in traj:
                a = p[arm]
                rows.append(list(a["position"]) + list(a["quaternion_wxyz"]))
            out[arm] = np.asarray(rows, dtype=np.float32)
        return out

    @staticmethod
    def _apply_rotvec_wxyz(quat_wxyz: np.ndarray, rotvec: np.ndarray) -> list[float]:
        q = np.asarray(quat_wxyz, dtype=np.float64)
        qn = float(np.linalg.norm(q))
        q = q / qn if qn > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])
        rv = np.asarray(rotvec, dtype=np.float64)
        ang = float(np.linalg.norm(rv))
        if ang > 1e-6:
            axis = rv / ang
            half = 0.5 * ang
            dq = np.array([np.cos(half), *(np.sin(half) * axis)], dtype=np.float64)
            # Hamilton product dq * q (world-frame small rotation)
            w1, x1, y1, z1 = dq
            w2, x2, y2, z2 = q
            q = np.array([
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ], dtype=np.float64)
            q /= max(1e-8, float(np.linalg.norm(q)))
        return [float(v) for v in q]

    def _build_edit_target_for_step(
        self, proposal: np.ndarray, fk_traj: dict[str, np.ndarray], edit: dict[str, Any], step_idx: int
    ) -> dict[str, Any]:
        idx = min(max(0, int(step_idx)), len(proposal) - 1)
        targets: dict[str, Any] = {}
        for arm_idx, arm in enumerate(ARMS):
            base_pose = fk_traj[arm][min(idx, len(fk_traj[arm]) - 1)]
            dp = np.asarray(edit[arm].get("delta_position", [0.0, 0.0, 0.0]), dtype=np.float64)
            dr = np.asarray(edit[arm].get("delta_rotation_vector", [0.0, 0.0, 0.0]), dtype=np.float64)
            pos = (base_pose[:3] + dp).tolist()
            quat = self._apply_rotvec_wxyz(base_pose[3:7], dr)
            grip_mode = edit[arm].get("gripper", "keep")
            if grip_mode == "open":
                g = 1.0
            elif grip_mode == "closed":
                g = 0.0
            else:
                g = float(np.clip(proposal[idx, arm_idx * 7 + 6], 0.0, 1.0))
            targets[arm] = {
                "position": [float(v) for v in pos],
                "quaternion_wxyz": quat,
                "gripper_closed": bool(g < 0.5),
                "gripper_opening": float(g),
            }
        return targets

    def _build_eef_target_payload(self, target: dict[str, Any]) -> dict[str, Any]:
        targets: dict[str, Any] = {}
        for arm in ARMS:
            t = target[arm]
            q = np.asarray(t["quaternion_wxyz"], dtype=np.float64)
            qn = float(np.linalg.norm(q))
            q = q / qn if qn > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])
            closed = bool(t.get("gripper_closed", False))
            targets[arm] = {
                "position": [float(v) for v in t["position"]],
                "quaternion_wxyz": [float(v) for v in q],
                "gripper_closed": closed,
                "gripper_opening": 0.0 if closed else 1.0,
            }
        return targets

    def resolve_edit(
        self, proposal: np.ndarray, fk_traj: dict[str, np.ndarray], edit: dict[str, Any], steps: int
    ) -> np.ndarray:
        assert self._rpc is not None and self._episode_id is not None
        n_steps = max(1, min(5, int(steps)))
        targets = self._build_edit_target_for_step(proposal, fk_traj, edit, n_steps - 1)
        res = self._rpc.call(
            "eef_joint_target",
            episode_id=self._episode_id,
            step_id=self._step_id,
            targets=targets,
        )
        act = np.asarray(res["action"], dtype=np.float32)
        return np.tile(act[None, :], (n_steps, 1))

    def resolve_eef_target(self, target: dict[str, Any], steps: int) -> np.ndarray:
        assert self._rpc is not None and self._episode_id is not None
        n_steps = max(1, min(5, int(steps)))
        targets = self._build_eef_target_payload(target)
        res = self._rpc.call(
            "eef_joint_target",
            episode_id=self._episode_id,
            step_id=self._step_id,
            targets=targets,
        )
        act = np.asarray(res["action"], dtype=np.float32)
        return np.tile(act[None, :], (n_steps, 1))

    def step_correction(
        self,
        *,
        mode: str,
        proposal: np.ndarray,
        fk_traj: dict[str, np.ndarray],
        edit: dict[str, Any] | None,
        target: dict[str, Any] | None,
        steps: int,
        current_state: np.ndarray,
        safety: Any,
        source: str = "teacher",
    ) -> tuple[SimObservation, bool, np.ndarray]:
        """Exact GPT-as-Policy closed-loop damped IK: recompute IK after every control ACK."""
        assert self._rpc is not None and self._episode_id is not None
        n_steps = max(1, min(5, int(steps)))
        self._rpc.call(
            "switch_control_source",
            episode_id=self._episode_id,
            step_id=self._step_id,
            source="gpt_eef",
        )
        cur_state = np.asarray(current_state, dtype=np.float32).copy()
        executed_rows: list[np.ndarray] = []
        done = False
        eef_payload = self._build_eef_target_payload(target or {}) if mode == "eef" else None
        for k in range(n_steps):
            if mode == "edit":
                step_targets = self._build_edit_target_for_step(proposal, fk_traj, edit or {}, k)
            elif mode == "eef":
                assert eef_payload is not None
                step_targets = eef_payload
            else:
                raise ValueError(f"Unsupported correction mode: {mode}")
            ik_res = self._rpc.call(
                "eef_joint_target",
                episode_id=self._episode_id,
                step_id=self._step_id,
                targets=step_targets,
            )
            act = np.asarray(ik_res["action"], dtype=np.float32)
            filtered = safety.filter_joint_chunk(act[None, :], cur_state)
            step_res = self._rpc.call(
                "chunk_step",
                episode_id=self._episode_id,
                step_id=self._step_id,
                actions=filtered,
            )
            self._step_id = int(step_res["step_id"])
            executed_rows.append(filtered[0])
            step_list = step_res.get("steps") or []
            if step_list:
                last_obs = step_list[-1].get("obs") or {}
                if "states" in last_obs:
                    cur_state = np.asarray(last_obs["states"], dtype=np.float32)
                else:
                    cur_state = filtered[0].copy()
                if any(r.get("terminated") or r.get("truncated") for r in step_list):
                    done = True
                    break
            else:
                cur_state = filtered[0].copy()
        obs_next = self.observe()
        exec_arr = np.asarray(executed_rows, dtype=np.float32) if executed_rows else np.zeros((0, 14), dtype=np.float32)
        return obs_next, done, exec_arr

    def step_chunk(self, actions: np.ndarray, *, source: str = "student") -> tuple[SimObservation, bool]:
        assert self._rpc is not None and self._episode_id is not None
        rpc_source = "student" if source == "student" else "gpt_eef"
        self._rpc.call(
            "switch_control_source",
            episode_id=self._episode_id,
            step_id=self._step_id,
            source=rpc_source,
        )
        res = self._rpc.call(
            "chunk_step",
            episode_id=self._episode_id,
            step_id=self._step_id,
            actions=np.asarray(actions, dtype=np.float32),
        )
        self._step_id = int(res["step_id"])
        steps = res.get("steps") or []
        done = bool(steps and (steps[-1].get("terminated") or steps[-1].get("truncated")))
        obs = self.observe()
        return obs, done

    def finalize(self, reason: str = "terminal") -> NativeOutcome:
        assert self._rpc is not None and self._episode_id is not None
        res = self._rpc.call(
            "finish_pilot",
            episode_id=self._episode_id,
            step_id=self._step_id,
            reason=reason,
        )
        outcome_file = self.output_dir / "evaluation_outcome.json"
        if outcome_file.exists():
            data = json.loads(outcome_file.read_text(encoding="utf-8"))
            return NativeOutcome(
                complete=bool(data.get("complete")),
                valid_for_success_rate=bool(data.get("valid_for_success_rate")),
                native_success=data.get("native_success"),
                native_score=data.get("native_score"),
                status=str(data.get("status", "incomplete")),
                steps_executed=int(data.get("native_control_steps", self._step_id)),
                max_episode_steps=int(data.get("native_step_limit", self.max_episode_steps)),
                metadata=data,
            )
        success = bool(res.get("success", False))
        complete = bool(res.get("terminated") or res.get("truncated"))
        return NativeOutcome(
            complete=complete,
            valid_for_success_rate=complete,
            native_success=success if complete else None,
            native_score=1.0 if success else 0.0,
            status="native_completed" if complete else "incomplete",
            steps_executed=int(res.get("step_id", self._step_id)),
            max_episode_steps=self.max_episode_steps,
            metadata=res,
        )

    def close(self) -> None:
        if self._rpc is not None:
            self._rpc.close()
            self._rpc = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=15)
            except Exception:
                self._proc.kill()
            self._proc = None
