"""Dynamic discovery and safe registration of Codex-compiled candidate guards and skills.

Loads concrete OutcomeGuard, IntentGuard, and CorrectionSkill subclasses from
`skill_library/candidates/<cluster_id>/` packages or `.py` modules lazily (avoiding
circular imports with SkillLibrary), validates zero-arg instantiation, and records
exact module:Class provenance for manifest auditability.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from ..guards.base import IntentGuard, OutcomeGuard
from .base import CorrectionSkill

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CANDIDATES_ROOT = REPO_ROOT / "skill_library" / "candidates"


@dataclass
class CandidateArtifacts:
    module_path: str
    outcome_guards: dict[str, type[OutcomeGuard]] = field(default_factory=dict)
    intent_guards: dict[str, type[IntentGuard]] = field(default_factory=dict)
    skills: dict[str, type[CorrectionSkill]] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (self.outcome_guards or self.intent_guards or self.skills)


def _ensure_repo_on_syspath(repo_root: Path) -> None:
    root_str = str(repo_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _normalize_module_spec(spec: str | Path, repo_root: Path) -> tuple[str, Optional[Path]]:
    """Convert a filesystem path or dotted module path under skill_library/candidates into a dotted module name."""
    if isinstance(spec, Path) or "/" in str(spec) or str(spec).endswith(".py"):
        p = Path(spec)
        if not p.is_absolute():
            p = (repo_root / p).resolve()
        else:
            p = p.resolve()
        rel = p.relative_to(repo_root.resolve())
        parts = list(rel.parts)
        if parts and parts[-1].endswith(".py"):
            if parts[-1] == "__init__.py":
                parts = parts[:-1]
            else:
                parts[-1] = parts[-1][:-3]
        return ".".join(parts), p
    dotted = str(spec).strip()
    candidate_dir = repo_root / Path(*dotted.split("."))
    if candidate_dir.is_dir():
        return dotted, candidate_dir
    candidate_py = candidate_dir.with_suffix(".py")
    if candidate_py.is_file():
        return dotted, candidate_py
    return dotted, None


def _is_concrete_subclass(obj: Any, base: type) -> bool:
    return (
        inspect.isclass(obj)
        and issubclass(obj, base)
        and obj is not base
        and not inspect.isabstract(obj)
    )


def _collect_from_module(mod: Any, artifacts: CandidateArtifacts) -> None:
    mod_name = getattr(mod, "__name__", artifacts.module_path)
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        # Skip classes imported from algosim's own builtin modules; keep only classes defined inside candidate package
        obj_mod = getattr(obj, "__module__", "")
        if not (obj_mod == artifacts.module_path or obj_mod.startswith(artifacts.module_path + ".")):
            continue
        if _is_concrete_subclass(obj, OutcomeGuard):
            gid = getattr(obj, "guard_id", None)
            if isinstance(gid, str) and gid.strip():
                try:
                    obj()
                except Exception as exc:
                    artifacts.errors.append(f"{obj_mod}:{obj.__name__} init failed: {exc}")
                    continue
                artifacts.outcome_guards[gid] = obj
                artifacts.sources[gid] = f"{obj_mod}:{obj.__name__}"
        elif _is_concrete_subclass(obj, IntentGuard):
            gid = getattr(obj, "guard_id", None)
            if isinstance(gid, str) and gid.strip():
                try:
                    obj()
                except Exception as exc:
                    artifacts.errors.append(f"{obj_mod}:{obj.__name__} init failed: {exc}")
                    continue
                artifacts.intent_guards[gid] = obj
                artifacts.sources[gid] = f"{obj_mod}:{obj.__name__}"
        elif _is_concrete_subclass(obj, CorrectionSkill):
            sid = getattr(obj, "skill_id", None)
            if isinstance(sid, str) and sid.strip():
                try:
                    obj()
                except Exception as exc:
                    artifacts.errors.append(f"{obj_mod}:{obj.__name__} init failed: {exc}")
                    continue
                artifacts.skills[sid] = obj
                artifacts.sources[sid] = f"{obj_mod}:{obj.__name__}"


def load_candidate_artifacts(
    spec: str | Path,
    *,
    repo_root: Optional[Path] = None,
    refresh: bool = False,
) -> CandidateArtifacts:
    """Import a candidate package/module and collect all valid OutcomeGuard, IntentGuard, and CorrectionSkill classes."""
    root = Path(repo_root or REPO_ROOT).resolve()
    _ensure_repo_on_syspath(root)
    dotted, fs_path = _normalize_module_spec(spec, root)
    artifacts = CandidateArtifacts(module_path=dotted)

    importlib.invalidate_caches()
    modules_to_scan: list[str] = []
    helper_mods: list[str] = []
    if fs_path is not None and fs_path.is_dir():
        for py in sorted(fs_path.glob("_*.py")):
            if py.name != "__init__.py":
                helper_mods.append(f"{dotted}.{py.stem}")
        for py in sorted(fs_path.glob("*.py")):
            if py.name.startswith("_"):
                continue
            modules_to_scan.append(f"{dotted}.{py.stem}")
        if (fs_path / "__init__.py").is_file():
            modules_to_scan.append(dotted)
    else:
        modules_to_scan.append(dotted)

    # Reload private helper modules (e.g. _evidence.py) first so dependent submodules see updated symbols
    if refresh:
        for hmod in helper_mods:
            if hmod in sys.modules:
                try:
                    importlib.reload(sys.modules[hmod])
                except Exception:
                    pass

    seen_mods: set[str] = set()
    for mod_name in modules_to_scan:
        if mod_name in seen_mods:
            continue
        seen_mods.add(mod_name)
        try:
            if refresh and mod_name in sys.modules:
                mod = importlib.reload(sys.modules[mod_name])
            else:
                mod = importlib.import_module(mod_name)
        except Exception as exc:
            artifacts.errors.append(f"import {mod_name} failed: {exc}")
            continue
        _collect_from_module(mod, artifacts)

    return artifacts


def merge_candidate_registries(
    candidate_modules: Sequence[str | Path],
    *,
    repo_root: Optional[Path] = None,
    refresh: bool = False,
) -> tuple[
    dict[str, type[OutcomeGuard]],
    dict[str, type[IntentGuard]],
    dict[str, type[CorrectionSkill]],
    dict[str, str],
    list[str],
]:
    """Load an ordered list of approved candidate modules into merged registries (later modules override earlier)."""
    o_reg: dict[str, type[OutcomeGuard]] = {}
    i_reg: dict[str, type[IntentGuard]] = {}
    s_reg: dict[str, type[CorrectionSkill]] = {}
    sources: dict[str, str] = {}
    errors: list[str] = []

    for spec in candidate_modules:
        art = load_candidate_artifacts(spec, repo_root=repo_root, refresh=refresh)
        o_reg.update(art.outcome_guards)
        i_reg.update(art.intent_guards)
        s_reg.update(art.skills)
        sources.update(art.sources)
        errors.extend(art.errors)

    return o_reg, i_reg, s_reg, sources, errors


def list_available_candidate_modules(
    candidates_root: Optional[Path] = None,
    *,
    repo_root: Optional[Path] = None,
) -> list[str]:
    """Return dotted module paths for all candidate packages/modules currently under skill_library/candidates/."""
    root = Path(repo_root or REPO_ROOT).resolve()
    croot = Path(candidates_root or (root / "skill_library" / "candidates")).resolve()
    if not croot.exists():
        return []
    found: list[str] = []
    for entry in sorted(croot.iterdir()):
        if entry.name.startswith("_") or entry.name.startswith("."):
            continue
        if entry.is_dir() and any(entry.glob("*.py")):
            dotted, _ = _normalize_module_spec(entry, root)
            found.append(dotted)
        elif entry.is_file() and entry.suffix == ".py":
            dotted, _ = _normalize_module_spec(entry, root)
            found.append(dotted)
    return found
