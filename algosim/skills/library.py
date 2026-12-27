"""Versioned SkillLibrary storing compiled outcome guards, intent guards, and correction skills.

Supports on-disk versioned snapshots (skill_library/versions/lib.v0 .. lib.v5)
with provenance metadata, rollback, and dynamic resolution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

from ..guards.base import IntentGuard, OutcomeGuard
from ..guards.builtin_v0 import GUARD_REGISTRY
from ..types import CorrectionContext
from .base import CorrectionSkill
from .builtin_v0 import SKILL_REGISTRY


DEFAULT_LIBRARY_ROOT = Path(__file__).resolve().parents[2] / "skill_library" / "versions"


class SkillLibrary:
    def __init__(
        self,
        version: str = "lib.v0",
        *,
        outcome_guards: Sequence[OutcomeGuard] = (),
        intent_guards: Sequence[IntentGuard] = (),
        skills: Sequence[CorrectionSkill] = (),
        candidate_modules: Sequence[str] = (),
        resolved_sources: Optional[dict[str, str]] = None,
        scope_overrides: Optional[dict[str, Sequence[str]]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.version = version
        self.outcome_guards = tuple(outcome_guards)
        self.intent_guards = tuple(intent_guards)
        self.skills = tuple(skills)
        self.candidate_modules = tuple(dict.fromkeys(str(m) for m in candidate_modules if str(m).strip()))
        self.resolved_sources = dict(resolved_sources or {})
        self.scope_overrides: dict[str, tuple[str, ...]] = {
            str(k): tuple(str(t) for t in v) for k, v in (scope_overrides or {}).items() if v
        }
        self.metadata = dict(metadata or {})
        self._uses: dict[str, int] = {}
        for g in (*self.outcome_guards, *self.intent_guards):
            if g.guard_id in self.scope_overrides:
                g.applies_to = self.scope_overrides[g.guard_id]
        for s in self.skills:
            if s.skill_id in self.scope_overrides:
                s.applies_to = self.scope_overrides[s.skill_id]

    @classmethod
    def default_v0(cls) -> "SkillLibrary":
        """Hand-written cold-start baseline lib.v0 (freeze guard + retreat skill)."""
        return cls(
            version="lib.v0",
            outcome_guards=(),
            intent_guards=(GUARD_REGISTRY["g_proposal_freeze"](),),
            skills=(SKILL_REGISTRY["sk_retreat_reobserve"](),),
            candidate_modules=(),
            resolved_sources={
                "g_proposal_freeze": "algosim.guards.builtin_v0:ProposalFreezeGuard",
                "sk_retreat_reobserve": "algosim.skills.builtin_v0:RetreatAndReobserveSkill",
            },
            metadata={"description": "Hand-written baseline lib.v0 (freeze guard + retreat skill)"},
        )

    @classmethod
    def from_ids(
        cls,
        version: str,
        *,
        outcome_guard_ids: Sequence[str] = (),
        intent_guard_ids: Sequence[str] = (),
        skill_ids: Sequence[str] = (),
        candidate_modules: Sequence[str] = (),
        scope_overrides: Optional[dict[str, Sequence[str]]] = None,
        repo_root: Optional[Path] = None,
        refresh_candidates: bool = False,
        metadata: Optional[dict[str, Any]] = None,
    ) -> "SkillLibrary":
        o_reg: dict[str, type[OutcomeGuard]] = {
            gid: gcls for gid, gcls in GUARD_REGISTRY.items() if issubclass(gcls, OutcomeGuard)
        }
        i_reg: dict[str, type[IntentGuard]] = {
            gid: gcls for gid, gcls in GUARD_REGISTRY.items() if issubclass(gcls, IntentGuard)
        }
        s_reg: dict[str, type[CorrectionSkill]] = dict(SKILL_REGISTRY)
        sources: dict[str, str] = {
            gid: f"{gcls.__module__}:{gcls.__name__}" for gid, gcls in GUARD_REGISTRY.items()
        }
        sources.update({sid: f"{scls.__module__}:{scls.__name__}" for sid, scls in SKILL_REGISTRY.items()})

        cand_list = tuple(dict.fromkeys(str(m) for m in candidate_modules if str(m).strip()))
        load_errors: list[str] = []
        if cand_list:
            from .candidate_loader import merge_candidate_registries

            co, ci, cs, csrc, load_errors = merge_candidate_registries(
                cand_list, repo_root=repo_root, refresh=refresh_candidates
            )
            o_reg.update(co)
            i_reg.update(ci)
            s_reg.update(cs)
            sources.update(csrc)

        o_guards = [o_reg[gid]() for gid in dict.fromkeys(outcome_guard_ids) if gid in o_reg]
        i_guards = [i_reg[gid]() for gid in dict.fromkeys(intent_guard_ids) if gid in i_reg]
        skills = [s_reg[sid]() for sid in dict.fromkeys(skill_ids) if sid in s_reg]

        active_ids = (
            [g.guard_id for g in o_guards]
            + [g.guard_id for g in i_guards]
            + [s.skill_id for s in skills]
        )
        resolved = {aid: sources[aid] for aid in active_ids if aid in sources}
        meta = dict(metadata or {})
        if load_errors:
            meta["candidate_load_errors"] = load_errors
        return cls(
            version=version,
            outcome_guards=o_guards,
            intent_guards=i_guards,
            skills=skills,
            candidate_modules=cand_list,
            resolved_sources=resolved,
            scope_overrides=scope_overrides,
            metadata=meta,
        )

    def to_manifest(self) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "version": self.version,
            "outcome_guards": [g.guard_id for g in self.outcome_guards],
            "intent_guards": [g.guard_id for g in self.intent_guards],
            "skills": [s.skill_id for s in self.skills],
            "candidate_modules": list(self.candidate_modules),
            "resolved_sources": dict(self.resolved_sources),
            "guard_count": len(self.outcome_guards) + len(self.intent_guards),
            "skill_count": len(self.skills),
            "metadata": self.metadata,
        }
        if self.scope_overrides:
            manifest["scope_overrides"] = {k: list(v) for k, v in self.scope_overrides.items()}
        return manifest

    def save(self, root: Path | None = None) -> Path:
        base = Path(root or DEFAULT_LIBRARY_ROOT)
        vdir = base / self.version
        vdir.mkdir(parents=True, exist_ok=True)
        manifest_path = vdir / "library_manifest.json"
        manifest_path.write_text(json.dumps(self.to_manifest(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return manifest_path

    @classmethod
    def load(
        cls,
        version: str,
        root: Path | None = None,
        *,
        repo_root: Optional[Path] = None,
        refresh_candidates: bool = False,
    ) -> "SkillLibrary":
        if version.startswith("candidate:"):
            # Ad-hoc loader for testing a single compiled candidate directly on top of lib.v0
            from .candidate_loader import load_candidate_artifacts

            cluster_name = version.split(":", 1)[1].strip()
            mod_path = (
                cluster_name
                if "." in cluster_name
                else f"skill_library.candidates.{cluster_name}"
            )
            art = load_candidate_artifacts(mod_path, repo_root=repo_root, refresh=refresh_candidates)
            if art.is_empty:
                raise FileNotFoundError(
                    f"No valid guards/skills found in candidate {mod_path!r} (errors={art.errors})"
                )
            base_v0 = cls.default_v0()
            return cls.from_ids(
                version=version,
                outcome_guard_ids=[g.guard_id for g in base_v0.outcome_guards] + list(art.outcome_guards),
                intent_guard_ids=[g.guard_id for g in base_v0.intent_guards] + list(art.intent_guards),
                skill_ids=[s.skill_id for s in base_v0.skills] + list(art.skills),
                candidate_modules=(art.module_path,),
                repo_root=repo_root,
                refresh_candidates=refresh_candidates,
                metadata={"parent_version": "lib.v0", "ad_hoc_candidate": art.module_path},
            )

        base = Path(root or DEFAULT_LIBRARY_ROOT)
        manifest_path = base / version / "library_manifest.json"
        if manifest_path.exists():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            return cls.from_ids(
                version=data.get("version", version),
                outcome_guard_ids=data.get("outcome_guards", ()),
                intent_guard_ids=data.get("intent_guards", ()),
                skill_ids=data.get("skills", ()),
                candidate_modules=data.get("candidate_modules", ()),
                scope_overrides=data.get("scope_overrides"),
                repo_root=repo_root,
                refresh_candidates=refresh_candidates,
                metadata=data.get("metadata", {}),
            )
        if version == "lib.v0":
            return cls.default_v0()
        # Fallback full compiled preset if user explicitly asks for lib.v5 before running compile
        if version == "lib.v5":
            return cls.from_ids(
                version="lib.v5",
                outcome_guard_ids=("g_grasp_miss", "g_structure_collapse"),
                intent_guard_ids=(
                    "g_proposal_freeze",
                    "g_early_release",
                    "g_unsafe_rim_crossing",
                    "g_wrong_destination",
                ),
                skill_ids=(
                    "sk_retreat_reobserve",
                    "sk_regrasp_after_miss",
                    "sk_lift_over_rim",
                    "sk_prevent_early_release",
                    "sk_realign_destination",
                ),
                metadata={"description": "Full compiled library reference snapshot"},
            )
        raise FileNotFoundError(f"Skill library version {version!r} not found under {base}")

    @staticmethod
    def failure_type(ctx: CorrectionContext) -> Optional[str]:
        outcome = (ctx.guard_result.get("outcome") or {}).get("type")
        intent = (ctx.guard_result.get("intent") or {}).get("type")
        return intent or outcome

    def best_match(
        self,
        ctx: CorrectionContext,
        *,
        threshold: float = 0.6,
        max_consecutive_override: Optional[int] = None,
        max_routing_override: Optional[int] = None,
    ) -> tuple[Optional[CorrectionSkill], float]:
        ftype = self.failure_type(ctx)
        if ftype is None:
            return None, 0.0
        best: Optional[CorrectionSkill] = None
        best_score = 0.0
        for sk in self.skills:
            if ftype not in sk.handles or not sk.matches_task(ctx.task_id):
                continue
            if ftype == "wrong_destination" and max_routing_override is not None:
                cap = int(max_routing_override)
            elif max_consecutive_override is not None:
                cap = int(max_consecutive_override)
            else:
                cap = sk.max_consecutive_uses
            if self._uses.get(ftype, 0) >= cap:
                continue
            score = float(sk.match(ctx))
            if score > best_score:
                best, best_score = sk, score
        if best is not None and best_score >= threshold:
            return best, best_score
        return None, best_score

    def is_budget_exhausted(
        self,
        ctx: CorrectionContext,
        *,
        threshold: float = 0.6,
        max_consecutive_override: Optional[int] = None,
        max_routing_override: Optional[int] = None,
    ) -> bool:
        """Return True iff a matching skill exists for ctx but was blocked solely by its consecutive cap."""
        ftype = self.failure_type(ctx)
        if ftype is None:
            return False
        for sk in self.skills:
            if ftype not in sk.handles or not sk.matches_task(ctx.task_id):
                continue
            if ftype == "wrong_destination" and max_routing_override is not None:
                cap = int(max_routing_override)
            elif max_consecutive_override is not None:
                cap = int(max_consecutive_override)
            else:
                cap = sk.max_consecutive_uses
            if self._uses.get(ftype, 0) >= cap and float(sk.match(ctx)) >= threshold:
                return True
        return False

    def record_use(self, failure_type: str) -> None:
        self._uses[failure_type] = self._uses.get(failure_type, 0) + 1

    def reset_episode_counters(self) -> None:
        self._uses.clear()
