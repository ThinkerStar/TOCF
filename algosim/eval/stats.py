"""Statistical tests and LaTeX table exporter matching 05_experiments.tex (Section 6.6).

Implements:
  - Wilson 95% CI for binary Native Success
  - Bootstrap 95% CI for RoboDojo partial Score
  - Paired McNemar's test (exact binomial) for binary success between two groups on identical seeds
  - Paired Wilcoxon signed-rank test + Median/IQR for calls, tokens, and LLM wait time
  - Cohen's kappa for B vs B' label agreement
  - Direct LaTeX table exporter for Paper Tables II & III
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest, wilcoxon


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (mean, low, high) in [0, 1]."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / float(total)
    denom = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * total)) / total)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def bootstrap_ci(
    values: Sequence[float], *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return round(mean, 4), round(mean, 4), round(mean, 4)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return round(mean, 4), round(lo, 4), round(hi, 4)


def paired_mcnemar(a_success: Sequence[bool], b_success: Sequence[bool]) -> dict[str, Any]:
    """Exact paired McNemar test on aligned seeds (n10 = A wins & B loses, n01 = B wins & A loses)."""
    n10 = sum(1 for a, b in zip(a_success, b_success) if a and not b)
    n01 = sum(1 for a, b in zip(a_success, b_success) if b and not a)
    n_disc = n10 + n01
    p_val = 1.0 if n_disc == 0 else float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"n_pairs": len(a_success), "a_only": n10, "b_only": n01, "p_value": round(p_val, 6)}


def paired_wilcoxon(a_vals: Sequence[float], b_vals: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    if len(diff) == 0 or np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        try:
            p_val = float(wilcoxon(diff, zero_method="wilcox").pvalue)
        except ValueError:
            p_val = 1.0
    return {
        "n_pairs": int(len(diff)),
        "a_median": round(float(np.median(a)), 3) if len(a) else 0.0,
        "a_iqr": round(float(np.subtract(*np.percentile(a, [75, 25]))), 3) if len(a) else 0.0,
        "b_median": round(float(np.median(b)), 3) if len(b) else 0.0,
        "b_iqr": round(float(np.subtract(*np.percentile(b, [75, 25]))), 3) if len(b) else 0.0,
        "p_value": round(p_val, 6),
    }


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    if not labels_a or len(labels_a) != len(labels_b):
        return 0.0
    n = len(labels_a)
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / float(n)
    cats = set(labels_a) | set(labels_b)
    pe = sum((labels_a.count(c) / float(n)) * (labels_b.count(c) / float(n)) for c in cats)
    if abs(1.0 - pe) < 1e-9:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def summarize_campaign(manifest: dict[str, Any]) -> dict[str, Any]:
    """Aggregate per-group Table III statistics & paired significance tests from run_manifest.json."""
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in manifest.get("episodes", []):
        by_group[ep["group"]].append(ep)

    group_stats: dict[str, dict[str, Any]] = {}
    for grp, eps in by_group.items():
        valid = [e for e in eps if e.get("valid_for_success_rate")]
        abstentions = len(eps) - len(valid)
        succ_count = sum(1 for e in valid if e.get("native_success") is True)
        sr_m, sr_lo, sr_hi = wilson_ci(succ_count, len(valid))
        scores = [float(e.get("native_score") or 0.0) * 100.0 for e in valid]
        sc_m, sc_lo, sc_hi = bootstrap_ci(scores)
        calls = [int(e.get("teacher_calls", 0)) for e in eps]
        skills = [int(e.get("skill_uses", 0)) for e in eps]
        overrides = [float(e.get("override_step_ratio", 0.0)) * 100.0 for e in eps]
        tok_in = [int((e.get("tokens") or {}).get("input", 0)) / 1e6 for e in eps]
        tok_ca = [int((e.get("tokens") or {}).get("cached_input", 0)) / 1e6 for e in eps]
        tok_out = [int((e.get("tokens") or {}).get("output", 0)) / 1e6 for e in eps]
        wait_s = [float(e.get("llm_wait_s", 0.0)) for e in eps]
        cost = [float(e.get("cost_usd", 0.0)) for e in eps]

        group_stats[grp] = {
            "group": grp,
            "n_episodes": len(eps),
            "n_valid": len(valid),
            "abstentions": abstentions,
            "native_success_pct": round(sr_m * 100.0, 1),
            "native_success_ci_pct": [round(sr_lo * 100.0, 1), round(sr_hi * 100.0, 1)],
            "score_mean": round(sc_m, 1),
            "score_ci": [round(sc_lo, 1), round(sc_hi, 1)],
            "teacher_calls_mean": round(float(np.mean(calls)), 2) if calls else 0.0,
            "teacher_calls_median": round(float(np.median(calls)), 2) if calls else 0.0,
            "skill_uses_mean": round(float(np.mean(skills)), 2) if skills else 0.0,
            "override_steps_pct": round(float(np.mean(overrides)), 1) if overrides else 0.0,
            "tokens_m_mean": {
                "input": round(float(np.mean(tok_in)), 3) if tok_in else 0.0,
                "cached": round(float(np.mean(tok_ca)), 3) if tok_ca else 0.0,
                "output": round(float(np.mean(tok_out)), 3) if tok_out else 0.0,
            },
            "llm_wait_s_mean": round(float(np.mean(wait_s)), 1) if wait_s else 0.0,
            "cost_usd_mean": round(float(np.mean(cost)), 3) if cost else 0.0,
        }

    # Paired tests vs Group F (H2: F vs B calls; H3: F vs E, F vs D, F vs G, F vs G+)
    paired_tests: dict[str, Any] = {}
    if "F" in by_group:
        f_map = {(e["task_id"], e["seed"]): e for e in by_group["F"] if e.get("valid_for_success_rate")}
        for other in ("A", "B", "Bprime", "C", "D", "E", "G", "Gplus"):
            if other not in by_group:
                continue
            o_map = {(e["task_id"], e["seed"]): e for e in by_group[other] if e.get("valid_for_success_rate")}
            keys = sorted(set(f_map) & set(o_map))
            if not keys:
                continue
            paired_tests[f"F_vs_{other}"] = {
                "mcnemar_success": paired_mcnemar(
                    [bool(f_map[k]["native_success"]) for k in keys],
                    [bool(o_map[k]["native_success"]) for k in keys],
                ),
                "wilcoxon_calls": paired_wilcoxon(
                    [float(f_map[k]["teacher_calls"]) for k in keys],
                    [float(o_map[k]["teacher_calls"]) for k in keys],
                ),
                "wilcoxon_wait_s": paired_wilcoxon(
                    [float(f_map[k]["llm_wait_s"]) for k in keys],
                    [float(o_map[k]["llm_wait_s"]) for k in keys],
                ),
            }

    return {
        "groups": group_stats,
        "paired_tests": paired_tests,
        "guard_fidelity": manifest.get("guard_fidelity") or {},
    }


def render_latex_main_table(summary: dict[str, Any]) -> str:
    """Export LaTeX rows directly drop-in compatible with 05_experiments.tex Table III."""
    order = [
        ("A", r"Pure $\pi_{0.5}$ (student only)"),
        ("B", r"GPT-as-Policy (stateful, per-chunk)"),
        ("Bprime", r"Stateless Teacher (per-chunk)"),
        ("C", r"Compiled Guards + Skills (no LLM)"),
        ("G", r"VLA-Corrector (LVM only)"),
        ("E", r"Equal-Budget Periodic Review"),
        ("D", r"Uncertainty-Triggered Review ($N{=}5$)"),
        ("Gplus", r"VLA-Corrector + Teacher (eq.\ budget)"),
        ("F", r"\textbf{TOCF (Ours)}"),
    ]
    lines = [
        "% Auto-generated by algosim/eval/stats.py (compatible with 05_experiments.tex Table III)",
        r"\begin{tabular}{@{}llcccccccc@{}}",
        r"\toprule",
        r"\textbf{Grp} & \textbf{Method} & \textbf{Success (\%, Wilson)} & \textbf{Score (Boot.)} & \textbf{Calls/Ep} & \textbf{Skills/Ep} & \textbf{Override (\%)} & \textbf{Tok (M, In/Ca/Out)} & \textbf{Wait (s)} & \textbf{Cost (\$)} \\",
        r"\midrule",
    ]
    gmap = summary.get("groups") or {}
    for code, label in order:
        if code not in gmap:
            continue
        g = gmap[code]
        sr = f"{g['native_success_pct']:.1f} [{g['native_success_ci_pct'][0]:.1f}, {g['native_success_ci_pct'][1]:.1f}]"
        sc = f"{g['score_mean']:.1f} [{g['score_ci'][0]:.1f}, {g['score_ci'][1]:.1f}]"
        t = g["tokens_m_mean"]
        tok = f"{t['input']:.2f}/{t['cached']:.2f}/{t['output']:.2f}"
        row_prefix = r"\rowcolor{ourrow} " if code == "F" else ""
        disp_code = code.replace("prime", "$'$").replace("plus", "$+$")
        lines.append(
            f"{row_prefix}{disp_code} & {label} & {sr} & {sc} & {g['teacher_calls_mean']:.2f} & "
            f"{g['skill_uses_mean']:.2f} & {g['override_steps_pct']:.1f}\\% & {tok} & "
            f"{g['llm_wait_s_mean']:.1f} & \\${g['cost_usd_mean']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def render_latex_guard_fidelity_table(guard_fidelity: dict[str, Any]) -> str:
    """Export LaTeX Table II (Guard Fidelity vs Shadow Teacher, RQ1)."""
    if not guard_fidelity:
        return ""
    ver = str(guard_fidelity.get("library_version", "lib.v1"))
    delay = float(guard_fidelity.get("interception_delay_mean_segs", 0.0))
    lat = float(guard_fidelity.get("latency_mean_ms", 0.0))

    def _row(label: str, metrics: dict[str, Any], highlight: bool = False) -> str:
        rec = float(metrics.get("recall", 0.0)) * 100.0
        prec = float(metrics.get("precision", 0.0)) * 100.0
        far = float(metrics.get("far", 0.0)) * 100.0
        prefix = r"\rowcolor{ourrow} " if highlight else ""
        return f"{prefix}{label} & {rec:.1f}\\% & {prec:.1f}\\% & {far:.1f}\\% & {delay:.2f} & {lat:.2f} \\\\"

    lines = [
        "% Auto-generated by algosim/eval/stats.py (compatible with 05_experiments.tex Table II)",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{Guard Family / Version} & \textbf{Recall}$\uparrow$ & \textbf{Prec.}$\uparrow$ & \textbf{FAR}$\downarrow$ & \textbf{Delay (segs)}$\downarrow$ & \textbf{Lat. (ms)}$\downarrow$ \\",
        r"\midrule",
        _row(f"Outcome Guards ({ver})", guard_fidelity.get("outcome") or {}),
        _row(f"Intent Guards ({ver})", guard_fidelity.get("intent") or {}),
        _row(f"Combined ({ver}, esc.-incl.)", guard_fidelity.get("combined") or {}, highlight=True),
    ]
    if guard_fidelity.get("hard_alarm"):
        lines.append(_row(f"Combined ({ver}, hard-only)", guard_fidelity["hard_alarm"]))
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def render_latex_ablation_table(ablation_data: dict[str, Any]) -> str:
    """Export LaTeX Table IV (7-Component Ablations, RQ5)."""
    variants = ablation_data.get("variants") or []
    if not variants:
        return ""
    lines = [
        "% Auto-generated by algosim/eval/stats.py (compatible with 05_experiments.tex Table IV)",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{Success (\%)}$\uparrow$ & \textbf{Score}$\uparrow$ & \textbf{Calls/Ep}$\downarrow$ & \textbf{Tokens (M/Ep)}$\downarrow$ \\",
        r"\midrule",
    ]
    for row in variants:
        prefix = r"\rowcolor{ourrow} " if row.get("id") == "F_full" else ""
        lines.append(
            f"{prefix}{row['label']} & {row['native_success_pct']:.1f}\\% & "
            f"{row['score_mean']:.1f} & {row['teacher_calls_mean']:.2f} & {row['tokens_m_mean']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"
