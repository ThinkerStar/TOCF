"""Self-contained HTML Batch/Episode Viewer (inspired by inspect-robots) & Paper Figures (Figs 3-5) + Tables II-IV."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .ablations import compute_b_vs_bprime_kappa
from .stats import (
    render_latex_ablation_table,
    render_latex_guard_fidelity_table,
    render_latex_main_table,
    summarize_campaign,
)


def _img_to_data_uri(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_confusion_and_delay_plot(guard_fidelity: dict[str, Any], out_path: Path) -> Optional[Path]:
    """Paper Fig. 3: Normalized Outcome & Intent Confusion Matrices + Interception Delay Histogram (RQ1)."""
    if not guard_fidelity:
        return None
    conf_o = guard_fidelity.get("confusion_outcome") or {}
    conf_i = guard_fidelity.get("confusion_intent") or {}
    delays = guard_fidelity.get("interception_delays_segs") or []

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), dpi=160)

    def _draw_cm(ax: Any, conf: dict[str, dict[str, int]], row_order: list[str], col_order: list[str], title: str) -> None:
        mat = np.zeros((len(row_order), len(col_order)), dtype=np.float64)
        raw = np.zeros_like(mat, dtype=int)
        for ri, rlab in enumerate(row_order):
            row_d = conf.get(rlab) or {}
            total = sum(row_d.values())
            for ci, clab in enumerate(col_order):
                cnt = int(row_d.get(clab, 0))
                raw[ri, ci] = cnt
                mat[ri, ci] = (cnt / float(total)) if total > 0 else 0.0
        ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(col_order)))
        ax.set_xticklabels(col_order, fontsize=8, rotation=20)
        ax.set_yticks(range(len(row_order)))
        ax.set_yticklabels(row_order, fontsize=8)
        ax.set_xlabel("Guard Prediction", fontsize=8)
        ax.set_ylabel("Teacher Reference", fontsize=8)
        ax.set_title(title, fontsize=9)
        for ri in range(len(row_order)):
            for ci in range(len(col_order)):
                val = mat[ri, ci]
                txt = f"{val * 100:.0f}%\n({raw[ri, ci]})" if raw[ri, ci] > 0 else "0"
                ax.text(ci, ri, txt, ha="center", va="center", fontsize=7, color="white" if val > 0.55 else "#111111")

    _draw_cm(
        axes[0],
        conf_o,
        ["not_started", "progressing", "recovered", "failed", "uncertain"],
        ["ok", "failed", "uncertain"],
        "Outcome Confusion Matrix",
    )
    _draw_cm(
        axes[1],
        conf_i,
        ["aligned", "misaligned", "uncertain"],
        ["aligned", "misaligned", "uncertain"],
        "Intent Confusion Matrix",
    )

    ax_d = axes[2]
    if delays:
        max_d = max(3, int(max(delays)))
        bins = np.arange(-0.5, max_d + 1.5, 1.0)
        ax_d.hist(delays, bins=bins, color="#00a3a6", edgecolor="#0f1720", alpha=0.85)
        step = 1 if max_d <= 10 else (5 if max_d <= 35 else 10)
        ax_d.set_xticks(range(0, max_d + 1, step))
    else:
        ax_d.text(0.5, 0.5, "No failure alarms\nin replay set", ha="center", va="center", transform=ax_d.transAxes, fontsize=9, color="#555")
    ax_d.set_xlabel("Interception Delay (segments) ↓", fontsize=8)
    ax_d.set_ylabel("Episodes", fontsize=8)
    ax_d.set_title("Interception Delay Histogram", fontsize=9)
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_pareto_plot(
    summary: dict[str, Any], out_path: Path, *, heartbeat_data: Optional[dict[str, Any]] = None
) -> Path:
    """Paper Fig. 4: Cost (Teacher Calls/Ep) vs Native Success Rate (%) + Heartbeat Sweep Frontier."""
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=160)
    gmap = summary.get("groups") or {}
    colors = {
        "A": "#6c757d",
        "B": "#1f77b4",
        "Bprime": "#17becf",
        "C": "#2ca02c",
        "D": "#ff7f0e",
        "E": "#d62728",
        "F": "#00a3a6",
        "G": "#9467bd",
        "Gplus": "#8c564b",
    }
    offsets = {
        "A": (-16, -15),
        "G": (-14, 9),
        "D": (9, -12),
        "C": (-16, 2),
        "F": (-12, 18),
        "E": (14, -3),
        "B": (-14, 9),
        "Bprime": (-24, 9),
        "Gplus": (9, 7),
    }
    for code, g in gmap.items():
        x = g["teacher_calls_mean"]
        y = g["native_success_pct"]
        size = 175 if code == "F" else 75
        marker = "*" if code == "F" else "o"
        ax.scatter([x], [y], s=size, marker=marker, color=colors.get(code, "#333333"), zorder=5 if code == "F" else 4, label=code)
        ox, oy = offsets.get(code, (6, 4))
        arrow = dict(arrowstyle="-", color="#999999", lw=0.6) if code in ("A", "C", "G", "E", "F") else None
        ax.annotate(
            code,
            (x, y),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=8.3,
            fontweight="bold" if code == "F" else "normal",
            arrowprops=arrow,
        )

    if heartbeat_data and heartbeat_data.get("points"):
        pts = sorted(heartbeat_data["points"], key=lambda p: float(p["teacher_calls_mean"]))
        xs = [float(p["teacher_calls_mean"]) for p in pts]
        ys = [float(p["native_success_pct"]) for p in pts]
        ax.plot(xs, ys, "--*", color="#007f82", linewidth=1.8, markersize=8, zorder=3, label="F Heartbeat Sweep")
        hb_offsets = {"Kinf": (-14, 22), "K16": (0, -16), "K8": (8, 26), "K4": (10, -4)}
        for p in pts:
            ox, oy = hb_offsets.get(str(p["label"]), (5, -12))
            ax.annotate(
                f"F({p['label']})",
                (float(p["teacher_calls_mean"]), float(p["native_success_pct"])),
                textcoords="offset points",
                xytext=(ox, oy),
                fontsize=7.6,
                color="#005d60",
            )

    ax.set_xlabel("Mean LLM Teacher Calls / Episode ↓")
    ax.set_ylabel("Native Task Success Rate (%) ↑")
    ax.set_title("Cost–Success Pareto Frontier (RoboDojo Held-Out Seeds)")
    x_vals = [float(g.get("teacher_calls_mean", 0.0)) for g in gmap.values()]
    if heartbeat_data and heartbeat_data.get("points"):
        x_vals.extend(float(p.get("teacher_calls_mean", 0.0)) for p in heartbeat_data["points"])
    max_x = max(x_vals) if x_vals else 70.0
    ax.set_xlim(-5, max(76.0, max_x * 1.12))
    ax.set_ylim(-5, 108)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_continual_plot(continual_data: dict[str, Any], out_path: Path) -> Path:
    """Paper Fig. 5: Continual Learning Curve (Write-Back Rounds vs Teacher Calls & Native Success)."""
    gated = continual_data.get("gated_curve") or []
    ungated = continual_data.get("ungated_curve") or []
    c_only = continual_data.get("c_only_curve") or []
    rounds = list(range(len(gated)))

    fig, ax1 = plt.subplots(figsize=(6.8, 4.2), dpi=160)
    ax2 = ax1.twinx()

    ax1.plot(rounds, [g["mean_teacher_calls"] for g in gated], "o-", color="#00a3a6", linewidth=2.0, alpha=0.85, label="F Calls/Ep (Gated)")
    ax1.set_xlabel("Write-Back Round (lib.v0 → lib.vK)")
    ax1.set_ylabel("Mean Teacher Calls / Episode ↓", color="#00a3a6")
    ax1.tick_params(axis="y", labelcolor="#00a3a6")
    max_calls = max([float(g["mean_teacher_calls"]) for g in gated] + [1.0])
    ax1.set_ylim(0.0, max(10.0, max_calls * 1.6))

    ax2.plot(rounds, [g["native_success_rate"] * 100 for g in gated], "s-", color="#0e8a5f", linewidth=2.2, label="F Success % (Gated)")
    if ungated:
        ax2.plot(rounds, [g["native_success_rate"] * 100 for g in ungated], "^--", color="#d03b3b", linewidth=1.8, label="F Success % (Ungated / Pollution)")
    if c_only:
        ax2.plot(rounds, [g["native_success_rate"] * 100 for g in c_only], "d:", color="#5b4fcf", linewidth=1.6, label="C Success % (Guards+Skills only)")
    ax2.set_ylabel("Native Success Rate (%) ↑", color="#0e8a5f")
    ax2.set_ylim(-5, 108)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
    ax1.set_title("Continual Call Reduction & Pollution Prevention via 5-Gate Write-Back (RQ4)")
    ax1.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def build_html_report(
    manifest_path: Path,
    *,
    continual_json: Optional[Path] = None,
    heartbeat_json: Optional[Path] = None,
    ablations_json: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Path:
    """Render self-contained HTML campaign dashboard + Paper Tables II-IV + Figs 3-5."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    summary = summarize_campaign(manifest)
    kappa = compute_b_vs_bprime_kappa(manifest)
    if kappa:
        summary["b_vs_bprime_kappa"] = kappa

    target_dir = Path(out_dir or Path(manifest_path).parent / "report")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Save summary JSON & LaTeX Tables II, III, IV
    (target_dir / "summary_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    latex_main = render_latex_main_table(summary)
    (target_dir / "table_main.tex").write_text(latex_main, encoding="utf-8")

    gf = summary.get("guard_fidelity") or {}
    latex_guard = render_latex_guard_fidelity_table(gf)
    if latex_guard:
        (target_dir / "table_guard_fidelity.tex").write_text(latex_guard, encoding="utf-8")

    fig3_uri = None
    if gf:
        fig3_png = generate_confusion_and_delay_plot(gf, target_dir / "fig3_confusion.png")
        fig3_uri = _img_to_data_uri(str(fig3_png)) if fig3_png else None

    hb_data = json.loads(Path(heartbeat_json).read_text(encoding="utf-8")) if (heartbeat_json and Path(heartbeat_json).exists()) else None
    pareto_png = generate_pareto_plot(summary, target_dir / "fig4_pareto.png", heartbeat_data=hb_data)
    pareto_uri = _img_to_data_uri(str(pareto_png))

    continual_uri = None
    if continual_json and Path(continual_json).exists():
        cdata = json.loads(Path(continual_json).read_text(encoding="utf-8"))
        c_png = generate_continual_plot(cdata, target_dir / "fig5_continual.png")
        continual_uri = _img_to_data_uri(str(c_png))

    ablation_html = ""
    if ablations_json and Path(ablations_json).exists():
        adata = json.loads(Path(ablations_json).read_text(encoding="utf-8"))
        latex_ab = render_latex_ablation_table(adata)
        if latex_ab:
            (target_dir / "table_ablations.tex").write_text(latex_ab, encoding="utf-8")
        arows = [
            f"<tr><td>{html.escape(str(r['id']))}</td><td>{r['native_success_pct']:.1f}%</td>"
            f"<td>{r['score_mean']:.1f}</td><td>{r['teacher_calls_mean']:.2f}</td><td>{r['tokens_m_mean']:.3f}M</td></tr>"
            for r in adata.get("variants", [])
        ]
        ablation_html = (
            "<h2>Component Ablations (Table IV)</h2>"
            "<table><thead><tr><th>Variant</th><th>Success %</th><th>Score</th><th>Calls/Ep</th><th>Tokens/Ep</th></tr></thead>"
            f"<tbody>{''.join(arows)}</tbody></table>"
        )

    # Build group summary table rows
    group_rows = []
    for code, g in (summary.get("groups") or {}).items():
        group_rows.append(
            f"<tr><td><b>{html.escape(code)}</b></td>"
            f"<td>{g['n_valid']}/{g['n_episodes']}</td>"
            f"<td>{g['native_success_pct']:.1f}% [{g['native_success_ci_pct'][0]:.1f}, {g['native_success_ci_pct'][1]:.1f}]</td>"
            f"<td>{g['score_mean']:.1f} [{g['score_ci'][0]:.1f}, {g['score_ci'][1]:.1f}]</td>"
            f"<td>{g['teacher_calls_mean']:.2f}</td>"
            f"<td>{g['skill_uses_mean']:.2f}</td>"
            f"<td>{g['override_steps_pct']:.1f}%</td>"
            f"<td>{g['llm_wait_s_mean']:.1f}s</td>"
            f"<td>${g['cost_usd_mean']:.3f}</td></tr>"
        )

    # Build sample episode strip (first 8 episodes with saved frames)
    sample_cards = []
    for ep in manifest.get("episodes", [])[:8]:
        rec_str = ep.get("records_path") or ""
        rec_path = Path(rec_str) if rec_str else None
        strip_imgs = []
        if rec_path is not None and rec_path.is_file():
            lines = [json.loads(ln) for ln in rec_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for rec in lines[:4]:
                head_p = ((rec.get("obs_before") or {}).get("rgb_paths") or {}).get("head")
                uri = _img_to_data_uri(head_p)
                if uri:
                    fd = rec.get("final_decision") or {}
                    cap = f"seg {rec['segment_index']} | {fd.get('source')}:{fd.get('mode')} ({fd.get('skill_id') or '-'})"
                    strip_imgs.append(f"<figure><img src='{uri}'/><figcaption>{html.escape(cap)}</figcaption></figure>")
        badge = "PASS" if ep.get("native_success") else "FAIL"
        badge_cls = "ok" if ep.get("native_success") else "fail"
        sample_cards.append(
            f"<div class='card'><h4>[{html.escape(ep['group'])}] {html.escape(ep['task_id'])} · seed={ep['seed']} "
            f"<span class='badge {badge_cls}'>{badge}</span> (score={ep.get('native_score')}, calls={ep.get('teacher_calls')}, skills={ep.get('skill_uses')})</h4>"
            f"<div class='strip'>{''.join(strip_imgs) or '<i>Images disabled for this run</i>'}</div></div>"
        )

    gf_html = ""
    if gf:
        comb = gf.get("combined") or {}
        hard = gf.get("hard_alarm") or {}
        gf_html = (
            f"<h2>Guard Fidelity vs Shadow Teacher (RQ1 / Table II)</h2>"
            f"<p>Library: <b>{html.escape(str(gf.get('library_version')))}</b> | "
            f"Recall: <b>{comb.get('recall', 0)*100:.1f}%</b> | Precision: <b>{comb.get('precision', 0)*100:.1f}%</b> | "
            f"Hard FAR: <b>{hard.get('far', comb.get('far', 0))*100:.1f}%</b> | Esc. FAR: <b>{comb.get('far', 0)*100:.1f}%</b> | "
            f"Mean Delay: <b>{gf.get('interception_delay_mean_segs', 0):.2f} segs</b> | "
            f"Pre-Irrecoverable Interception: <b>{gf.get('pre_irrecoverable_interception_rate', 0)*100:.1f}%</b> | "
            f"Guard Latency: <b>{gf.get('latency_mean_ms', 0):.2f} ms</b></p>"
        )

    kappa_html = ""
    if kappa:
        kappa_html = (
            f"<p><b>B vs B' Label Agreement (Cohen's &kappa; on {kappa['n_aligned_segments']} aligned segments):</b> "
            f"execution_status &kappa; = <b>{kappa['execution_status_kappa']}</b>, "
            f"intent_status &kappa; = <b>{kappa['intent_status_kappa']}</b></p>"
        )

    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>TOCF RoboDojo Evaluation Report</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 1180px; color: #1b242c; background: #f8fafb; }}
h1, h2 {{ color: #0f1720; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; margin: 12px 0 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
th, td {{ border: 1px solid #dde4e7; padding: 8px 10px; text-align: left; font-size: 13px; }}
th {{ background: #eef4f6; }}
.plots {{ display: flex; gap: 16px; flex-wrap: wrap; }}
.plots img {{ max-width: 100%; background: #fff; border: 1px solid #dde4e7; border-radius: 6px; padding: 6px; }}
.card {{ background: #fff; border: 1px solid #dde4e7; border-radius: 8px; padding: 12px; margin-bottom: 12px; }}
.strip {{ display: flex; gap: 10px; flex-wrap: wrap; }}
.strip figure {{ margin: 0; text-align: center; }}
.strip img {{ width: 160px; border: 1px solid #ccc; border-radius: 4px; }}
.strip figcaption {{ font-size: 11px; color: #555; }}
.badge {{ padding: 2px 7px; border-radius: 4px; font-size: 11px; color: #fff; }}
.badge.ok {{ background: #0e8a5f; }}
.badge.fail {{ background: #d03b3b; }}
pre {{ background: #141b20; color: #e6eaed; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; }}
</style></head><body>
<h1>TOCF RoboDojo Simulation Report</h1>
<p>Backend: <b>{html.escape(str(manifest.get('backend')))}</b> | Teacher: <b>{html.escape(str(manifest.get('teacher_backend')))}</b> | Split: <b>{html.escape(str(manifest.get('split')))}</b> | Seeds SHA256: <code>{html.escape(str(manifest.get('seeds_sha256'))[:16])}</code> | Episodes: <b>{manifest.get('episode_count')}</b></p>
<h2>Main Comparison Table (Table III)</h2>
<table><thead><tr><th>Group</th><th>Valid/N</th><th>Native Success (Wilson 95% CI)</th><th>Score (Bootstrap 95% CI)</th><th>Calls/Ep</th><th>Skills/Ep</th><th>Override %</th><th>LLM Wait</th><th>Est. Cost</th></tr></thead>
<tbody>{''.join(group_rows)}</tbody></table>
{kappa_html}
{gf_html}
{ablation_html}
<h2>Figures (Figs 3–5)</h2>
<div class="plots">
  {f"<img src='{fig3_uri}' alt='Fig 3 Confusion & Delay'/>" if fig3_uri else ""}
  {f"<img src='{pareto_uri}' alt='Fig 4 Pareto'/>" if pareto_uri else ""}
  {f"<img src='{continual_uri}' alt='Fig 5 Continual'/>" if continual_uri else ""}
</div>
<h2>Sample Episode Filmstrips</h2>
{''.join(sample_cards)}
<h2>Auto-Generated LaTeX Table III (Drop-In for 05_experiments.tex)</h2>
<pre>{html.escape(latex_main)}</pre>
</body></html>"""

    out_html = target_dir / "index.html"
    out_html.write_text(html_doc, encoding="utf-8")
    return out_html
