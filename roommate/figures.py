"""Draw figures F1-F13 from the tables saved by roommate/evaluate.py.

Usage:
    python -m roommate.figures --tag fake
    python -m roommate.figures --tag real --results results/real --out figures/real
    python -m roommate.figures --tag fake --threshold 0.8   # another good-pair line

Every figure is saved as a PNG (slides) under figures/<tag>/, and all thirteen are
combined into one PDF (report) at figures/<tag>/all_figures.pdf. The script only
reads results/<tag>/ tables, so one command redraws all thirteen figures once the
real survey data has been evaluated.

The good-pair threshold comes from the evaluation run by default; --threshold
overrides it for the figure marks and recomputes the threshold-dependent measures
(F4 main comparison, F7 ablations) from the saved pair scores, so the bars and the
line always agree.

The fake-data tables only show that the code works; they are not findings.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: set before pyplot is imported
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

from . import schema as S

METHOD_ORDER = ["A (greedy)", "B (K-Means + greedy)", "C (max-weight matching)",
                "C (learned weights)"]
METHOD_COLORS = {
    "A (greedy)": "#4e79a7",
    "B (K-Means + greedy)": "#f28e2b",
    "C (max-weight matching)": "#59a14f",
    "C (learned weights)": "#b07aa1",
}
METHOD_SHORT = {
    "A (greedy)": "A\n(greedy)",
    "B (K-Means + greedy)": "B\n(K-Means + greedy)",
    "C (max-weight matching)": "C\n(max-weight)",
    "C (learned weights)": "C\n(learned weights)",
}
PROFILE_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]
CLUSTER_PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
                   "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]
GENDER_MARKERS = {"Female": "o", "Male": "^", "Prefer not to say": "s"}

# Files every figure needs; the optional ones are drawn with a note if missing.
REQUIRED = ["cleaning.csv", "cohort.csv", "main_comparison.csv",
            "ablations.csv", "pairs.csv", "summary.json"]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def _read_csv(path):
    """Read one results table, returning an empty frame when it is absent or blank."""
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _require_results(results_dir, data_hint):
    """Check the folder exists and holds the tables the figures are drawn from."""
    if not results_dir.is_dir():
        tag = results_dir.name
        csv_hint = "data/fake/fake_responses.csv" if tag == "fake" else data_hint
        raise SystemExit(
            f"No results in {results_dir.as_posix()}. "
            f"Run `python -m roommate.evaluate {csv_hint} --tag {tag}` first."
        )
    missing = [name for name in REQUIRED if not (results_dir / name).is_file()]
    if missing:
        raise SystemExit(
            f"Results in {results_dir.as_posix()} are incomplete (missing "
            f"{', '.join(missing)}). Rerun `python -m roommate.evaluate` on this tag first."
        )


# Set by draw_all while it collects the combined PDF; None when a figure is saved on
# its own (then only the PNG is written).
_PDF_PAGES = None


def _save(fig, out_dir, name):
    """Save one figure as PNG and add it as a page of the combined PDF.

    Returns the PNG path. The combined PDF path is returned once by draw_all after
    all figures have been drawn.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    if _PDF_PAGES is not None:
        _PDF_PAGES.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    return [png]


def _placeholder(ax, message):
    """Draw a readable note where a table is missing or empty."""
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center",
            transform=ax.transAxes, fontsize=11, color="#475569", wrap=True)


def _p_text(p):
    """Format a p-value briefly."""
    if p is None or not np.isfinite(p):
        return ""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _method_labels(present):
    """Short two-line x labels for the methods that are actually in a table."""
    return [METHOD_SHORT.get(m, m) for m in present]


def _cluster_colours(labels):
    """Stable colour per "<gender>:<k>" cluster label."""
    groups = {}
    for label in labels:
        groups.setdefault(str(label).split(":")[0], []).append(str(label))
    colours, k = {}, 0
    for gender in sorted(groups):
        members = sorted(set(groups[gender]), key=lambda s: int(s.split(":")[1]))
        for label in members:
            colours[label] = CLUSTER_PALETTE[k % len(CLUSTER_PALETTE)]
            k += 1
    return colours


def apply_threshold(frame, per_pair, threshold, group_column):
    """Recompute mean/lowest/share_good from the saved pair scores at `threshold`.

    The evaluation tables store the measures computed with that run's threshold;
    when the user asks for another threshold (figures --threshold), the saved pair
    scores are enough to recompute them. Rows without saved pairs are left alone.
    """
    if frame.empty or per_pair.empty or "c_score" not in per_pair.columns:
        return frame
    out = frame.copy()
    for index, row in out.iterrows():
        scores = per_pair.loc[per_pair[group_column] == row[group_column], "c_score"]
        scores = scores.to_numpy(dtype=float)
        if not len(scores):
            continue
        out.at[index, "mean_score"] = float(scores.mean())
        out.at[index, "lowest_score"] = float(scores.min())
        out.at[index, "share_good"] = float((scores >= threshold).mean())
    return out


# ---------------------------------------------------------------------------
# F1: workflow diagram
# ---------------------------------------------------------------------------

def _workflow_box(ax, cx, cy, w, h, text, face, edge):
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                         boxstyle="round,pad=0.006,rounding_size=0.015",
                         linewidth=1.4, facecolor=face, edgecolor=edge)
    ax.add_patch(box)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=10, linespacing=1.4)


def _workflow_arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color="#475569", linewidth=1.8,
                                shrinkA=0, shrinkB=0, mutation_scale=14))


def _f1_workflow(tables, summary, out_dir):
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    w, h = 0.27, 0.19
    top_y, bottom_y = 0.76, 0.32
    xs = [0.16, 0.5, 0.84]
    _workflow_box(ax, xs[0], top_y, w, h,
                  "Survey\n(Google Sheet export, CSV)", "#dbeafe", "#3b6ea5")
    _workflow_box(ax, xs[1], top_y, w, h,
                  "Load + encode\n(answers turned into numbers)", "#e0e7ff", "#4f5fa8")
    _workflow_box(ax, xs[2], top_y, w, h,
                  "Clean\n(consent, attention, consistency,\nduplicates, PII redaction)",
                  "#fef3c7", "#a17c1c")
    _workflow_box(ax, xs[2], bottom_y, w, h,
                  "Scores and matching\nc_ij = questionnaire score,\nt_ij = text score\n"
                  "A greedy / B K-Means /\nC max-weight matching", "#dcfce7", "#3f7d4f")
    _workflow_box(ax, xs[1], bottom_y, w, h,
                  "Evaluation\n(mean and lowest pair score,\nshare of good pairs, Spearman,\n"
                  "ablations, runtime)", "#ece9fe", "#6b5aa8")
    _workflow_box(ax, xs[0], bottom_y, w, h,
                  "Tables and figures\nresults/<tag>/ and figures/<tag>/\n"
                  "(one command redraws them)", "#fee2e2", "#a14b4b")

    _workflow_arrow(ax, (xs[0] + w / 2, top_y), (xs[1] - w / 2, top_y))
    _workflow_arrow(ax, (xs[1] + w / 2, top_y), (xs[2] - w / 2, top_y))
    _workflow_arrow(ax, (xs[2], top_y - h / 2), (xs[2], bottom_y + h / 2))
    _workflow_arrow(ax, (xs[2] - w / 2, bottom_y), (xs[1] + w / 2, bottom_y))
    _workflow_arrow(ax, (xs[1] - w / 2, bottom_y), (xs[0] + w / 2, bottom_y))

    _workflow_box(ax, 0.5, 0.14, 0.72, 0.11,
                  "AI extensions (19 Nov)\nlearned weights from ratings · unusual "
                  "responses · roommate types",
                  "#f3e8ff", "#7e57a8")

    ax.set_title("F1 Workflow: from the survey export to the tables and figures",
                 fontsize=14, pad=14)
    ax.text(0.5, 0.035, "python -m roommate.figures --tag <tag> redraws every figure "
            "from the saved results", ha="center", fontsize=9, color="#475569")
    return _save(fig, out_dir, "F1_workflow")


# ---------------------------------------------------------------------------
# F2: who answered
# ---------------------------------------------------------------------------

def _f2_who_answered(tables, summary, out_dir):
    cleaning = tables["cleaning"]
    cohort = tables["cohort"]
    fig = plt.figure(figsize=(13.2, 5.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 1.0, 1.15])

    # Left: how many responses each cleaning step removed.
    ax = fig.add_subplot(gs[0, 0])
    if cleaning.empty:
        _placeholder(ax, "cleaning.csv is missing or empty")
    else:
        # "Free text anonymised" edits text but never removes anyone, so it is not a removal reason.
        steps = cleaning[~cleaning["step"].isin(["Responses received", "Free text anonymised"])]
        removed = steps["removed"].to_numpy(dtype=int)
        y = np.arange(len(steps))
        ax.barh(y, removed, color="#e15759", height=0.62)
        ax.set_yticks(y, steps["step"].tolist())
        ax.invert_yaxis()
        ax.set_xlabel("Responses removed (count)")
        ax.set_title("Removals by cleaning reason")
        for yi, value in zip(y, removed):
            ax.text(value + 0.07, yi, str(int(value)), va="center", fontsize=8.5)
        ax.set_xlim(0, max(int(removed.max()), 1) * 1.3)
        received = int(cleaning.iloc[0]["left"])
        kept = int(cleaning.iloc[-1]["left"])
        ax.text(0.98, 0.97, f"{received} received, {kept} kept",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, color="#b91c1c")

    # Middle: kept respondents by gender.
    ax = fig.add_subplot(gs[0, 1])
    order = ["Female", "Male", "Prefer not to say"]
    if cohort.empty:
        _placeholder(ax, "cohort.csv is missing or empty")
    else:
        counts = cohort["gender"].value_counts()
        values = [int(counts.get(gender, 0)) for gender in order]
        bars = ax.bar(range(len(order)), values,
                      color=["#4e79a7", "#59a14f", "#bab0ac"], width=0.65)
        ax.bar_label(bars, fontsize=9, padding=2)
        ax.set_xticks(range(len(order)), ["Female", "Male", "Prefer not\nto say"], fontsize=8.5)
        ax.set_ylabel("Kept respondents (count)")
        ax.set_title("Kept respondents by gender")
        ax.set_ylim(0, max(values + [1]) * 1.22)
        not_paired = int((~cohort["poolable"].astype(bool)).sum()) if "poolable" in cohort else 0
        if not_paired:
            ax.text(0.98, 0.97, f"{not_paired} kept but not paired",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.5, color="#475569")

    # Right: kept respondents by intended length of stay.
    ax = fig.add_subplot(gs[0, 2])
    if cohort.empty:
        _placeholder(ax, "cohort.csv is missing or empty")
    else:
        stay_order = list(S.STAY_WEIGHT)
        counts = cohort["stay"].value_counts()
        values = [int(counts.get(stay, 0)) for stay in stay_order]
        bars = ax.bar(range(len(stay_order)), values, color="#b07aa1", width=0.65)
        ax.bar_label(bars, fontsize=9, padding=2)
        ax.set_xticks(range(len(stay_order)),
                      ["One\nsemester", "One\nacademic year", "More than\none year"],
                      fontsize=8.5, rotation=20, ha="right")
        ax.set_ylabel("Kept respondents (count)")
        ax.set_title("Kept respondents by intended stay")
        ax.set_ylim(0, max(values + [1]) * 1.22)

    fig.suptitle("F2 Who answered: cleaning removals and the cleaned cohort",
                 fontsize=13.5, y=1.02)
    fig.tight_layout(w_pad=3.0)
    return _save(fig, out_dir, "F2_who_answered")


# ---------------------------------------------------------------------------
# F3: lifestyle answer spread
# ---------------------------------------------------------------------------

def _f3_lifestyle_spread(tables, summary, out_dir):
    cohort = tables["cohort"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.6), sharey=True)
    if cohort.empty:
        _placeholder(axes[0, 0], "cohort.csv is missing or empty")
    else:
        for ax, name in zip(axes.ravel(), S.FEATURE_NAMES):
            low, high = S.FEATURES[name][2], S.FEATURES[name][3]
            answers = list(range(low, high + 1))
            counts = [int((cohort[name] == value).sum()) for value in answers]
            bars = ax.bar(range(len(answers)), counts, color="#4e79a7", width=0.62)
            ax.bar_label(bars, fontsize=8.5, padding=2)
            ax.set_xticks(range(len(answers)), [str(value) for value in answers])
            ax.set_title(S.FEATURE_LABELS[name])
            ax.set_xlabel(f"Answer code ({low}-{high})")
            ax.set_ylim(0, max(counts + [1]) * 1.18)
        for ax in axes[:, 0]:
            ax.set_ylabel("Respondents (count)")

    fig.suptitle(f"F3 Lifestyle answer spread ({len(cohort)} cleaned respondents)",
                 fontsize=13.5)
    fig.text(0.5, 0.005,
             "Codes run 1-5 (temperature 1-3: 1 = cooler, 2 = moderate, 3 = warmer). "
             "Bedtime 1 = before 11 PM, 5 = after 2 AM; wake-up time 1 = before 7 AM, "
             "5 = after 10 AM; higher = more of the trait.",
             ha="center", fontsize=8.5, color="#475569")
    fig.tight_layout(rect=(0, 0.025, 1, 0.96))
    return _save(fig, out_dir, "F3_lifestyle_spread")


# ---------------------------------------------------------------------------
# F4: main comparison
# ---------------------------------------------------------------------------

def _f4_main_comparison(tables, summary, out_dir):
    main = tables["main_comparison"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    if main.empty:
        _placeholder(ax, "main_comparison.csv is missing or empty")
    else:
        threshold = float(summary.get("threshold", 0.7))
        main = apply_threshold(main, tables["pairs"], threshold, "method")
        present = [m for m in METHOD_ORDER if m in set(main["method"])]
        missing = [m for m in METHOD_ORDER if m not in present]
        present += [m for m in main["method"] if m not in present]  # keep any extras
        metrics = [("mean_score", "Mean pair score"),
                   ("lowest_score", "Lowest pair score"),
                   ("share_good", "Share of good pairs")]
        x = np.arange(len(metrics))
        width = 0.8 / max(len(present), 1)
        for k, method in enumerate(present):
            row = main[main["method"] == method].iloc[0]
            values = [float(row[column]) for column, _ in metrics]
            bars = ax.bar(x + (k - (len(present) - 1) / 2) * width, values, width,
                          color=METHOD_COLORS.get(method, "#94a3b8"), label=method)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        ax.set_xticks(x, [label for _, label in metrics])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Score or share (0-1)")
        ax.set_title("F4 Main comparison: pair quality of A, B and C "
                     "(C also with learned weights)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13),
                  ncol=max(len(present), 1), fontsize=8.5)
        pairs = main["pairs"].unique()
        note = f"Good pair = c_ij >= {threshold:.2f}."
        if len(pairs) == 1:
            note += f" n = {int(pairs[0])} pairs per method."
        ax.text(0.99, 0.98, note, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color="#475569")
        if missing:
            ax.text(0.01, 0.02, "Not in the table: " + ", ".join(missing),
                    transform=ax.transAxes, fontsize=8, color="#b91c1c")
    return _save(fig, out_dir, "F4_main_comparison")


# ---------------------------------------------------------------------------
# F5: pair score distributions
# ---------------------------------------------------------------------------

def _f5_pair_scores(tables, summary, out_dir):
    pairs = tables["pairs"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    threshold = float(summary.get("threshold", 0.7))
    if pairs.empty:
        _placeholder(ax, "pairs.csv is missing or empty")
    else:
        present = [m for m in METHOD_ORDER if m in set(pairs["method"])]
        present += [m for m in pairs["method"] if m not in present]
        rng = np.random.default_rng(0)
        for k, method in enumerate(present):
            scores = pairs.loc[pairs["method"] == method, "c_score"].to_numpy(dtype=float)
            colour = METHOD_COLORS.get(method, "#94a3b8")
            ax.boxplot(scores, positions=[k + 1], widths=0.5, showfliers=False,
                       patch_artist=True,
                       boxprops=dict(facecolor=colour, alpha=0.3, edgecolor=colour),
                       medianprops=dict(color="#111827", linewidth=1.6),
                       whiskerprops=dict(color=colour),
                       capprops=dict(color=colour))
            jitter = rng.uniform(-0.16, 0.16, len(scores))
            ax.scatter(k + 1 + jitter, scores, s=20, alpha=0.5, color=colour, linewidths=0)
        ax.set_xticks(range(1, len(present) + 1), _method_labels(present))
        ax.set_xlabel("Matching method")
        ax.set_ylabel("Questionnaire pair score c_ij (0-1)")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0.4, len(present) + 0.7)
        ax.axhline(threshold, linestyle="--", linewidth=1.3, color="#b91c1c")
        ax.text(len(present) + 0.62, threshold + 0.012,
                f"good-pair threshold = {threshold:.2f}",
                ha="right", va="bottom", fontsize=8.5, color="#b91c1c")
        ax.set_title("F5 Pair score distribution for A, B, C and C with learned weights")
        ax.text(0.01, 0.98, "Dots = chosen pairs; box = interquartile range.",
                transform=ax.transAxes, va="top", fontsize=8.5, color="#475569")
    return _save(fig, out_dir, "F5_pair_scores")


# ---------------------------------------------------------------------------
# F6: profile ratings vs our score
# ---------------------------------------------------------------------------

def _f6_ratings(tables, summary, out_dir):
    ratings = tables["ratings_long"]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    info = summary.get("ratings", {}) if isinstance(summary, dict) else {}
    rho = info.get("spearman_pooled")
    if ratings.empty:
        _placeholder(ax, "ratings_long.csv is missing or empty")
    else:
        rng = np.random.default_rng(0)
        jitter = rng.uniform(-0.18, 0.18, len(ratings))
        profiles = sorted(ratings["profile"].unique())
        for k, profile in enumerate(profiles):
            mask = (ratings["profile"] == profile).to_numpy()
            ax.scatter(ratings.loc[mask, "score"],
                       ratings.loc[mask, "rating"] + jitter[mask],
                       s=15, alpha=0.45, linewidths=0,
                       color=PROFILE_COLORS[k % len(PROFILE_COLORS)],
                       label=f"Profile {profile}")
        # Binned mean rating: quantile bins on the score, one point per bin.
        try:
            bins = pd.qcut(ratings["score"], 6, duplicates="drop")
            binned = (ratings.assign(bin=bins)
                      .groupby("bin", observed=True)
                      .agg(score=("score", "mean"), rating=("rating", "mean")))
            ax.plot(binned["score"], binned["rating"], color="#111827",
                    marker="o", markersize=5, linewidth=1.6, zorder=5,
                    label="Binned mean rating")
        except (ValueError, TypeError):
            pass
        ax.set_yticks(range(1, 6))
        ax.set_ylim(0.6, 5.4)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Questionnaire pair score c(respondent, profile) (0-1)")
        ax.set_ylabel("Profile rating (1-5)")
        n_ratings = len(ratings)
        n_people = int(info.get("respondents") or ratings["student_id"].nunique())
        rho_text = f"{rho:.2f}" if rho is not None and np.isfinite(rho) else "n/a"
        p_text = _p_text(info.get("p_value_pooled"))
        title = f"F6 Ratings vs our pair score: Spearman rho = {rho_text}"
        if p_text:
            title += f" ({p_text})"
        ax.set_title(f"{title}\n{n_ratings} ratings from {n_people} respondents",
                     fontsize=11.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13),
                  ncol=6, fontsize=8.5)
    return _save(fig, out_dir, "F6_ratings")


# ---------------------------------------------------------------------------
# F7: ablations of C
# ---------------------------------------------------------------------------

def _f7_ablations(tables, summary, out_dir):
    ablations = tables["ablations"]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    if ablations.empty:
        _placeholder(ax, "ablations.csv is missing or empty")
    else:
        threshold = float(summary.get("threshold", 0.7))
        ablations = apply_threshold(ablations, tables.get("ablation_pairs", pd.DataFrame()),
                                    threshold, "setting")
        settings = ablations["setting"].tolist()
        y = np.arange(len(settings))
        metrics = [("mean_score", "Mean pair score", "#4e79a7"),
                   ("lowest_score", "Lowest pair score", "#f28e2b"),
                   ("share_good", "Share of good pairs", "#59a14f")]
        height = 0.24
        for k, (column, label, colour) in enumerate(metrics):
            values = ablations[column].to_numpy(dtype=float)
            bars = ax.barh(y + (k - 1) * height, values, height=height,
                           color=colour, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)
        ax.set_yticks(y, settings, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Score or share (0-1)")
        ax.set_title("F7 Ablations of C: contribution of text and stay weighting\n"
                     f"(good pair = c_ij >= {threshold:.2f})",
                     fontsize=12)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncol=3, fontsize=9)
    return _save(fig, out_dir, "F7_ablations")


# ---------------------------------------------------------------------------
# F8: runtime vs cohort size
# ---------------------------------------------------------------------------

def _f8_speed(tables, summary, out_dir):
    simulated = tables["simulated"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    if simulated.empty:
        _placeholder(ax, "simulated.csv is missing or empty (no speed test run)")
    else:
        sizes = sorted(simulated["students"].unique())
        present = [m for m in METHOD_ORDER if m in set(simulated["method"])]
        present += [m for m in simulated["method"] if m not in present]
        markers = {"A (greedy)": "o", "B (K-Means + greedy)": "s",
                   "C (max-weight matching)": "^", "C (learned weights)": "D"}
        for method in present:
            sub = simulated[simulated["method"] == method].sort_values("students")
            style = "-" if len(sub) >= 2 else "none"
            ax.plot(sub["students"], sub["seconds"], linestyle=style,
                    marker=markers.get(method, "o"), markersize=6,
                    color=METHOD_COLORS.get(method, "#94a3b8"), label=method)
        ax.set_yscale("log")
        ax.set_xticks(sizes, [f"{int(size):,}" for size in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Cohort size (students)")
        ax.set_ylabel("Runtime (seconds, log scale)")
        ax.set_title("F8 Runtime vs cohort size for A, B and C (log y scale)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=9)
        ax.text(0.01, 0.98,
                "Simulated cohorts have no free text, so C runs questionnaire-only.",
                transform=ax.transAxes, va="top", fontsize=8.5, color="#475569")
    return _save(fig, out_dir, "F8_speed")


# ---------------------------------------------------------------------------
# F9: matching picture
# ---------------------------------------------------------------------------

def _f9_matching(tables, summary, out_dir):
    pairs = tables["pairs"]
    fig, ax = plt.subplots(figsize=(8.6, 8.6))
    chosen = pd.DataFrame()
    gender = ""
    if not pairs.empty:
        chosen = pairs[pairs["method"] == "C (max-weight matching)"]
    if chosen.empty:
        _placeholder(ax, "pairs.csv has no pairs for C (max-weight matching)")
    else:
        counts = chosen["gender"].value_counts()
        gender = str(counts.index[0])
        pool = chosen[chosen["gender"] == gender].sort_values("c_score", ascending=False)
        pool = pool.head(7)  # at most 14 students keeps the picture readable
        nodes = []
        for _, row in pool.iterrows():
            for node in (row["student_a"], row["student_b"]):
                if node not in nodes:
                    nodes.append(node)
        n = len(nodes)
        angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, n, endpoint=False)
        positions = {node: (float(np.cos(a)), float(np.sin(a)))
                     for node, a in zip(nodes, angles)}

        low, high = float(pool["c_score"].min()), float(pool["c_score"].max())
        for _, row in pool.iterrows():
            x1, y1 = positions[row["student_a"]]
            x2, y2 = positions[row["student_b"]]
            weight = 2.0 + 5.0 * ((row["c_score"] - low) / (high - low) if high > low else 0.5)
            ax.plot([x1, x2], [y1, y2], color="#59a14f", linewidth=weight, zorder=1)
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if angle > 90:
                angle -= 180
            elif angle < -90:
                angle += 180
            ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{row['c_score']:.2f}",
                    ha="center", va="center", fontsize=7.5, rotation=angle,
                    color="#1f3d2b", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                              edgecolor="none", alpha=0.85))
        ax.scatter([p[0] for p in positions.values()],
                   [p[1] for p in positions.values()],
                   s=950, color="#e2e8f0", edgecolor="#334155", linewidth=1.4, zorder=3)
        for node, (x, y) in positions.items():
            ax.text(1.22 * x, 1.22 * y, node, ha="center", va="center",
                    fontsize=8.5, zorder=4)
        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.5, 1.4)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"F9 Matching picture: C's chosen pairs in the {gender.lower()} pool "
                     f"(top {len(pool)} pairs)", fontsize=12.5)
        ax.text(0, -1.36, "Nodes = students; edges = pairs chosen by C (max-weight "
                "matching); line width and label show c_ij.",
                ha="center", va="bottom", fontsize=8.5, color="#475569")
    if chosen.empty:
        ax.set_title("F9 Matching picture: C's chosen pairs", fontsize=12.5)
    return _save(fig, out_dir, "F9_matching")


# ---------------------------------------------------------------------------
# F10: clusters
# ---------------------------------------------------------------------------

def _f10_clusters(tables, summary, out_dir):
    clusters = tables["clusters"]
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    if clusters.empty:
        _placeholder(ax, "clusters.csv is missing or empty")
    else:
        labels = clusters["cluster"].astype(str).tolist()
        colours = _cluster_colours(labels)
        for cluster in sorted(colours, key=lambda s: (s.split(":")[0], int(s.split(":")[1]))):
            mask = clusters["cluster"].astype(str) == cluster
            sub = clusters[mask]
            gender = cluster.split(":")[0]
            for _, row in sub.iterrows():
                ax.scatter(row["pc1"], row["pc2"], s=42, marker=GENDER_MARKERS.get(gender, "o"),
                           color=colours[cluster], edgecolor="white", linewidth=0.5,
                           alpha=0.9, zorder=3)
        ax.set_xlabel("Principal component 1 (standardised lifestyle answers)")
        ax.set_ylabel("Principal component 2 (standardised lifestyle answers)")
        ax.set_title("F10 Approach B's K-Means clusters in 2-D "
                     "(PCA of the 9 lifestyle features)")
        handles = [Patch(facecolor=colours[c], edgecolor="white", label=c)
                   for c in sorted(colours, key=lambda s: (s.split(":")[0], int(s.split(":")[1])))]
        handles += [Line2D([], [], marker=marker, linestyle="none", color="#475569",
                           markersize=7, label=gender)
                    for gender, marker in GENDER_MARKERS.items()
                    if gender in set(str(s).split(":")[0] for s in labels)]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  fontsize=8.5, title="Cluster / gender", title_fontsize=9)
        ax.text(0.01, 0.02, "Clusters are fitted per gender; the PCA projection is shared.",
                transform=ax.transAxes, fontsize=8.5, color="#475569")
    return _save(fig, out_dir, "F10_clusters")


# ---------------------------------------------------------------------------
# F11: learned weights (supervised learning from the profile ratings)
# ---------------------------------------------------------------------------

def _f11_learned_weights(tables, summary, out_dir):
    weights = tables["learned_weights"]
    cv = tables["learned_cv"]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    if weights.empty:
        _placeholder(ax, "learned_weights.csv is missing or empty.\n"
                         "Run `python -m roommate.evaluate ... --tag fake` first.")
    else:
        tab = weights.iloc[::-1].reset_index(drop=True)  # largest weight at the top
        y = np.arange(len(tab))
        learned = tab["learned_weight"].to_numpy(dtype=float)
        low = tab["low_90"].to_numpy(dtype=float)
        high = tab["high_90"].to_numpy(dtype=float)
        equal = tab["equal_weight"].to_numpy(dtype=float)
        ax.barh(y, learned, height=0.62, color="#b07aa1", label="learned weight")
        ax.errorbar(learned, y,
                    xerr=[np.clip(learned - low, 0, None), np.clip(high - learned, 0, None)],
                    fmt="none", ecolor="#334155", elinewidth=1.3, capsize=3,
                    label="90% bootstrap range")
        ax.scatter(equal, y, marker="|", s=150, color="#111827", zorder=4,
                   label="equal weight (1/9)")
        ax.set_yticks(y, tab["question"].tolist())
        ax.set_xlabel("Weight w_k in the pair score c_ij")
        ax.set_xlim(0, max(float(high.max()), float(equal.max())) * 1.15)
        ax.set_title("F11 What matters to students: learned weights "
                     "with 90% bootstrap range")
        cvs = summary.get("learned", {}).get("cv_summary", {}) if isinstance(summary, dict) else {}
        if not cv.empty:
            cvs = {"spearman_learned_mean": float(cv["spearman_learned"].mean()),
                   "spearman_equal_mean": float(cv["spearman_equal"].mean()),
                   "learned_better_share": float((cv["spearman_learned"] > cv["spearman_equal"]).mean()),
                   "folds": int(len(cv))}
        if cvs:
            note = (f"Held-out Spearman with the ratings (5-fold x 5 repeats, grouped by "
                    f"respondent, {int(cvs['folds'])} folds): learned "
                    f"{cvs['spearman_learned_mean']:.3f} vs equal "
                    f"{cvs['spearman_equal_mean']:.3f}; learned better in "
                    f"{cvs['learned_better_share']:.0%} of folds.")
            ax.text(0.5, -0.17, note, transform=ax.transAxes, ha="center", va="top",
                    fontsize=8.5, color="#475569")
        ax.text(0.5, -0.28, "Bars = weights fitted on all respondents (non-negative least "
                "squares); whiskers = 90% range over respondents resampled with replacement.",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.0, color="#475569")
        ax.legend(loc="lower right", fontsize=8.5)
    return _save(fig, out_dir, "F11_learned_weights")


# ---------------------------------------------------------------------------
# F12: roommate types
# ---------------------------------------------------------------------------

def _f12_roommate_types(tables, summary, out_dir):
    types = tables["roommate_types"]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    if types.empty:
        _placeholder(ax, "roommate_types.csv is missing or empty.\n"
                         "Run `python -m roommate.evaluate ... --tag fake` first.")
    else:
        tab = types.sort_values("students", ascending=False).reset_index(drop=True)
        columns = [name for name in S.FEATURE_NAMES if name in tab.columns]
        means = tab[columns].to_numpy(dtype=float)
        # Colour = how far each type is from the average student, in answer points on a
        # 1-5 scale (temperature's 1-3 scale is stretched to match). Comparing types only
        # with each other would paint every cell fully red or blue when there are 2 types,
        # making a 0.3-point difference look as strong as a 2-point one.
        sizes = tab["students"].to_numpy(dtype=float)
        overall = (means * sizes[:, None]).sum(axis=0) / sizes.sum()
        span = np.array([S.FEATURES[c][3] - S.FEATURES[c][2] for c in columns], dtype=float)
        z = (means - overall) * (4.0 / span)
        limit = max(abs(float(np.nanmin(z))), abs(float(np.nanmax(z))), 1.0)
        ax.grid(False)
        image = ax.imshow(z, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(columns)),
                      [S.FEATURE_LABELS[c] for c in columns], rotation=30, ha="right")
        ylabels = [f"Type {int(t)} (n={int(n)})\n{str(d)[:58]}"
                   for t, n, d in zip(tab["type"], tab["students"], tab["description"])]
        ax.set_yticks(range(len(tab)), ylabels)
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                ax.text(j, i, f"{means[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(z[i, j]) > 0.65 * limit else "#1f2937")
        colourbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
        colourbar.set_label("difference from the average student\n(answer points, 1-5 scale)")
        ax.set_title("F12 Roommate types found by K-Means "
                     "(mean lifestyle answer per type)")
        ax.text(0.5, -0.3, "K-Means on the 9 lifestyle answers; each type is named by the "
                "answers that differ most from the average student.",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#475569")
    return _save(fig, out_dir, "F12_roommate_types")


# ---------------------------------------------------------------------------
# F13: unusual responses (Isolation Forest)
# ---------------------------------------------------------------------------

def _f13_unusual_responses(tables, summary, out_dir):
    unusual = tables["unusual"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    if unusual.empty:
        _placeholder(ax, "unusual.csv is missing or empty.\n"
                         "Run `python -m roommate.evaluate ... --tag fake` first.")
    else:
        score = unusual["anomaly_score"].to_numpy(dtype=float)
        flagged = unusual["unusual"].to_numpy(dtype=bool)
        traps = unusual["failed_trap"].to_numpy(dtype=bool)
        rng = np.random.default_rng(0)
        jitter = rng.uniform(0.0, 1.0, len(score))
        normal = ~flagged & ~traps
        ax.scatter(score[normal], jitter[normal], s=18, color="#cbd5e1", alpha=0.8,
                   linewidths=0, label="normal response")
        ax.scatter(score[flagged & ~traps], jitter[flagged & ~traps], s=55,
                   facecolor="none", edgecolor="#b07aa1", linewidth=1.4,
                   label="flagged unusual")
        ax.scatter(score[traps], jitter[traps], s=48, marker="x", color="#b91c1c",
                   linewidth=1.6, label="failed a trap question")
        if flagged.any():
            cut = float(score[flagged].min())
            ax.axvline(cut, linestyle="--", color="#b07aa1", linewidth=1.2)
            ax.text(cut, 1.02, "lowest flagged score", ha="center", va="bottom",
                    fontsize=8, color="#b07aa1")
        ax.set_xlabel("Isolation Forest anomaly score (higher = more unusual)")
        ax.set_ylabel("Respondents (random jitter)")
        ax.set_yticks([])
        ax.set_ylim(-0.05, 1.12)
        ax.set_title("F13 Unusual responses: Isolation Forest score "
                     "with trap failures highlighted")
        info = summary.get("unusual", {}) if isinstance(summary, dict) else {}
        n = int(info.get("responses", len(score)))
        flagged_n = int(info.get("flagged_unusual", int(flagged.sum())))
        traps_n = int(info.get("failed_traps", int(traps.sum())))
        caught = int(info.get("traps_also_flagged", 0))
        note = (f"{n} consented responses; {flagged_n} flagged unusual; {traps_n} failed a "
                f"trap question and {caught} of those were also flagged.")
        ax.text(0.5, -0.2, note, transform=ax.transAxes, ha="center", va="top",
                fontsize=8.5, color="#475569")
        ax.text(0.5, -0.3, "The flags never remove anyone from the main results; they are "
                "reported and used in one extra comparison.",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.0, color="#475569")
        ax.legend(loc="upper left", fontsize=8.5)
    return _save(fig, out_dir, "F13_unusual_responses")


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def draw_all(results_dir, out_dir, threshold=None):
    """Draw F1-F13 from results_dir into out_dir.

    Returns 14 paths: the 13 PNGs plus the combined PDF (all_figures.pdf).
    `threshold` overrides the good-pair line for the figure marks and the measures
    recomputed from the saved pair scores (default: the value saved by evaluate).
    """
    global _PDF_PAGES
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    _require_results(results_dir, "data/raw/responses.csv")

    tables = {name: _read_csv(results_dir / f"{name}.csv")
              for name in ("cleaning", "cohort", "main_comparison", "ablations",
                           "ablation_pairs", "pairs", "ratings_long", "simulated",
                           "clusters", "learned_weights", "learned_cv",
                           "roommate_types", "unusual")}
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    saved_threshold = float(summary.get("threshold", 0.7))
    summary = {**summary, "threshold": saved_threshold if threshold is None else float(threshold)}

    out_dir.mkdir(parents=True, exist_ok=True)
    # Older versions wrote one PDF per figure; remove those so only the combined
    # PDF remains.
    for stale in out_dir.glob("F*.pdf"):
        stale.unlink()

    pdf_path = out_dir / "all_figures.pdf"
    paths = []
    with PdfPages(pdf_path) as pages:
        _PDF_PAGES = pages
        try:
            for draw in (_f1_workflow, _f2_who_answered, _f3_lifestyle_spread,
                         _f4_main_comparison, _f5_pair_scores, _f6_ratings,
                         _f7_ablations, _f8_speed, _f9_matching, _f10_clusters,
                         _f11_learned_weights, _f12_roommate_types, _f13_unusual_responses):
                paths.extend(draw(tables, summary, out_dir))
        finally:
            _PDF_PAGES = None
    paths.append(pdf_path)
    return paths


def main():
    """Command line entry point: python -m roommate.figures --tag fake."""
    ap = argparse.ArgumentParser(description="Draw figures F1-F13 from the saved evaluation tables.")
    ap.add_argument("--tag", default="fake", help="read results/<tag>/, write figures/<tag>/")
    ap.add_argument("--results", default=None,
                    help="results folder (default: results/<tag>)")
    ap.add_argument("--out", default=None,
                    help="output folder (default: figures/<tag>)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="good-pair threshold for the figure marks (default: the value "
                         "saved by `roommate.evaluate`)")
    args = ap.parse_args()

    results_dir = Path(args.results) if args.results else Path("results") / args.tag
    out_dir = Path(args.out) if args.out else Path("figures") / args.tag
    paths = draw_all(results_dir, out_dir, threshold=args.threshold)
    print(f"Wrote {len(paths)} files to {out_dir}:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
