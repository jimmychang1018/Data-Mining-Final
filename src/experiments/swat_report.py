import csv
from pathlib import Path

from src.step4.evaluation import compare_with_paper

from .swat_latex import write_latex

PAPER_TABLE = Path(__file__).resolve().parents[2] / "docs" / "paper_table1.csv"


def write_paper_comparison(v0, v1, path):
    metrics = ("precision", "recall", "f1")
    reference = next(row for row in compare_with_paper(v0, PAPER_TABLE, "SWaT")
                     if row["paper_method"] == "TOPOMA")
    paper = {metric: reference[f"paper_{metric}"] for metric in metrics}
    csv_rows = [dict(source="paper_table_1", setting="TOPOMA (published)", **paper)]
    for row in (v0, v1):
        csv_rows.append(dict(source="local_experiment", setting=f"TOPOMA {row['version']} (full updates)",
                             **{metric: row[metric] for metric in metrics},
                             fp=row["fp"], fn=row["fn"],
                             **{f"delta_{metric}_vs_paper": row[metric] - paper[metric]
                                for metric in metrics}))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[1]))
        writer.writeheader()
        writer.writerows(csv_rows)
    return paper


def sensitivity_points(rows, group, version, anchor):
    ref_weight = .5 if group == "warmup_points" else 1
    points = {}
    for row in rows:
        if row["version"] != version:
            continue
        if row["group"] == group:
            setting = ((row["alpha_mean"], row["alpha_variance"])
                       if group == "threshold_alpha" else row["value"])
            points[setting] = row
        elif row["group"] == "anomaly_update_weight" and row["value"] == ref_weight:
            points[anchor] = row
    for setting, row in sorted(points.items()):
        if group == "threshold_alpha":
            mean, variance = setting
            label = str(mean) if mean == variance else f"({mean}, {variance})"
        else:
            label = str(setting)
        yield label, row


def write_report(rows, anchors, fixed, verified, path, *, latex=False):
    def select(group, version, value=None):
        return [r for r in rows if r["group"] == group and r["version"] == version
                and (value is None or r["value"] == value)]

    v0, v1 = (select("anomaly_update_weight", v, 1)[0] for v in ("v0", "v1"))
    zero_v0, zero_v1 = (select("anomaly_update_weight", v, 0)[0] for v in ("v0", "v1"))
    metrics = ("precision", "recall", "f1")
    paper = write_paper_comparison(v0, v1, path.with_name("paper_comparison.csv"))
    best = {v: max(select("anomaly_update_weight", v), key=lambda r: r["f1"]) for v in ("v0", "v1")}
    lines = [
        "# Experiments",
        "",
        "## Experimental setup",
        "",
        f"We evaluate TOPOMA on the official SWaT test stream using two normal reference sets. "
        f"Normal v0 contains {v0['train_rows']:,} rows. Normal v1 contains {v1['train_rows']:,} rows "
        "and is exactly v0 after removing the first 1,800 rows (30 minutes). We verified equality "
        "of the two raw test arrays, timestamps, and labels before running the experiments.",
        "",
        f"The reference setting uses a history length of {fixed['history_size']}, threshold "
        f"probability {fixed['probability']:g}, projection retention {fixed['alpha']:g}, "
        f"threshold mean and variance retention {fixed['alpha_mean']:g} and "
        f"{fixed['alpha_variance']:g}, score norm `{fixed['norm']}`, and ridge epsilon "
        f"{fixed['epsilon']:g}. At the reference block size of {anchors['downsample']} raw rows, "
        f"each run evaluates {v0['samples']:,} points. Test blocks use the sensor median and "
        "majority label, with ties assigned to normal and incomplete blocks dropped. "
        "The normal reference set supplies the standardization statistics.",
        "",
        "We report point-wise precision, recall, F1, and the fraction of normal points "
        "flagged as anomalies (FPR). All evaluated points, including warmup points, contribute "
        "to these metrics. We checked the recalculated predictions, scores, and thresholds "
        f"against {verified} saved v0 results.",
        "",
        "## Comparison with the original TOPOMA results",
        "",
        "| TOPOMA result (SWaT) | Precision | Recall | F1 | FP | FN |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Paper (Table 1) | {paper['precision']:.4f} | {paper['recall']:.4f} | "
        f"{paper['f1']:.2f} | -- | -- |",
    ]
    for row in (v0, v1):
        lines.append(f"| Local {row['version']} (full updates) | {row['precision']:.4f} | {row['recall']:.4f} | "
                     f"{row['f1']:.4f} | {row['fp']:,} | {row['fn']:,} |")
    lines.extend([
        "",
        "The published SWaT row comes from Table 1 of the TOPOMA paper (PAKDD 2024). "
        "F1 is quoted to the published precision, and Table 1 does not report FP or FN.",
        "",
        f"Relative to the paper, local v0 differs by {v0['f1']-paper['f1']:+.4f} in F1, "
        f"{100*(v0['precision']-paper['precision']):+.2f} percentage points in precision, and "
        f"{100*(v0['recall']-paper['recall']):+.2f} percentage points in recall. Local v1 has "
        f"a recall gap of {100*(v1['recall']-paper['recall']):+.2f} percentage points. "
        "The exact match between the local and published data versions and evaluation protocols "
        "remains unverified.",
        "",
        f"Under full updates, changing to v1 changes recall by "
        f"{100*(v1['recall']-v0['recall']):+.2f} percentage points and F1 by "
        f"{v1['f1']-v0['f1']:+.4f}. The corresponding changes in FP and FN are "
        f"{v1['fp']-v0['fp']:+,d} and {v1['fn']-v0['fn']:+,d}.",
        "",
        "## Anomaly update weight",
        "",
        "We vary the multiplier *w* applied to the incoming score's weight in the threshold "
        "mean and variance updates. For a point predicted anomalous after 1,000 warmup points, "
        "the effective retention is `1 − (1 − alpha) × w`. Normal predictions and warmup "
        "points use full updates. Projection updates use the same rule for every weight. "
        "Weight 0 skips anomalous threshold updates, and weight 1 is the original full-update reference.",
        "",
        "| Weight | v0 P | v0 R | v0 F1 | v0 FPR | v1 P | v1 R | v1 F1 | v1 FPR |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in select("anomaly_update_weight", "v0"):
        other = select("anomaly_update_weight", "v1", row["value"])[0]
        scores = " | ".join(f"{r[m]:.4f}" for r in (row, other)
                            for m in ("precision", "recall", "f1", "false_positive_rate"))
        lines.append(f"| {row['value']:g} | {scores} |")
    lines.extend([
        "",
        f"The highest observed F1 in the weight sweep is {best['v0']['f1']:.4f} at "
        f"w = {best['v0']['value']:g} for v0 and {best['v1']['f1']:.4f} at "
        f"w = {best['v1']['value']:g} for v1. With w = 0, recall and false positive rate were "
        f"{zero_v0['recall']:.2%} and {zero_v0['false_positive_rate']:.2%} for v0, and "
        f"{zero_v1['recall']:.2%} and {zero_v1['false_positive_rate']:.2%} for v1.",
        "",
        "The dashed lines mark the published TOPOMA values for precision, recall, and F1. "
        "The star marks the published precision and recall in the trade-off plot. "
        "Table 1 does not report FPR.",
        "",
        "![Update-weight sensitivity](plots/anomaly_weight.png)",
        "",
        "![Precision and recall trade-off](plots/precision_recall_tradeoff.png)",
        "",
        "## Sensitivity to other settings",
        "",
        "Each experiment changes one setting from the full-update reference, except that the "
        "mean and variance retention coefficients are varied together. The warmup sweep keeps "
        "the anomaly multiplier at 0.5 and compares 2, 1,000, and 3,000 points.",
        "",
        "| Setting | Value | v0 P | v0 R | v0 F1 | v1 P | v1 R | v1 F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for group, anchor in anchors.items():
        if group == "anomaly_update_weight":
            continue
        other = dict(sensitivity_points(rows, group, "v1", anchor))
        for label, row in sensitivity_points(rows, group, "v0", anchor):
            scores = " | ".join(f"{r[m]:.4f}" for r in (row, other[label]) for m in metrics)
            lines.append(f"| {group} | {label} | {scores} |")
    tighter, looser = min(select("probability", "v1"), key=lambda r: r["value"]), max(
        select("probability", "v1"), key=lambda r: r["value"])
    short, long = sorted(select("warmup_points", "v1"), key=lambda r: r["value"])
    lines.extend([
        "",
        f"A larger threshold probability lowers the variance margin for fixed score moments. "
        f"For v1, recall is {tighter['recall']:.2%} at p = {tighter['value']:g} and "
        f"{looser['recall']:.2%} at p = {looser['value']:g}. The normal-point false positive "
        f"rate changes from {tighter['false_positive_rate']:.2%} to "
        f"{looser['false_positive_rate']:.2%}. With w = 0.5, v1 F1 changes from "
        f"{short['f1']:.4f} at {short['value']:,} warmup points to {long['f1']:.4f} "
        f"at {long['value']:,} points.",
        "",
        "![Sensitivity to model and preprocessing settings](plots/parameter_sensitivity.png)",
        "",
        "## Interpretation and limitations",
        "",
        "The sweep measures sensitivity on a single labeled SWaT test stream. The strongest "
        "observed settings are exploratory and require separate validation before selection for "
        "deployment or claims of generalization. Changing the downsampling block changes the "
        "evaluation time grid and can change the ground-truth labels through majority voting. "
        "Its results describe the combined effect of preprocessing and evaluation resolution.",
        "",
        "The complete metrics, confusion counts, effective run settings and source metadata "
        "are available in [metrics.csv](metrics.csv) and [sources.json](sources.json). "
        "The paper comparison and signed differences are in [paper_comparison.csv](paper_comparison.csv).",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if latex:
        write_latex(lines, path.with_suffix(".tex"))
    return paper
