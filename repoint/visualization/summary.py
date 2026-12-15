"""One compact loss curve and full-test metric table, rendered without Torch."""
from __future__ import annotations
import io
import json
import math
from pathlib import Path


def metric_table(metrics):
    """Validate full-test coverage and return display labels and values."""
    if metrics.get("status") != "complete" or metrics.get("full_test") is not True:
        raise ValueError("Completed full-test metrics are required")
    count = metrics.get("samples")
    if type(count) is not int or count < 1:
        raise ValueError("A positive full-test sample count is required")
    conditions = metrics.get("conditions")
    if not isinstance(conditions, dict) or not all(isinstance(v, dict) for v in conditions.values()):
        raise ValueError("Metrics conditions must be objects")
    generated = "original_" + str(metrics.get("steps"))
    if generated not in conditions:
        raise ValueError("Missing generated condition: " + generated)
    body_keys = ("mpjpe_mm", "pa_mpjpe_mm", "mve_mm")
    body = any(any(k in c.get("mean", {}) for k in body_keys) for c in conditions.values())
    labels = ["MPJPE / mm", "PA-MPJPE / mm", "MVE / mm"] if body else []
    has_chamfer = any("chamfer_mm" in c.get("point_cloud_diagnostics", {}) for c in conditions.values())
    has_scale = any("centered_rms_ratio_pred_over_gt" in c.get("point_cloud_diagnostics", {}) for c in conditions.values())
    if has_chamfer:
        labels.append("Chamfer / mm")
    if has_scale:
        labels.append("RMS ratio")
    if not labels:
        raise ValueError("Generated point-cloud metrics are missing")
    rows, row_labels = [], []
    for key, label in (("clean", "Clean"), ("original_input", "Input"), (generated, "Bridge")):
        if key not in conditions:
            continue
        condition = conditions[key]
        if condition.get("samples") != count:
            raise ValueError("Condition does not cover the full test set: " + key)
        values = [condition.get("mean", {}).get(k) for k in body_keys] if body else []
        if body and any(v is None for v in values):
            raise ValueError("Missing finite body metrics for " + key)
        diagnostics = condition.get("point_cloud_diagnostics", {})
        diagnostic_keys = ([] if not has_chamfer else ["chamfer_mm"]) + ([] if not has_scale else ["centered_rms_ratio_pred_over_gt"])
        for name in diagnostic_keys:
            value = diagnostics.get(name)
            values.append(value.get("mean") if isinstance(value, dict) else value)
        if not body and all(v is None for v in values):
            raise ValueError("Missing point-cloud metrics for " + key)
        display = []
        for column, value in zip(labels, values):
            if value is None:
                display.append("—")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Missing finite metric for " + key)
            else:
                display.append(f"{value:.3f}" if column == "RMS ratio" else f"{value:.2f}")
        rows.append(display)
        row_labels.append(label)
    return labels, row_labels, rows


def training_summary_png(epoch_metrics, *, test_metrics=None, title="PointDenoiser", adaptation=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frozen = isinstance(adaptation, dict) and adaptation.get("mode") == "frozen"
    if frozen and epoch_metrics:
        raise ValueError("Frozen zero-update evaluation must not contain training loss records")
    table_data = metric_table(test_metrics) if test_metrics is not None else None
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        figure, axes = plt.subplots(1, 2, figsize=(14, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1, 1.4]})
        try:
            regressor_training = any("train_regressor_loss" in row for row in epoch_metrics)
            points = [(row["epoch"], row.get("train_regressor_loss") if regressor_training
                       else row.get("train_bridge_loss", row.get("train_v_loss"))) for row in epoch_metrics]
            points = [(epoch, value) for epoch, value in points if value is not None]
            if frozen:
                axes[0].axis("off")
                axes[0].set_title("Frozen pretrained Bridge")
                axes[0].text(.5, .5, "No training performed\n0 optimizer updates", ha="center", va="center", transform=axes[0].transAxes)
            elif points:
                epochs, values = zip(*points)
                if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                    raise ValueError("Training loss must be finite")
                axes[0].plot(epochs, values, color="#245a92", linewidth=1.7)
                if all(v > 0 for v in values):
                    axes[0].set_yscale("log")
            else:
                axes[0].text(.5, .5, "Training loss unavailable", ha="center", va="center", transform=axes[0].transAxes)
            if not frozen:
                axes[0].set(title="Regressor training loss" if regressor_training else "Training loss",
                            xlabel="Epoch", ylabel="Regressor loss" if regressor_training else "Bridge loss")
                axes[0].grid(alpha=.2)
                axes[0].spines[["top", "right"]].set_visible(False)
            axes[1].axis("off")
            if table_data is None:
                axes[1].set_title("Test metrics")
                axes[1].text(.5, .5, "Pending full-test inference", ha="center", va="center", transform=axes[1].transAxes)
            else:
                labels, row_labels, rows = table_data
                axes[1].set_title(f"Test metrics · n={test_metrics['samples']:,} · {test_metrics['steps']} DDPM steps")
                table = axes[1].table(cellText=rows, rowLabels=row_labels, colLabels=labels, cellLoc="center", loc="center")
                table.auto_set_font_size(False)
                table.set_fontsize(9)
                table.scale(1, 2)
                for (row, col), cell in table.get_celld().items():
                    cell.set_edgecolor("#dbe3eb")
                    cell.set_linewidth(.5)
                    if row == 0:
                        cell.set_facecolor("#eef3f8")
            figure.suptitle(title, fontsize=13)
            stream = io.BytesIO()
            metadata = {"Title": title, "Description": json.dumps({"summary_version": 2, "full_test": test_metrics is not None, "test_metrics": test_metrics, "adaptation": adaptation}, sort_keys=True)}
            figure.savefig(stream, format="png", dpi=140, metadata=metadata)
            return stream.getvalue()
        finally:
            plt.close(figure)


def save_training_summary(path, epoch_metrics, *, test_metrics=None, title="PointDenoiser", adaptation=None):
    path = Path(path)
    data = training_summary_png(epoch_metrics, test_metrics=test_metrics, title=title, adaptation=adaptation)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
