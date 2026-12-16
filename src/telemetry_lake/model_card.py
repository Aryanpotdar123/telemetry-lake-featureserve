"""Stage 4 — Generate Markdown model cards from experiment run dicts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def generate_model_card(run: dict, out_path: str) -> str:
    """Write a Markdown model card and return the path written.

    Args:
        run: A run dict from ExperimentStore.list_runs() or get_best_run().
        out_path: Filesystem path for the .md file.

    Returns:
        The out_path string.
    """
    metrics = json.loads(run.get("metrics_json", "{}"))
    params = json.loads(run.get("params_json", "{}"))
    target = params.get("target", run.get("target", "unknown"))
    ridge_lambda = params.get("ridge_lambda", run.get("ridge_lambda", "unknown"))

    lines: list[str] = []
    lines.append("# Model Card")
    lines.append("")
    lines.append(f"**Model Type:** Ridge Regression (closed-form)")
    lines.append(f"**Target:** {target}")
    lines.append(f"**Ridge Lambda:** {ridge_lambda}")
    lines.append(f"**Run ID:** {run.get('run_id', 'unknown')}")
    lines.append(f"**Experiment:** {run.get('experiment_name', 'unknown')}")
    lines.append(f"**Timestamp:** {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"**Status:** {run.get('status', 'unknown')}")
    lines.append("")

    # Metrics table
    lines.append("## Metrics")
    lines.append("")
    lines.append("| Split | RMSE | MAE | R^2 | N |")
    lines.append("|-------|------|-----|-----|---|")
    for split_name in ["train", "val", "test"]:
        split_metrics = metrics.get(split_name, {})
        rmse = split_metrics.get("rmse", "—")
        mae = split_metrics.get("mae", "—")
        r2 = split_metrics.get("r2", "—")
        n = split_metrics.get("n", "—")
        # Format floats
        rmse_s = f"{rmse:.6f}" if isinstance(rmse, float) else str(rmse)
        mae_s = f"{mae:.6f}" if isinstance(mae, float) else str(mae)
        r2_s = f"{r2:.6f}" if isinstance(r2, float) else str(r2)
        lines.append(f"| {split_name} | {rmse_s} | {mae_s} | {r2_s} | {n} |")
    lines.append("")

    # Dataset description
    lines.append("## Dataset")
    lines.append("")
    train_n = metrics.get("train", {}).get("n", "unknown")
    val_n = metrics.get("val", {}).get("n", "unknown")
    test_n = metrics.get("test", {}).get("n", "unknown")
    lines.append(f"- Train rows: {train_n}")
    lines.append(f"- Val rows: {val_n}")
    lines.append(f"- Test rows: {test_n}")
    lines.append(f"- Features: {len(params.get('feature_names', []))} numeric telemetry fields")
    lines.append("")

    # Leakage check
    leakage = params.get("leakage_violations", [])
    lines.append("## Leakage Check")
    lines.append("")
    if leakage:
        lines.append(f"**VIOLATIONS DETECTED:** {leakage}")
    else:
        lines.append("No leakage violations detected.")
    lines.append("")

    # Limitations
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Model is linear (ridge regression); may underfit complex relationships.")
    lines.append("- Trained on a small dataset; generalisation to unseen devices is unverified.")
    lines.append("- No cross-validation; single temporal split used.")
    lines.append("- Feature engineering limited to pre-computed window aggregates.")
    lines.append("- No uncertainty quantification (point predictions only).")
    lines.append("")

    content = "\n".join(lines)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(content, encoding="utf-8")
    return out_path
