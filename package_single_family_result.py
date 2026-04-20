import argparse
import json
import shutil
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package a completed single-family hybrid run into a clean result folder."
    )
    parser.add_argument("--source-dir", required=True, help="Completed model family result directory.")
    parser.add_argument("--output-dir", required=True, help="Destination folder for the curated package.")
    parser.add_argument(
        "--family-name",
        default="hybrid_tcn_lstm",
        help="Label to use for the completed hybrid family.",
    )
    return parser.parse_args()


def dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        rendered: List[str] = []
        for col in df.columns:
            value = row[col]
            if pd.isna(value):
                rendered.append("")
            elif isinstance(value, float):
                rendered.append(f"{value:.4f}")
            else:
                rendered.append(str(value))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    for item in source_dir.iterdir():
        destination = output_dir / item.name
        if item.is_file():
            shutil.copy2(item, destination)

    metrics_path = source_dir / "metrics_summary.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    hybrid_metrics = metrics["hybrid_metrics"]
    xgb_metrics = metrics.get("xgboost_metrics") or {}

    comparison_df = pd.DataFrame(
        [
            {
                "model": args.family_name,
                "test_accuracy": hybrid_metrics["test_accuracy"],
                "test_macro_f1": hybrid_metrics["test_macro_f1"],
                "type": "hybrid",
            },
            {
                "model": "xgboost_baseline",
                "test_accuracy": xgb_metrics.get("test_accuracy"),
                "test_macro_f1": xgb_metrics.get("test_macro_f1"),
                "type": "baseline",
            },
        ]
    )

    comparison_df.to_csv(output_dir / "model_comparison_table.csv", index=False)
    comparison_df.to_json(
        output_dir / "model_comparison_table.json",
        orient="records",
        indent=2,
    )
    markdown_lines = [
        "# Model Comparison Table",
        "",
        "Comparison between the optimized hybrid family and the XGBoost baseline produced in the same rerun.",
        "",
        dataframe_to_markdown_table(comparison_df),
        "",
    ]
    (output_dir / "model_comparison_table.md").write_text(
        "\n".join(markdown_lines),
        encoding="utf-8",
    )

    plot_df = comparison_df.copy()
    metric_cols = ["test_accuracy", "test_macro_f1"]

    plt.figure(figsize=(8, 4.8))
    sns.heatmap(
        plot_df.set_index("model")[metric_cols],
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
    )
    plt.title("Optimized Run Metrics Heatmap")
    plt.xlabel("Metric")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison_heatmap.png", dpi=220)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(data=plot_df, x="model", y="test_accuracy", hue="model", dodge=False, legend=False, ax=axes[0], palette="Blues_d")
    axes[0].set_title("Test Accuracy")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.0, 1.0)
    for patch in axes[0].patches:
        height = patch.get_height()
        axes[0].annotate(
            f"{height:.3f}",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 4),
            textcoords="offset points",
        )

    sns.barplot(data=plot_df, x="model", y="test_macro_f1", hue="model", dodge=False, legend=False, ax=axes[1], palette="Greens_d")
    axes[1].set_title("Test Macro-F1")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.0)
    for patch in axes[1].patches:
        height = patch.get_height()
        axes[1].annotate(
            f"{height:.3f}",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 4),
            textcoords="offset points",
        )

    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison_bar.png", dpi=220)
    plt.close(fig)

    shutil.copy2(source_dir / "hybrid_confusion_matrix.png", output_dir / "best_model_confusion_matrix.png")
    if (source_dir / "xgboost_confusion_matrix.png").exists():
        shutil.copy2(
            source_dir / "xgboost_confusion_matrix.png",
            output_dir / "baseline_xgboost_confusion_matrix.png",
        )
    if (source_dir / "training_history.png").exists():
        shutil.copy2(source_dir / "training_history.png", output_dir / "best_model_training_history.png")

    summary_lines = [
        "# Optimized Single-Family Result Summary",
        "",
        f"- Hybrid family: `{args.family_name}`",
        f"- Hybrid test accuracy: `{hybrid_metrics['test_accuracy']:.4f}`",
        f"- Hybrid test macro-F1: `{hybrid_metrics['test_macro_f1']:.4f}`",
        f"- XGBoost baseline accuracy: `{xgb_metrics.get('test_accuracy', float('nan')):.4f}`",
        f"- XGBoost baseline macro-F1: `{xgb_metrics.get('test_macro_f1', float('nan')):.4f}`",
        "- Requested goal was accuracy greater than `0.90`; this package reports the best completed clean rerun metrics actually achieved.",
        "",
        "## Main files",
        "",
        "- `best_model_confusion_matrix.png`",
        "- `baseline_xgboost_confusion_matrix.png`",
        "- `best_model_training_history.png`",
        "- `model_comparison_heatmap.png`",
        "- `model_comparison_bar.png`",
        "- `model_comparison_table.csv` / `.md` / `.json`",
        "- original training artifacts copied from the completed rerun",
        "",
    ]
    (output_dir / "result_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
