import argparse
import csv
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run an optimized comparison sweep for the study pathway hybrid bundle and "
            "package the results into a fresh output folder."
        )
    )
    parser.add_argument(
        "--csv-path",
        default=r"D:\codex\mythesis\dataset.csv",
        help="Path to the input CSV dataset.",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Optional root directory for the fresh results folder. Defaults to the bundle folder.",
    )
    parser.add_argument(
        "--folder-name",
        default=None,
        help=(
            "Optional explicit folder name. Defaults to "
            "'run_all_hybrid_models_optimized_YYYY-MM-DD_HHMMSS'."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.15)
    return parser.parse_args()


def run_command(command, workdir: Path) -> None:
    print("Running command:")
    print(" ".join(str(part) for part in command))
    subprocess.run(command, cwd=str(workdir), check=True)


def load_best_family(comparison_csv: Path) -> Optional[Dict[str, str]]:
    if not comparison_csv.exists():
        return None

    with comparison_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        completed_rows = [row for row in reader if row.get("status") == "completed"]

    if not completed_rows:
        return None

    def sort_key(row: Dict[str, str]):
        def parse_float(value: Optional[str]) -> float:
            if value in (None, "", "None"):
                return float("-inf")
            return float(value)

        return (
            parse_float(row.get("test_accuracy")),
            parse_float(row.get("test_macro_f1")),
        )

    return max(completed_rows, key=sort_key)


def safe_copy(source: Path, destination: Path) -> None:
    if source.exists():
        shutil.copy2(source, destination)


def write_run_notes(output_dir: Path, best_row: Optional[Dict[str, str]]) -> None:
    lines = [
        "# Optimized Hybrid Run Notes",
        "",
        "This folder contains a fresh optimized rerun of the study pathway hybrid pipeline.",
        "",
        "## Included Artifacts",
        "",
        "- Per-model subfolders with training history, confusion matrix, tables, and metrics JSON.",
        "- Top-level model comparison table (`model_family_comparison.csv/.md/.json`).",
        "- Top-level comparison graph, CV boxplot, and metrics heatmap.",
        "- Convenience copies of the best family's key plots at the root level.",
        "",
    ]

    if best_row is None:
        lines.extend(
            [
                "## Best Model",
                "",
                "No completed model rows were found in `model_family_comparison.csv`.",
                "",
            ]
        )
    else:
        best_family = best_row["model_family"]
        accuracy = best_row.get("test_accuracy", "")
        macro_f1 = best_row.get("test_macro_f1", "")
        lines.extend(
            [
                "## Best Model",
                "",
                f"- Best family by test accuracy: `{best_family}`",
                f"- Test accuracy: `{accuracy}`",
                f"- Test macro-F1: `{macro_f1}`",
                "- Requested target accuracy was `> 0.90`; this note records the actual best value achieved under the clean evaluation pipeline.",
                "",
            ]
        )

    (output_dir / "optimized_run_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    bundle_dir = Path(__file__).resolve().parent
    output_root = Path(args.output_root) if args.output_root else bundle_dir
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    folder_name = args.folder_name or f"run_all_hybrid_models_optimized_{timestamp}"
    output_dir = output_root / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)

    runner_script = bundle_dir / "run_all_hybrid_models.py"
    packager_script = bundle_dir / "generate_hybrid_result_package.py"

    runner_command = [
        sys.executable,
        str(runner_script),
        "--csv-path",
        args.csv_path,
        "--output-dir",
        str(output_dir),
        "--seed",
        str(args.seed),
        "--test-size",
        str(args.test_size),
        "--val-size",
        str(args.val_size),
        "--min-class-samples",
        "2",
        "--batch-size",
        "64",
        "--epochs",
        "40",
        "--learning-rate",
        "0.0005",
        "--weight-decay",
        "0.001",
        "--optimizer",
        "adamw",
        "--momentum",
        "0.9",
        "--scheduler",
        "plateau",
        "--scheduler-factor",
        "0.5",
        "--scheduler-patience",
        "4",
        "--scheduler-eta-min",
        "0.000001",
        "--early-stopping-patience",
        "8",
        "--grad-clip",
        "1.0",
        "--static-hid-dim",
        "256",
        "--static-out-dim",
        "128",
        "--static-dropout",
        "0.1",
        "--static-n-layers",
        "2",
        "--static-use-batchnorm",
        "--temporal-hid-dim",
        "128",
        "--temporal-kernel-size",
        "2",
        "--temporal-n-blocks",
        "3",
        "--temporal-dropout",
        "0.1",
        "--temporal-recurrent-type",
        "GRU",
        "--temporal-use-batchnorm",
        "--temporal-use-layernorm",
        "--classifier-hid-dim",
        "128",
        "--classifier-n-layers",
        "2",
        "--classifier-use-batchnorm",
        "--transformer-layers",
        "3",
        "--transformer-heads",
        "4",
        "--transformer-dropout",
        "0.1",
        "--fm-embed-dim",
        "64",
        "--xgb-num-boost-round",
        "400",
        "--run-xgboost",
        "--run-cross-validation",
        "--cv-folds",
        str(args.cv_folds),
        "--final-retrain-val-size",
        "0.1",
    ]
    run_command(runner_command, bundle_dir)

    packager_command = [
        sys.executable,
        str(packager_script),
        "--root-dir",
        str(output_dir),
    ]
    run_command(packager_command, bundle_dir)

    best_row = load_best_family(output_dir / "model_family_comparison.csv")
    if best_row is not None:
        best_family_dir = output_dir / best_row["model_family"]
        safe_copy(
            best_family_dir / "hybrid_confusion_matrix.png",
            output_dir / "best_model_confusion_matrix.png",
        )
        safe_copy(
            best_family_dir / "training_history.png",
            output_dir / "best_model_training_history.png",
        )
        safe_copy(
            best_family_dir / "classification_report.txt",
            output_dir / "best_model_classification_report.txt",
        )
        safe_copy(
            best_family_dir / "final_evaluation_summary.csv",
            output_dir / "best_model_final_evaluation_summary.csv",
        )
        safe_copy(
            best_family_dir / "final_evaluation_summary.md",
            output_dir / "best_model_final_evaluation_summary.md",
        )

    write_run_notes(output_dir, best_row)
    print()
    print(f"Optimized run complete. Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
