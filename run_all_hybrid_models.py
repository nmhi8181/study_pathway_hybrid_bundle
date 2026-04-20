import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all hybrid model families using the cleaned study pathway pipeline."
    )
    parser.add_argument("--csv-path", required=True, help="Path to the input CSV dataset.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory. If omitted, the cleaned pipeline writes into the bundle folder.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--min-class-samples", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--optimizer",
        choices=("adamw", "adam", "sgd", "rmsprop"),
        default="adamw",
    )
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument(
        "--scheduler",
        choices=("none", "plateau", "cosine"),
        default="plateau",
    )
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--scheduler-patience", type=int, default=5)
    parser.add_argument("--scheduler-eta-min", type=float, default=1e-6)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--static-hid-dim", type=int, default=128)
    parser.add_argument("--static-out-dim", type=int, default=64)
    parser.add_argument("--static-dropout", type=float, default=0.2)
    parser.add_argument("--static-n-layers", type=int, default=1)
    parser.add_argument("--static-use-batchnorm", action="store_true")
    parser.add_argument("--temporal-hid-dim", type=int, default=64)
    parser.add_argument("--temporal-kernel-size", type=int, default=3)
    parser.add_argument("--temporal-n-blocks", type=int, default=2)
    parser.add_argument("--temporal-dropout", type=float, default=0.1)
    parser.add_argument(
        "--temporal-recurrent-type",
        choices=("LSTM", "GRU"),
        default="LSTM",
    )
    parser.add_argument("--temporal-use-batchnorm", action="store_true")
    parser.add_argument("--temporal-use-layernorm", action="store_true")
    parser.add_argument("--classifier-hid-dim", type=int, default=64)
    parser.add_argument("--classifier-n-layers", type=int, default=1)
    parser.add_argument("--classifier-use-batchnorm", action="store_true")
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-dropout", type=float, default=0.1)
    parser.add_argument("--fm-embed-dim", type=int, default=32)
    parser.add_argument("--xgb-num-boost-round", type=int, default=200)
    parser.add_argument("--run-xgboost", action="store_true")
    parser.add_argument("--run-fairness", action="store_true")
    parser.add_argument("--run-random-search", action="store_true")
    parser.add_argument("--random-search-iterations", type=int, default=10)
    parser.add_argument("--run-cross-validation", action="store_true")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--final-retrain-val-size", type=float, default=0.1)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle_dir = Path(__file__).resolve().parent
    pipeline_script = bundle_dir / "study_pathway_hybrid_clean.py"
    if not pipeline_script.exists():
        raise FileNotFoundError(f"Could not find cleaned pipeline script at {pipeline_script}")

    command = [
        sys.executable,
        str(pipeline_script),
        "--csv-path",
        args.csv_path,
        "--compare-model-families",
        "--seed",
        str(args.seed),
        "--test-size",
        str(args.test_size),
        "--val-size",
        str(args.val_size),
        "--min-class-samples",
        str(args.min_class_samples),
        "--batch-size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--optimizer",
        args.optimizer,
        "--momentum",
        str(args.momentum),
        "--scheduler",
        args.scheduler,
        "--scheduler-factor",
        str(args.scheduler_factor),
        "--scheduler-patience",
        str(args.scheduler_patience),
        "--scheduler-eta-min",
        str(args.scheduler_eta_min),
        "--early-stopping-patience",
        str(args.early_stopping_patience),
        "--grad-clip",
        str(args.grad_clip),
        "--static-hid-dim",
        str(args.static_hid_dim),
        "--static-out-dim",
        str(args.static_out_dim),
        "--static-dropout",
        str(args.static_dropout),
        "--static-n-layers",
        str(args.static_n_layers),
        "--temporal-hid-dim",
        str(args.temporal_hid_dim),
        "--temporal-kernel-size",
        str(args.temporal_kernel_size),
        "--temporal-n-blocks",
        str(args.temporal_n_blocks),
        "--temporal-dropout",
        str(args.temporal_dropout),
        "--temporal-recurrent-type",
        args.temporal_recurrent_type,
        "--classifier-hid-dim",
        str(args.classifier_hid_dim),
        "--classifier-n-layers",
        str(args.classifier_n_layers),
        "--transformer-layers",
        str(args.transformer_layers),
        "--transformer-heads",
        str(args.transformer_heads),
        "--transformer-dropout",
        str(args.transformer_dropout),
        "--fm-embed-dim",
        str(args.fm_embed_dim),
        "--xgb-num-boost-round",
        str(args.xgb_num_boost_round),
        "--final-retrain-val-size",
        str(args.final_retrain_val_size),
    ]

    if args.output_dir:
        command.extend(["--output-dir", args.output_dir])
    if args.static_use_batchnorm:
        command.append("--static-use-batchnorm")
    if args.temporal_use_batchnorm:
        command.append("--temporal-use-batchnorm")
    if args.temporal_use_layernorm:
        command.append("--temporal-use-layernorm")
    if args.classifier_use_batchnorm:
        command.append("--classifier-use-batchnorm")
    if args.run_xgboost:
        command.append("--run-xgboost")
    if args.run_fairness:
        command.append("--run-fairness")
    if args.run_random_search:
        command.extend(
            ["--run-random-search", "--random-search-iterations", str(args.random_search_iterations)]
        )
    if args.run_cross_validation:
        command.extend(["--run-cross-validation", "--cv-folds", str(args.cv_folds)])
    if args.no_plots:
        command.append("--no-plots")

    print("Running command:")
    print(" ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
