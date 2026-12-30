import argparse
import json
from pathlib import Path
from typing import NamedTuple


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR


class ModelSettings(NamedTuple):
    edge_remove_pe: float
    bioaug_gamma: float
    contrast_beta: float
    contrast_tau: float
    teacher_momentum: float
    hyper_num: int
    hyper_layers: int
    loop: bool


MODEL_SETTINGS = {
    "ns1000": ModelSettings(0.1, 0.25, 0.15, 0.3, 0.995, 64, 2, True),
    "ns500": ModelSettings(0.5, 1.0, 0.15, 0.1, 0.98, 32, 2, False),
    "sp1000": ModelSettings(0.3, 1.0, 0.3, 0.3, 0.98, 64, 2, True),
    "sp500": ModelSettings(0.3, 1.0, 0.15, 0.3, 0.995, 32, 2, True),
    "str1000": ModelSettings(0.1, 0.25, 0.05, 0.1, 0.995, 32, 2, True),
    "str500": ModelSettings(0.3, 1.0, 0.15, 0.3, 0.995, 32, 2, True),
}


def project_path(*parts):
    return BASE_DIR.joinpath(*parts)


def data_path(*parts):
    return DATA_DIR.joinpath(*parts)


def build_config(argv=None):
    parser = argparse.ArgumentParser(description="GRASP", allow_abbrev=False, add_help=False)
    parser.add_argument("--help", action="help")


    parser.add_argument("-cell_type", type=str, default="hESC")
    parser.add_argument("-sample", type=str, default="sample1")
    parser.add_argument(
        "--split-data-root",
        type=Path,
        default=DATA_DIR / "Data",
        help="Root directory containing network/cell/sample split CSV files.",
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=DATA_DIR / "Benchmark Datasets",
        help="Root directory containing benchmark expression, TF, target, and label files.",
    )


    parser.add_argument("-seed", type=int, default=8)
    parser.add_argument("-device", default="cpu")
    parser.add_argument("--preset", choices=MODEL_SETTINGS, default="sp1000")
    parser.add_argument("--evaluation-mode", choices=["val_only", "final_test"], default="val_only")
    parser.add_argument("--output-dir", type=Path)
    for key in ("lr", "epochs", "pre_epochs", "batch_size"):
        parser.add_argument("-" + key, type=float if key == "lr" else int, default=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    preset = BASE_DIR / "configs" / f"{args.preset}.json"
    settings = json.loads(preset.read_text(encoding="utf-8"))
    allowed = {"net_type", "net_scale", "lr", "epochs", "pre_epochs", "batch_size",
               "alpha", "hidden_dim", "output_dim", "num_head"}
    if set(settings) != allowed:
        parser.error(f"Unexpected or missing preset fields: {sorted(set(settings) ^ allowed)}")
    settings.update(MODEL_SETTINGS[args.preset]._asdict())
    for key, value in settings.items():
        if key not in vars(args):
            setattr(args, key, value)

    for key in ("epochs", "pre_epochs", "batch_size", "hyper_num", "hyper_layers"):
        value = getattr(args, key)
        if type(value) is not int or value < 1:
            parser.error(f"{key} must be a positive integer")
    for key in ("lr", "contrast_beta", "contrast_tau", "bioaug_gamma"):
        if not 0 < getattr(args, key) < float("inf"):
            parser.error(f"{key} must be finite and positive")
    for key in ("edge_remove_pe", "teacher_momentum"):
        if not 0 < getattr(args, key) < 1:
            parser.error(f"{key} must be strictly between 0 and 1")

    args.benchmark_root = args.benchmark_root.resolve()
    args.benchmark_dir = args.benchmark_root.joinpath(
        args.net_type + " Dataset",
        args.cell_type,
        "TFs+" + str(args.net_scale),
    )
    args.exp_file = args.benchmark_dir / "BL--ExpressionData.csv"
    args.tf_file = args.benchmark_dir / "TF.csv"
    args.target_file = args.benchmark_dir / "Target.csv"
    args.label_file = args.benchmark_dir / "Label.csv"

    args.split_data_root = args.split_data_root.resolve()
    args.split_dir = args.split_data_root.joinpath(
        args.net_type,
        args.cell_type + " " + str(args.net_scale),
        args.sample,
    )
    args.train_file = args.split_dir / "Train_set.csv"
    args.val_file = args.split_dir / "Validation_set.csv"
    args.test_file = args.split_dir / "Test_set.csv"

    run_name = f"{args.net_type}_{args.net_scale}_{args.cell_type}_{args.sample}_seed{args.seed}_{args.evaluation_mode}"
    args.output_dir = (args.output_dir or BASE_DIR / "outputs" / run_name).resolve()
    args.model_path = args.output_dir / "model"
    args.result_path = args.output_dir / "results"
    args.input_dim = None

    return args
