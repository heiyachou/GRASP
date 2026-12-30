"""Generate new dyad-isolated splits; use the supplied files for exact replay."""
import argparse
from pathlib import Path

import numpy as np

from grasp.benchmark_statistics import Network_Statistic
from grasp.splits import train_val_test_set, Hard_Negative_Specific_train_test_val


def main(argv=None):
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", choices=["Specific", "Non-Specific", "STRING"], required=True)
    parser.add_argument("--data", required=True, help="Cell type, e.g. hESC")
    parser.add_argument("--num", type=int, choices=[500, 1000], default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--benchmark-root", type=Path, default=root / "Benchmark Datasets")
    parser.add_argument("--output-root", type=Path, default=root / "Data")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")
    benchmark = args.benchmark_root / f"{args.net} Dataset" / args.data / f"TFs+{args.num}"
    inputs = [benchmark / name for name in ("Label.csv", "Target.csv", "TF.csv")]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    targets = [args.output_root / args.net / f"{args.data} {args.num}" / f"sample{i + 1}" for i in range(args.samples)]
    for directory in targets:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Refusing to overwrite {directory}; choose a fresh --output-root")
    density = Network_Statistic(args.data, args.num, args.net)
    np.random.seed(args.seed)
    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
        outputs = [directory / name for name in ("Train_set.csv", "Validation_set.csv", "Test_set.csv")]
        if args.net == "Specific":
            Hard_Negative_Specific_train_test_val(*inputs, *outputs)
        else:
            train_val_test_set(*inputs, *outputs, density)
        print(directory)


if __name__ == "__main__":
    main()
