import random
import sys
from pathlib import Path

import numpy as np
import torch

from .config import build_config
from .data import Data
from .models.encoders import Encoder
from .models.hypergraph import TeacherHypergraphView
from .models.link_predictor import LinkPredictor
from .trainer import Trainer
import json


def parse_args(argv=None):


    return build_config(argv)


def set_seed(seed):


    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv=None):


    args = parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}. Choose a fresh --output-dir.")
    set_seed(args.seed)

    data = Data(args).load()
    args.input_dim = data.input_dim

    student = Encoder(args)
    teacher = Encoder(args)
    hyper_view = TeacherHypergraphView(args)
    predictor = LinkPredictor(args)

    trainer = Trainer(args, data, student, teacher, hyper_view, predictor)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n", encoding="utf-8")
    metrics = trainer.fit()
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    main()
