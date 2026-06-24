from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chatbot_transformer.config import TrainingConfig
from chatbot_transformer.train import run_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-split", default="train[:300000]")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    config = TrainingConfig(train_split=args.dataset_split, epochs=args.epochs)
    run_training(config)


if __name__ == "__main__":
    main()

