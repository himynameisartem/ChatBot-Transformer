from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class TrainingConfig:
    embedding_dim: int = 256
    n_blocks: int = 4
    n_heads: int = 8
    max_len: int = 64
    batch_size: int = 32
    vocab_size: int = 15_000
    learning_rate: float = 3e-4
    epochs: int = 10
    train_split: str = "train[:300000]"
    dataset_name: str = "Den4ikAI/russian_dialogues"
    artifacts_dir: Path = Path("artifacts")
    checkpoints_dir: Path = Path("checkpoints")


SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[START]", "[END]"]

