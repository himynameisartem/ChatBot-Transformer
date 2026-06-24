from __future__ import annotations

import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from torch.utils.data import Dataset

from .config import SPECIAL_TOKENS, TrainingConfig


def load_dialogue_split(config: TrainingConfig):
    dataset = load_dataset(config.dataset_name, split=config.train_split)
    dataset = dataset.filter(lambda row: row["relevance"] == 1)
    dataset = dataset.filter(lambda row: row["question"] is not None and row["answer"] is not None)
    return dataset


def split_dataset(dataset, validation_ratio: float = 0.1):
    split = dataset.train_test_split(test_size=validation_ratio, seed=42)
    return split["train"], split["test"]


def train_tokenizer(dataset, config: TrainingConfig) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(vocab_size=config.vocab_size, special_tokens=SPECIAL_TOKENS)

    def batch_iterator():
        for item in dataset:
            yield f'{item["question"]} {item["answer"]}'

    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)
    return tokenizer


class PreTokenizedDataset(Dataset):
    def __init__(self, tokenizer: Tokenizer, dataset, max_len: int):
        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.start_id = tokenizer.token_to_id("[START]")
        self.end_id = tokenizer.token_to_id("[END]")
        self.max_len = max_len
        self.data = []

        for item in dataset:
            q_ids = tokenizer.encode(item["question"]).ids
            a_ids = tokenizer.encode(item["answer"]).ids

            encoder_input = (q_ids + [self.end_id])[:max_len]
            decoder_input = ([self.start_id] + a_ids)[:max_len]
            decoder_target = (a_ids + [self.end_id])[:max_len]

            encoder_input += [self.pad_id] * (max_len - len(encoder_input))
            decoder_input += [self.pad_id] * (max_len - len(decoder_input))
            decoder_target += [self.pad_id] * (max_len - len(decoder_target))

            self.data.append((encoder_input, decoder_input, decoder_target))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        enc, dec_in, dec_out = self.data[idx]
        return {
            "encoder_input": torch.tensor(enc, dtype=torch.long),
            "decoder_input": torch.tensor(dec_in, dtype=torch.long),
            "decoder_target": torch.tensor(dec_out, dtype=torch.long),
        }
