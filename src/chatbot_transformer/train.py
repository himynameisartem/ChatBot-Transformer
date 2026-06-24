from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .config import TrainingConfig
from .data import PreTokenizedDataset, load_dialogue_split, split_dataset, train_tokenizer
from .model import Transformer, generate_square_subsequent_mask


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    running_loss = 0.0
    start_time = time.time()

    for batch_idx, batch in enumerate(loader):
        src = batch["encoder_input"].to(device)
        tgt_in = batch["decoder_input"].to(device)
        tgt_out = batch["decoder_target"].to(device)

        optimizer.zero_grad()
        tgt_mask = generate_square_subsequent_mask(tgt_in.size(1)).to(device)
        output = model(src, tgt_in, tgt_mask=tgt_mask)
        loss = criterion(output.view(-1, output.size(-1)), tgt_out.view(-1))
        loss.backward()
        optimizer.step()

        value = loss.item()
        total_loss += value
        running_loss += value

        if (batch_idx + 1) % 100 == 0:
            elapsed = (time.time() - start_time) / 60
            print(
                f"Epoch {epoch + 1} | Batch {batch_idx + 1}/{len(loader)} | "
                f"Mean Loss: {running_loss / 100:.4f} | Time: {elapsed:.2f} min"
            )
            running_loss = 0.0

    return total_loss / len(loader)


def run_training(config: TrainingConfig):
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dialogue_split(config)
    train_data, val_data = split_dataset(dataset)
    tokenizer = train_tokenizer(train_data, config)
    tokenizer_path = config.artifacts_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    train_dataset = PreTokenizedDataset(tokenizer, train_data, config.max_len)
    val_dataset = PreTokenizedDataset(tokenizer, val_data, config.max_len)
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)
    device = get_device()
    model = Transformer(
        src_vocab_size=config.vocab_size,
        tgt_vocab_size=config.vocab_size,
        embedding_dim=config.embedding_dim,
        n_blocks=config.n_blocks,
        n_heads=config.n_heads,
        max_len=config.max_len,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.token_to_id("[PAD]"))
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    for epoch in range(config.epochs):
        print(f"\n===== EPOCH {epoch + 1}/{config.epochs} =====")
        start_epoch_time = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, epoch)
        epoch_time = (time.time() - start_epoch_time) / 60
        checkpoint_path = config.checkpoints_dir / f"transformer_epoch_{epoch + 1}.pt"

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": train_loss,
                "config": config.__dict__,
            },
            checkpoint_path,
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Epoch Time: {epoch_time:.2f} min")
        print(f"Saved: {checkpoint_path}")

    return model, tokenizer, device

