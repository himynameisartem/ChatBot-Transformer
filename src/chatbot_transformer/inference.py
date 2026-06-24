from __future__ import annotations

import torch
from tokenizers import Tokenizer

from .config import TrainingConfig
from .model import Transformer
from .train import get_device


def load_model(checkpoint_path: str, tokenizer_path: str):
    tokenizer = Tokenizer.from_file(tokenizer_path)
    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    saved_config = checkpoint.get("config", {})
    config = TrainingConfig(**saved_config) if saved_config else TrainingConfig()
    model = Transformer(
        src_vocab_size=config.vocab_size,
        tgt_vocab_size=config.vocab_size,
        embedding_dim=config.embedding_dim,
        n_blocks=config.n_blocks,
        n_heads=config.n_heads,
        max_len=config.max_len,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer, device, config


def generate_answer(model, tokenizer, text: str, device, max_len: int = 64, temperature: float = 0.8):
    pad_id = tokenizer.token_to_id("[PAD]")
    start_id = tokenizer.token_to_id("[START]")
    end_id = tokenizer.token_to_id("[END]")

    src_ids = tokenizer.encode(text).ids
    src_ids = (src_ids + [end_id])[:max_len]
    src_ids += [pad_id] * (max_len - len(src_ids))
    src = torch.tensor([src_ids], dtype=torch.long).to(device)

    generated = [start_id]
    with torch.no_grad():
        for _ in range(max_len):
            tgt = torch.tensor([generated], dtype=torch.long).to(device)
            output = model(src, tgt)
            logits = output[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            if next_token == end_id:
                break
            generated.append(next_token)

    return tokenizer.decode(generated[1:])
