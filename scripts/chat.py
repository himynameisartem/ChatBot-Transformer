from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chatbot_transformer.inference import generate_answer, load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    model, tokenizer, device, config = load_model(args.checkpoint, args.tokenizer)
    answer = generate_answer(
        model=model,
        tokenizer=tokenizer,
        text=args.prompt,
        device=device,
        max_len=config.max_len,
        temperature=args.temperature,
    )
    print(answer)


if __name__ == "__main__":
    main()
