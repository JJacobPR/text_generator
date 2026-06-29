import torch

from data import CharDataModule
from model import LSTM
from model import TransformerDecoder

SEQ_LENGTH = 50
MODE = "Transformer"  # LSTM | Transformer
SAVE_PATH = "../output/texts"

@torch.no_grad()
def generate_text(
        model,
        data_module,
        start_text: str,
        seq_len: int = SEQ_LENGTH,
        length: int = 300,
        temperature: float = 0.8,  # Slightly lowered for better text cohesion
):
    model.eval()

    # Convert start text to tensor
    context = (
        torch.tensor(
            [data_module.char2idx[c] for c in start_text.lower()],
            dtype=torch.long,
        )
        .unsqueeze(0)
        .to(model.device)
    )

    generated = start_text

    for _ in range(length):
        # Use return_all_tokens=False to get 2D logits [batch, vocab_size] instead of 3D
        logits = model(context, return_all_tokens=False)

        logits = logits / temperature
        probs = torch.softmax(logits, dim=-1)

        next_idx = torch.multinomial(probs, num_samples=1).item()
        next_char = data_module.idx2char[next_idx]

        generated += next_char

        next_tensor = torch.tensor([[next_idx]], device=model.device)

        # Append first, then slice to seq_len (allows start_text to be shorter than 50)
        context = torch.cat([context, next_tensor], dim=1)[:, -seq_len:]

    return generated


def main():
    data_module = CharDataModule(
        seq_len=SEQ_LENGTH,
        batch_size=128,
    )
    data_module.setup()

    if MODE == "LSTM":
        model = LSTM.load_from_checkpoint("../output/checkpoints/lstm.ckpt")
    else:
        model = TransformerDecoder.load_from_checkpoint(
            "../output/checkpoints/transformer.ckpt"
        )


    generated_text = generate_text(
        model=model,
        data_module=data_module,
        start_text="Example Text"
    )

    print(generated_text)

    with open(f"{SAVE_PATH}/generated_text_{MODE.lower()}.txt", "w", encoding="utf-8") as fout:
        fout.write(generated_text)


if __name__ == "__main__":
    main()