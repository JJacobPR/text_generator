import torch

from data import CharDataModule
from model import LSTM, TransformerDecoder

SEQ_LENGTH = 50
MODE = "LSTM"  # LSTM | Transformer


def model_test_accuracy(model, data_module):
    model.eval()
    # Ensure model is on the right device
    device = next(model.parameters()).device

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in data_module.test_dataloader():
            x, y = x.to(device), y.to(device)

            # Get full sequence logits [B, Seq_len, Vocab_size]
            logits = model(x, return_all_tokens=True)

            # Get predictions for all positions
            preds = torch.argmax(logits, dim=-1)  # [B, Seq_len]

            # Compare sequences flattened to count individual character predictions
            correct += (preds == y).sum().item()
            total += y.numel()  # total characters in batch

    accuracy = correct / total * 100
    print(f"Test accuracy: {accuracy:.2f}%")
    return accuracy


def main():
    data_module = CharDataModule(
        seq_len=SEQ_LENGTH,
        batch_size=128,
    )
    data_module.setup()

    # Load from appropriate checkpoint
    ckpt_path = "../output/checkpoints/lstm-v1.ckpt" if MODE == "LSTM" else "../output/checkpoints/transformer.ckpt"

    if MODE == "LSTM":
        model = LSTM.load_from_checkpoint(ckpt_path)
    else:
        model = TransformerDecoder.load_from_checkpoint(ckpt_path)

    # Move model to GPU if available
    if torch.cuda.is_available():
        model = model.to("cuda")

    model_test_accuracy(model, data_module)


if __name__ == "__main__":
    main()