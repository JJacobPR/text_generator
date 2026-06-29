import pytorch_lightning as pl
import torch
import torch.nn as nn
from torchmetrics import Accuracy, F1Score


class LSTM(pl.LightningModule):
    def __init__(
            self,
            vocab_size: int,
            emb_dim: int = 64,
            hidden_dim: int = 128,
            num_layers: int = 2,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.embedding = nn.Embedding(vocab_size, emb_dim)

        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        self.fc = nn.Linear(hidden_dim, vocab_size)

        self.loss_fn = nn.CrossEntropyLoss()

        self.train_acc = Accuracy(task="multiclass", num_classes=vocab_size)
        self.val_acc = Accuracy(task="multiclass", num_classes=vocab_size)

        self.train_f1 = F1Score(task="multiclass", num_classes=vocab_size)
        self.val_f1 = F1Score(task="multiclass", num_classes=vocab_size)

    def forward(self, x, return_all_tokens=True):
        embed = self.embedding(x)

        out, _ = self.lstm(embed)

        if not return_all_tokens:
            out = out[:, -1, :]

        logits = self.fc(out)
        return logits

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x, return_all_tokens=True)

        vocab_size = logits.size(-1)
        logits_flat = logits.view(-1, vocab_size)
        y_flat = y.view(-1)

        loss = self.loss_fn(logits_flat, y_flat)
        preds_flat = torch.argmax(logits_flat, dim=-1)

        acc = self.train_acc(preds_flat, y_flat)
        f1 = self.train_f1(preds_flat, y_flat)

        self.log("loss/train", loss, prog_bar=True)
        self.log("acc/train", acc, on_step=False, on_epoch=True)
        self.log("f1/train", f1, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x, return_all_tokens=True)

        vocab_size = logits.size(-1)
        logits_flat = logits.view(-1, vocab_size)
        y_flat = y.view(-1)

        loss = self.loss_fn(logits_flat, y_flat)
        preds_flat = torch.argmax(logits_flat, dim=-1)

        acc = self.val_acc(preds_flat, y_flat)
        f1 = self.val_f1(preds_flat, y_flat)

        self.log("loss/val", loss, prog_bar=True)
        self.log("acc/val", acc, on_step=False, on_epoch=True)
        self.log("f1/val", f1, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-2)