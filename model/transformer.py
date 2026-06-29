import pytorch_lightning as pl
import torch
import torch.nn as nn
from torchmetrics import Accuracy, F1Score


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return x


class TransformerDecoder(pl.LightningModule):
    def __init__(
            self,
            vocab_size: int,
            emb_dim: int = 128,
            nhead: int = 4,
            hidden_dim: int = 256,
            num_layers: int = 3,
            dropout: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.embedding = nn.Embedding(vocab_size, emb_dim)

        self.pos_encoding = PositionalEncoding(emb_dim, max_len=5000)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=emb_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim,
            batch_first=True,
            norm_first=True,
            dropout=dropout
        )

        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )

        self.fc = nn.Linear(emb_dim, vocab_size)

        self.loss_fn = nn.CrossEntropyLoss()

        self.train_acc = Accuracy(task="multiclass", num_classes=vocab_size)
        self.val_acc = Accuracy(task="multiclass", num_classes=vocab_size)

        self.train_f1 = F1Score(task="multiclass", num_classes=vocab_size)
        self.val_f1 = F1Score(task="multiclass", num_classes=vocab_size)

    def forward(self, x, return_all_tokens=True):
        embed = self.embedding(x)  # [batch, seq_len, emb_dim]
        embed = self.pos_encoding(embed)

        seq_len = x.size(1)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=x.device
        )

        out = self.transformer_decoder(
            tgt=embed, memory=embed, tgt_mask=causal_mask, memory_mask=causal_mask
        )

        # Handle Many-to-Many vs Many-to-One
        if not return_all_tokens:
            out = out[:, -1, :]  # Extract only the last token [batch, emb_dim]

        logits = self.fc(out)  # [batch, seq_len, vocab_size] or [batch, vocab_size]
        return logits

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x, return_all_tokens=True)

        # Flatten 3D logits and 2D targets to calculate loss and metrics across all tokens
        vocab_size = logits.size(-1)
        logits_flat = logits.view(-1, vocab_size)
        y_flat = y.view(-1)

        loss = self.loss_fn(logits_flat, y_flat)
        preds_flat = torch.argmax(logits_flat, dim=-1)

        self.train_acc(preds_flat, y_flat)
        self.train_f1(preds_flat, y_flat)

        self.log("loss/train", loss, prog_bar=True)
        self.log("acc/train", self.train_acc, on_step=False, on_epoch=True)
        self.log("f1/train", self.train_f1, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x, return_all_tokens=True)

        # Flattening applied to validation step as well
        vocab_size = logits.size(-1)
        logits_flat = logits.view(-1, vocab_size)
        y_flat = y.view(-1)

        loss = self.loss_fn(logits_flat, y_flat)
        preds_flat = torch.argmax(logits_flat, dim=-1)

        self.val_acc(preds_flat, y_flat)
        self.val_f1(preds_flat, y_flat)

        self.log("loss/val", loss, prog_bar=True)
        self.log("acc/val", self.val_acc, on_step=False, on_epoch=True)
        self.log("f1/val", self.val_f1, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-2)
