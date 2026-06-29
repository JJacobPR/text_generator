from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

# Global path reference used for locating training data
cwd = Path.cwd().parent

DATA_SOURCE = Path(cwd / "training_data" / "")

class CharDataset(Dataset):
    def __init__(self, data: torch.Tensor, seq_len: int):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        # Subtract seq_len so the final index doesn't go out of bounds
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        # Dynamically slice only the exact sequence requested by the DataLoader
        x = self.data[idx: idx + self.seq_len]
        y = self.data[idx +1 : idx + self.seq_len + 1]
        return x, y


class CharDataModule(pl.LightningDataModule):

    def __init__(
            self,
            seq_len: int = 50,
            batch_size: int = 64,
            num_workers: int = 4,
    ):
        super().__init__()

        # --- Hyperparameters ---
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.persistent_workers = num_workers > 0

        # --- Vocabulary Mappings ---
        self.chars = None
        self.vocab_size = None
        self.idx2char = None
        self.char2idx = None

        # --- Dataset Partitions ---
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def setup(self, stage=None):
        # Load and preprocess the raw text data
        text = (
            DATA_SOURCE
            .read_text(encoding="utf-8")
            .lower()
        )

        # Build character vocabulary
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)

        # Create character-to-index and index-to-character mappings
        self.char2idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx2char = {i: ch for ch, i in self.char2idx.items()}

        # Encode the entire text dataset into integers
        encoded = torch.tensor([self.char2idx[ch] for ch in text], dtype=torch.long)

        # Calculate split indices (80% train, 10% val, 10% test)
        n = len(encoded)
        train_end = int(0.8 * n)
        val_end = int(0.9 * n)

        # Partition the data
        train_data = encoded[:train_end]
        val_data = encoded[train_end:val_end]
        test_data = encoded[val_end:]

        # Initialize the Dataset objects
        self.train_ds = CharDataset(train_data, self.seq_len)
        self.val_ds = CharDataset(val_data, self.seq_len)
        self.test_ds = CharDataset(test_data, self.seq_len)

    # --- DataLoaders ---

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=True,
        )