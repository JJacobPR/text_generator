import sys
from pathlib import Path

from pytorch_lightning.loggers import TensorBoardLogger

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from data import CharDataModule
from model import LSTM, TransformerDecoder

BATCH_SIZE = 128
HIDDEN_DIM = 128
NUM_LAYERS = 2
SEQ_LENGTH = 50
EMBEDDING_DIM = 64
MODE = "LSTM" # LSTM | Transformer

LOG_DIR = Path("../output/logs")
CHECKPOINTS_DIR = Path("../output/checkpoints")

def main():

    early_stop = EarlyStopping(
        monitor="loss/val",
        patience=10,
        mode="min",
        verbose=True,
    )

    checkpoint = ModelCheckpoint(
        monitor="loss/val",
        dirpath=CHECKPOINTS_DIR,
        filename=MODE.lower(),
        save_top_k=1,
        mode="min",
    )

    tb_logger = TensorBoardLogger(
        save_dir=LOG_DIR,
        name=MODE,
    )

    data_module = CharDataModule(
        seq_len=SEQ_LENGTH,
        batch_size=BATCH_SIZE,
    )

    data_module.setup()

    if MODE == "LSTM":
        model = LSTM(
            vocab_size=data_module.vocab_size,
            emb_dim=EMBEDDING_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
        )

    if MODE != "LSTM":
        model = TransformerDecoder(
            vocab_size=data_module.vocab_size,
            emb_dim=EMBEDDING_DIM,
            nhead=4,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            seq_len=SEQ_LENGTH,
    )

    trainer = pl.Trainer(
        max_epochs=20,
        callbacks=[early_stop, checkpoint],
        logger=tb_logger,
        log_every_n_steps=100,
        accelerator="gpu"
    )


    trainer.fit(model, datamodule=data_module)


if __name__ == "__main__":
    main()

