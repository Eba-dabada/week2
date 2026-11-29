import pytest
import torch
from src import train
from src.train import Bank_Marketing, load_checkpoint


def test_best_model_saved(tmp_path):
    ckpt_path = tmp_path / "best_model.pt"
    rc = train.main(["--out", str(ckpt_path), "--epochs", "2"])

    assert rc == 0
    assert ckpt_path.exists()
def test_loading_checkpoint(tmp_path):
    ckpt_path = tmp_path / "best_model.pt"
    rc = train.main(["--out", str(ckpt_path), "--epochs", "2"])
    assert rc == 0

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Bank_Marketing(num_feature=41)
    saved_epoch, best_metrics, best_epoch, history = load_checkpoint(ckpt_path, model)

    assert saved_epoch == best_epoch
    assert best_metrics == min(history["val_losses"])