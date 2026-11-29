import pytest
import torch
from src import train


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("resume_suite")


def test_4_epoch_run(run_dir):
    normal_out = run_dir / "normal.pt"
    rc = train.main(["--out", str(normal_out), "--epochs", "4"])
    assert rc == 0
    assert normal_out.exists()


def test_3rd_epoch_interrupted(run_dir, monkeypatch):
    resumed_out = run_dir / "resumed.pt"
    last_ckpt_path = run_dir / "last_resumed.pt"
    orig_evaluate = train.evaluate
    calls = {"count": 0}

    def _interrupted_on_3rd_epoch(model, loader, loss_fn, device=None):
        calls["count"] += 1
        if calls["count"] == 3:
            raise KeyboardInterrupt()
        return orig_evaluate(model, loader, loss_fn, device=device)

    monkeypatch.setattr(train, "evaluate", _interrupted_on_3rd_epoch)
    rc = train.main(["--out", str(resumed_out), "--epochs", "4"])
    assert rc == 130

    last_ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
    assert last_ckpt["epoch"] == 2
    assert len(last_ckpt["history"]["train_losses"]) == 2

    normal_ckpt = torch.load(run_dir / "normal.pt", map_location="cpu", weights_only=True)
    weights_differ = any(
        not torch.equal(last_ckpt["model_state_dict"][k], normal_ckpt["model_state_dict"][k])
        for k in normal_ckpt["model_state_dict"]
    )
    assert weights_differ, "Expected epoch-2 interrupted weights to differ from final epoch-4 weights"


def test_resumed_run_matches_normal_weights(run_dir):
    normal_out = run_dir / "normal.pt"
    resumed_out = run_dir / "resumed.pt"

    rc = train.main(["--out", str(resumed_out), "--epochs", "4", "--resume"])
    assert rc == 0

    normal_ckpt = torch.load(normal_out, map_location="cpu", weights_only=True)
    resumed_ckpt = torch.load(resumed_out, map_location="cpu", weights_only=True)

    assert len(resumed_ckpt["history"]["train_losses"]) == 4
    assert normal_ckpt["epoch"] == resumed_ckpt["epoch"]
    assert normal_ckpt["best_epoch"] == resumed_ckpt["best_epoch"]

    for layer_name in normal_ckpt["model_state_dict"]:
        assert torch.allclose(
            normal_ckpt["model_state_dict"][layer_name],
            resumed_ckpt["model_state_dict"][layer_name],
            atol=1e-7,
        ), f"Weights diverged in {layer_name}"