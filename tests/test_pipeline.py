"""Offline integration and correctness checks."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.api import app
from scripts.generate_synthetic_smoke_test import generate
from src.data.augmentations import transform
from src.data.extract_faces import extract, prepare
from src.data.splits import split
from src.explainability.gradcam import gradcam
from src.inference.export_onnx import export
from src.inference.predictor import Predictor
from src.models.spatial_baseline import SpatialBaseline
from src.models.temporal_detector import TemporalDeepfakeDetector
from src.utils.config import Config, Model
from src.utils.seed import seed_all

torch.set_num_threads(min(3, torch.get_num_threads()))
seed_all(42)


@pytest.mark.parametrize("cls", [SpatialBaseline, TemporalDeepfakeDetector])
def test_shapes(cls: type[SpatialBaseline] | type[TemporalDeepfakeDetector]) -> None:
    m = cls(Model(pretrained=False)).eval()
    with torch.no_grad():
        x = torch.randn(2, 16, 3, 224, 224)
        o = m(x)
        assert o["video_logit"].shape == (2,)
        assert o["frame_logits"].shape == o["attention_weights"].shape == (2, 16)
        torch.testing.assert_close(o["attention_weights"].sum(1), torch.ones(2))
        if isinstance(m, SpatialBaseline):
            torch.testing.assert_close(
                o["video_logit"].sigmoid(), o["frame_logits"].sigmoid().mean(1)
            )
            assert m(x[:, 0])["frame_logits"].shape == (2, 1)


def test_groups(tmp_path: Path) -> None:
    generate(tmp_path)
    path = prepare(tmp_path, tmp_path / "out", Config().data, None)
    with split(path, Config()).open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    for key in ["actor_id", "video_id"]:
        a, b, c = [
            {r[key] for r in rows if r["split"] == s} for s in ("train", "val", "test")
        ]
        assert a and b and c and not (a & b or b & c or a & c)
    for s in ("train", "val", "test"):
        assert {r["label"] for r in rows if r["split"] == s} == {"0", "1"}


def test_replay() -> None:
    img = np.random.default_rng(0).integers(256, size=(95, 95, 3), dtype=np.uint8)
    clips = [transform([img] * 16, True) for _ in range(5)]
    assert all(torch.equal(x, x[:1].expand_as(x)) for x in clips)
    assert any(not torch.equal(x, clips[0]) for x in clips)


def test_cam() -> None:
    model = TemporalDeepfakeDetector(Model(pretrained=False))
    model.freeze_backbone()
    maps = gradcam(model, torch.randn(1, 4, 3, 224, 224))
    assert len(maps) == 3
    for _, orig, overlay in maps:
        assert overlay.shape == orig.shape == (224, 224, 3)
        assert overlay.dtype == np.uint8 and np.isfinite(overlay).all()


@pytest.mark.parametrize("head", ["bilstm_attention", "transformer"])
def test_onnx(tmp_path: Path, head: str) -> None:
    cfg = Config(model=Model(pretrained=False, temporal_head=head))
    if head == "transformer":
        cfg.data.img_size = 64
    assert (
        export(TemporalDeepfakeDetector(cfg.model), cfg, tmp_path / "test.onnx") < 1e-3
    )


def test_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config(model=Model(pretrained=False, hidden_dim=8))
    cfg.data.img_size = 64
    (tmp_path / "checkpoints").mkdir()
    torch.save(
        dict(
            model=TemporalDeepfakeDetector(cfg.model).state_dict(),
            config=cfg.model_dump(),
        ),
        tmp_path / "checkpoints/best_temporal.pt",
    )
    generate(tmp_path)
    sample = tmp_path / "fake/id0_clip.mp4"
    monkeypatch.setenv("ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("BACKEND", "pytorch")
    with TestClient(app) as client:
        assert client.get("/health").json()["model_status"] == "ready"
        assert (
            client.post("/analyze", files={"file": ("x.txt", b"abc")}).status_code
            == 415
        )
        app.state.engine = Predictor(tmp_path, "pytorch", True)
        response = client.post(
            "/analyze", files={"file": (sample.name, sample.read_bytes())}
        )
        assert response.status_code == 200
        assert len(response.json()["top_suspicious_frames"]) == 3
        assert len(response.json()["frame_scores"]) == 16


def test_missing(tmp_path: Path) -> None:
    class Sparse:
        n = 0

        def detect(self, img: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
            self.n += 1
            return (
                np.array([[5, 5, 10, 10], [0, 0, 128, 128]])
                if self.n % 4 == 1
                else None,
                np.ones(2),
            )

    generate(tmp_path)
    path = tmp_path / "fake/id0_clip.mp4"
    imgs, times, count = extract(path, Config().data, Sparse())
    assert (
        count == 4
        and np.array_equal(imgs[0], imgs[1])
        and times[1] == pytest.approx(1 / 12)
    )
    with pytest.raises(ValueError):
        extract(path, Config().data.model_copy(update={"min_valid_faces": 5}), Sparse())


def test_validation_threshold() -> None:
    from src.training.metrics import evaluate

    labels = [0.0, 1.0, 0.0, 1.0]
    val = evaluate(labels, [0.1, 0.4, 0.2, 0.8])
    assert val["optimal_threshold"] == 0.4 and val["f1"] == 1
    report = evaluate(labels, [0.3, 0.35, 0.3, 0.7], val["optimal_threshold"])
    assert report["accuracy"] == 0.75 and report["f1"] == pytest.approx(2 / 3)


def test_blank_mtcnn() -> None:
    from src.data.extract_faces import crop, detector

    assert crop(np.zeros((128, 128, 3), np.uint8), detector(), Config().data) is None


def test_xception() -> None:
    model = TemporalDeepfakeDetector(
        Model(backbone="xception", pretrained=False, hidden_dim=8)
    ).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 2, 3, 224, 224))["frame_logits"].shape == (1, 2)


def test_celebdf_balanced(tmp_path: Path) -> None:
    from collections import Counter

    from src.data.adapters import discover

    raw = tmp_path / "clips"
    generate(raw)
    (raw / "real").rename(raw / "Celeb-real")
    (raw / "fake").rename(raw / "Celeb-synthesis")
    (raw / "YouTube-real").mkdir()
    (raw / "Celeb-real/id1_clip.mp4").rename(raw / "YouTube-real/other.mp4")
    for i in range(6):
        (raw / "Celeb-synthesis" / f"id{i}_id{(i + 1) % 6}_0000.mp4").write_bytes(
            (raw / "Celeb-synthesis/id0_clip.mp4").read_bytes()
        )
    files = discover(raw, "celebdf")
    assert {(p.parent.name, label) for p, label, _ in files} == {
        ("Celeb-real", 0),
        ("YouTube-real", 0),
        ("Celeb-synthesis", 1),
    }
    assert any(ids == ("id0", "id1") for _, _, ids in files)

    def sample(seed: int) -> list[str]:
        path = prepare(
            raw,
            tmp_path / "result",
            Config().data,
            None,
            dataset_format="celebdf",
            max_per_class=4,
            seed=seed,
        )
        with path.open() as file:
            rows = list(csv.DictReader(file))
        assert Counter(r["label"] for r in rows) == {"0": 4, "1": 4}
        return [r["video_id"] for r in rows]

    assert sample(9) == sample(9) != sample(10)


@pytest.mark.parametrize("official", [False, True])
def test_planned_splits(tmp_path: Path, official: bool) -> None:
    raw = tmp_path / "inputs"
    generate(raw)
    (raw / "real").rename(raw / "Celeb-real")
    (raw / "fake").rename(raw / "Celeb-synthesis")
    official_list = raw / "List_of_testing_videos.txt"
    names = ["Celeb-real/id0_clip.mp4", "Celeb-synthesis/id0_clip.mp4"]
    official_list.write_text(f"1 {names[0]}\n0 {names[1]}\n")
    cfg = Config()
    path = prepare(
        raw,
        tmp_path / "data",
        cfg.data,
        None,
        dataset_format="celebdf",
        actor_pools=True,
        official_test=official_list if official else None,
        max_per_class=3,
    )
    with split(path, cfg).open() as file:
        rows = list(csv.DictReader(file))
    if official:
        assert {Path(r["source_path"]) for r in rows if r["split"] == "test"} == {
            raw / n for n in names
        }
    sets = [
        {a for r in rows if r["split"] == s for a in r["actor_id"].split("|")}
        for s in ("train", "val", "test")
    ]
    assert all(sets) and not (
        sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]
    )


def test_ffpp(tmp_path: Path) -> None:
    from src.data.adapters import discover

    for name in (
        "original_sequences/youtube/c23/videos/002.mp4",
        "manipulated_sequences/FaceSwap/c23/videos/002_039.mp4",
    ):
        file = tmp_path / name
        file.parent.mkdir(parents=True)
        file.touch()
    assert [(label, ids) for _, label, ids in discover(tmp_path, "ffpp")] == [
        (0, ("002",)),
        (1, ("002", "039")),
    ]


def test_comparison_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    import cv2

    from scripts.evaluate_comparison import compare
    from scripts.generate_synthetic_smoke_test import train_smoke

    out = tmp_path / "artifacts"
    splits, temp = train_smoke(tmp_path / "data/raw", out, True)
    folder = out / "comparison"
    result = compare(temp.with_name("best_baseline.pt"), temp, splits, folder)
    assert json.loads((folder / "comparison_summary.json").read_text()) == result
    assert cv2.imread(str(folder / "comparison_roc_pr.png")).size > 0
    with splits.open() as file:
        assert result["video_ids"] == [
            r["video_id"] for r in csv.DictReader(file) if r["split"] == "test"
        ]
    for model in ("baseline", "temporal"):
        expected = json.loads((out / model / "test.json").read_text())
        for key in (
            "validation_threshold",
            "roc_auc",
            "pr_auc",
            "f1",
            "eer",
            "log_loss",
            "accuracy",
        ):
            assert result[model][key] == pytest.approx(expected[key], abs=1e-3)
    table = capsys.readouterr().out
    assert "Spatial Baseline" in table and "Temporal Detector" in table


def test_kaggle_notebook() -> None:
    import json

    path = Path(__file__).resolve().parents[1] / "notebooks/train_kaggle_celebdf.ipynb"
    nb = json.loads(path.read_text())
    assert nb["nbformat"] == 4 and nb["metadata"]["kernelspec"]["language"] == "python"
    assert len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 7
    for c in code:
        assert c["outputs"] == [] and c["execution_count"] is None
        compile("".join(c["source"]), str(path), "exec")


def test_mps_policy(monkeypatch):
    from contextlib import nullcontext
    import torch
    from src.utils.device import amp, device, face_device, grad_scaler

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.delenv("DEEPFAKE_DEVICE", raising=False)
    dev = device()
    assert dev.type == "cpu"
    assert face_device().type == "cpu"
    assert isinstance(amp(dev), nullcontext)
    assert not grad_scaler(dev).is_enabled()
