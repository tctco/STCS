import torch
from stcs_track.appearance import AppearanceClassifier


def test_resized_osnet_checkpoint_loads_with_weights_only(tmp_path):
    classifier = AppearanceClassifier(tmp_path / "weights.pth", 4, [(300, 80)], 16, "cpu")
    classifier.model = torch.nn.Linear(2, 4)
    path = tmp_path / "osnet.pt"
    torch.save(classifier.checkpoint(), path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert loaded["num_classes"] == 4
    assert 0 < loaded["crop_scale"] < 1
