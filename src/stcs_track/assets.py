"""Download and verify the versioned GitHub Release model assets."""

import os
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

RELEASE_TAG = "stcs-track-v0.1.0"
RELEASE_URL = f"https://github.com/tctco/STCS/releases/download/{RELEASE_TAG}"
DETECTOR = "rtmdet-ins-tiny-stcs.torchscript.pt"
OSNET = "osnet_x0_25_imagenet_renamed.pth"
CHECKSUMS = {
    DETECTOR: "89eb353326d7e74b5a23d36816e495dabf7db917979819b11873e10c4f80eb68",
    OSNET: "0cf8f66a79484876a97165d7450d5a55a28f41d55002e6d957f22310ac01d460",
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def model_path(name, model_dir=None):
    expected = CHECKSUMS[name]
    use_cache = model_dir is None
    root = (
        Path(model_dir)
        if model_dir is not None
        else (Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "stcs-track" / RELEASE_TAG)
    )
    path = root / name
    if path.is_file() and sha256(path) == expected:
        return path
    if not use_cache:
        raise ValueError(f"Missing model or checksum mismatch: {path}")
    root.mkdir(parents=True, exist_ok=True)
    request = Request(f"{RELEASE_URL}/{name}", headers={"User-Agent": "stcs-track"})
    with NamedTemporaryFile(dir=root, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with urlopen(request, timeout=60) as response, pending.open("wb") as stream:
            copyfileobj(response, stream)
        if sha256(pending) != expected:
            raise ValueError(f"Checksum mismatch for release model: {name}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path
