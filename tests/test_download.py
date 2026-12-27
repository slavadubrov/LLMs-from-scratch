import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.mark.parametrize(
    "module",
    sorted(
        path
        for path in Path(__file__).parents[1].glob("*/*/*.py")
        if "def download_file(url, destination):" in path.read_text()
    ),
)
def test_interrupted_download_preserves_checkpoint(module, tmp_path, monkeypatch):
    for dependency in ("tensorflow", "torch", "previous_chapters", "tiktoken"):
        monkeypatch.setitem(sys.modules, dependency, MagicMock())
    download = runpy.run_path(str(module))["download_file"]
    target = tmp_path / "weights"
    target.write_bytes(b"old")
    with patch("urllib.request.urlopen") as request:
        response = request.return_value.__enter__.return_value
        response.headers = {"Content-Length": "10"}
        response.read.side_effect = [b"part", OSError("interrupted")]
        with pytest.raises(OSError, match="interrupted"):
            download("weights", target)
        assert request.call_args.kwargs["timeout"] > 0
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]
