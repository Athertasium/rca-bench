import json
import urllib.request
from pathlib import Path

import pytest
from rca_faults.mockllm import MockError, MockLLM

from rca_mock_llm.config import parse_faults


def _get(url: str) -> object:
    with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310 - local test server
        return json.loads(resp.read())


def test_mock_llm_process_lifecycle(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "mock.log"
    with MockLLM("rag-qa", log) as mock:
        assert mock.url.startswith("http://127.0.0.1:")
        faults = parse_faults([{"id": "f", "endpoint": "chat", "status": 503}])
        mock.prepare(faults)
        installed = _get(f"{mock.url}/_admin/faults")
        assert [f["id"] for f in installed["faults"]] == ["f"]  # type: ignore[index]
        mock.prepare([])
        assert _get(f"{mock.url}/_admin/faults") == {"faults": []}
    assert log.is_file()
    with pytest.raises(MockError, match="admin call failed"):
        mock.prepare([])  # stopped


def test_missing_mock_dir(tmp_path: Path) -> None:
    with pytest.raises(MockError, match="no mock replies"):
        MockLLM("rag-qa", tmp_path / "log", mock_dir=tmp_path / "nope").start()


def test_a_server_that_dies_is_reported(tmp_path: Path) -> None:
    bad = tmp_path / "mock"
    bad.mkdir()
    (bad / "broken.yaml").write_text("chat: [{id: x}]\n", encoding="utf-8")  # invalid rule
    mock = MockLLM("rag-qa", tmp_path / "log", mock_dir=bad)
    with pytest.raises(MockError, match="exited"):
        mock.start()
    mock.stop()
