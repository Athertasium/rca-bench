from pathlib import Path

import pytest

from rca_mock_llm.config import (
    DEFAULT_MODELS,
    ConfigError,
    Fault,
    Malformed,
    MockConfig,
    load_config,
    parse_faults,
)


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_example_loads(config: MockConfig) -> None:
    assert {"mock-model", "mock-embed", "mock-model-mini"} <= set(config.models)
    assert [r.id for r in config.chat][:2] == ["weather-call-tool", "weather-answer"]
    assert config.stubs["weather"].body == {"city": "Paris", "temp_c": 21}
    assert config.faults == ()


def test_no_paths_gives_defaults() -> None:
    cfg = load_config([])
    assert cfg.models == DEFAULT_MODELS and cfg.chat == () and cfg.stubs == {}


def test_merges_files_and_directories(tmp_path: Path) -> None:
    d = tmp_path / "conf"
    d.mkdir()
    _write(d, "b.yaml", "chat: [{id: b, reply: {content: B}}]\nmodels: [m2]")
    _write(d, "a.yml", "chat: [{id: a, reply: {content: A}}]\nmodels: [m1, mock-model]")
    _write(d, "ignored.txt", "not yaml: [")
    extra = _write(tmp_path, "x.yaml", "faults: [{id: f, status: 500}]\nstubs: {s: {}}")
    cfg = load_config([d, extra])
    assert [r.id for r in cfg.chat] == ["a", "b"]  # sorted within a directory
    assert cfg.models == (*DEFAULT_MODELS, "m1", "m2")
    assert [f.id for f in cfg.faults] == ["f"]
    assert cfg.stubs["s"].status == 200


def test_empty_file_is_fine(tmp_path: Path) -> None:
    assert load_config([_write(tmp_path, "e.yaml", "")]).chat == ()


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("[1, 2]", "top level must be a mapping"),
        ("chats: []", "unknown key"),
        ("chat: [{id: a, reply: {}}]", "content or tool_calls"),
        ("chat: [{id: a, reply: {content: x}, extra: 1}]", "Extra inputs"),
        ("chat: [{id: a, reply: {content: x}}, {id: a, reply: {content: y}}]", "duplicate"),
        ("faults: [{id: f}]", "does nothing"),
        ("faults: [{id: f, status: 429, malformed: empty, endpoint: chat}]", "exclusive"),
        ("faults: [{id: f, malformed: truncate}]", "needs endpoint chat"),
        ("faults: [{id: f, status: 200}]", "greater than or equal to 400"),
        ("faults: [{id: f, status: 500, on_calls: [0]}]", "1-based"),
        ("chat: [{id: a, match: {last_role: bot}, reply: {content: x}}]", "last_role"),
        ("key: [unclosed", "invalid YAML"),
        ("faults: [{id: f, status: 500, on_calls: []}]", "non-empty"),
        ("faults: [{id: f, delay_ms: 5, code: x}]", "need a status"),
        ("stubs: {s: {status: 204}}", "cannot carry a body"),
        ("stubs: {s: {status: 101}}", "greater than or equal to 200"),
        ("models: mock-x", "models must be a list"),
        ("models: [1]", "non-empty strings"),
        ("stubs: [a]", "stubs must be a dict"),
        ("chat: {id: a}", "chat must be a list"),
    ],
)
def test_rejects_bad_config(tmp_path: Path, text: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        load_config([_write(tmp_path, "bad.yaml", text)])


def test_duplicate_stub_across_files(tmp_path: Path) -> None:
    a = _write(tmp_path, "a.yaml", "stubs: {s: {}}")
    b = _write(tmp_path, "b.yaml", "stubs: {s: {}}")
    with pytest.raises(ConfigError, match="defined twice"):
        load_config([a, b])


def test_missing_path(example_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config([example_path.with_name("nope.yaml")])


def test_parse_faults() -> None:
    faults = parse_faults([{"id": "x", "endpoint": "chat", "malformed": "empty"}])
    assert faults[0].malformed is Malformed.EMPTY
    with pytest.raises(ConfigError, match="must be a list"):
        parse_faults({"id": "x"})
    with pytest.raises(ConfigError, match="duplicate"):
        parse_faults([{"id": "x", "status": 500}, {"id": "x", "status": 500}])
    with pytest.raises(ConfigError):
        parse_faults([{"id": "x"}])


@pytest.mark.parametrize(
    ("on_calls", "times", "triggered"),
    [
        (None, None, [1, 2, 3, 4]),
        (None, 2, [1, 2]),
        ((2, 4), None, [2, 4]),
        ((1, 3), 2, [1]),
    ],
)
def test_triggers_on(
    on_calls: tuple[int, ...] | None, times: int | None, triggered: list[int]
) -> None:
    fault = Fault(id="f", status=500, on_calls=on_calls, times=times)
    assert [n for n in range(1, 5) if fault.triggers_on(n)] == triggered


def test_with_faults_keeps_rest(config: MockConfig) -> None:
    updated = config.with_faults([Fault(id="f", delay_ms=5)])
    assert updated.chat == config.chat and [f.id for f in updated.faults] == ["f"]
    assert config.faults == ()  # original unchanged
