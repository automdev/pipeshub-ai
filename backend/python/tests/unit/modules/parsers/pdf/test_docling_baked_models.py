"""The Docling PDF models in the image: where the parser finds them, what happens when Docling rejects them, and the
pins and build step in ``docling_models``. The first PDF parse must make no Hugging Face request and no fallback to
another parser may happen without a log line."""
from __future__ import annotations

import errno
import functools
import hashlib
import logging
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from app.modules.parsers.pdf import docling_models as dm
from app.modules.parsers.pdf import docling_processor as dp

PINS = dm.DOCLING_PDF_MODELS


@pytest.fixture
def fake_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory laid out as the image's, with tiny files; the pins and licence texts are patched to match."""
    new_pins = []
    for pin in PINS:
        files = {}
        for name in pin.files:
            data = f"{pin.folder}/{name}".encode()
            path = tmp_path / pin.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            files[name] = dm.FilePin(len(data), hashlib.sha256(data).hexdigest() if pin.files[name].sha256 else None)
        new_pins.append(dm.ModelPin(**{**pin.__dict__, "files": files}))
    licences = {}
    (tmp_path / "LICENSES").mkdir()
    for name in dm.LICENCE_TEXTS:
        (tmp_path / "LICENSES" / name).write_bytes(name.encode())
        licences[name] = hashlib.sha256(name.encode()).hexdigest()
    (tmp_path / "NOTICE").write_text("notice")
    monkeypatch.setattr(dm, "DOCLING_PDF_MODELS", tuple(new_pins))
    monkeypatch.setattr(dm, "LICENCE_TEXTS", licences)
    monkeypatch.setattr(dm, "DEFAULT_DIR", str(tmp_path))
    monkeypatch.setattr(dp.docling_models, "DEFAULT_DIR", str(tmp_path))
    monkeypatch.delenv("DOCLING_ARTIFACTS_PATH", raising=False)
    monkeypatch.delenv(dm.MODELS_DIR_ENV, raising=False)
    monkeypatch.setattr(dp, "_baked_disabled", False)
    monkeypatch.setattr(dp, "_baked_verified", {})
    return tmp_path


def _heron_file(root: Path, name: str) -> Path:
    return root / PINS[0].folder / name


# -- U1 -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["accurate", "fast"])
def test_baked_path_complete_dir_is_returned(fake_dir: Path, mode: str) -> None:
    assert dp._baked_artifacts_path(mode) == str(fake_dir)


@pytest.mark.parametrize("name", ["config.json", "preprocessor_config.json", "model.safetensors"])
@pytest.mark.parametrize("damage", ["missing", "size"])
def test_baked_path_heron_file_missing_or_wrong_size(fake_dir: Path, name: str, damage: str) -> None:
    path = _heron_file(fake_dir, name)
    path.unlink() if damage == "missing" else path.write_bytes(path.read_bytes() + b"x")
    assert dp._baked_artifacts_path("accurate") is None
    assert dp._baked_artifacts_path("fast") is None


@pytest.mark.parametrize("mode", ["accurate", "fast"])
@pytest.mark.parametrize("damage", ["missing", "size"])
def test_baked_path_tableformer_file_missing_or_wrong_size(fake_dir: Path, mode: str, damage: str) -> None:
    other = "fast" if mode == "accurate" else "accurate"
    for name in PINS[1].required(mode):
        path = fake_dir / PINS[1].folder / name
        original = path.read_bytes()
        path.unlink() if damage == "missing" else path.write_bytes(original + b"x")
        assert dp._baked_artifacts_path(mode) is None, name
        assert dp._baked_artifacts_path(other) == str(fake_dir), "the other mode does not need these files"
        path.write_bytes(original)


def test_baked_path_fast_needs_only_fast(fake_dir: Path) -> None:
    for name in PINS[1].required("accurate"):
        (fake_dir / PINS[1].folder / name).unlink()
    assert dp._baked_artifacts_path("fast") == str(fake_dir)


def test_baked_path_operator_setting_wins(fake_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCLING_ARTIFACTS_PATH", "/models")
    assert dp._baked_artifacts_path("accurate") is None
    assert dp._baked_choice("accurate")[1] == "operator"


def test_baked_path_off_and_empty_values(fake_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(dm.MODELS_DIR_ENV, "off")
    assert dp._baked_artifacts_path("accurate") is None
    assert dp._baked_choice("accurate")[1:] == ("hub", "off")
    monkeypatch.setenv(dm.MODELS_DIR_ENV, "")
    monkeypatch.setenv("DOCLING_ARTIFACTS_PATH", "")
    assert dp._baked_artifacts_path("accurate") == str(fake_dir)


def test_baked_path_disabled_flag_returns_none(fake_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dp, "_baked_disabled", True)
    assert dp._baked_artifacts_path("accurate") is None


# -- U2 -----------------------------------------------------------------------------------------------------------

class _Converter:
    def __init__(self, artifacts: str | None, probe: Any) -> None:
        self.artifacts, self.probe = artifacts, probe

    def initialize_pipeline(self, fmt: Any) -> None:
        self.probe(self)


@pytest.fixture
def converters(fake_dir: Path, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    state = types.SimpleNamespace(built=[], probes=0, fail=None, lock=threading.Lock())

    def probe(conv: _Converter) -> None:
        with state.lock:
            state.probes += 1
        if state.fail is not None and conv.artifacts is not None:
            raise state.fail

    @functools.lru_cache(maxsize=1)
    def get() -> _Converter:
        conv = _Converter(dp._baked_artifacts_path("accurate"), probe)
        state.built.append(conv)
        return conv

    monkeypatch.setattr(dp, "_get_converter", get)
    monkeypatch.setattr(dp, "_pdf_probe_done", False)
    monkeypatch.setattr(dp, "require_off_loop", lambda: None)
    return state


def test_converter_uses_baked_dir(fake_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class Options:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    import docling.datamodel.pipeline_options as po
    import docling.document_converter as dc

    monkeypatch.setattr(po, "ThreadedPdfPipelineOptions", Options)
    monkeypatch.setattr(dc, "PdfFormatOption", lambda **k: None)
    monkeypatch.setattr(dc, "DocumentConverter", lambda **k: object())
    dp._get_converter.cache_clear()
    try:
        dp._get_converter()
        assert seen["artifacts_path"] == str(fake_dir)
        monkeypatch.setenv(dm.MODELS_DIR_ENV, "off")
        dp._get_converter.cache_clear()
        dp._get_converter()
        assert seen["artifacts_path"] is None
    finally:
        dp._get_converter.cache_clear()


def test_pdf_converter_logs_the_source_once(converters: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    first = dp._pdf_converter()
    assert dp._pdf_converter() is first
    events = [r for r in caplog.records if r.getMessage().startswith("docling.models.source")]
    assert [r.getMessage() for r in events] == ["docling.models.source source=image"]
    assert converters.probes == 1


@pytest.mark.parametrize("setting,reason", [("off", "off"), ("/nowhere", "incomplete")])
def test_pdf_converter_hub_source_has_a_reason_and_no_probe(
    converters: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, setting: str, reason: str
) -> None:
    monkeypatch.setenv(dm.MODELS_DIR_ENV, setting)
    caplog.set_level(logging.INFO)
    dp._pdf_converter()
    assert f"docling.models.source source=hub reason={reason}" in [r.getMessage() for r in caplog.records]
    assert converters.probes == 0


def test_pdf_converter_operator_source(converters: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("DOCLING_ARTIFACTS_PATH", "/models")
    caplog.set_level(logging.INFO)
    dp._pdf_converter()
    assert "docling.models.source source=operator" in [r.getMessage() for r in caplog.records]
    assert converters.probes == 0


def test_init_failure_falls_back_to_hub_loudly(converters: Any, caplog: pytest.LogCaptureFixture) -> None:
    converters.fail = ValueError("layout config mismatch")
    caplog.set_level(logging.INFO)
    conv = dp._pdf_converter()
    assert conv.artifacts is None and dp._baked_disabled is True
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage() for r in errors] == [
        "docling.models.source source=hub reason=ValueError: layout config mismatch"
    ]
    assert dp._pdf_converter() is conv and converters.probes == 1, "the second call does not probe again"


def test_concurrent_failing_probe_runs_once(converters: Any, caplog: pytest.LogCaptureFixture) -> None:
    converters.fail = ValueError("rejected")
    caplog.set_level(logging.INFO)
    results: list[Any] = []

    def work() -> None:
        results.append(dp._pdf_converter())

    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert converters.probes == 1
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1
    assert len(converters.built) == 2, "the first converter and one rebuilt"
    assert {id(r) for r in results} == {id(converters.built[1])}


def test_memory_error_from_probe_propagates(converters: Any) -> None:
    converters.fail = MemoryError()
    with pytest.raises(MemoryError):
        dp._pdf_converter()
    assert dp._baked_disabled is False and dp._pdf_probe_done is False
    converters.fail = OSError(errno.ENOMEM, "no memory")
    with pytest.raises(OSError):
        dp._pdf_converter()
    assert dp._baked_disabled is False


def test_converter_for_picks_by_head_or_name(converters: Any) -> None:
    pdf = dp._converter_for("x.bin", b"%PDF-1.7")
    assert converters.probes == 1
    assert dp._converter_for("A.PDF", b"") is pdf
    assert dp._converter_for("a.docx", b"PK\x03\x04") is pdf  # the shared converter, no further probe
    assert converters.probes == 1


def test_docx_in_worker_does_not_probe(converters: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    class Result:
        status = types.SimpleNamespace(value="success")
        input = types.SimpleNamespace(_backend=types.SimpleNamespace(unload=lambda: None))
        document = types.SimpleNamespace(model_dump_json=lambda: "{}")

    monkeypatch.setattr(_Converter, "convert", lambda self, *a, **k: Result(), raising=False)
    assert dp._parse_document_in_worker("report.docx", b"PK\x03\x04rest") == "{}"
    assert converters.probes == 0
    assert dp._parse_document_in_worker("report.pdf", b"%PDF-1.4") == "{}"
    assert converters.probes == 1


def test_chat_docx_does_not_load_pdf_models(converters: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    from app.modules.parsers import chat_docling

    source = inspect.getsource(chat_docling.docx_to_blocks)
    assert "initialize_pipeline" not in source and "_pdf_converter" not in source
    assert "_get_converter()" in source
    assert converters.probes == 0


def test_get_converter_never_probes() -> None:
    assert "initialize_pipeline" not in __import__("inspect").getsource(dp._get_converter)


# -- U3 -----------------------------------------------------------------------------------------------------------

def test_verify_good_dir_is_clean_and_allows_cards(fake_dir: Path) -> None:
    assert dm.verify(fake_dir) == []
    (fake_dir / PINS[0].folder / "README.md").write_text("card")
    assert dm.verify(fake_dir) == []


def test_verify_reports_each_problem(fake_dir: Path) -> None:
    heron = PINS[0]
    _heron_file(fake_dir, "config.json").unlink()
    _heron_file(fake_dir, "preprocessor_config.json").write_bytes(b"x")
    weights = _heron_file(fake_dir, "model.safetensors")
    weights.write_bytes(b"y" * len(weights.read_bytes()))  # same size, other bytes
    (fake_dir / heron.folder / "extra.bin").write_bytes(b"z")
    (fake_dir / "LICENSES" / "Apache-2.0.txt").write_bytes(b"altered")
    (fake_dir / "LICENSES" / "CDLA-Permissive-2.0.txt").unlink()
    (fake_dir / "NOTICE").unlink()
    problems = "\n".join(dm.verify(fake_dir))
    assert "config.json: missing" in problems
    assert "preprocessor_config.json: size 1" in problems
    assert "model.safetensors: sha256 " in problems and "expected " in problems
    assert "extra.bin: not a pinned file" in problems
    assert "LICENSES/Apache-2.0.txt: sha256" in problems
    assert "LICENSES/CDLA-Permissive-2.0.txt: missing" in problems
    assert "NOTICE: missing" in problems


def test_verify_not_a_directory(tmp_path: Path) -> None:
    assert dm.verify(tmp_path / "nope")


def test_bake_downloads_pins_and_fixes_metadata(fake_dir: Path, tmp_path_factory: pytest.TempPathFactory,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path_factory.mktemp("baked")
    licences = fake_dir / "LICENSES"
    calls: list[dict[str, Any]] = []

    def snapshot_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        pin = next(p for p in dm.DOCLING_PDF_MODELS if p.repo_id == kwargs["repo_id"])
        for name in pin.files:
            src = fake_dir / pin.folder / name
            dst = Path(kwargs["local_dir"]) / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
        (Path(kwargs["local_dir"]) / ".cache").mkdir()
        return kwargs["local_dir"]

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    secret = fake_dir / "token"
    secret.write_text("hf_secret\n")
    monkeypatch.setattr(dm, "TOKEN_FILE", str(secret))
    monkeypatch.setenv("HF_TOKEN", "must-not-be-used")
    dm.bake(target, licences, epoch=123)
    assert [c["revision"] for c in calls] == [p.revision for p in dm.DOCLING_PDF_MODELS]
    assert all(len(c["revision"]) == 40 and set(c["allow_patterns"]) >= set(p.files)
               for c, p in zip(calls, dm.DOCLING_PDF_MODELS, strict=True))
    assert all(c["token"] == "hf_secret" for c in calls)
    assert not list(target.rglob(".cache"))
    assert "NOTICE" in {p.name for p in target.iterdir()}
    assert dm.verify(target) == []
    assert {p.stat().st_mtime for p in target.rglob("*")} == {123}
    assert {p.stat().st_mode & 0o777 for p in target.rglob("*") if p.is_file()} == {0o644}
    assert {p.stat().st_mode & 0o777 for p in target.rglob("*") if p.is_dir()} == {0o755}


def test_bake_reads_no_token_from_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_TOKEN", "from-env")
    monkeypatch.setattr(dm, "TOKEN_FILE", str(tmp_path / "absent"))
    assert dm._token() is None


def test_bake_refuses_a_licence_text_that_does_not_match(fake_dir: Path, tmp_path_factory: pytest.TempPathFactory,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **k: None)
    bad = tmp_path_factory.mktemp("lic")
    for name in dm.LICENCE_TEXTS:
        (bad / name).write_bytes(b"other")
    with pytest.raises(RuntimeError, match="licence text"):
        dm.bake(tmp_path_factory.mktemp("out"), bad)


# -- U4: the pins against the installed Docling ---------------------------------------------------------------------

def test_pins_match_docling_defaults() -> None:
    from docling.datamodel.pipeline_options import (
        LayoutObjectDetectionOptions,
        ThreadedPdfPipelineOptions,
    )
    from docling.models.utils.hf_model_download import is_pinned_revision

    for pin in PINS:
        assert is_pinned_revision(pin.revision) and len(pin.revision) == 40
        for name, file in pin.files.items():
            assert file.sha256 is None or len(file.sha256) == 64, name
    heron = PINS[0]
    options = ThreadedPdfPipelineOptions().layout_options
    assert isinstance(options, LayoutObjectDetectionOptions)
    assert options.engine_options.engine_type.value == "transformers"
    spec = options.model_spec
    assert spec.repo_id == heron.repo_id
    assert spec.revision == heron.upstream_ref
    assert heron.folder == spec.repo_id.replace("/", "--")
    assert set(PINS[1].modes) == {"accurate", "fast"}
    assert all(f"/{mode}/" in name for mode, names in PINS[1].modes.items() for name in names)


def test_tableformer_download_matches_upstream_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    import docling.models.stages.table_structure.table_structure_model as tsm

    captured: dict[str, Any] = {}

    def fake(**kwargs: Any) -> Path:
        captured.update(kwargs)
        return Path("/nowhere")

    monkeypatch.setattr(tsm, "download_hf_model", fake)
    tsm.TableStructureModel.download_models()
    table = PINS[1]
    assert captured["repo_id"] == table.repo_id
    assert captured["revision"] == table.upstream_ref
    assert tsm.TableStructureModel._model_repo_folder == table.folder
    for mode in ("accurate", "fast"):
        assert any(f"/{mode}/" in name for name in table.files)


# -- U5 / U6 ---------------------------------------------------------------------------------------------------------

def test_cli_reports_baked_models_offline(fake_dir: Path, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[int] = []
    monkeypatch.setattr(dm, "fetch", lambda: calls.append(1) or [])
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert dm.main([]) == 0
    out = capsys.readouterr().out
    assert "docling-project/docling-layout-heron (in the image)" in out
    assert "docling-project/docling-models (in the image)" in out
    assert calls == []


def test_cli_off_fills_cache(fake_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv(dm.MODELS_DIR_ENV, "off")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(dm, "fetch", lambda: ["docling-project/docling-models"])
    assert dm.main([]) == 0
    assert capsys.readouterr().out.strip() == "docling-project/docling-models"


def test_cli_verify_exit_codes(fake_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert dm.main(["verify", str(fake_dir)]) == 0
    _heron_file(fake_dir, "config.json").unlink()
    assert dm.main(["verify", str(fake_dir)]) == 1
    assert "config.json: missing" in capsys.readouterr().err


def test_non_default_dir_is_hashed_once(fake_dir: Path, tmp_path_factory: pytest.TempPathFactory,
                                        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    other = tmp_path_factory.mktemp("custom")
    import shutil

    shutil.copytree(fake_dir, other, dirs_exist_ok=True)
    monkeypatch.setenv(dm.MODELS_DIR_ENV, str(other))
    counter = {"n": 0}
    real = dm.verify
    monkeypatch.setattr(dm, "verify", lambda *a, **k: counter.__setitem__("n", counter["n"] + 1) or real(*a, **k))
    assert dp._baked_artifacts_path("accurate") == str(other)
    assert dp._baked_artifacts_path("fast") == str(other)
    assert counter["n"] == 1
    # same size, other bytes
    monkeypatch.setattr(dp, "_baked_verified", {})
    weights = other / PINS[0].folder / "model.safetensors"
    weights.write_bytes(b"#" * len(weights.read_bytes()))
    assert dp._baked_artifacts_path("accurate") is None
    assert "model.safetensors" in caplog.text


def test_default_dir_is_never_hashed(fake_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> list[str]:
        raise AssertionError("hashed")

    monkeypatch.setattr(dm, "verify", boom)
    assert dp._baked_artifacts_path("accurate") == str(fake_dir)
    monkeypatch.setenv(dm.MODELS_DIR_ENV, str(fake_dir))
    assert dp._baked_artifacts_path("accurate") == str(fake_dir)


def test_a_rebuild_inside_the_cache_clear_window_never_reads_the_rejected_dir(
    fake_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A converter another thread builds between ``cache_clear()`` and the flag must not read the rejected directory:
    the flag is set first. ``cache_clear`` here clears and then asks for the converter, as that thread would."""
    built: list[_Converter] = []

    def probe(conv: _Converter) -> None:
        if conv.artifacts is not None:
            raise ValueError("rejected")

    @functools.lru_cache(maxsize=1)
    def get() -> _Converter:
        conv = _Converter(dp._baked_artifacts_path("accurate"), probe)
        built.append(conv)
        return conv

    real_clear = get.cache_clear

    def clear_then_race() -> None:
        real_clear()
        get()

    monkeypatch.setattr(get, "cache_clear", clear_then_race, raising=False)
    monkeypatch.setattr(dp, "_get_converter", get)
    monkeypatch.setattr(dp, "_pdf_probe_done", False)
    monkeypatch.setattr(dp, "require_off_loop", lambda: None)
    conv = dp._pdf_converter()
    assert conv.artifacts is None, "the PDF converter after a rejected probe still reads the rejected directory"
    assert dp._converter_for("a.pdf", b"%PDF-").artifacts is None


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("[enforce fail at alloc_cpu.cpp:117] . DefaultCPUAllocator: can't allocate memory: you tried to allocate 1 bytes"),
        RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"),
    ],
    ids=["cpu_allocator", "out_of_memory"],
)
def test_a_torch_allocation_failure_in_the_probe_is_raised_not_latched(
    converters: Any, caplog: pytest.LogCaptureFixture, failure: RuntimeError
) -> None:
    converters.fail = failure
    caplog.set_level(logging.INFO)
    with pytest.raises(RuntimeError, match="allocate|out of memory"):
        dp._pdf_converter()
    assert dp._baked_disabled is False and dp._pdf_probe_done is False
    assert not [r for r in caplog.records if r.levelno == logging.ERROR]
    converters.fail = None
    assert dp._pdf_converter().artifacts is not None, "the next PDF still reads the image's models"


def test_an_allocation_failure_behind_another_error_counts_too() -> None:
    try:
        try:
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        except RuntimeError as inner:
            raise ValueError("could not load the layout model") from inner
    except ValueError as outer:
        assert dp._is_out_of_memory(outer)
    assert not dp._is_out_of_memory(RuntimeError("layer shape mismatch"))
