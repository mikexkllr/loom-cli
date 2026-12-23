"""Offloading oversized output to disk, and the compaction middleware's promise
to degrade instead of breaking a build."""

import pytest

pytest.importorskip("deepagents")

from langchain_core.language_models import FakeListChatModel

from loom.core import artifact_store as store_mod
from loom.core.artifact_store import ArtifactStore, compaction_trigger, summarization_middleware
from loom.core.config import LoomConfig


def test_only_output_over_the_budget_leaves_the_context(tmp_path):
    store = ArtifactStore(tmp_path / "deep" / "artifacts")
    config = LoomConfig(artifact_offload_tokens=50)
    assert store.maybe_offload("short", config) == "short"
    assert list(store.root.iterdir()) == []

    big = "zeile mit umlaut: ü\n" * 200
    ref = store.maybe_offload(big, config, label="pytest")
    (path,) = store.root.iterdir()
    assert path.read_text(encoding="utf-8") == big
    assert path.name.startswith("pytest-") and str(path) in ref and len(ref) < len(big)


def test_the_same_output_twice_is_one_file_and_different_output_is_two(tmp_path):
    store = ArtifactStore(tmp_path)
    assert store.offload("a" * 100) == store.offload("a" * 100)
    store.offload("b" * 100)
    assert len(list(tmp_path.iterdir())) == 2


def test_an_artifact_reads_back_by_path_or_uri(tmp_path):
    store = ArtifactStore(tmp_path)
    store.offload("the detail")
    (path,) = tmp_path.iterdir()
    assert store.read(str(path)) == store.read(f"artifact://{path}") == "the detail"


def test_the_reference_offload_returns_can_be_read(tmp_path):
    store = ArtifactStore(tmp_path)
    assert store.read(store.offload("the detail")) == "the detail"


def test_a_tiny_window_never_compacts_on_the_first_message(monkeypatch):
    config = LoomConfig(compaction_threshold=0.5)
    monkeypatch.setattr(LoomConfig, "context_window_for", lambda self, m, default=0: 2_048)
    assert compaction_trigger(config, "ollama/tiny") == 4_000
    monkeypatch.setattr(LoomConfig, "context_window_for", lambda self, m, default=0: 100_000)
    assert compaction_trigger(config, "ollama/big") == 50_000


def test_a_model_that_cannot_be_built_keeps_the_default_compaction(monkeypatch, tmp_path):
    from deepagents.backends import FilesystemBackend

    def no_key(*a, **k):
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    monkeypatch.setattr("loom.core.model_router.build_model", no_key)
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    assert summarization_middleware(LoomConfig(), backend) is None


def test_the_middleware_is_built_on_the_model_that_runs_not_the_configured_one(monkeypatch, tmp_path):
    from deepagents.backends import FilesystemBackend

    built = []
    model = FakeListChatModel(responses=["x"])
    monkeypatch.setattr("loom.core.model_router.build_model", lambda m, c: built.append(m) or model)
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    config = LoomConfig(orchestrator="claude-sonnet-5")
    assert summarization_middleware(config, backend, model_string="ollama/qwen3:4b") is not None
    assert built == ["ollama/qwen3:4b"]


def test_upstream_rejecting_our_arguments_degrades_to_none(monkeypatch):
    def changed(*a, **k):
        raise TypeError("unexpected keyword argument 'trigger'")

    monkeypatch.setattr("deepagents.middleware.summarization.SummarizationMiddleware", changed)
    assert store_mod.summarization_middleware(LoomConfig(), None, model=object()) is None
