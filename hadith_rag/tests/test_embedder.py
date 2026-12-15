import builtins

import pytest

from hadith_rag.embedder import BGEM3Embedder


def test_missing_flagembedding_reports_install_guidance(monkeypatch):
    original_import = builtins.__import__

    def import_without_flagembedding(name, *args, **kwargs):
        if name == "FlagEmbedding":
            raise ModuleNotFoundError(
                "No module named 'FlagEmbedding'",
                name="FlagEmbedding",
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_flagembedding)

    with pytest.raises(RuntimeError, match="FlagEmbedding is required for BGE-M3"):
        BGEM3Embedder()


def test_flagembedding_internal_import_error_is_not_mislabeled(monkeypatch):
    original_import = builtins.__import__

    def import_with_incompatible_dependency(name, *args, **kwargs):
        if name == "FlagEmbedding":
            raise ImportError(
                "cannot import name 'is_torch_fx_available'",
                name="transformers.utils.import_utils",
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_incompatible_dependency)

    with pytest.raises(ImportError, match="is_torch_fx_available"):
        BGEM3Embedder()
