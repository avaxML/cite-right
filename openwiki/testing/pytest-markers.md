---
type: testing-reference
title: Pytest Markers and Optional Dependencies
description: Agent-only reference for tests/conftest.py. Documents the seven markers registered in pytest_configure, the rust_core and rust_core_with_blocks fixtures, the requires_* skip decorators and their probes, importorskip and environment gates for optional dependencies, and the align_pair_blocks_details capability check for the Rust extension.
tags: [pytest, markers, optional-dependencies, rust, spacy, embeddings, tiktoken, huggingface, pysbd, slow, skip-decorators, fixtures, conftest, abi3, _core, match-blocks]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-b774a369d680d48a9a4648c3
    resource: repo://rust_core/Cargo.toml
  - id: openwiki-source-5e3251d7fd54ced7f7fb97fd
    resource: repo://rust_core/src/lib.rs
  - id: openwiki-source-8c2260658c1a4514202dea35
    resource: repo://rust_core/src/smith_waterman.rs
  - id: openwiki-source-edff227b75f84c03f46d0ad0
    resource: repo://src/cite_right/core/aligner_rust.py
  - id: openwiki-source-f0a6e7dc03522b2682f88655
    resource: repo://tests/conftest.py
  - id: openwiki-source-811d84c9631d27a47d6421e0
    resource: repo://tests/test_alignment_rust_parity.py
  - id: openwiki-source-0b33dd5875ebfdc95765d3bf
    resource: repo://tests/test_backend_status_parity.py
  - id: openwiki-source-cce21eea781802cf8abb7d2e
    resource: repo://tests/test_citations_api.py
  - id: openwiki-source-ed3843d128139ec63fe718cd
    resource: repo://tests/test_citations_embeddings.py
  - id: openwiki-source-81dc541c73d5fbfa6a7e1947
    resource: repo://tests/test_citations_multi_span.py
  - id: openwiki-source-c19184933e02abf94a1d8996
    resource: repo://tests/test_citations_spacy.py
  - id: openwiki-source-80f294a40e89a55a58070064
    resource: repo://tests/test_contradiction_detection.py
  - id: openwiki-source-65928cca2ebb9ea6c0a8088e
    resource: repo://tests/test_fact_verification.py
  - id: openwiki-source-fa870c43cb320c9eee84e785
    resource: repo://tests/test_integrations.py
  - id: openwiki-source-61cbfe170d8c82a627f10456
    resource: repo://tests/test_inverted_index.py
  - id: openwiki-source-e382b87c132d39a54cbb70c7
    resource: repo://tests/test_multilingual_content.py
  - id: openwiki-source-5ddf2e3b4fca9c3c6270fdcf
    resource: repo://tests/test_rust_prepare_with_embeddings.py
  - id: openwiki-source-080e59970ba842db8a5af39c
    resource: repo://tests/test_segmenter.py
  - id: openwiki-source-504b2f2935732e841fcda112
    resource: repo://tests/test_status_reasons.py
  - id: openwiki-source-36b939d58e5df2aab8391f30
    resource: repo://tests/test_tokenizer_huggingface.py
  - id: openwiki-source-0fa240144dc0ad4bb220ac81
    resource: repo://tests/test_tokenizer_tiktoken.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Pytest Markers and Optional Dependencies

`tests/conftest.py` is the shared source of gate definitions for optional-dependency tests in this repo. It registers seven marker names, defines availability probes and fixtures for the Rust extension `cite_right._core`, and defines `skipif` decorators (`requires_rust`, `requires_rust_blocks`, `requires_spacy`, `requires_spacy_model`, `requires_embeddings`, `requires_tiktoken`, `requires_huggingface`, `requires_pysbd`) that test files import from `.conftest`. The same conftest also defines `basic_citation_config`, `multi_span_config`, `paper_scenario_config`, the unused `spacy_nlp` fixture, and the DSPy paper-scenario source strings reused across the test suite, but this page covers only the marker, probe, fixture, and skip surface.

Two distinctions matter for anyone editing or selecting tests. First, registration is not gating: `pytest_configure` only makes the seven names known to pytest, and in the current tree no test applies them as `pytest.mark.rust`, `pytest.mark.spacy`, and so on. Actual skipping comes from the `skipif` decorators, fixtures, `pytest.importorskip` calls, an embeddings environment-variable opt-in, and a few local gates in individual test files. Second, the Rust gates are two-level: a test that touches the Rust extension must skip cleanly when `cite_right._core` is not importable, and a test that needs match blocks must additionally skip when the extension is importable but lacks `align_pair_blocks_details`. Skip messages are concrete, so a missing optional dependency is reported as the reason for the skip rather than as a failure, but the exact wording depends on which mechanism fired.

## Marker Registration

`pytest_configure` in `tests/conftest.py` registers seven markers with `config.addinivalue_line("markers", ...)` and installs no marker-based skipping of its own:

| Marker | Registered in conftest as | Current gating in the suite |
| --- | --- | --- |
| `rust` | requires Rust extension | `requires_rust` skipif, the `rust_core` fixture, `pytest.param(..., marks=requires_rust)`, and `importorskip("cite_right._core")` in the status-reasons backend fixture |
| `spacy` | requires spaCy and en_core_web_sm model | `requires_spacy_model` in the spaCy citation and segmenter tests; a local constructor gate in the fact-verification tests |
| `embeddings` | requires sentence-transformers | `CITE_RIGHT_RUN_EMBEDDINGS_TESTS=1` opt-in plus `importorskip("sentence_transformers")` in the embeddings tests |
| `tiktoken` | requires tiktoken | Module-level `importorskip("tiktoken")` in the tokenizer suite; `requires_tiktoken` stacked once with `requires_rust` in the Rust-prepare suite |
| `huggingface` | requires transformers/tokenizers | Module-level `importorskip` for both packages in the tokenizer suite |
| `pysbd` | requires pysbd | `requires_pysbd` in the segmenter and multilingual suites |
| `slow` | marks tests as slow | No test currently carries the marker; it only becomes a selection lever if a test is marked in the future |

`pyproject.toml` does not redeclare the markers. Its `[tool.pytest.ini_options]` section sets `testpaths`, file and function patterns, and warning filters, and carries the comment "Markers are registered in conftest.py via `pytest_configure`". Registration makes the names known to pytest if a test applies one, including under `--strict-markers`, but a `-m rust` or `-m slow` selection in the current tree selects nothing because no test carries those marks.

The capability gates behind the `rust` and `spacy` names cover the largest surfaces. On the Rust side, `requires_rust` gates the Smith-Waterman parity tests, the inverted-index tests, the Rust-prepare tests, tokenizer parity, and backend-parity tests, while `requires_rust_blocks` gates the narrower match-blocks tests. On the spaCy side, `requires_spacy_model` gates `SpacySegmenter` and `SpacyAnswerSegmenter` tests in `tests/test_citations_spacy.py` and `tests/test_segmenter.py`, and the `SpacyClaimDecomposer` tests in `tests/test_fact_verification.py` use a local gate instead.

The `slow` marker is registered but currently unused. It has no availability probe and does not skip by itself; it would only act as a `-m 'not slow'` or `-m slow` selection filter for tests that carry it.

## Rust Extension Fixtures

Two fixtures hand the imported `cite_right._core` module to a test, skipping when the module or the required capability is absent.

`rust_core` returns the `cite_right._core` module object when it imports, and calls `pytest.skip("Rust extension not built")` on `ImportError`. In the current tree it is requested only by `tests/test_alignment_rust_parity.py`, where the non-blocks tests call `align_pair_details`, `align_best`, `align_best_details`, `align_topk_details`, and `align_batch_details` on the raw module. Other Rust-gated tests generally exercise the public aligner, prepared corpus, or citation builders rather than the raw module, so they use the decorator or parameter marks described below instead of this fixture.

`rust_core_with_blocks` additionally requires `hasattr(_core, "align_pair_blocks_details")`. When the module is importable but that symbol is missing, the fixture calls `pytest.skip("Rust extension is missing align_pair_blocks_details (rebuild required)")`. The capability check is the contract-level test for whether this extension build can drive the `multi_span_evidence` path through raw entry points.

The check exists because an extension build can import cleanly yet be incomplete: without the gate, a blocks test would fail with `AttributeError` instead of skipping. Note the scope limits. The conftest probe checks only `align_pair_blocks_details`. `RustSmithWatermanAligner(return_match_blocks=True)` checks both `align_pair_blocks_details` and `align_batch_blocks_details` at construction time and raises `RuntimeError` with a "rebuild it or use backend='python'" message if either is missing, and with `return_match_blocks=False` it checks `align_pair_details` and `align_batch_details`. A build that has the pair-blocks symbol but not the batch-blocks symbol therefore passes the conftest blocks gate but fails construction of the wrapper in blocks mode. Conversely, the non-blocks wrapper check is what `tests/test_citations_api.py` pins with a fake core exposing only `align_pair`: `backend="auto"` falls back to the Python results, while `backend="rust"` raises `RuntimeError` matching "detailed alignment".

The current `_core` module registration in `rust_core/src/lib.rs` exports `align_pair`, `align_pair_details`, `align_pair_blocks_details`, `align_best`, `align_best_details`, `align_topk_details`, `align_batch_details`, `align_batch_blocks_details`, `rust_tokenize_and_prepare`, `rust_align_batch_candidates`, and `rust_build_citations_fast`, plus the `InvertedIndex`, `PreparedCorpus`, and `AliasRemap` classes. Tests depend directly on only part of that surface: the alignment parity suite calls the `*_details` alignment functions and `align_pair_blocks_details` through the fixtures, the tokenizer parity suite calls `rust_tokenize_and_prepare` directly, and the backend-parity, citation-support, and paraphrase-alias suites monkeypatch `PreparedCorpus.build_citations` and `rust_build_citations_fast` to track which native builder ran. `rust_align_batch_candidates` is exported by the module but has no Python caller or test in the current tree, and `align_batch_with_match_blocks` is not a Python export at all: it is an internal Rust helper in `rust_core/src/smith_waterman.rs` behind `align_batch_blocks_details` and the legacy fast citation builder. The extension is built as an abi3 module (`abi3-py311` in `rust_core/Cargo.toml`, `module-name = "cite_right._core"` in `pyproject.toml`), but the conftest capability check keys on symbol presence, not on wheel version.

## Rust Skip Decorators

`requires_rust` and `requires_rust_blocks` are `pytest.mark.skipif` objects whose conditions are evaluated at conftest import time from the same probes as the fixtures, so the decorator decision and the fixture decision agree. Their reason strings are not identical, though:

- `requires_rust` — `pytest.mark.skipif(not _rust_available(), reason="Rust extension not built")`. The reason matches the `rust_core` fixture message.
- `requires_rust_blocks` — `pytest.mark.skipif(not _rust_has_blocks_details(), reason="Rust extension missing align_pair_blocks_details")`. This reason differs from the `rust_core_with_blocks` fixture message ("Rust extension is missing align_pair_blocks_details (rebuild required)"), even though both gates key on the same `hasattr(_core, "align_pair_blocks_details")` probe.

`requires_rust` is the broad gate. It is applied to whole tests in `tests/test_alignment_rust_parity.py`, `tests/test_inverted_index.py`, `tests/test_rust_prepare_with_embeddings.py`, `tests/test_paraphrase_support.py`, `tests/test_paraphrase_alias_fixtures.py`, `tests/test_citations_api.py`, `tests/test_backend_status_parity.py`, and `tests/test_tokenizer_rust_parity.py`, and it is also attached to individual `pytest.param` cases with `marks=requires_rust` in `tests/test_backend_status_parity.py`, `tests/test_citation_support.py`, `tests/test_contradiction_detection.py`, `tests/test_term_aliases.py`, and `tests/test_tokenizer_rust_parity.py`, so only the Rust parameter case skips while its Python sibling still runs. The shape varies by what the test needs: raw-module parity tests pair `@requires_rust` with the `rust_core` fixture; the wrapper test `test_rust_wrapper_align_best_details_matches_extension` is decorated but takes no fixture because it constructs `RustSmithWatermanAligner` itself; the inverted-index and Rust-prepare tests are decorated but use `PreparedCitationCorpus` and `align_citations` rather than the raw module.

`requires_rust_blocks` is narrower. It is used by four tests in `tests/test_alignment_rust_parity.py` (the equal-score coverage regression, the `align_pair_blocks_details` blocks match, the blocks-vs-non-blocks traceback identity test, and the wrapper batch ordered-results test) and by the single end-to-end test `test_align_citations_multi_span_python_and_rust_backends_match` in `tests/test_citations_multi_span.py`; the other multi-span tests in that file run ungated on `backend="python"`. The direct-entry-point tests take `rust_core_with_blocks`, while the wrapper batch test takes no fixture and constructs `RustSmithWatermanAligner(return_match_blocks=True)`.

`requires_rust_blocks` is intentionally strict at the pair level: a build that has `align_pair_details` but not `align_pair_blocks_details` still skips, because the multi-span path cannot run. It is not a complete blocks-capability proof, however, because the conftest probe does not check `align_batch_blocks_details`; a build missing only the batch symbol passes the decorator and then fails wrapper construction with `RuntimeError` instead of `AttributeError`.

## Optional-Dependency Skip Decorators

The remaining conftest decorators are the canonical package gates for their domains, but their current usage is uneven:

- `requires_spacy` — skips if `spacy` is not importable. Reason: `"spaCy is not installed"`. Defined but not currently imported by any test; spaCy tests that need a parser use the model gate below.
- `requires_spacy_model` — skips if `spacy` is missing or `spacy.load("en_core_web_sm")` raises `OSError`. Reason: `"spaCy model en_core_web_sm not installed"`. Used by `tests/test_citations_spacy.py` and `tests/test_segmenter.py`.
- `requires_embeddings` — skips if `sentence_transformers` is not importable. Reason: `"sentence-transformers is not installed"`. Defined but not currently imported by any test; the embeddings suites use the environment opt-in and `importorskip` instead.
- `requires_tiktoken` — skips if `tiktoken` is not importable. Reason: `"tiktoken is not installed"`. Used once, stacked with `@requires_rust` on `test_custom_tokenizer_falls_back_to_python` in `tests/test_rust_prepare_with_embeddings.py`.
- `requires_huggingface` — skips unless both `transformers` and `tokenizers` are importable. Reason: `"transformers/tokenizers not installed"`. Defined but not currently imported by any test; the HuggingFace tokenizer suite uses module-level `importorskip` instead.
- `requires_pysbd` — skips if `pysbd` is not importable. Reason: `"pysbd is not installed"`. Used throughout `tests/test_segmenter.py` and by two tests in `tests/test_multilingual_content.py`.

Most probes are `importlib.util.find_spec(...)` calls, so checking for the package does not import it. There are two exceptions. The Rust probes import `cite_right._core` (they must, to test for the blocks symbol), and `_spacy_model_available()` imports `spacy` and actually calls `spacy.load("en_core_web_sm")`, returning `False` on `OSError` because the model is a separate download from the `spacy` package; `pip install "cite-right[spacy]"` installs the package but the model still needs `python -m spacy download en_core_web_sm`. Because every `skipif` condition is evaluated when `tests/conftest.py` is imported, collection triggers the Rust import and, when spaCy is installed, a real model load, and the resulting skip decisions are frozen for the session; monkeypatching modules later does not retroactively change them.

Several files gate per module or per fixture with `pytest.importorskip` instead of the conftest decorators. `tests/test_tokenizer_tiktoken.py` calls `pytest.importorskip("tiktoken")` at the top of the module, and `tests/test_tokenizer_huggingface.py` does the same for both `transformers` and `tokenizers`; both are the right shape when every test in the file needs the dependency. The embeddings fixture in `tests/test_citations_embeddings.py` and the helper in `tests/test_multilingual_content.py` call `pytest.importorskip("sentence_transformers")` at fixture setup. `tests/test_status_reasons.py` gates its Rust parameter with `pytest.importorskip("cite_right._core")` inside the `backend` fixture, so the Python parameter still runs while the Rust parameter skips.

Two further gates live entirely outside conftest. The `SpacyClaimDecomposer` fixtures in `tests/test_fact_verification.py` try to construct the decomposer and call `pytest.skip("spaCy not installed")` on `RuntimeError`, a different message and mechanism from `requires_spacy_model`. And `tests/test_integrations.py` gates the LangChain and LlamaIndex extras with local `skipif` marks over the `LANGCHAIN_AVAILABLE` and `LLAMAINDEX_AVAILABLE` booleans exported by `cite_right`, including inverse gates that run only when the library is absent; there are no conftest markers or decorators for those extras even though `pyproject.toml` declares them.

The embeddings suites add an environment opt-in before any package or model check. `tests/test_citations_embeddings.py` module-skips unless `CITE_RIGHT_RUN_EMBEDDINGS_TESTS` equals `"1"` (reason: `"Set CITE_RIGHT_RUN_EMBEDDINGS_TESTS=1 to run embeddings tests"`); when enabled, its fixture importorskips `sentence_transformers` and skips with `"Embedding model is not available offline: ..."` if constructing `SentenceTransformerEmbedder` raises `OSError`. The `TestMultilingualSemanticEmbeddings` class in `tests/test_multilingual_content.py` is `skipif`-gated on the same variable, and its helper importorskips `sentence_transformers`, tries a multilingual model, falls back to a smaller one, and skips with `"Embedding model not available: ..."` on `OSError`. The env var is therefore an opt-in in front of both the package check and the model download, not merely an extra decorator.

## Decision Flow

```mermaid
flowchart TD
    A["Test collected"] --> B["conftest probes evaluated at import time"]
    B --> C{"Rust gate present?"}
    C -- "yes" --> D{"cite_right._core importable?"}
    D -- "no" --> S1["Skip Rust extension not built"]
    D -- "yes" --> E{"Blocks gate present?"}
    E -- "yes" --> F{"align_pair_blocks_details present?"}
    F -- "no" --> S2["Skip missing align_pair_blocks_details"]
    F -- "yes" --> R["Run test"]
    E -- "no" --> R
    C -- "no" --> G{"Other gate present?"}
    G -- "spaCy package or model" --> H{"find_spec and model load pass?"}
    H -- "no" --> S3["Skip spaCy or model reason"]
    H -- "yes" --> R
    G -- "embeddings opt-in" --> I{"CITE_RIGHT_RUN_EMBEDDINGS_TESTS equals 1?"}
    I -- "no" --> S4["Skip set env var to run embeddings tests"]
    I -- "yes" --> J{"sentence_transformers importable?"}
    J -- "no" --> S5["Skip package or model reason"]
    J -- "yes" --> R
    G -- "tiktoken huggingface pysbd" --> K{"Required packages importable?"}
    K -- "no" --> S6["Skip with package reason"]
    K -- "yes" --> R
    G -- "none" --> R
```

Each gate is independent: an embeddings test stacked with a Rust gate must pass both, and a `pytest.param` Rust case skips alone while its Python sibling runs. The registered marker names and the `slow` mark take no part in this flow in the current tree; they only affect marker registration and would-be `-m` selection.

## How The Fixtures And Decorators Interact

`rust_core` and `rust_core_with_blocks` are the only Rust fixtures, and `spacy_nlp` is a defined-but-currently-unrequested spaCy fixture in the same conftest. The interaction rules are:

- Raw-module parity tests pair the matching decorator with the matching fixture (`requires_rust` with `rust_core`, `requires_rust_blocks` with `rust_core_with_blocks`), so the skip fires at decoration time and the fixture hands over the module when the gate passes. This pairing is a convention for tests that need the raw module, not a suite-wide rule.
- A test decorated with `@requires_rust` or `@requires_rust_blocks` that does not take the fixture still skips when its probe failed at import time; the test body is responsible for its own import or construction. This is the common shape for public-API tests such as the inverted-index, Rust-prepare, and wrapper tests.
- A test that takes the `rust_core` fixture without the decorator still skips on `ImportError` at fixture setup, and `rust_core_with_blocks` additionally skips when `align_pair_blocks_details` is missing. The skip happens later than decoration time, but the outcome is the same.
- Parameter-level marks (`marks=requires_rust`) and the status-reasons `backend` fixture skip only the Rust case of a parametrized test, leaving the Python case to run.

Taking `rust_core` instead of `rust_core_with_blocks` in a blocks test is safe only while the matching `requires_rust_blocks` decorator is also present to catch a missing pair-blocks symbol; without either blocks gate, an incomplete build surfaces as `AttributeError` on the raw module or `RuntimeError` from wrapper construction. And because the conftest blocks probe checks only the pair symbol, even a correctly paired test can fail at wrapper construction if `align_batch_blocks_details` alone is missing.

`spacy_nlp` calls `pytest.importorskip("spacy")` and then tries `spacy.load("en_core_web_sm")`, skipping with `"spaCy model en_core_web_sm not installed"` on `OSError`, but no current test requests it. The spaCy tests instead use `requires_spacy_model` or, in the fact-verification file, construct the decomposer inside a try/except that skips on `RuntimeError`.

## Pointers

- `tests/conftest.py` — marker registration in `pytest_configure`; the `_rust_available` / `_rust_has_blocks_details` / `_spacy_available` / `_spacy_model_available` / `_embeddings_available` / `_tiktoken_available` / `_huggingface_available` / `_pysbd_available` probes; `requires_rust` / `requires_rust_blocks` / `requires_spacy` / `requires_spacy_model` / `requires_embeddings` / `requires_tiktoken` / `requires_huggingface` / `requires_pysbd`; and the `rust_core` / `rust_core_with_blocks` / `spacy_nlp` fixtures.
- `pyproject.toml` — `[project.optional-dependencies]` for `spacy`, `embeddings`, `tiktoken`, `huggingface`, `pysbd`, `langchain`, and `llamaindex`; `[tool.pytest.ini_options]` note that markers are registered in conftest rather than redeclared; `[tool.maturin]` module name `cite_right._core`.
- `rust_core/Cargo.toml` and `rust_core/src/lib.rs` — the abi3 build setting and the `_core` module registration whose exports the Rust gates probe. `rust_core/src/smith_waterman.rs` holds the internal `align_batch_with_match_blocks` helper behind the batch-blocks entry point.
- `src/cite_right/_core.pyi` — the stub surface for the extension classes and alignment functions.
- `src/cite_right/core/aligner_rust.py` — `RustSmithWatermanAligner`, whose construction-time checks (`align_pair_details` plus `align_batch_details`, or both blocks entry points in match-blocks mode) are stricter than the conftest blocks probe.
- `tests/test_alignment_rust_parity.py` — the only consumer of the `rust_core` fixtures and the primary consumer of `requires_rust` and `requires_rust_blocks`.
- `tests/test_inverted_index.py`, `tests/test_rust_prepare_with_embeddings.py`, `tests/test_paraphrase_support.py`, `tests/test_paraphrase_alias_fixtures.py`, `tests/test_citations_api.py`, `tests/test_backend_status_parity.py`, `tests/test_tokenizer_rust_parity.py` — decorator-level `requires_rust` consumers using public APIs, wrappers, or parameter marks rather than the raw-module fixtures.
- `tests/test_citations_api.py` — also pins incomplete-core behavior: an `_core` exposing only `align_pair` falls back under `backend="auto"` and raises under `backend="rust"`.
- `tests/test_citations_multi_span.py` — single `requires_rust_blocks` end-to-end Rust-vs-Python multi-span test; the remaining tests run on the Python backend ungated.
- `tests/test_backend_status_parity.py`, `tests/test_citation_support.py`, `tests/test_paraphrase_alias_fixtures.py` — monkeypatch tracking of `PreparedCorpus.build_citations` versus `rust_build_citations_fast`.
- `tests/test_citations_spacy.py`, `tests/test_segmenter.py` — `requires_spacy_model` and `requires_pysbd` consumers.
- `tests/test_fact_verification.py` — local spaCy constructor gate for `SpacyClaimDecomposer`.
- `tests/test_tokenizer_tiktoken.py`, `tests/test_tokenizer_huggingface.py` — module-level `pytest.importorskip` rather than the conftest decorators.
- `tests/test_citations_embeddings.py`, `tests/test_multilingual_content.py` — `CITE_RIGHT_RUN_EMBEDDINGS_TESTS=1` opt-in in front of the `sentence-transformers` package and model checks.
- `tests/test_status_reasons.py` — `importorskip("cite_right._core")` in the `backend` fixture gating only the Rust parameter.
- `tests/test_integrations.py` — local LangChain/LlamaIndex availability gates outside conftest.
- [Rust Acceleration](../advanced/rust-acceleration.md) — the public-facing Rust extension guide, including backend selection and the fallback when `_core` is missing or incomplete.
- [Contract Tests](contract-tests.md) — the parity contract enforced by `tests/test_alignment_rust_parity.py`, including the tie-breaker and the `align_pair_blocks_details` shape.
