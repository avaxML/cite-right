---
type: testing-reference
title: Pytest Markers and Optional Dependencies
description: Agent-only reference for tests/conftest.py. Documents the seven registered markers (rust, spacy, embeddings, tiktoken, huggingface, pysbd, slow), the rust_core and rust_core_with_blocks fixtures, and the requires_rust / requires_rust_blocks skip decorators used to gate tests on the optional Rust extension and optional dependency extras.
tags: [pytest, markers, optional-dependencies, rust, spacy, embeddings, tiktoken, huggingface, pysbd, slow, skip-decorators, fixtures, conftest, abi3, _core, match-blocks]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-b774a369d680d48a9a4648c3
    resource: repo://rust_core/Cargo.toml
  - id: openwiki-source-5e3251d7fd54ced7f7fb97fd
    resource: repo://rust_core/src/lib.rs
  - id: openwiki-source-0b1b3279f2fdef17b4081691
    resource: repo://src/cite_right/_core.pyi
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-edff227b75f84c03f46d0ad0
    resource: repo://src/cite_right/core/aligner_rust.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-f0a6e7dc03522b2682f88655
    resource: repo://tests/conftest.py
  - id: openwiki-source-811d84c9631d27a47d6421e0
    resource: repo://tests/test_alignment_rust_parity.py
  - id: openwiki-source-0b33dd5875ebfdc95765d3bf
    resource: repo://tests/test_backend_status_parity.py
  - id: openwiki-source-ed3843d128139ec63fe718cd
    resource: repo://tests/test_citations_embeddings.py
  - id: openwiki-source-81dc541c73d5fbfa6a7e1947
    resource: repo://tests/test_citations_multi_span.py
  - id: openwiki-source-c19184933e02abf94a1d8996
    resource: repo://tests/test_citations_spacy.py
  - id: openwiki-source-80f294a40e89a55a58070064
    resource: repo://tests/test_contradiction_detection.py
  - id: openwiki-source-61cbfe170d8c82a627f10456
    resource: repo://tests/test_inverted_index.py
  - id: openwiki-source-e382b87c132d39a54cbb70c7
    resource: repo://tests/test_multilingual_content.py
  - id: openwiki-source-7f296f237e0fb19bbf8abc82
    resource: repo://tests/test_paraphrase_alias_fixtures.py
  - id: openwiki-source-5ddf2e3b4fca9c3c6270fdcf
    resource: repo://tests/test_rust_prepare_with_embeddings.py
  - id: openwiki-source-504b2f2935732e841fcda112
    resource: repo://tests/test_status_reasons.py
  - id: openwiki-source-36b939d58e5df2aab8391f30
    resource: repo://tests/test_tokenizer_huggingface.py
  - id: openwiki-source-3e26afa3cc5a306b47c12606
    resource: repo://tests/test_tokenizer_rust_parity.py
  - id: openwiki-source-0fa240144dc0ad4bb220ac81
    resource: repo://tests/test_tokenizer_tiktoken.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# Pytest Markers and Optional Dependencies

`tests/conftest.py` is the single source of truth for the optional-dependency test gates in this repo. It registers seven pytest markers, defines availability probes for the Rust extension and for the optional `[spacy]`, `[embeddings]`, `[tiktoken]`, `[huggingface]`, and `[pysbd]` extras, and exposes fixtures and skip decorators that other test files import to gate their tests cleanly. The same conftest also defines `basic_citation_config`, `multi_span_config`, `paper_scenario_config`, and the DSPy paper-scenario source strings reused across the test suite, but this page covers only the marker / fixture / skip surface.

Registration alone does not gate anything. The seven markers are vocabulary for `-m` selection and for `--strict-markers`; the actual skipping is done by the `pytest.mark.skipif` decorators, by fixtures that call `pytest.skip`, by module-level `pytest.importorskip`, or by file-local environment opt-ins. A test that touches the Rust extension skips cleanly only when it asks for one of those gates: `requires_rust` / the `rust_core` fixture for a missing `cite_right._core`, or `requires_rust_blocks` / the `rust_core_with_blocks` fixture when it also needs the match-blocks entry points for the `multi_span_evidence` path. A test that touches spaCy likewise needs `requires_spacy_model` or the `spacy_nlp` fixture when it needs the `en_core_web_sm` model, not just the package. Skip messages are concrete, so a missing optional dependency is reported as the reason for the skip rather than as a failure.

## Marker Registration

`pytest_configure` in `tests/conftest.py` registers the seven markers with `config.addinivalue_line("markers", ...)`:

| Marker | Registered meaning | Skip reason from the matching conftest gates |
| --- | --- | --- |
| `rust` | requires Rust extension | `"Rust extension not built"` |
| `spacy` | requires spaCy and en_core_web_sm model | `"spaCy is not installed"` (package gate) or `"spaCy model en_core_web_sm not installed"` (model gate) |
| `embeddings` | requires sentence-transformers | `"sentence-transformers is not installed"` |
| `tiktoken` | requires tiktoken | `"tiktoken is not installed"` |
| `huggingface` | requires transformers/tokenizers | `"transformers/tokenizers not installed"` |
| `pysbd` | requires pysbd | `"pysbd is not installed"` |
| `slow` | marks tests as slow | (no auto-skip; runs unless `-m 'not slow'` filters it out) |

The seven lines are the only place these markers are declared. `pyproject.toml` notes "Markers are registered in conftest.py via `pytest_configure`" rather than re-declaring them, so a CI run that runs `pytest` against the conftest sees the full set and a `pytest --strict-markers` run does not flag them as unknown.

In the current suite the marker names mostly mirror the domains gated by the decorators below; tests do not apply `@pytest.mark.rust`, `@pytest.mark.spacy`, and so on to select or skip themselves, and there is no `pytestmark` or collection hook that turns a marker into a skip. The `rust` decorator is the high-traffic gate: it covers the Smith-Waterman parity tests, the inverted-index tests, the Rust prepare tests (including prepare with a dummy embedder), the Rust tokenizer parity tests, paraphrase and term-alias fixture tests, and backend-parity tests that parametrize over `backend="python"` / `backend="rust"`. The spaCy gate that tests actually use is `requires_spacy_model`, in `tests/test_citations_spacy.py` and `tests/test_segmenter.py`.

The `slow` marker is a soft selection label. It is registered so `-m 'not slow'` can drop slow tests from a quick run and so `-m slow` can target them in a long run, but it does not run an availability check and does not skip by itself. No current test is marked `slow`, so today the label is available vocabulary rather than an active filter.

## Rust Extension Fixtures

Two fixtures hand the imported `cite_right._core` module to a test, skipping the same way the matching `requires_rust` / `requires_rust_blocks` decorators do.

`rust_core` returns the `cite_right._core` module object when it imports, and calls `pytest.skip("Rust extension not built")` on `ImportError`. In the current suite only `tests/test_alignment_rust_parity.py` takes this fixture directly, calling the raw alignment entry points `align_pair_details`, `align_best`, `align_best_details`, `align_batch_details`, and `align_topk_details`. Most other Rust tests do not take the fixture at all: they are decorated with `@requires_rust` and drive the public API (`align_citations(..., backend="rust")` or `PreparedCitationCorpus.from_sources(..., use_rust=True)`), which reaches `rust_tokenize_and_prepare`, the Rust `PreparedCorpus`, and the native citation builders indirectly through `src/cite_right/core/prepared_corpus.py` and `src/cite_right/citations.py`.

`rust_core_with_blocks` additionally requires `hasattr(_core, "align_pair_blocks_details")`. When the module is importable but that symbol is missing, the fixture calls `pytest.skip("Rust extension is missing align_pair_blocks_details (rebuild required)")`. The capability check is the contract-level test for "is this extension new enough to drive the `multi_span_evidence` path?".

The capability check exists because an imported extension is not necessarily a current one: `rust_core/Cargo.toml` builds an `abi3-py311` module, so a stale wheel can import cleanly while lacking the `*_blocks_details` entry points. Without the `rust_core_with_blocks` gate, a blocks test on such a build would `AttributeError` instead of skipping. The same idea runs at `RustSmithWatermanAligner` construction time, where a missing entry point raises `RuntimeError` with a rebuild message, so a test that constructs the aligner sees a hard fail and a test that takes the fixture sees a clean skip. The two probes are not identical, though: conftest checks only `align_pair_blocks_details`, while the aligner with `return_match_blocks=True` requires both `align_pair_blocks_details` and `align_batch_blocks_details` (see [Rust Skip Decorators](#rust-skip-decorators)). Current code and tests do not pin the release that introduced the blocks entry points.

The module these fixtures guard is registered in the `#[pymodule] fn _core` block at the end of `rust_core/src/lib.rs`, which adds the functions `align_pair`, `align_pair_details`, `align_pair_blocks_details`, `align_best`, `align_best_details`, `align_topk_details`, `align_batch_details`, `align_batch_blocks_details`, `rust_tokenize_and_prepare`, `rust_align_batch_candidates`, and `rust_build_citations_fast`, plus the classes `InvertedIndex`, `PreparedCorpus`, and `AliasRemap`. `src/cite_right/_core.pyi` declares the stub surface for the alignment, prepare, and citation-building entry points; `align_batch_with_match_blocks` is an internal Rust helper used inside `lib.rs`, not a Python-exposed entry point. The `rust_core_with_blocks` capability check guards the case where `align_pair_blocks_details` is absent from an older imported build.

## Rust Skip Decorators

Two `pytest.mark.skipif` decorators import the same probes as the matching fixtures, so a test that picks the decorator and a test that picks the fixture skip under the same condition. The blocks reason strings differ slightly between the two forms:

- `requires_rust` — `pytest.mark.skipif(not _rust_available(), reason="Rust extension not built")`. Apply to any test that calls into `cite_right._core`, directly or through the Rust backend of the public API.
- `requires_rust_blocks` — `pytest.mark.skipif(not _rust_has_blocks_details(), reason="Rust extension missing align_pair_blocks_details")`. Apply to any test that calls `align_pair_blocks_details`, `align_batch_blocks_details`, or the `RustSmithWatermanAligner(return_match_blocks=True)` wrapper. The matching fixture's reason adds a `"(rebuild required)"` suffix; the decorator's does not.

`requires_rust` is the widely applied decorator. Beyond `tests/test_alignment_rust_parity.py`, `tests/test_inverted_index.py`, `tests/test_rust_prepare_with_embeddings.py`, `tests/test_paraphrase_support.py`, and `tests/test_citations_api.py`, it is also used in `tests/test_paraphrase_alias_fixtures.py`, `tests/test_tokenizer_rust_parity.py`, `tests/test_backend_status_parity.py`, `tests/test_citation_support.py`, `tests/test_contradiction_detection.py`, and `tests/test_term_aliases.py`. In the backend-parity files it is often applied as a parameter mark — `pytest.param("rust", marks=requires_rust)` — so only the Rust parameter skips when `_core` is missing while the Python parameter still runs. The direct-`_core` shape in the parity file pairs the decorator with the `rust_core` fixture; the public-API tests typically take no fixture and let the decorator skip before the body runs.

`requires_rust_blocks` is narrower. It is used by four tests in `tests/test_alignment_rust_parity.py` (the equal-score coverage regression, the wrapper batch ordered-results test, the blocks-vs-Python match, and the blocks-vs-non-blocks traceback identity test) and by one test in `tests/test_citations_multi_span.py` (full `SpanCitations` equality between `backend="python"` and `backend="rust"` under `multi_span_evidence=True`). The multi-span test does not take `rust_core_with_blocks`; the decorator alone gates it, because it drives `align_citations` rather than the raw entry points.

`requires_rust_blocks` is intentionally strict in one direction: a build that has `align_pair_details` but not `align_pair_blocks_details` still skips, because the multi-span path cannot run. It is weaker than the aligner check in the other direction: conftest probes only `hasattr(_core, "align_pair_blocks_details")`, whereas `RustSmithWatermanAligner(return_match_blocks=True)` raises `RuntimeError` unless both `align_pair_blocks_details` and `align_batch_blocks_details` are present (and, with `return_match_blocks=False`, unless both `align_pair_details` and `align_batch_details` are present). A hypothetical build exposing the pair blocks entry point but not the batch one would pass the conftest gate and then fail at aligner construction.

## Optional-Dependency Skip Decorators

The remaining skip decorators do not have a paired fixture, but they are the canonical gate for tests in their domain.

- `requires_spacy` — skips if `spacy` is not importable. Reason: `"spaCy is not installed"`. Use this for tests that touch spaCy constructors but not a particular model.
- `requires_spacy_model` — skips if `spacy` is importable but `spacy.load("en_core_web_sm")` raises `OSError`. Reason: `"spaCy model en_core_web_sm not installed"`. Use this for tests that call the parser end to end.
- `requires_embeddings` — skips if `sentence_transformers` is not importable. Reason: `"sentence-transformers is not installed"`.
- `requires_tiktoken` — skips if `tiktoken` is not importable. Reason: `"tiktoken is not installed"`.
- `requires_huggingface` — skips unless both `transformers` and `tokenizers` are importable. Reason: `"transformers/tokenizers not installed"`.
- `requires_pysbd` — skips if `pysbd` is not importable. Reason: `"pysbd is not installed"`.

Most probes are `importlib.util.find_spec(...)` calls, not import attempts, so a missing optional dependency does not raise during probe evaluation. Two probes are stronger: `_rust_available()` really imports `cite_right._core`, and `_spacy_model_available()` runs `spacy.load("en_core_web_sm")` inside a `try`/`except OSError` because the model is a separate download from the `spacy` package; `pip install "cite-right[spacy]"` installs the package but the model still needs `python -m spacy download en_core_web_sm`. Because the decorators are built at conftest import time, the spaCy model probe loads the model during collection.

Not every defined gate currently has a consumer. `requires_spacy_model` is used in `tests/test_citations_spacy.py` and `tests/test_segmenter.py`, `requires_pysbd` in `tests/test_segmenter.py` and `tests/test_multilingual_content.py`, and `requires_tiktoken` in `tests/test_rust_prepare_with_embeddings.py`; `requires_spacy`, `requires_embeddings`, and `requires_huggingface` are defined in conftest but no current test imports them, and the `spacy_nlp` fixture (below) is likewise defined but not taken by any current test. Treat the unused decorators as available vocabulary for new per-test gates, not as evidence that the suite currently exercises them.

Some test files do not use these decorators and instead call `pytest.importorskip(...)` at the top of the module (for example `tests/test_tokenizer_tiktoken.py` for `tiktoken` and `tests/test_tokenizer_huggingface.py` for `transformers` and `tokenizers`). That is the same idea, applied per module rather than per test. The module-level `importorskip` is the right choice when every test in the file needs the dependency, and the conftest decorator is the right choice when only some tests in the file do. A third style appears in `tests/test_status_reasons.py`, whose `backend` fixture calls `pytest.importorskip("cite_right._core")` only for its `"rust"` parameter, leaving the `"python"` parameter runnable without the extension.

`tests/test_citations_embeddings.py` and the embeddings class in `tests/test_multilingual_content.py` add an extra gate on top of the package. The first file skips the whole module unless `CITE_RIGHT_RUN_EMBEDDINGS_TESTS` is `"1"`, and its `embedder` fixture then calls `pytest.importorskip("sentence_transformers")` and skips on `OSError` from the model load. The multilingual class uses a class-level `skipif` on the same environment variable with reason `"Set CITE_RIGHT_RUN_EMBEDDINGS_TESTS=1 to run embeddings tests"`, and its helper calls `pytest.importorskip("sentence_transformers")` before constructing the embedder. The tests still need `sentence-transformers` and a downloadable model, so the env-var gate is an opt-in on top of the package-level availability check; neither file uses the `requires_embeddings` decorator.

## Decision Flow

```mermaid
flowchart TD
    A["Test selected"] --> B{"Which gate does the test ask for?"}
    B -->|"requires_rust or rust_core"| C{"cite_right._core importable?"}
    C -->|no| D["Skip: Rust extension not built"]
    C -->|yes| R["Run test"]
    B -->|"requires_rust_blocks or rust_core_with_blocks"| F{"Has align_pair_blocks_details?"}
    F -->|no| G["Skip: missing align_pair_blocks_details"]
    F -->|yes| H{"Also constructs aligner with return_match_blocks?"}
    H -->|no| R
    H -->|yes| I{"Has align_batch_blocks_details too?"}
    I -->|no| J["RuntimeError at aligner construction"]
    I -->|yes| R
    B -->|"spacy package or model gate"| K{"spacy importable?"}
    K -->|no| L["Skip: spaCy is not installed"]
    K -->|yes| M{"Model gate requested?"}
    M -->|no| R
    M -->|yes| N{"spacy.load en_core_web_sm succeeds?"}
    N -->|no| O["Skip: en_core_web_sm not installed"]
    N -->|yes| R
    B -->|"embeddings tiktoken huggingface pysbd"| P{"find_spec probe passes?"}
    P -->|no| Q["Skip with the decorator reason"]
    P -->|yes| R
    B -->|"module importorskip or env opt-in"| S{"Dependency and opt-in present?"}
    S -->|no| T["Skip at module or fixture scope"]
    S -->|yes| R
    B -->|"registered marker only"| U{"Selected by the -m expression?"}
    U -->|no| V["Filtered out before run"]
    U -->|yes| R
    B -->|"no gate"| R
```

Each gate the test asks for is evaluated independently: a decorator skips at collection, a fixture skips at setup, and a marker only filters selection. The skip messages are concrete enough that a missing dependency shows up in `pytest -v` as `SKIPPED [<reason>]` rather than as a stack trace, which is the right behavior for a library that is published with optional features.

## How The Fixtures And Decorators Interact

`rust_core`, `rust_core_with_blocks`, and `spacy_nlp` are the fixtures conftest exports for the marker surface. The Rust fixtures and decorators are independent mechanisms over the same probes; neither requires the other.

- A test decorated with `@requires_rust` and taking the `rust_core` fixture skips with `"Rust extension not built"` if `_core` is missing and runs otherwise. This is the pairing in `tests/test_alignment_rust_parity.py`, whose tests call the raw entry points.
- A test decorated with `@requires_rust_blocks` and taking the `rust_core_with_blocks` fixture skips with `"Rust extension not built"` if `_core` is missing, with `"Rust extension missing align_pair_blocks_details"` from the decorator, or with `"Rust extension is missing align_pair_blocks_details (rebuild required)"` from the fixture, depending on which gate fires first.
- A test that takes the `rust_core` fixture but is not decorated with `@requires_rust` still skips on `ImportError`; the skip happens inside the fixture body rather than at decoration time, but the result is the same.
- A test that is decorated with `@requires_rust` or `@requires_rust_blocks` but does not take the fixture still skips; the test body is responsible for its own import, and the conftest probe has already decided whether to skip. This is the shape of the public-API Rust tests and of the multi-span backend-parity test in `tests/test_citations_multi_span.py`.
- When `requires_rust` is attached to a single `pytest.param`, only that parameter is skipped; sibling parameters (typically `"python"`) still run.

A test that needs `align_pair_blocks_details` and takes `rust_core` instead of `rust_core_with_blocks` would skip when the extension is missing but `AttributeError` when the extension is too old. The convention for raw-entry-point tests is to use the matching fixture: `requires_rust` with `rust_core`, `requires_rust_blocks` with `rust_core_with_blocks`. Public-API tests instead pair the decorator with a `backend="rust"` call and no fixture. Either way, the blocks gate remains weaker than building `RustSmithWatermanAligner(return_match_blocks=True)`, which additionally requires `align_batch_blocks_details` and fails with `RuntimeError` rather than skipping.

`spacy_nlp` is a separate fixture in the same conftest. It calls `pytest.importorskip("spacy")` and then tries `spacy.load("en_core_web_sm")`, skipping with `"spaCy model en_core_web_sm not installed"` on `OSError`. It is independent of `requires_spacy_model`: a test may take the fixture, use the decorator, or (as current spaCy tests do) use the decorator without the fixture. No current test takes `spacy_nlp`.

## Pointers

- `tests/conftest.py` — marker registration, `requires_rust` / `requires_rust_blocks` / `requires_spacy` / `requires_spacy_model` / `requires_embeddings` / `requires_tiktoken` / `requires_huggingface` / `requires_pysbd`, the `_rust_available` / `_rust_has_blocks_details` / `_spacy_available` / `_spacy_model_available` / `_embeddings_available` / `_tiktoken_available` / `_huggingface_available` / `_pysbd_available` probes, and the `rust_core` / `rust_core_with_blocks` / `spacy_nlp` fixtures.
- `tests/test_alignment_rust_parity.py` — primary consumer of `requires_rust` and `requires_rust_blocks`, and the only file that takes the `rust_core` / `rust_core_with_blocks` fixtures directly.
- `tests/test_inverted_index.py`, `tests/test_rust_prepare_with_embeddings.py`, `tests/test_paraphrase_support.py`, `tests/test_paraphrase_alias_fixtures.py`, `tests/test_tokenizer_rust_parity.py`, `tests/test_citations_api.py` — additional `@requires_rust` consumers that drive the public API or prepared corpus.
- `tests/test_backend_status_parity.py`, `tests/test_citation_support.py`, `tests/test_contradiction_detection.py`, `tests/test_term_aliases.py` — `requires_rust` applied as `pytest.param(..., marks=requires_rust)` so only the Rust parameter skips.
- `tests/test_citations_multi_span.py` — `requires_rust_blocks` consumer that exercises the `multi_span_evidence` path through `align_citations(backend="rust")` without taking the fixture.
- `tests/test_status_reasons.py` — alternate Rust gate: its `backend` fixture calls `pytest.importorskip("cite_right._core")` for the `"rust"` parameter only.
- `tests/test_citations_spacy.py`, `tests/test_segmenter.py` — `requires_spacy_model` consumers; `tests/test_segmenter.py` and `tests/test_multilingual_content.py` also consume `requires_pysbd`.
- `tests/test_tokenizer_tiktoken.py`, `tests/test_tokenizer_huggingface.py` — module-level `pytest.importorskip` rather than the conftest decorators.
- `tests/test_citations_embeddings.py`, `tests/test_multilingual_content.py` — `CITE_RIGHT_RUN_EMBEDDINGS_TESTS=1` opt-in on top of `pytest.importorskip("sentence_transformers")` and model-load skips, not the `requires_embeddings` decorator.
- `pyproject.toml` — `[project.optional-dependencies]` for `spacy`, `embeddings`, `tiktoken`, `huggingface`, `pysbd`, `langchain`, `llamaindex`; `[tool.pytest.ini_options]` notes the markers are registered in conftest rather than re-declared.
- `src/cite_right/__init__.py` — the public surface for `SpacySegmenter`, `SpacyAnswerSegmenter`, `PySBDSegmenter`, `HuggingFaceTokenizer`, `TiktokenTokenizer`, `SentenceTransformerEmbedder`, and the rest of the optional classes gated by the markers.
- `src/cite_right/citations.py` — the pipeline that the optional dependencies feed into; it probes `cite_right._core` itself (`HAS_RUST_CORE`) for the `backend="auto"` fallback.
- `src/cite_right/core/prepared_corpus.py` — prepare, including the Rust prepare path (`RUST_PREPARE_AVAILABLE`, `rust_tokenize_and_prepare`) that runs on the simple tokenizer / simple segmenter combination.
- `src/cite_right/contradiction.py` — the cheap contradiction check that runs after Smith-Waterman and can flip a citation to `"partial"`.
- `rust_core/` — the Rust extension source. `Cargo.toml` (pyo3 `abi3-py311`) and the `lib.rs` `#[pymodule]` registration that defines the Python-exposed entry points and classes.
- `src/cite_right/_core.pyi` — the type stub for `cite_right._core`, declaring the alignment, prepare, and citation-building entry points the Python side calls.
- `src/cite_right/core/aligner_rust.py` — `RustSmithWatermanAligner`, which requires both blocks entry points when `return_match_blocks=True` (both details entry points otherwise) and raises `RuntimeError` with a rebuild message on mismatch — a stricter probe than conftest's single-symbol check.
- [Rust Acceleration](../advanced/rust-acceleration.md) — the public-facing Rust extension guide, including the `backend="auto" | "python" | "rust"` switch and the fallback when `_core` is missing.
- [Contract Tests](contract-tests.md) — the parity contract enforced by `tests/test_alignment_rust_parity.py`, including the tie-breaker and the `align_pair_blocks_details` shape.
