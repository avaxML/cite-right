---
type: agent-routing
title: Cite-Right Wiki Quickstart
description: Agent-only routing map for the documentation tree under openwiki/. Indexes the 17 public content pages plus Home and the 2 agent-only pages under openwiki/testing/, lists the public-vs-agent split and the docs-only nav entries, and points new agents at the right entry page (index.md for reader questions, concepts/how-it-works.md for pipeline work, testing/contract-tests.md for Rust parity work).
tags: [quickstart, agent-routing, public-pages, agent-only, testing, index, how-it-works, contract-tests, pytest-markers, mkdocs, public-paths, instructions, page-map, cite-right-0-5-0, upgrading, api-reference]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
  - id: openwiki-source-91363bdd1b2a0070990dba19
    resource: repo://docs/advanced/performance-tuning.md
  - id: openwiki-source-59879efb2b40bea773679c4f
    resource: repo://docs/concepts/hallucination-detection.md
  - id: openwiki-source-3ec2ec210b257aa5c573d15b
    resource: repo://docs/index.md
  - id: openwiki-source-ae25cd2075c37f1257ec9f5c
    resource: repo://docs/upgrading/0.5.md
  - id: openwiki-source-757f2a5291d89612677f740d
    resource: repo://mkdocs.yml
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-05c3bec64c5e68a936893998
    resource: repo://scripts/publish_openwiki_to_docs.py
  - id: openwiki-source-0d7249770abeac51acffd6d9
    resource: repo://src/cite_right/__init__.py
  - id: openwiki-source-0b1b3279f2fdef17b4081691
    resource: repo://src/cite_right/_core.pyi
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-edff227b75f84c03f46d0ad0
    resource: repo://src/cite_right/core/aligner_rust.py
  - id: openwiki-source-376cf838d701ccf9f40efc03
    resource: repo://src/cite_right/core/citation_config.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-32f69dac67cf7ab0d63041c2
    resource: repo://src/cite_right/core/results.py
  - id: openwiki-source-5efe25e83718d5c05dbced26
    resource: repo://src/cite_right/core/span_support.py
  - id: openwiki-source-f0a6e7dc03522b2682f88655
    resource: repo://tests/conftest.py
  - id: openwiki-source-811d84c9631d27a47d6421e0
    resource: repo://tests/test_alignment_rust_parity.py
  - id: openwiki-source-0b33dd5875ebfdc95765d3bf
    resource: repo://tests/test_backend_status_parity.py
  - id: openwiki-source-504b2f2935732e841fcda112
    resource: repo://tests/test_status_reasons.py
  - id: openwiki-source-8e03e1d95e4fe48075d1f479
    resource: repo://tests/test_term_aliases.py
  - id: openwiki-source-3e26afa3cc5a306b47c12606
    resource: repo://tests/test_tokenizer_rust_parity.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Cite-Right Wiki Quickstart

This page is the routing map for the Cite-Right documentation tree under `openwiki/`. It is for coding agents, not for readers, and it is not published to the public site. There are two audiences in this tree:

- **Public pages** under `openwiki/` that mirror what `mkdocs.yml` ships to GitHub Pages: **17 content pages plus Home** at `openwiki/index.md` (18 public paths in total). Readers see only these, plus the docs-only nav entries below.
- **Agent-only pages** under `openwiki/testing/`. There are 2 of them. They are denser, may mention `openwiki/` paths, and are not published.

The job of this page is to point a new agent at the right entry page for the question it actually has. Public-to-public links use relative paths (for example `../concepts/how-it-works.md`). Public-to-agent links are forbidden: no public page may link to `testing/` or to this routing page. This page itself is the one and only place that names the split.

The current release is **0.5.0**: `cite_right.__version__` and `pyproject.toml` both say `0.5.0`, `requires-python` is `>=3.11`, and the core dependencies are `numpy>=1.24` and `pydantic>=2.0`. The 0.5.0 release ships `abi3-py311` wheels, linux/aarch64 wheels, and an sdist.

## How The Tree Is Wired

`openwiki/INSTRUCTIONS.md` is the user-authored brief and is not generated. The public paths are listed there under "Public Paths" and match the openwiki-generated subset of `mkdocs.yml` exactly. After each successful update, `scripts/publish_openwiki_to_docs.py` copies those 18 public paths from `openwiki/` into `docs/`, stripping OKF front matter and rewriting `openwiki/` hrefs to MkDocs-relative paths. The two pages under `openwiki/testing/`, this routing page, `INSTRUCTIONS.md`, and the `.claims/` tree are agent-only and never get published. The publish script also skips OKF `# Files` / `# Directories` directory listings and leaves `docs/api/`, `docs/assets/`, and stylesheets alone.

Home at `openwiki/index.md` is the 18th public path and must be a real Home page with one H1 and sections, not an OKF `# Files` / `# Directories` listing.

`mkdocs.yml` has 22 nav entries: the 18 public paths above, plus four **docs-only** entries that are neither generated under `openwiki/` nor copied by the publish script — the 0.5.0 upgrade guide at `docs/upgrading/0.5.md` and the three `docs/api/` mkdocstrings pages (`api/core-functions.md`, `api/data-models.md`, `api/configuration.md`).

There is one documentation site. Do not invent a second nav, a `/wiki/` URL, a Wiki tab, or a "see the wiki" cross-link. Public pages never mention `wiki`, `MkDocs`, or `OpenWiki`. This page is allowed to name those because it is not on the public site.

## The Public Page Index

Home (`openwiki/index.md`) is the 18th public path and is not counted in the 17 content pages below. Each entry gives the linked path, a one-line role, and the canonical source the page documents.

### Getting Started (2)

- [Installation](getting-started/installation.md) — `openwiki/getting-started/installation.md`: install name `cite-right`, import package `cite_right`, Python 3.11+, 0.5.0 (`pip install cite-right==0.5.0`) with `abi3-py311` wheels, linux/aarch64 wheels, sdist, and the `embeddings` / `spacy` / `huggingface` / `tiktoken` extras (plus `pysbd` / `langchain` / `llamaindex` in `pyproject.toml`). Source: `pyproject.toml`, `docs/getting-started/installation.md`.
- [Quickstart](getting-started/quickstart.md) — `openwiki/getting-started/quickstart.md`: the basic `align_citations` pattern, reading per-span `status` and `evidence`, multiple sources, and `PreparedCitationCorpus` for repeated queries. Defines `"supported"`, `"partial"`, `"unsupported"` at the default `supported_answer_coverage = 0.6`. Source: `src/cite_right/citations.py`, `docs/getting-started/quickstart.md`.

### Core Concepts (4)

- [How It Works](concepts/how-it-works.md) — `openwiki/concepts/how-it-works.md`: the pipeline orientation. Segment answer, prepare source passage windows, tokenize with one instance, index-first candidate selection, Smith-Waterman localization, offset rebase, ranking, contradiction check, status assignment. Covers the default / Rust path, the lexical fallback path, the embedder path, content-word overlap, the Data2txt second pass, 0.5.0 term aliases, and opt-in status diagnostics. Entry point for any "how does the pipeline work?" question. Source: `src/cite_right/citations.py`, `src/cite_right/core/span_support.py`, `docs/concepts/how-it-works.md`.
- [Citation Alignment](concepts/citation-alignment.md) — `openwiki/concepts/citation-alignment.md`: the I/O contract for `align_citations`. `SourceDocument` vs `SourceChunk` with chunk-offset rebasing; `SpanCitations` (`answer_span`, ranked `citations`, `retrieval_support`, `status`); half-open `char_start` / `char_end`; the evidence equality invariant; status from the best exact citation, not embedding similarity. Source: `src/cite_right/core/results.py`, `docs/concepts/citation-alignment.md`.
- [Hallucination Detection](concepts/hallucination-detection.md) — `openwiki/concepts/hallucination-detection.md`: the groundedness tagger in `src/cite_right/hallucination.py`. `"unsupported"` is "no localized citation survived," not a high-precision hallucination label. RAGTruth test (2,675 answers) numbers: false-supported on gold hallucinations about 1.6%, unsupported precision about 14%. Demonstrates `compute_hallucination_metrics`, `HallucinationConfig.include_partial_in_grounded`, and the `is_grounded` / `is_hallucinated` / `check_groundedness` convenience helpers. Source: `src/cite_right/hallucination.py`, `docs/concepts/hallucination-detection.md`.
- [Fact Verification](concepts/fact-verification.md) — `openwiki/concepts/fact-verification.md`: `verify_facts` and claim decomposition in `src/cite_right/fact_verification.py`. Sentence-level tagging can hide a mixed sentence; `SimpleClaimDecomposer` keeps one claim per sentence; `SpacyClaimDecomposer` splits coordinated clauses and needs the spacy extra. Source: `src/cite_right/fact_verification.py`, `docs/concepts/fact-verification.md`.

### Configuration (4)

- [Citation Configuration](configuration/citation-config.md) — `openwiki/configuration/citation-config.md`: `CitationConfig` and `CitationWeights` in `src/cite_right/core/citation_config.py`. Defaults: `supported_answer_coverage=0.6`, `top_k=3`, `min_final_score=0.0`, `min_answer_coverage=0.2`, `min_embedding_similarity=0.3`, `max_candidates_lexical=200`, `max_candidates_embedding=200`, `max_candidates_total=400`. Covers the 0.5.0 opt-ins `report_possible_source=False` and `term_aliases=()`, embedder-aware behavior, and contradiction interaction. Source: `src/cite_right/core/citation_config.py`.
- [Presets](configuration/presets.md) — `openwiki/configuration/presets.md`: the `CitationConfig` presets `balanced()` (which is exactly `CitationConfig()`), `strict()`, `permissive()`, `fast()`. Permissive still requires localized Smith-Waterman evidence and does not emit embedding-only citations. Source: `src/cite_right/core/citation_config.py`.
- [Tokenizers](configuration/tokenizers.md) — `openwiki/configuration/tokenizers.md`: tokenizer options. `SimpleTokenizer` (default, Unicode NFKC, case-fold, original offsets kept), `HuggingFaceTokenizer`, `TiktokenTokenizer`. A custom tokenizer misses the Rust prepare path and takes the lexical fallback with no inverted index. Source: `src/cite_right/text/tokenizer.py`, `src/cite_right/core/prepared_corpus.py`.
- [Segmenters](configuration/segmenters.md) — `openwiki/configuration/segmenters.md`: segmenter options. `SimpleSegmenter` / `SimpleAnswerSegmenter` (default), `SpacySegmenter` / `SpacyAnswerSegmenter`, `PySBDSegmenter`. A custom source segmenter misses the Rust prepare path and takes the lexical fallback with no inverted index. Source: `src/cite_right/core/prepared_corpus.py`.

### Integrations (3)

- [LangChain Integration](integrations/langchain.md) — `openwiki/integrations/langchain.md`: `from_langchain_documents` and `from_langchain_chunks` in `src/cite_right/integrations.py`; then call `align_citations` as usual. Notes on `LANGCHAIN_AVAILABLE` and the optional `langchain` extra. Source: `src/cite_right/integrations.py`.
- [LlamaIndex Integration](integrations/llamaindex.md) — `openwiki/integrations/llamaindex.md`: `from_llamaindex_nodes` and `from_llamaindex_chunks` in `src/cite_right/integrations.py`; then call `align_citations` as usual. Notes on `LLAMAINDEX_AVAILABLE` and the optional `llamaindex` extra. Source: `src/cite_right/integrations.py`.
- [Custom Sources](integrations/custom-sources.md) — `openwiki/integrations/custom-sources.md`: non-framework source inputs. Build `SourceDocument` / `SourceChunk` directly, or use `from_dicts` in `src/cite_right/integrations.py`. Then call `align_citations` as usual. Covers chunk rebasing and offset invariants. Source: `src/cite_right/integrations.py`.

### Advanced Topics (4)

- [Multi-Span Evidence](advanced/multi-span-evidence.md) — `openwiki/advanced/multi-span-evidence.md`: `CitationConfig(multi_span_evidence=True)`. Prefer `evidence_spans` or `exact_evidence` for precise attribution. Legacy `evidence` / `char_start` / `char_end` stay a contiguous enclosing span. Off by default. Source: `src/cite_right/citations.py`, `docs/advanced/multi-span-evidence.md`.
- [Embedding Retrieval](advanced/embedding-retrieval.md) — `openwiki/advanced/embedding-retrieval.md`: `pip install "cite-right[embeddings]==0.5.0"` then `SentenceTransformerEmbedder("all-MiniLM-L6-v2")`. Index-first still chooses lexical seeds; `_add_embedding_candidates` may add non-index windows. They still need Smith-Waterman. `retrieval_support` is not a `Citation` and does not flip status. Rust prepare still runs with the embedder on the simple tokenizer/segmenter path, and the embedding index is built on those prepared candidates. Source: `src/cite_right/citations.py`, `src/cite_right/models/embedding_index.py`, `src/cite_right/models/sbert_embedder.py`.
- [Rust Acceleration](advanced/rust-acceleration.md) — `openwiki/advanced/rust-acceleration.md`: the optional `cite_right._core` extension. `backend="auto" | "python" | "rust"`. Prepare, inverted index, and alignment stay on the hot path, including the native citation builders. Rust must match Python outputs. If `_core` is missing, candidate selection falls back to lexical prefilter. Smith-Waterman is not skipped for speed. Source: `src/cite_right/core/aligner_rust.py`, `src/cite_right/core/aligner_py.py`, `rust_core/`, `src/cite_right/_core.pyi`, `docs/advanced/rust-acceleration.md`.
- [Performance Tuning](advanced/performance-tuning.md) — `openwiki/advanced/performance-tuning.md`: the index-first pipeline. Smith-Waterman runs on index hits plus optional embedding extras, not on every window. On the 50-case pack with no embedder, 0.4.0 p50 wall is about 12.4ms versus about 175.8ms in 0.3.1, roughly 14×. spp is 81.3% versus 83.4%. RAGTruth test quality on 2,675 answers matched 0.3.1. Embedder encoding is extra cost on top. Source: `bench_rust.py`, `docs/advanced/performance-tuning.md`.

## The Agent-Only Page Index

The pages under `openwiki/testing/` are for coding agents only. They never reach the public site. They are denser, and they may mention `openwiki/` paths and source-file paths.

- [Pytest Markers](testing/pytest-markers.md) — `openwiki/testing/pytest-markers.md`: the seven pytest markers registered in `tests/conftest.py` (`rust`, `spacy`, `embeddings`, `tiktoken`, `huggingface`, `pysbd`, `slow`), the `rust_core` and `rust_core_with_blocks` fixtures (and `spacy_nlp`), and the `requires_rust` / `requires_rust_blocks` / `requires_spacy` / `requires_spacy_model` / `requires_embeddings` / `requires_tiktoken` / `requires_huggingface` / `requires_pysbd` skip decorators. Registration is not gating: `pytest_configure` only makes the marker names known, `pyproject.toml` does not redeclare them, and actual skipping comes from those decorators, fixtures, `importorskip`, and local gates. Points at `src/cite_right/__init__.py` for the public surface, `src/cite_right/citations.py` for the pipeline, `src/cite_right/core/prepared_corpus.py` for prepare, `src/cite_right/contradiction.py` for the cheap contradiction check, and `rust_core/` for the extension. Source: `tests/conftest.py`, `pyproject.toml`.
- [Contract Tests](testing/contract-tests.md) — `openwiki/testing/contract-tests.md`: the Python vs Rust parity contract that makes the backends interchangeable. It now has four layers: alignment-tuple parity in `tests/test_alignment_rust_parity.py`; backend status and coverage in `tests/test_backend_status_parity.py`; status semantics and diagnostics in `tests/test_status_reasons.py` with `tests/status_reason_fixtures.py`; and tokenizer and alias semantics in `tests/test_tokenizer_rust_parity.py`, `tests/test_paraphrase_alias_fixtures.py` / `tests/paraphrase_fixtures.py`, and `tests/test_term_aliases.py`. Compares status, offsets, scores, matches, `match_blocks`, diagnostics, and best-candidate selection between `SmithWatermanAligner` and the `cite_right._core` extension, including the `align_pair_blocks_details` capability check. Source: `tests/test_alignment_rust_parity.py`, `tests/test_backend_status_parity.py`, `tests/test_status_reasons.py`, `src/cite_right/core/aligner_rust.py`, `src/cite_right/core/aligner_py.py`.

## Picking The Entry Page

Use this table to pick the right starting point for a new task. Reader questions and pipeline questions take different paths.

| You need to… | Open |
| --- | --- |
| Answer a reader / user question, or write a public page | `openwiki/index.md` (Home) and the 17 public content pages above |
| Understand or modify the pipeline (segment, tokenize, index, align, rank, contradict, status) | [How It Works](concepts/how-it-works.md) |
| Change a config default, add a config field, or update a preset | [Citation Configuration](configuration/citation-config.md) then [Presets](configuration/presets.md) |
| Work on 0.5.0 status diagnostics or term aliases | [Citation Configuration](configuration/citation-config.md), then `src/cite_right/core/span_support.py` and `src/cite_right/core/citation_config.py` |
| Add or change a tokenizer / segmenter, or wire a custom one | [Tokenizers](configuration/tokenizers.md) and [Segmenters](configuration/segmenters.md) |
| Add a LangChain / LlamaIndex / custom-source integration | [LangChain Integration](integrations/langchain.md), [LlamaIndex Integration](integrations/llamaindex.md), [Custom Sources](integrations/custom-sources.md) |
| Change the Rust extension, the `backend=` switch, the native builders, or the fallback | [Rust Acceleration](advanced/rust-acceleration.md) and [Contract Tests](testing/contract-tests.md) |
| Review 0.5.0 upgrade impact (status changes, internal `_core` bindings) | `docs/upgrading/0.5.md` (docs-only, not under `openwiki/`) |
| Look up the generated API reference | `docs/api/` via mkdocstrings in `mkdocs.yml` (docs-only, not under `openwiki/`) |
| Change the inverted index, multi-span evidence, embedder recall, or any "advanced" feature | [Multi-Span Evidence](advanced/multi-span-evidence.md), [Embedding Retrieval](advanced/embedding-retrieval.md), [Performance Tuning](advanced/performance-tuning.md) |
| Touch a test that depends on an optional extra (Rust, spaCy, embeddings, tiktoken, huggingface, pysbd) | [Pytest Markers](testing/pytest-markers.md) |
| Touch the Python / Rust parity contract | [Contract Tests](testing/contract-tests.md) |
| Update the public voice or the invariants list | `openwiki/INSTRUCTIONS.md` |

## What You Must Not Do On Public Pages

These are the rules every public page has to honor. The full list is in `openwiki/INSTRUCTIONS.md`; the abbreviated version is below.

- Use public-to-public relative links only. No `/openwiki/` or `openwiki/` prefixes in reader-facing hrefs.
- Never link a public page to `openwiki/testing/` or to this routing page.
- Never use the words `wiki`, `MkDocs`, or `OpenWiki` in prose. Never contrast two documentation sites. Never write "see the wiki" or "see MkDocs".
- Use the install name `cite-right` and the import package `cite_right` exactly. The product is Cite-Right in prose.
- Address the reader as `you`. One H1, short opening paragraph, `##` Title Case sections, small runnable example before theory.
- Status literals are exactly `"supported"`, `"partial"`, `"unsupported"`. The literal is `"partial"`, never `"partially_supported"`. `"partial"` means citations exist but a support check failed: low answer coverage, contradiction, or — when term aliases are declared — incomplete content coverage.
- The only allowed measured numbers are: 50-case pack with no embedder, p50 wall about 12.4ms versus about 175.8ms in 0.3.1 (roughly 14×), spp 81.3% versus 83.4%; RAGTruth test 2,675 answers, false-supported on gold hallucinations about 1.6%, unsupported precision about 14%. Anything else is omitted.
- Do not write that the pipeline skips Smith-Waterman for speed. Do not write that Rust prepare is skipped when an embedder is set.
- Do not document `evaluation/`, hill-climb, or RAGTruth tables beyond the two allowed measured lines.
- Do not generate a second public tree (`architecture/`, `operations/`, `workflows/`). Extra depth for agents belongs under `openwiki/testing/` or not at all.

## Invariants To Preserve

These must stay true on every generated page that touches them. The canonical list is in `openwiki/INSTRUCTIONS.md` under "Invariants".

- Public API: `align_citations`, `PreparedCitationCorpus`. Default `supported_answer_coverage` is 0.6.
- Half-open `char_start` / `char_end`. Evidence equals the sliced source after chunk rebasing: `source.text[citation.char_start:citation.char_end] == citation.evidence`.
- Status is exactly `"supported"`, `"partial"`, or `"unsupported"`. Never `"partially_supported"`. `"partial"` is a cited span that fails a support check (below-coverage, contradiction, or incomplete alias content coverage); `"unsupported"` is no surviving citation.
- Default / Rust path: inverted index, rare-token intersect, Smith-Waterman localizes on hits. The index chooses windows. Smith-Waterman still localizes. On a Rust-prepared corpus the Python-side `inverted_index` is still `None` because the index lives in `rust_corpus`; `_select_candidates` queries `rust_corpus.query_index` (or a standalone `inverted_index` when present) and falls back to lexical selection when the index finds nothing or alias retrieval is in use.
- Fallback: no Rust, or a custom tokenizer / source segmenter, then `PreparedCitationCorpus.from_sources` takes the Python path with `inverted_index=None` and no `rust_corpus`, and `_select_candidates` uses lexical selection.
- Embedder: `_add_embedding_candidates` may add non-index windows. Those still need Smith-Waterman. `retrieval_support` is not a `Citation` and does not flip status.
- Rust prepare still runs with an embedder when `SimpleTokenizer` and `SimpleSegmenter` are in use.
- Contradiction (negation, number, leftover n-gram slot, entity swap) downgrades to `"partial"` with citations, never `"unsupported"`. The check uses the full candidate passage, not only truncated Smith-Waterman evidence. Source "The vaccine is safe and effective." and answer "The vaccine is not safe." is `"partial"` with citations.
- Content-word overlap can emit a citation when sequential Smith-Waterman coverage is low.
- Data2txt `field:value` gets a second Smith-Waterman pass with `gap_score=0`. Invented fields stay `"unsupported"`.
- 0.5.0 opt-ins: `CitationConfig(report_possible_source=True)` additionally exposes `status_reason`, `contradiction_checks`, and a `possible_source` hint on non-supported spans; the underlying status mapping (`below_coverage` / `contradiction` → `"partial"`, `no_candidate` → `"unsupported"`) is unchanged. With `term_aliases` declared, `"supported"` also requires `content_coverage == 1.0` on the best citation.

## Pointers

- `openwiki/INSTRUCTIONS.md` — the user-authored brief. Public Paths list, invariants, voice rules, testing-page rules. Not generated.
- `mkdocs.yml` — the nav that the public site renders: 22 entries = the 18 copied public paths (Home + 17 content pages) plus docs-only `upgrading/0.5.md` and the three `docs/api/` mkdocstrings pages.
- `docs/index.md` — the source of truth for the public Home voice. Match the voice of the current public pages.
- `docs/upgrading/0.5.md` — the docs-only 0.5.0 upgrade guide: status can change, `content_coverage` is a new component key, secondaries on `supported` spans can demote to `retrieval_support`, and the internal `_core` bindings changed. Link to it from Home with `upgrading/0.5.md`; do not generate it under `openwiki/`.
- `docs/concepts/how-it-works.md`, `docs/concepts/hallucination-detection.md`, `docs/advanced/rust-acceleration.md` — additional voice anchors named in `openwiki/INSTRUCTIONS.md`.
- `src/cite_right/__init__.py` — the public surface at `__version__ = "0.5.0"`: `align_citations`, `PreparedCitationCorpus`, `SourceDocument`, `SourceChunk`, `CitationConfig`, `CitationWeights`, `verify_facts`, `compute_hallucination_metrics`, the segmenter / tokenizer / embedder / claim-decomposer classes, the presets' carrier types, and the helpers used on public pages.
- `src/cite_right/citations.py` — the pipeline. `align_citations` builds a `PreparedCitationCorpus` and delegates to `corpus.align(...)` with `_process_answer_span_with_backend`; per-span segmentation, candidate selection (`_select_candidates`, `_add_index_candidates_from_corpus`, `_add_lexical_candidates`, `_add_embedding_candidates`), Smith-Waterman, the content-coverage admission rule, the structured-field `gap_score=0` retry, ranking, contradiction (via `span_support`), status.
- `src/cite_right/core/prepared_corpus.py` — prepare. Windowing, tokenization, IDF, embedding index. The Rust-vs-Python prepare branch lives in `PreparedCitationCorpus.from_sources`: Rust prepare requires `SimpleTokenizer` + `SimpleSegmenter` and stores the index in `rust_corpus` with Python-side `inverted_index=None`; the Python path leaves `inverted_index=None` with no `rust_corpus`.
- `src/cite_right/core/citation_config.py` — `CitationConfig` and `CitationWeights`. Defaults, presets, `multi_span_*`, and the 0.5.0 fields `report_possible_source` and `term_aliases` (with alias validation).
- `src/cite_right/core/results.py` — `SpanStatus = Literal["supported", "partial", "unsupported"]`, `StatusReason`, and the optional diagnostic fields on `SpanCitations` (`status_reason`, `contradiction_checks`, `possible_source`).
- `src/cite_right/core/span_support.py` — status classification: `_STATUS_BY_REASON` maps `below_coverage` and `contradiction` to `"partial"` and `no_candidate` to `"unsupported"`; contradiction runs over the full candidate passage and, with aliases, `"supported"` requires `content_coverage == 1.0`.
- `src/cite_right/core/aligner_py.py` and `src/cite_right/core/aligner_rust.py` — the two Smith-Waterman backends. The Rust wrapper performs the detailed-output capability checks (`align_pair_details` / `align_batch_details`, plus `align_pair_blocks_details` / `align_batch_blocks_details` when match blocks are requested).
- `src/cite_right/contradiction.py` — the cheap contradiction check (`iter_contradiction_checks` is what `span_support` calls).
- `rust_core/` — the Rust extension source (`Cargo.toml`, `rust_core/src/`). The internal surface declared in `src/cite_right/_core.pyi` is: `align_pair`, `align_pair_details`, `align_pair_blocks_details`, `align_best`, `align_best_details`, `align_topk_details`, `align_batch_details`, `align_batch_blocks_details`, `rust_tokenize_and_prepare`, `rust_build_citations_fast`, `PreparedCorpus.build_citations` (both builders require `query_stopword_ids` and accept an optional `AliasRemap`), `AliasRemap`, `InvertedIndex`, and `PreparedCorpus` query/token accessors such as `query_index` and `get_candidate_tokens`. `align_batch_with_match_blocks` is not declared there.
- `tests/conftest.py` — the seven registered pytest markers, the `_rust_available` / `_rust_has_blocks_details` / `_spacy_available` / `_spacy_model_available` / `_embeddings_available` / `_tiktoken_available` / `_huggingface_available` / `_pysbd_available` probes, the `rust_core` / `rust_core_with_blocks` / `spacy_nlp` fixtures, the `requires_*` skip decorators, and the `basic_citation_config` / `multi_span_config` / `paper_scenario_config` fixtures.
- `tests/test_alignment_rust_parity.py`, `tests/test_backend_status_parity.py`, `tests/test_status_reasons.py`, `tests/test_tokenizer_rust_parity.py`, `tests/test_term_aliases.py` — the parity and status-semantics contracts documented in [Contract Tests](testing/contract-tests.md).
- `pyproject.toml` — version `0.5.0`, `requires-python >=3.11`, core deps, `[project.optional-dependencies]` for `spacy`, `embeddings`, `tiktoken`, `huggingface`, `pysbd`, `langchain`, `llamaindex`; `[tool.pytest.ini_options]` notes that markers are registered in conftest rather than re-declared; `[tool.maturin]` builds `cite_right._core` from `rust_core/Cargo.toml`.
- `scripts/publish_openwiki_to_docs.py` — copies the 18 public paths from `openwiki/` into `docs/` after a successful update, stripping front matter and rewriting hrefs. The two `openwiki/testing/` pages and this routing page are not published.
- [Rust Acceleration](advanced/rust-acceleration.md) — public-facing Rust extension guide, including the `backend="auto" | "python" | "rust"` switch and the fallback when `_core` is missing.
- [How It Works](concepts/how-it-works.md) — where Smith-Waterman sits in the pipeline.
- [Contract Tests](testing/contract-tests.md) — the parity contract test reference.
- [Pytest Markers](testing/pytest-markers.md) — the other testing reference page.
