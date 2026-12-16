---
type: agent-routing
title: Cite-Right Wiki Quickstart
description: Agent-only routing map for the Cite-Right documentation tree at 0.5.0. Indexes the 17 public content pages plus Home, the 2 curated pages under testing/, the tree README, and the docs-only upgrade guide, and routes reader, pipeline, configuration, Rust-parity, and test questions to the right entry page.
tags: [quickstart, agent-routing, cite-right-0.5.0, public-pages, agent-only, testing, upgrading, content-coverage, term-aliases, possible-source, rust-parity]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-ca6cb4b1a14fd7969dfae3ec
    resource: repo://CHANGELOG.md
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
  - id: openwiki-source-ad97420c2a0900f616ed0fef
    resource: repo://src/cite_right/contradiction.py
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
  - id: openwiki-source-550db9930b2cb7cc86a30bd9
    resource: repo://src/cite_right/text/content_coverage.py
  - id: openwiki-source-f0a6e7dc03522b2682f88655
    resource: repo://tests/conftest.py
  - id: openwiki-source-811d84c9631d27a47d6421e0
    resource: repo://tests/test_alignment_rust_parity.py
  - id: openwiki-source-0b33dd5875ebfdc95765d3bf
    resource: repo://tests/test_backend_status_parity.py
  - id: openwiki-source-520d5b3faa1258b05cf94e0e
    resource: repo://tests/test_publish_openwiki_to_docs.py
  - id: openwiki-source-504b2f2935732e841fcda112
    resource: repo://tests/test_status_reasons.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# Cite-Right Wiki Quickstart

This page is the routing map for the Cite-Right documentation tree under `openwiki/`. It is for coding agents, not for readers, and it is not published to the public site. Do not confuse it with the public reader quickstart at [getting-started/quickstart.md](getting-started/quickstart.md).

There are three audiences in this tree:

- **Public pages** under `openwiki/` that mirror what `mkdocs.yml` ships to GitHub Pages from `docs/`. There are 17 content pages, plus Home. Readers see only these (and the docs-only pages below).
- **Docs-only pages** that live in `docs/` and in the `mkdocs.yml` nav but are never generated under `openwiki/`: the 0.5.0 upgrade guide at `docs/upgrading/0.5.md` and the `docs/api/` mkdocstrings reference.
- **Agent-only pages**: this routing map, [README.md](README.md), [INSTRUCTIONS.md](INSTRUCTIONS.md), and the 2 curated pages under `testing/`. They are denser, may mention `openwiki/` paths, and are not published.

## Start Here At 0.5.0

Cite-Right `0.5.0` (`__version__` in `src/cite_right/__init__.py`, `version` in `pyproject.toml`) keeps the same public API — `align_citations` and `PreparedCitationCorpus` — and Python 3.11+ with abi3 wheels (`abi3-py311`), linux/aarch64 wheels, and an sdist. Every entry page below should show `cite-right==0.5.0` in install snippets, never `0.4.0`.

0.5.0 adds no new public entry point. It changes admission, status, output components, diagnostics, and the private Rust bindings:

- **Content coverage is now a default component and an admission rule.** Every `Citation.components` includes `content_coverage`: the fraction of answer content tokens found in the full candidate passage, counting repeated occurrences. Python and Rust admit a citation only when `content_coverage > 0` and either sequential `answer_coverage` or `content_coverage` meets `min_answer_coverage`. Shared punctuation or stopwords alone no longer admit a citation.
- **Opt-in diagnostics.** `CitationConfig(report_possible_source=True)` (default `False`) adds `SpanCitations.status_reason`, `contradiction_checks`, and, for qualifying `partial`/`unsupported` spans, a `possible_source` hint. With the flag off the three fields are `None` and omitted from serialization.
- **Caller-supplied term aliases.** `CitationConfig(term_aliases=(("clamp", "bracket"),))` declares equivalent single words for retrieval and alignment. It requires `SimpleTokenizer`, and with aliases enabled a cited span stays `partial` (`below_coverage`) unless `content_coverage == 1.0`, even when it meets `supported_answer_coverage`.
- **Secondary demotion on supported spans.** Secondaries that fail the primary support checks become eligible for `retrieval_support` before `top_k` / `max_citations_per_source` limits are applied, so a lower-ranked supporting citation can fill the freed slot. The primary citation still determines span status.
- **Status can move both ways.** Reordered wording and faithful restatements (including equivalent comma-grouped amounts such as `1,200` / `1200` on the Rust path) can move up; reversed `before`/`after`, swapped names or click/press/tap targets, and changed amount value, sign, percent marker, currency unit, label, or direction can move `supported` to `partial`. Recheck exact-status, citation-count, and component-key snapshots against [docs/upgrading/0.5.md](../docs/upgrading/0.5.md).
- **Private Rust bindings changed; public calls did not.** `rust_tokenize_and_prepare` now requires keyword-only `normalize_numbers` / `normalize_percent` / `normalize_currency`; both Rust citation builders require `query_stopword_ids` and accept optional `alias_remap`. See [advanced/rust-acceleration.md](advanced/rust-acceleration.md).

The job of this page is to point a new agent at the right entry page for the question it actually has. Public-to-public links use relative paths (for example `../concepts/how-it-works.md`). Public-to-agent links are forbidden: no public page may link to `testing/` or to this routing page. This page itself is the one and only place that names the split.

## How The Tree Is Wired

[INSTRUCTIONS.md](INSTRUCTIONS.md) is the user-authored brief and is not generated. It lists the Public Paths and they must match `mkdocs.yml` and `PUBLIC_PATHS` in `scripts/publish_openwiki_to_docs.py` exactly — all three lists or the publisher silently ignores a page. The publishable set is those 18 paths: `index.md` (Home) plus the 17 content pages indexed below. Adding a public page means updating the brief, the nav, and `PUBLIC_PATHS` together.

`openwiki/index.md` is currently an auto-generated OKF `# Files` listing. The brief treats `index.md` as a real Home page with one H1 and sections, not a listing, and publisher tests pin that a listing `index.md` leaves an existing `docs/index.md` untouched. The section listings (`advanced/index.md`, `concepts/index.md`, `configuration/index.md`, `getting-started/index.md`, `integrations/index.md`, `testing/index.md`) are likewise navigation artifacts, not curated pages; none of them is in `PUBLIC_PATHS`, so the publisher never copies them.

After each successful update, `scripts/publish_openwiki_to_docs.py` copies the `PUBLIC_PATHS` files that are present from `openwiki/` into `docs/`, strips OKF front matter, rewrites `openwiki/` hrefs to MkDocs-relative paths, and leaves `docs/api/`, `docs/assets/`, and `docs/stylesheets/` alone. Missing files are logged and skipped; a missing `openwiki/` or `docs/` root exits nonzero. The 2 curated pages under `openwiki/testing/`, this routing page, [README.md](README.md), and [INSTRUCTIONS.md](INSTRUCTIONS.md) are agent-only and never get published — `testing/` is in the publisher's skip prefixes and `README.md` / `INSTRUCTIONS.md` are in its skip names.

Two areas are docs-only and are never generated under `openwiki/`: `docs/upgrading/0.5.md` (maintained in `docs/`, in the nav under Getting Started as "Upgrade to 0.5.0", linked from Home as `upgrading/0.5.md`) and `docs/api/` (`api/core-functions.md`, `api/data-models.md`, `api/configuration.md` via mkdocstrings). Neither is in `PUBLIC_PATHS`. On public pages, point at the public types in prose; do not generate those files under `openwiki/` and do not send readers to a wiki.

There is one documentation site. Do not invent a second nav, a `/wiki/` URL, a Wiki tab, or a "see the wiki" cross-link. Public pages never mention `wiki`, `MkDocs`, or `OpenWiki`. This page is allowed to name those because it is not on the public site.

## The Public Page Index

Home (`index.md`) is published alongside the 17 content pages below and is not counted in the 17. Each entry gives the linked path, a one-line 0.5.0 role, and the canonical source the page documents.

### Getting Started (2 openwiki pages)

- [getting-started/installation.md](getting-started/installation.md) — install `cite-right==0.5.0` (import package `cite_right`), Python 3.11+, 0.5.0 abi3 wheels (`abi3-py311`), linux/aarch64 wheels, sdist, and the `embeddings` / `spacy` / `huggingface` / `tiktoken` / `pysbd` / `langchain` / `llamaindex` extras. Source: `pyproject.toml`, `docs/getting-started/installation.md`.
- [getting-started/quickstart.md](getting-started/quickstart.md) — the basic `align_citations` pattern, reading per-span `status` and `evidence`, multiple sources, and `PreparedCitationCorpus` reuse for repeated queries. At 0.5.0 `"supported"` also requires full `content_coverage == 1.0` when `term_aliases` is configured. Source: `src/cite_right/citations.py`, `docs/getting-started/quickstart.md`.
- Docs-only companion: [docs/upgrading/0.5.md](../docs/upgrading/0.5.md) — "Upgrade from 0.4.0 to 0.5.0": span-status moves in both directions, `components["content_coverage"]`, secondary demotion, `report_possible_source` diagnostics, `term_aliases`, and the internal `_core` binding changes. Route every exact-status or snapshot breakage question here first. Source: `CHANGELOG.md`, `docs/upgrading/0.5.md`.

### Core Concepts (4)

- [concepts/how-it-works.md](concepts/how-it-works.md) — the pipeline orientation. Segment answer, prepare source passage windows (Rust prepare honors `TokenizerConfig.normalize_numbers` / `normalize_percent` / `normalize_currency`), tokenize with one instance, index-first / lexical / embedder / alias candidate selection, Smith-Waterman localization, content-coverage admission, ranking, secondary demotion on supported spans, contradiction check on the full passage, status assignment. Covers the default / Rust path, the fallback path, the embedder path, content-word overlap, and the Data2txt second pass. Entry point for any "how does the pipeline work?" question. Source: `src/cite_right/citations.py`, `src/cite_right/core/span_support.py`, `docs/concepts/how-it-works.md`.
- [concepts/citation-alignment.md](concepts/citation-alignment.md) — the I/O contract for `align_citations`. `SourceDocument` vs `SourceChunk` with chunk-offset rebasing; `SpanCitations` (`answer_span`, ranked `citations`, `retrieval_support`, `status`, plus opt-in `status_reason` / `contradiction_checks` / `possible_source`); `Citation.components` including the now-default `content_coverage`; half-open `char_start` / `char_end`; the evidence equality invariant; status from the best exact citation, not embedding similarity or overall score. Source: `src/cite_right/core/results.py`, `docs/concepts/citation-alignment.md`.
- [concepts/hallucination-detection.md](concepts/hallucination-detection.md) — the groundedness tagger in `src/cite_right/hallucination.py`. `"unsupported"` is "no localized citation survived," not a high-precision hallucination label. RAGTruth test (2,675 answers) numbers: false-supported on gold hallucinations about 1.6%, unsupported precision about 14%. Demonstrates `compute_hallucination_metrics`, `HallucinationConfig.include_partial_in_grounded`, and the `is_grounded` / `is_hallucinated` / `check_groundedness` convenience helpers. No new measured numbers were added at 0.5.0. Source: `src/cite_right/hallucination.py`, `docs/concepts/hallucination-detection.md`.
- [concepts/fact-verification.md](concepts/fact-verification.md) — `verify_facts` and claim decomposition in `src/cite_right/fact_verification.py`. Sentence-level tagging can hide a mixed sentence; `SimpleClaimDecomposer` keeps one claim per sentence; `SpacyClaimDecomposer` splits coordinated clauses and needs the spacy extra. Source: `src/cite_right/fact_verification.py`, `docs/concepts/fact-verification.md`.

### Configuration (4)

- [configuration/citation-config.md](configuration/citation-config.md) — `CitationConfig` and `CitationWeights` in `src/cite_right/core/citation_config.py`. Defaults: `supported_answer_coverage=0.6`, `top_k=3`, `min_final_score=0.0`, `min_answer_coverage=0.2`, `min_embedding_similarity=0.3`, `max_candidates_lexical=200`, `max_citations_per_source=2`, `max_retrieval_support=3`. New at 0.5.0: `report_possible_source=False` (status reasons, contradiction check names, `possible_source` hints) and `term_aliases=()` (equivalent single words; requires `SimpleTokenizer`; gates `"supported"` on `content_coverage == 1.0`). Also documents content-coverage admission, secondary demotion, multi-span evidence, embedder interaction, and contradiction interaction. The removed `allow_embedding_only` / `supported_embedding_similarity` options raise on construction — use `retrieval_support` instead. Source: `src/cite_right/core/citation_config.py`, `src/cite_right/core/span_support.py`.
- [configuration/presets.md](configuration/presets.md) — the `CitationConfig` presets: `balanced()`, `strict()`, `permissive()`, `fast()`. None of them enables `report_possible_source` or `term_aliases`; permissive still requires localized Smith-Waterman evidence and does not emit embedding-only citations. Source: `src/cite_right/core/citation_config.py`.
- [configuration/tokenizers.md](configuration/tokenizers.md) — tokenizer options. `SimpleTokenizer` (default, Unicode NFKC, case-fold, original offsets kept), `HuggingFaceTokenizer`, `TiktokenTokenizer`, and `TokenizerConfig` normalization flags (`normalize_numbers`, `normalize_percent`, `normalize_currency`, all default `True`) — now honored by Rust prepare on every path. `term_aliases` requires `SimpleTokenizer` whole-word token IDs. A custom tokenizer leaves the Python prepared corpus with `inverted_index=None` and lexical selection (the legacy Rust builder can still run under `backend="rust"`). Source: `src/cite_right/text/tokenizer.py`, `src/cite_right/text/tokenizer_huggingface.py`, `src/cite_right/text/tokenizer_tiktoken.py`.
- [configuration/segmenters.md](configuration/segmenters.md) — segmenter options. `SimpleSegmenter` / `SimpleAnswerSegmenter` (default), `SpacySegmenter` / `SpacyAnswerSegmenter`, `PySBDSegmenter`. A custom segmenter leaves `inverted_index=None` and lexical selection, like a custom tokenizer. Source: `src/cite_right/text/segmenter_simple.py`, `src/cite_right/text/segmenter_spacy.py`, `src/cite_right/text/segmenter_pysbd.py`.

### Integrations (3)

- [integrations/langchain.md](integrations/langchain.md) — `from_langchain_documents` and `from_langchain_chunks` in `src/cite_right/integrations.py`; then call `align_citations` as usual. Notes on `LANGCHAIN_AVAILABLE` and the optional `langchain` extra. Source: `src/cite_right/integrations.py`.
- [integrations/llamaindex.md](integrations/llamaindex.md) — `from_llamaindex_nodes` and `from_llamaindex_chunks` in `src/cite_right/integrations.py`; then call `align_citations` as usual. Notes on `LLAMAINDEX_AVAILABLE` and the optional `llama-index` extra. Source: `src/cite_right/integrations.py`.
- [integrations/custom-sources.md](integrations/custom-sources.md) — non-framework source inputs. Build `SourceDocument` / `SourceChunk` directly, or use `from_dicts` in `src/cite_right/integrations.py`. Then call `align_citations` as usual. Covers chunk rebasing and offset invariants. Source: `src/cite_right/integrations.py`.

### Advanced Topics (4)

- [advanced/multi-span-evidence.md](advanced/multi-span-evidence.md) — `CitationConfig(multi_span_evidence=True)`. Prefer `evidence_spans` or `exact_evidence` for precise attribution. Legacy `evidence` / `char_start` / `char_end` stay a contiguous enclosing span. Off by default. Source: `src/cite_right/citations.py`, `docs/advanced/multi-span-evidence.md`.
- [advanced/embedding-retrieval.md](advanced/embedding-retrieval.md) — `pip install "cite-right[embeddings]==0.5.0"` then `SentenceTransformerEmbedder("all-MiniLM-L6-v2")`. Index-first still chooses lexical seeds; `_add_embedding_candidates` may add non-index windows. They still need Smith-Waterman. `retrieval_support` is not a `Citation` and does not flip status — and at 0.5.0 it is also where demoted secondaries on a supported span land. Rust prepare still runs with the embedder on the simple tokenizer/segmenter path. Source: `src/cite_right/citations.py`, `src/cite_right/models/embedding_index.py`, `src/cite_right/models/sbert_embedder.py`.
- [advanced/rust-acceleration.md](advanced/rust-acceleration.md) — the optional `cite_right._core` extension. `backend="auto" | "python" | "rust"`. Prepare, inverted index, both citation builders, and alignment stay on the hot path and must match Python outputs, including `content_coverage`. 0.5.0 internal bindings: `rust_tokenize_and_prepare` requires keyword-only `normalize_numbers` / `normalize_percent` / `normalize_currency`; `PreparedCorpus.build_citations` and `rust_build_citations_fast` require `query_stopword_ids` and accept optional `alias_remap` (`AliasRemap`); in the fast builder both are keyword-only and `query_stopword_ids` is newly required. If `_core` is missing, candidate selection falls back to lexical prefilter. Smith-Waterman is not skipped for speed. Source: `src/cite_right/_core.pyi`, `src/cite_right/core/aligner_rust.py`, `src/cite_right/core/aligner_py.py`, `rust_core/`, `docs/advanced/rust-acceleration.md`.
- [advanced/performance-tuning.md](advanced/performance-tuning.md) — the index-first pipeline. Smith-Waterman runs on index hits plus optional embedding extras, not on every window. The only allowed measured numbers remain the pre-0.5.0 ones; do not add 0.5.0 latency or quality figures that are not in current source. Embedder encoding is extra cost on top. Source: `bench_rust.py`, `docs/advanced/performance-tuning.md`.

## The Agent-Only Page Index

These pages are for coding agents only. They never reach the public site. They are denser, and they may mention `openwiki/` paths and source-file paths.

- [README.md](README.md) — agent-facing map of the `openwiki/` tree itself: the public-vs-agent-only split (the 18 `PUBLIC_PATHS` vs docs-only `docs/api/` and `docs/upgrading/0.5.md`), how agents should use the tree as just-in-time context, and how pages reach `docs/` via `scripts/publish_openwiki_to_docs.py`. Start here for tree and publishing questions; it is in the publisher's skip names and is never published. Source: `scripts/publish_openwiki_to_docs.py`, `mkdocs.yml`.
- [testing/pytest-markers.md](testing/pytest-markers.md) — the seven pytest markers registered in `tests/conftest.py` (`rust`, `spacy`, `embeddings`, `tiktoken`, `huggingface`, `pysbd`, `slow`), the `rust_core` / `rust_core_with_blocks` / `spacy_nlp` fixtures, and the `requires_rust` / `requires_rust_blocks` / `requires_spacy` / `requires_spacy_model` / `requires_embeddings` / `requires_tiktoken` / `requires_huggingface` / `requires_pysbd` skip decorators. Points at `src/cite_right/__init__.py` for the public surface, `src/cite_right/citations.py` for the pipeline, `src/cite_right/core/prepared_corpus.py` for prepare, `src/cite_right/contradiction.py` for the cheap contradiction check, and `rust_core/` for the extension. Source: `tests/conftest.py`, `pyproject.toml`.
- [testing/contract-tests.md](testing/contract-tests.md) — the Python vs Rust parity contract across all three citation builders (Python, prepared Rust `PreparedCorpus.build_citations`, legacy Rust `rust_build_citations_fast`). Three layers: aligner-tuple parity (`tests/test_alignment_rust_parity.py`), tokenizer prepare parity (`tests/test_tokenizer_rust_parity.py`), and builder parity (`tests/test_backend_status_parity.py`, `tests/test_status_reasons.py`, `tests/test_citation_support.py`, `tests/test_paraphrase_alias_fixtures.py`, `tests/test_term_aliases.py`) comparing status, offsets, `evidence_spans`, components including `content_coverage`, `status_reason` diagnostics, and demotion. Points at `src/cite_right/_core.pyi`, `src/cite_right/core/aligner_py.py`, and `src/cite_right/core/aligner_rust.py`. Source: `tests/test_alignment_rust_parity.py`, `src/cite_right/core/aligner_rust.py`, `src/cite_right/core/aligner_py.py`.

`INSTRUCTIONS.md` in this directory is the user-authored brief (public paths, voice rules, invariants, testing-page rules) — read it before writing any public page; it is not generated and never published.

## Picking The Entry Page

Use this table to pick the right starting point for a new task. Reader questions and pipeline questions take different paths.

| You need to… | Open |
| --- | --- |
| Answer a reader / user question, or write a public page | Home (`docs/index.md`) and the 17 public pages above |
| Explain a 0.5.0 status flip, a broken snapshot, or a changed citation count | [docs/upgrading/0.5.md](../docs/upgrading/0.5.md), then [concepts/citation-alignment.md](concepts/citation-alignment.md) and [configuration/citation-config.md](configuration/citation-config.md) |
| Understand or modify the pipeline (segment, tokenize, index, align, admit, rank, demote, contradict, status) | [concepts/how-it-works.md](concepts/how-it-works.md) |
| Change a config default, add a config field, or update a preset | [configuration/citation-config.md](configuration/citation-config.md) then [configuration/presets.md](configuration/presets.md) |
| Add status reasons, contradiction check names, or a `possible_source` hint | [configuration/citation-config.md](configuration/citation-config.md) (Status diagnostics), [concepts/citation-alignment.md](concepts/citation-alignment.md), `src/cite_right/core/span_support.py` |
| Declare equivalent words, or change `content_coverage` admission | [configuration/citation-config.md](configuration/citation-config.md), [concepts/how-it-works.md](concepts/how-it-works.md), `src/cite_right/text/content_coverage.py` |
| Add or change a tokenizer / segmenter, or wire a custom one | [configuration/tokenizers.md](configuration/tokenizers.md) and [configuration/segmenters.md](configuration/segmenters.md) |
| Add a LangChain / LlamaIndex / custom-source integration | [integrations/langchain.md](integrations/langchain.md), [integrations/llamaindex.md](integrations/llamaindex.md), [integrations/custom-sources.md](integrations/custom-sources.md) |
| Change the Rust extension, the `backend=` switch, the fallback, or a `_core` binding | [advanced/rust-acceleration.md](advanced/rust-acceleration.md) and [testing/contract-tests.md](testing/contract-tests.md) |
| Change the inverted index, multi-span evidence, embedder recall, secondary demotion, or any "advanced" feature | [advanced/multi-span-evidence.md](advanced/multi-span-evidence.md), [advanced/embedding-retrieval.md](advanced/embedding-retrieval.md), [advanced/performance-tuning.md](advanced/performance-tuning.md) |
| Touch a test that depends on an optional extra (Rust, spaCy, embeddings, tiktoken, huggingface, pysbd) | [testing/pytest-markers.md](testing/pytest-markers.md) |
| Touch the Python / Rust parity contract | [testing/contract-tests.md](testing/contract-tests.md) |
| Work out what is public, what is agent-only, or how pages get published | [README.md](README.md), [INSTRUCTIONS.md](INSTRUCTIONS.md), `scripts/publish_openwiki_to_docs.py` |
| Update the public voice or the invariants list | [INSTRUCTIONS.md](INSTRUCTIONS.md) |

## What You Must Not Do On Public Pages

These are the rules every public page has to honor. The full list is in [INSTRUCTIONS.md](INSTRUCTIONS.md); the abbreviated version is below.

- Use public-to-public relative links only. No `/openwiki/` or `openwiki/` prefixes in reader-facing hrefs.
- Never link a public page to `openwiki/testing/` or to this routing page.
- Never use the words `wiki`, `MkDocs`, or `OpenWiki` in prose. Never contrast two documentation sites. Never write "see the wiki" or "see MkDocs".
- Use the install name `cite-right` and the import package `cite_right` exactly. The product is Cite-Right in prose. At 0.5.0, pin `cite-right==0.5.0` in install snippets.
- Address the reader as `you`. One H1, short opening paragraph, `##` Title Case sections, small runnable example before theory.
- Status literals are exactly `"supported"`, `"partial"`, `"unsupported"`. The literal is `"partial"`, never `"partially_supported"`. `"partial"` means low answer coverage **or** contradiction — at 0.5.0 including incomplete `content_coverage` when `term_aliases` is configured.
- Status comes from the best citation's answer coverage (plus `content_coverage` when aliases are enabled) and the contradiction check — never from the overall citation score or embedding similarity alone. Do not write "best citation score" for this.
- Do not present a `possible_source` as a citation or as support. It is an opt-in hint on a `partial`/`unsupported` span only; verify the passage before citing it. Do not document the `status_reason` / `contradiction_checks` fields as always present — they exist only when `report_possible_source=True`.
- Do not omit `content_coverage` from component examples or snapshot descriptions at 0.5.0, and do not claim Python and Rust admit citations by different rules.
- The only allowed measured numbers are: 50-case pack with no embedder, p50 wall about 12.4ms versus about 175.8ms in 0.3.1 (roughly 14×), spp 81.3% versus 83.4%; RAGTruth test 2,675 answers, false-supported on gold hallucinations about 1.6%, unsupported precision about 14%. Anything else is omitted — including any new 0.5.0 latency or quality figure.
- Do not write that the pipeline skips Smith-Waterman for speed. Do not write that Rust prepare is skipped when an embedder is set, or that Rust prepare ignores `TokenizerConfig` normalization flags.
- Do not document `evaluation/`, hill-climb, or RAGTruth tables beyond the two allowed measured lines.
- Do not generate `docs/api/` or `docs/upgrading/0.5.md` under `openwiki/`; those stay docs-only. Do not generate a second public tree (`architecture/`, `operations/`, `workflows/`). Extra depth for agents belongs under `openwiki/testing/` or not at all.

## Invariants To Preserve

These must stay true on every generated page that touches them.

- Public API: `align_citations`, `PreparedCitationCorpus`. Default `supported_answer_coverage` is 0.6.
- Half-open `char_start` / `char_end`. Evidence equals the sliced source after chunk rebasing: `source.text[citation.char_start:citation.char_end] == citation.evidence`.
- Status is exactly `"supported"`, `"partial"`, or `"unsupported"`. Never `"partially_supported"`. `"partial"` is low coverage or contradiction; `"partial"` also covers the alias case where content coverage is incomplete.
- Default / Rust path: inverted index, rare-token intersect, Smith-Waterman localizes on hits. The index chooses windows. Smith-Waterman still localizes.
- Fallback: no Rust, or a custom tokenizer / segmenter, then `PreparedCitationCorpus.from_sources` leaves `inverted_index=None` and `_select_candidates` uses lexical selection.
- Embedder: `_add_embedding_candidates` may add non-index windows. Those still need Smith-Waterman. `retrieval_support` is not a `Citation` and does not flip status.
- Rust prepare still runs with an embedder when `SimpleTokenizer` and `SimpleSegmenter` are in use, and at 0.5.0 it honors `TokenizerConfig.normalize_numbers` / `normalize_percent` / `normalize_currency` (required keyword-only arguments on the private `rust_tokenize_and_prepare` binding).
- Contradiction (negation, number, leftover n-gram slot, entity swap, temporal polarity, number context, control target) downgrades to `"partial"` with citations, never `"unsupported"`. The check uses the full candidate passage, not only truncated Smith-Waterman evidence. Source "The vaccine is safe and effective." and answer "The vaccine is not safe." is `"partial"` with citations. With `report_possible_source=True` the triggered checks are named, in evaluation order: `has_negation_mismatch`, `has_number_mismatch`, `has_entity_swap`, `has_temporal_polarity_mismatch`, `has_number_context_mismatch`, `has_control_target_mismatch`; `status_reason` is one of `supported` / `below_coverage` / `contradiction` / `no_candidate`.
- Content-word overlap can emit a citation when sequential Smith-Waterman coverage is low — at 0.5.0 formalized as `components["content_coverage"]` (default, both builders), with admission requiring `content_coverage > 0` and sequential or content coverage meeting `min_answer_coverage`. Punctuation- or stopword-only overlap alone does not admit.
- With `term_aliases` configured, `"supported"` additionally requires `content_coverage == 1.0`; aliases require `SimpleTokenizer`, and evidence/offsets still refer to the original source text.
- On a `"supported"` span, secondary citations that fail the primary support checks are demoted to `retrieval_support` before `top_k` / `max_citations_per_source` limits (subject to `max_retrieval_support`); a lower-ranked supporting citation can fill the slot, and the primary citation determines span status.
- A `possible_source` hint (opt-in only) attaches only to qualifying `partial`/`unsupported` spans, reports the top ranked passage's range and retrieval score, and never establishes support or flips status.
- Data2txt `field:value` gets a second Smith-Waterman pass with `gap_score=0`. Invented fields stay `"unsupported"`.

## Pointers

- [INSTRUCTIONS.md](INSTRUCTIONS.md) — the user-authored brief. Public Paths list, invariants, voice rules, testing-page rules. Not generated.
- [README.md](README.md) — agent-facing tree map: public-vs-agent-only split, just-in-time use, and the publish flow into `docs/`.
- [`mkdocs.yml`](../mkdocs.yml) — the nav that the public site renders. Home, the 17 content pages, the docs-only `upgrading/0.5.md` guide, and the `docs/api/` API reference. Must match `PUBLIC_PATHS` and the brief.
- [`docs/upgrading/0.5.md`](../docs/upgrading/0.5.md) — the 0.5.0 upgrade guide (docs-only, never under `openwiki/`): status moves, `content_coverage`, demotion, diagnostics, aliases, `_core` bindings. Also see `CHANGELOG.md` `[0.5.0]`.
- [`docs/index.md`](../docs/index.md) — the source of truth for the public Home voice. Match the voice of the current public pages.
- `docs/concepts/how-it-works.md`, `docs/concepts/hallucination-detection.md`, `docs/advanced/rust-acceleration.md` — additional voice anchors named in `INSTRUCTIONS.md`.
- `src/cite_right/__init__.py` — the public surface (`__version__ = "0.5.0"`). `align_citations`, `PreparedCitationCorpus`, `SourceDocument`, `SourceChunk`, `CitationConfig`, `CitationWeights`, the segmenter / tokenizer / embedder classes, the presets, and the helpers used on public pages.
- `src/cite_right/citations.py` — the pipeline. Per-span segmentation, candidate selection, Smith-Waterman, content-coverage admission and components, ranking, secondary demotion, contradiction, status.
- `src/cite_right/core/span_support.py` — classification and diagnostics at 0.5.0: `citation_status_reason` (including the alias `content_coverage == 1.0` gate) and `build_span_citations` (`status_reason`, `contradiction_checks`, `possible_source`).
- `src/cite_right/core/results.py` — `SpanCitations` (including the three opt-in diagnostic fields, omitted from serialization when unset), `Citation.components`, `PossibleSourceMatch`, `RetrievalSupport`, and the `SpanStatus` / `StatusReason` literals.
- `src/cite_right/core/prepared_corpus.py` — prepare. Windowing, tokenization, IDF, inverted index. The Rust-vs-Python prepare branch lives here, including the `TokenizerConfig` normalization flags passed to `rust_tokenize_and_prepare` and the `SimpleTokenizer` requirement for `term_aliases`.
- `src/cite_right/core/citation_config.py` — `CitationConfig` and `CitationWeights`. Defaults, presets, `report_possible_source`, and `term_aliases`.
- `src/cite_right/text/content_coverage.py` — `content_token_coverage` and query stopword classification behind `components["content_coverage"]` on both builders.
- `src/cite_right/core/aligner_py.py` and `src/cite_right/core/aligner_rust.py` — the two Smith-Waterman backends. The Rust wrapper performs the `align_pair_blocks_details` capability check.
- `src/cite_right/contradiction.py` — the cheap contradiction check; `iter_contradiction_checks` yields the check names reported under `report_possible_source`.
- `rust_core/` — the Rust extension source. `Cargo.toml` and `rust_core/src/`. The Python-exposed entry points `align_pair`, `align_pair_details`, `align_pair_blocks_details`, `align_best`, `align_best_details`, `align_topk_details`, `align_batch_details`, `align_batch_blocks_details`, `rust_tokenize_and_prepare`, `rust_build_citations_fast`, `InvertedIndex`, `PreparedCorpus` (with `build_citations`), and `AliasRemap` are declared in `src/cite_right/_core.pyi`. (`align_batch_with_match_blocks` is an internal Rust helper, not a Python-exposed entry point.)
- `tests/conftest.py` — the seven pytest markers, the `_rust_available` / `_rust_has_blocks_details` / `_spacy_available` / `_spacy_model_available` / `_embeddings_available` / `_tiktoken_available` / `_huggingface_available` / `_pysbd_available` probes, and the `rust_core` / `rust_core_with_blocks` / `spacy_nlp` fixtures.
- `tests/test_alignment_rust_parity.py` — aligner-tuple parity. `tests/test_backend_status_parity.py`, `tests/test_status_reasons.py`, `tests/test_citation_support.py`, `tests/test_paraphrase_alias_fixtures.py`, and `tests/test_term_aliases.py` — builder parity for status, `content_coverage`, diagnostics, and demotion. Documented in [testing/contract-tests.md](testing/contract-tests.md).
- `tests/test_publish_openwiki_to_docs.py` — pins the publisher: front-matter stripping, listing protection, `testing/` exclusion, and every `PUBLIC_PATHS` entry present in the `mkdocs.yml` nav (with `api/` excluded).
- `pyproject.toml` — `[project.optional-dependencies]` for `spacy`, `embeddings`, `tiktoken`, `huggingface`, `pysbd`, `langchain`, `llamaindex`; `[tool.pytest.ini_options]` notes that markers are registered in conftest rather than re-declared.
- [`scripts/publish_openwiki_to_docs.py`](../scripts/publish_openwiki_to_docs.py) — copies the 18 `PUBLIC_PATHS` from `openwiki/` into `docs/` after a successful update, stripping front matter and rewriting hrefs. The 2 curated `openwiki/testing/` pages, this routing page, `README.md`, and `INSTRUCTIONS.md` are not published.
- [advanced/rust-acceleration.md](advanced/rust-acceleration.md) — public-facing Rust extension guide, including the `backend="auto" | "python" | "rust"` switch, the fallback when `_core` is missing, and the 0.5.0 internal binding changes.
- [concepts/how-it-works.md](concepts/how-it-works.md) — where Smith-Waterman, content-coverage admission, and demotion sit in the pipeline.
- [testing/contract-tests.md](testing/contract-tests.md) — the parity contract test reference.
- [testing/pytest-markers.md](testing/pytest-markers.md) — the other testing reference page.
