---
type: testing-reference
title: Rust/Python Contract Tests
description: Agent-only reference for Python vs Rust parity across all three citation builders. Covers Smith-Waterman tuple parity, tokenizer prepare parity, and end-to-end parity of status, offsets, evidence_spans, components including content_coverage, status_reason diagnostics, and citation demotion.
tags: [contract-tests, rust, python, smith-waterman, parity, alignment, _core, match-blocks, best-match, tie-breaking, skip, fixtures, status, content-coverage, demotion, term-aliases, tokenizer]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-0b1b3279f2fdef17b4081691
    resource: repo://src/cite_right/_core.pyi
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-565dc547e636f5aa89fb94bd
    resource: repo://src/cite_right/core/aligner_py.py
  - id: openwiki-source-edff227b75f84c03f46d0ad0
    resource: repo://src/cite_right/core/aligner_rust.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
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
  - id: openwiki-source-df57747bca40c504bae47be5
    resource: repo://tests/test_citation_support.py
  - id: openwiki-source-504b2f2935732e841fcda112
    resource: repo://tests/test_status_reasons.py
  - id: openwiki-source-8e03e1d95e4fe48075d1f479
    resource: repo://tests/test_term_aliases.py
  - id: openwiki-source-3e26afa3cc5a306b47c12606
    resource: repo://tests/test_tokenizer_rust_parity.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# Rust/Python Contract Tests

This page is the agent-only reference for the parity contract between the pure-Python implementation and the Rust-backed `cite_right._core` extension. Cite-Right ships Rust as an optional acceleration of the same pipeline; the contract is that substituting one backend for the other does not change observable behavior. If a test on this page fails after changing either side, fix the change so the outputs match — do not weaken the test.

The contract has three layers, and a change can break any of them independently:

1. **Aligner tuple parity** (`tests/test_alignment_rust_parity.py`) — the raw Smith-Waterman entry points return identical tuples.
2. **Tokenizer prepare parity** (`tests/test_tokenizer_rust_parity.py`) — Rust source preparation tokenizes and normalizes exactly like the Python `SimpleTokenizer`, so token IDs fed to alignment mean the same thing on both sides.
3. **Citation-builder parity** (`tests/test_backend_status_parity.py`, `tests/test_status_reasons.py`, `tests/test_citation_support.py`, `tests/test_paraphrase_alias_fixtures.py`, `tests/test_term_aliases.py`) — the three ways of building citations agree on status, offsets, `evidence_spans`, `components` (including `content_coverage`), status-reason diagnostics, and demotion.

## The Three Builders

Citation building for one answer span happens in `_process_answer_span` in `src/cite_right/citations.py`. After candidate selection, exactly one of three builders produces the initial `Citation` / `RetrievalSupport` lists; everything downstream (classification, demotion, limiting, ranking, span assembly) is shared Python code. Parity therefore reduces to: the three builders must produce equivalent inputs to that shared tail.

| Builder | Entry point | Selected when |
|---|---|---|
| Python | `_build_python_citations` in `src/cite_right/citations.py` | `backend="python"`, or a native builder is unavailable/fails and falls back |
| Prepared Rust | `_core.PreparedCorpus.build_citations` (returns `PyCitationResult`) | `backend` resolves to the Rust aligner **and** the corpus has a `rust_corpus` (prepared with `use_rust=True`, default tokenizer/segmenter) |
| Legacy Rust | `_core.rust_build_citations_fast` (returns JSON) | `backend="rust"` with the Rust aligner but no prepared corpus (e.g. a custom tokenizer forced the Python prepare path) |

Routing details that the tests pin down:

- `_default_aligner` maps `backend="python"` to `SmithWatermanAligner`, `backend="rust"` to `RustSmithWatermanAligner`, and `backend="auto"` to Rust with a `RuntimeError` fallback to Python. `return_match_blocks` on the aligner follows `cfg.multi_span_evidence` in all cases.
- The prepared path is tried first. If it raises, `use_corpus_fast_path` is cleared and the legacy path is tried; if that also fails or is unavailable, `_build_python_citations` runs. A native failure degrades silently to the next builder rather than erroring.
- Both native builders receive the same contract inputs: the answer token IDs, the selected candidate indices, lexical and embedding scores, a `config_tuple`, a `multi_span_config` tuple (`multi_span_evidence`, merge gap, max spans), the three scoring integers, the query stopword IDs (`query_stopword_ids`), and optionally an `AliasRemap` (`src/cite_right/_core.pyi`). The prepared builder additionally receives source-ID and base-offset maps and reads tokens from the Rust corpus; the legacy builder receives marshalled candidate data (text, offsets, token IDs, token spans).
- Both native builders return, per citation, `score`, `source_id`, `source_index`, `candidate_index`, `char_start`, `char_end`, `evidence`, `evidence_spans` (char offsets plus text), and a `components` dict, plus retrieval-support entries with passage offsets and lexical/embedding scores. `citations.py` converts both shapes into the same `Citation` / `RetrievalSupport` models, so any divergence in offsets, spans, or components is directly comparable.

Tests prove the intended builder actually ran (not just that results agree) by monkeypatching `_core.PreparedCorpus.build_citations` and `_core.rust_build_citations_fast` with trackers and asserting the exact call sequence — e.g. `["prepared", "legacy"]` in `test_native_builders_admit_reordered_claim`, and in `test_citation_support.py` asserting the Python builder is not called for `backend="rust"` and is called exactly once for `backend="python"`.

## What Citation-Level Parity Asserts

`test_builders_agree` in `tests/test_backend_status_parity.py` is the headline cross-builder test. For six parametrized cases (reordered paraphrase below the sequential minimum, query-only stopwords, stopword-only span, manual replay over the paraphrase fixture corpus, and two issue-49 cases) it builds three corpora — Python (`use_rust=False`), Rust-prepared (`use_rust=True`), and custom protocol-tokenizer — and compares five combinations against the Python/Python reference:

- Python corpus + Rust backend (legacy builder),
- Rust corpus + Python backend,
- Rust corpus + Rust backend (prepared builder),
- custom-tokenizer corpus + Python backend, and + Rust backend.

For every span it asserts the status list is identical, the citation `source_id` order is identical, and `components["answer_coverage"]` and `components["content_coverage"]` match with `abs=1e-9`. Coverage components are compared approximately because the native builders compute floats in Rust; statuses and ordering must match exactly.

`tests/test_status_reasons.py` adds exact diagnostic parity: `test_diagnostics_have_exact_backend_and_entry_point_parity` compares `model_dump(include={"status_reason", "contradiction_checks", "possible_source"})` exactly across prepared/one-shot entry points and both backends, and `test_alias_diagnostics_have_backend_and_entry_point_parity` additionally asserts `evidence == passage[char_start:char_end]`, the expected `content_coverage`, and that a present `possible_source.score` equals the citation's `lexical_score`. With `report_possible_source=False` the three diagnostic fields are `None` and absent from both `model_dump()` and `model_dump_json()`, and the base result is unchanged (`test_off_preserves_result_and_config_serialization`).

## Content Coverage

`content_coverage` is a first-class component in all three builders, not a Python-only extra:

- Python: `_build_exact_citation` computes `content_token_coverage(answer_tokens, candidate.token_ids, stopword_ids, alias_ids)` and stores it in `metrics["content_coverage"]` before `_build_citation` writes the `components` dict.
- Native: both Rust builders receive `query_stopword_ids` and return `content_coverage` inside `components`; the stub documents that these IDs are excluded from content coverage and that `alias_remap` supplies equivalent token IDs for alignment and coverage.
- Definition (`src/cite_right/text/content_coverage.py`): the fraction of non-stopword answer tokens that occur in the passage token multiset (with multiplicity), after alias canonicalization. Query stopwords are classified per query (`query_stopword_token_ids`): a token is non-content if its normalized text is a stopword or consists only of separators. Ratio/percent signs (`%`, `٪`, `؉`, `؊`, …) are content, not separators; punctuation ornaments such as `.`, `⁉️`, `、`, `❓`, `❗` are not.

Content coverage gates behavior identically across builders, and the tests assert the same numeric values everywhere — e.g. the reordered-claim case admits with `answer_coverage == 4/11` and `content_coverage == 5/6` on both native builders while the sequential (Smith-Waterman) coverage alone is below the strict minimum:

- Admission: `_should_use_alignment` accepts when sequential `answer_coverage` **or** passage-level `content_coverage` meets `min_answer_coverage`, and never for a stopword/punctuation-only overlap (`content_coverage > 0` is required). `test_punctuation_only_overlap_does_not_admit_citation` (unsupported, no citations, Python and Rust) and `test_arabic_ratio_sign_counts_as_content` (`content_coverage == 2/3`) pin the separator rules on both backends.
- Supported classification: `citation_status_reason` in `src/cite_right/core/span_support.py` returns `supported` only when `answer_coverage >= supported_answer_coverage` **and**, when term aliases are configured, `content_coverage == 1.0`. Alias cases assert `answer_coverage == content_coverage == 1` on Python, legacy, and prepared paths (`tests/test_term_aliases.py`, `tests/test_paraphrase_alias_fixtures.py`).
- A stopword-only span never admits: `test_protocol_tokenizer_covers_content_words` and the `stopword-only` / `query-only-stopword` cases in `test_builders_agree` keep builders in agreement on this, including with a user-supplied protocol tokenizer.
- Status derived from the reason: `supported → supported`, `below_coverage → partial`, `contradiction → partial`, `no_candidate → unsupported`. Contradiction checks (negation, number, temporal polarity, …) run in the shared Python tail over the full passage text, so a builder-specific evidence bug surfaces as a status-reason divergence — e.g. `test_reversed_temporal_claim_is_partial` asserts `partial` / `contradiction` / `["has_temporal_polarity_mismatch"]` on all three builders (with a deliberately stricter `min_answer_coverage` for the native params, which changes only whether a `possible_source` hint is emitted).

## Demotion And Slot Filling

Demotion is shared-tail behavior, but it only works if all three builders feed it equivalent citations, and `tests/test_citation_support.py` verifies it end-to-end per builder:

- `_classify_and_limit_citations` (`src/cite_right/citations.py`) sorts citations by `_citation_sort_key`, classifies the primary (highest-ranked) citation with `citation_status_reason`, and **only if the primary is supported** re-classifies each secondary: supported secondaries stay citations; unsupported/contradicted secondaries are demoted out of `citations` and, when `max_retrieval_support > 0`, appended to `retrieval_support` as retrieval-only entries (deduplicated by candidate index). Quotas (`top_k`, per-source dedup by `(source_id, evidence_spans)`, `max_citations_per_source`) are then applied by `_limit_ranked_citations`, and retrieval support is re-ranked/capped by `_rank_retrieval_support`.
- `test_supporting_citation_fills_slot_released_by_demotion` runs parametrized over Python / prepared-Rust / legacy-Rust, per-source-limit on/off, and two weak-passage kinds (contradiction, incomplete alias coverage). In every parameterization the weak passage is demoted to retrieval support (also replacing a retrieval-only entry where the quota forces it), the agreeing fallback is promoted to the second citation slot, and the span is `supported` with `status_reason == "supported"`, no contradiction checks, and no `possible_source` hint. The tracker asserts exactly the expected native builder ran (or the Python builder ran once).
- The guard rail: `test_supporting_secondary_does_not_replace_contradicted_primary` — when the primary citation is contradicted, demotion/promotion does not run, the contradicted primary stays first, status is `partial` with reason `contradiction`, and a `possible_source` hint points at the primary. A supporting secondary never silently rescues a contradicted span.

## Tokenizer Prepare Parity

If Rust prepare tokenized differently, every downstream comparison would diverge. `tests/test_tokenizer_rust_parity.py` pins prepare itself:

- For all eight combinations of `normalize_numbers` / `normalize_percent` / `normalize_currency` and a corpus covering grouped numbers, currency symbols, percent variants, fullwidth forms, Arabic-Indic digits, and curly punctuation: `rust_tokenize_and_prepare(...).get_vocab()` keys equal the Python `SimpleTokenizer` vocabulary, and prepared candidate token IDs equal `tokenizer.tokenize(text).token_ids` for the answer side.
- End-to-end: default Rust prepare matches a Python-path prepare (a non-`SimpleTokenizer` wrapper forces Python prepare) on status, the `matches` component, and evidence text.
- Quantity semantics survive prepare on both backends: grouped-number restatements (`2,410.12` ↔ `2410.12`) and equivalent currency/percent restatements stay `supported`; changed amounts, signs, currencies, percent directions, and labels are never `supported` (asserted `partial` across a 17-case matrix on both backends).
- Prepare routing: `PreparedCitationCorpus.from_sources(use_rust=True)` only takes the Rust path for the default `SimpleTokenizer` + `SimpleSegmenter`; any custom tokenizer/segmenter takes the Python path and leaves `rust_corpus is None` (which is exactly what selects the legacy builder at alignment time). Tests assert `(corpus.rust_corpus is not None) == use_rust` throughout.

## Term-Alias Parity

Alias handling crosses all three builders and is covered by `tests/test_term_aliases.py` and `tests/test_paraphrase_alias_fixtures.py`:

- Python remaps token IDs with `remap_ids(answer_tokens, alias_ids)` before alignment and canonicalizes IDs for coverage; both native builders receive an `AliasRemap` instead and apply the same equivalences inside Rust for alignment and coverage. `content_coverage` counts alias-canonicalized tokens, and the supported gate requires `content_coverage == 1.0` whenever aliases are configured.
- `test_alias_fixture_paths` runs every paraphrase fixture (positive + twins) through all four `(use_rust, backend)` combinations, with and without aliases, lexical-only and with a fixture embedder. It records `(status, [(source_index, answer_coverage, content_coverage), …])` per combination and asserts all three non-Python combinations equal the Python result; positives are `supported` (with aliases), every twin is never `supported`, evidence always equals the passage slice at the citation offsets, and the tracked native calls are exactly `legacy × (1 + twins)` then `prepared × (1 + twins)`.
- `test_original_guards_at_deployment_threshold` asserts all four combinations return `partial` for the deployment-guard cases.
- `test_alias_normalization_coverage_and_corpus_reuse` asserts alias normalization (unicode, entity punctuation, trailing dash, stopword groups in both directions) yields `supported` with both coverages `== 1` on Python, legacy, and prepared paths; the caller's tokenizer vocabulary is unmutated by alias resolution; and replaying a prepared corpus with reordered alias groups reproduces the identical serialized span.
- Negation/contradiction checks see through aliases identically on both backends (`test_alias_resolution_preserves_curly_apostrophe_negation`: `partial`, `answer_coverage ≈ 5/6`), and an unused alias group must not displace a literal candidate (`test_unused_alias_does_not_displace_literal_candidate`).

## Aligner Tuple Contract

The tests assert that for the same query sequence, candidate sequence, and scoring parameters (`match_score=2`, `mismatch_score=-1`, `gap_score=-1`), the Rust entry point returns exactly the tuple the Python aligner returns.

The contract is enforced on these Rust entry points (`src/cite_right/_core.pyi`):

- `align_pair_details` — pair alignment, six integers.
- `align_pair_blocks_details` — same six plus `match_blocks`, used when `CitationConfig(multi_span_evidence=True)`.
- `align_best_details` — best-candidate selection across a list, 7-element tuple with deterministic tie-breaking.
- `align_topk_details` — top-k selection, a list of 7-element tuples in the same sort order; `align_best_details` must equal its first item.
- `align_batch_details` / `align_batch_blocks_details` — per-candidate detail tuples in input order, exposed through `RustSmithWatermanAligner.align_batch`.

The contract also requires:

- Empty candidate lists return `None` from `align_best` and `align_best_details`.
- The `RustSmithWatermanAligner` wrapper exposes the same `align_best_details` tuple shape as the raw extension.
- Collecting `match_blocks` does not change which alignment is chosen: the first six elements of `align_pair_blocks_details` equal the `align_pair_details` tuple on the same input.

### Tuple Shape

- `align_pair_details` returns `(score, token_start, token_end, query_start, query_end, matches)`. Six integers. `token_start` / `token_end` are the half-open span in `seq2`; `query_start` / `query_end` are the half-open span in `seq1`.
- `align_pair_blocks_details` returns the same six integers followed by `match_blocks: list[tuple[int, int]]` — `(token_start, token_end)` runs in `seq2` for the exact matches in the selected alignment.
- `align_best_details` / each `align_topk_details` item returns `(score, index, token_start, token_end, query_start, query_end, matches)`, where `index` is the position in the input candidate list, or `None` (for `align_best_details`) for an empty candidate list.

The `Alignment` dataclass returned by `SmithWatermanAligner.align` has the same field names: `score`, `token_start`, `token_end`, `query_start`, `query_end`, `matches`, and optionally `match_blocks`. Tests unpack the Rust tuple and the Python `Alignment` and assert element-wise equality.

### Tie-Breaking Contract

When two alignments score the same, both backends must agree on the winner. The Python rule lives in `_fill_matrix_reduced_state` (default path) and `_fill_matrix` (block-collecting path) in `src/cite_right/core/aligner_py.py` — during the fill, on equal score: more matches wins, then smaller `token_start`, then smaller `query_start`, then direction priority (diagonal < up < left); at the best-endpoint selection: more matches, smaller `token_start`, larger span length, smaller `query_start`, then smaller end indices. For cross-candidate selection the test encodes the same rule as the sort key in `_python_alignment_sort_key`:

1. Higher `score` wins.
2. Higher `matches` wins.
3. Smaller `token_start` wins.
4. Larger span length (`token_end - token_start`) wins.
5. Smaller `query_start` wins.
6. Smaller original `index` wins.
7. `token_end`, then `query_end`, as final tie-breakers.

`test_rust_parity_for_equal_score_more_matches_case` (seq1 `[0, 1, 0]`, seq2 `[0, 1, 1, 1, 0]`) pins rule 2: on equal score the more-matches cell must win and the Rust traceback (including `match_blocks`) must agree with Python. `test_rust_align_best_prefers_more_matches_on_equal_scores` pins the same rule for `align_best_details` across candidates, and `test_rust_align_topk_matches_python_selection` / `test_rust_align_best_matches_topk_first_item` pin top-k ordering and best ≡ top-1.

## Skip Decorators And Fixtures

Tests skip cleanly when the Rust extension is missing or out of date. The mechanism lives in `tests/conftest.py`:

- `requires_rust` — skips if `cite_right._core` cannot be imported. Reason: "Rust extension not built".
- `requires_rust_blocks` — additionally skips if `_core` does not expose `align_pair_blocks_details`. Reason: "Rust extension missing align_pair_blocks_details".
- Fixtures `rust_core` and `rust_core_with_blocks` return the imported module, skipping the same way.

`requires_rust` tests call the raw extension entry points directly. `requires_rust_blocks` tests call `align_pair_blocks_details` and the `RustSmithWatermanAligner(return_match_blocks=True)` wrapper. The wrapper also checks for the detailed entry points at construction time and raises `RuntimeError` with a rebuild message if they are missing: with `return_match_blocks=True` it requires `align_pair_blocks_details` and `align_batch_blocks_details`; otherwise `align_pair_details` and `align_batch_details`. Citation-level tests that exercise the native builders directly (status parity, alias fixtures, tokenizer parity) are gated with `@requires_rust`, and the `backend` fixture in `tests/test_status_reasons.py` uses `pytest.importorskip("cite_right._core")` for its Rust parameter.

## Test Map

### `tests/test_alignment_rust_parity.py`

- `test_rust_parity` — six-element `align_pair_details` equals the Python `Alignment` on three cases (clean repeat, embedded sub-match, no-overlap). `requires_rust`.
- `test_rust_parity_for_equal_score_more_matches_case` — equal-score/more-matches regression with `match_blocks`. `requires_rust_blocks`.
- `test_rust_align_best_matches_python_selection` — `align_best_details` picks the same candidate as the Python `_python_alignment_sort_key` selector; expected winner `(4, 1, 0, 2, 0, 2, 2)` for claim `[1, 2]`. `requires_rust`.
- `test_rust_align_best_prefers_more_matches_on_equal_scores` — cross-candidate equal-score tie goes to more matches. `requires_rust`.
- `test_rust_align_topk_matches_python_selection` and `test_rust_align_best_matches_topk_first_item` — top-k order matches the Python sort; best ≡ top-1. `requires_rust`.
- `test_rust_align_best_empty_returns_none` — `align_best` and `align_best_details` return `None` on an empty list. `requires_rust`.
- `test_rust_wrapper_align_best_details_matches_extension` — wrapper tuple equals raw extension tuple. `requires_rust`.
- `test_rust_align_batch_extension_preserves_input_order` — `align_batch_details` matches repeated Python `align` in input order. `requires_rust`.
- `test_rust_wrapper_align_batch_matches_python_ordered_results` — wrapper `align_batch` with blocks equals Python `Alignment` list. `requires_rust_blocks`.
- `test_rust_align_pair_blocks_details_matches_python_blocks` — two-block case `[1, 2, 3, 4]` vs `[1, 2, 9, 9, 3, 4]` → blocks `[0, 2)`, `[4, 6)`. `requires_rust_blocks`.
- `test_rust_block_and_non_block_entrypoints_share_alignment` — `with_blocks[:6] == without_blocks`. `requires_rust_blocks`.

### Citation-builder parity files

- `tests/test_backend_status_parity.py` — `test_builders_agree` (status + source order + coverages across all builder/tokenizer combinations), `test_native_builders_admit_reordered_claim` (both native builders admit with `4/11` / `5/6`, call order `["prepared", "legacy"]`), `test_reversed_temporal_claim_is_partial` (all three builders), punctuation-only and Arabic-ratio-sign content rules.
- `tests/test_status_reasons.py` — exact diagnostic-field parity across backend × entry point, alias diagnostics with expected `content_coverage` and evidence-slice identity, diagnostics-off serialization preservation, hint abstention for boilerplate spans.
- `tests/test_citation_support.py` — demotion/slot-filling across Python, prepared, and legacy builders; contradicted-primary guard rail; builder-routing trackers.
- `tests/test_tokenizer_rust_parity.py` — vocab/ID prepare parity over all normalization flag combinations; quantity restatements supported, changed quantities never supported, on both backends.
- `tests/test_paraphrase_alias_fixtures.py` — fixture positives/twins/decoys with identical observed `(status, source_index, answer_coverage, content_coverage)` on all four combinations, with/without aliases and embedder; native call-count assertions.
- `tests/test_term_aliases.py` — alias normalization to full coverage on all three builders, tokenizer-vocabulary immutability, corpus-replay determinism, alias-aware negation.

## What These Tests Do Not Cover

- End-to-end public-API scenarios beyond parity (hallucination fixtures, DSPy paper scenarios, citations API behavior) live in `tests/test_citations_api.py`, `tests/test_hallucination.py`, and `tests/test_dspy_paper_scenarios.py`; they compare `SpanCitations` between `backend="python"` and `backend="rust"` but do not isolate which builder ran.
- Inverted-index parity is in `tests/test_inverted_index.py`; embedder interaction with Rust prepare is in `tests/test_rust_prepare_with_embeddings.py`; the `match_blocks` citation path is in `tests/test_citations_multi_span.py` (also `requires_rust_blocks`, since `multi_span_evidence=True` routes through the blocks entry points).

## Pointers

- `tests/test_alignment_rust_parity.py`, `tests/test_backend_status_parity.py`, `tests/test_status_reasons.py`, `tests/test_citation_support.py` — aligner and builder contract tests.
- `tests/test_tokenizer_rust_parity.py`, `tests/test_paraphrase_alias_fixtures.py`, `tests/test_term_aliases.py` — prepare, alias, and coverage parity.
- `tests/conftest.py` — `requires_rust`, `requires_rust_blocks`, `rust_core`, `rust_core_with_blocks`.
- `src/cite_right/citations.py` — `_process_answer_span` routing, `_build_python_citations`, `_classify_and_limit_citations` (demotion), `_default_aligner`.
- `src/cite_right/core/span_support.py` — `citation_status_reason` (supported gate incl. `content_coverage == 1.0` under aliases), status mapping, `possible_source` hints.
- `src/cite_right/text/content_coverage.py` — `content_token_coverage`, `query_stopword_token_ids`, separator rules.
- `src/cite_right/core/prepared_corpus.py` — Rust prepare fast path vs Python fallback; `rust_corpus is None` selects the legacy builder.
- `src/cite_right/core/aligner_py.py` — `SmithWatermanAligner`, matrix fills, tie-breaking, traceback/`match_blocks`.
- `src/cite_right/core/aligner_rust.py` — `RustSmithWatermanAligner` wrapper and construction-time entry-point checks.
- `src/cite_right/_core.pyi` — extension stub: aligner entry points, `PreparedCorpus.build_citations`, `rust_build_citations_fast`, `rust_tokenize_and_prepare`, `AliasRemap`, `PyCitationResult`.
- `rust_core/` — the Rust extension source (`Cargo.toml`, `rust_core/src/`).
