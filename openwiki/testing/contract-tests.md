---
type: testing-reference
title: Contract Tests
description: Agent-only guide to the Python/Rust parity and status-semantics contracts that keep the backends interchangeable — Smith-Waterman tuple parity, backend and status-reason parity, alias fixtures, and Rust tokenizer parity, including the status_reason mapping in span_support.py and the requires_rust skip gates.
tags: [contract-tests, rust, python, smith-waterman, parity, alignment, _core, status-reason, span-support, term-aliases, tokenizer, backend-parity, fixtures, skip]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
  - id: openwiki-source-0b1b3279f2fdef17b4081691
    resource: repo://src/cite_right/_core.pyi
  - id: openwiki-source-565dc547e636f5aa89fb94bd
    resource: repo://src/cite_right/core/aligner_py.py
  - id: openwiki-source-edff227b75f84c03f46d0ad0
    resource: repo://src/cite_right/core/aligner_rust.py
  - id: openwiki-source-32f69dac67cf7ab0d63041c2
    resource: repo://src/cite_right/core/results.py
  - id: openwiki-source-5efe25e83718d5c05dbced26
    resource: repo://src/cite_right/core/span_support.py
  - id: openwiki-source-f0a6e7dc03522b2682f88655
    resource: repo://tests/conftest.py
  - id: openwiki-source-5132caa0b08ae73d14d15e88
    resource: repo://tests/paraphrase_fixtures.py
  - id: openwiki-source-5c38628ad862405078bb776a
    resource: repo://tests/status_reason_fixtures.py
  - id: openwiki-source-811d84c9631d27a47d6421e0
    resource: repo://tests/test_alignment_rust_parity.py
  - id: openwiki-source-0b33dd5875ebfdc95765d3bf
    resource: repo://tests/test_backend_status_parity.py
  - id: openwiki-source-7f296f237e0fb19bbf8abc82
    resource: repo://tests/test_paraphrase_alias_fixtures.py
  - id: openwiki-source-504b2f2935732e841fcda112
    resource: repo://tests/test_status_reasons.py
  - id: openwiki-source-8e03e1d95e4fe48075d1f479
    resource: repo://tests/test_term_aliases.py
  - id: openwiki-source-3e26afa3cc5a306b47c12606
    resource: repo://tests/test_tokenizer_rust_parity.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Contract Tests

This page is the agent-only reference for the contracts that make the pure-Python and Rust backends interchangeable. Cite-Right ships the Rust extension `cite_right._core` as an optional acceleration of the same pipeline; the contract is that `backend="python"`, `backend="rust"`, a Python-prepared corpus, and a Rust-prepared corpus return the same status, offsets, scores, and diagnostics for the same input, so `align_citations(answer, sources, backend="auto")` can substitute one path for another without behavior change. See [Rust Acceleration](../advanced/rust-acceleration.md) for how the extension is selected and [How It Works](../concepts/how-it-works.md) for where Smith-Waterman and status assignment sit in the pipeline.

If a test on this page fails after a change to either backend, the contract has regressed. Fix the change so the Python and Rust outputs match — do not weaken the test, relax its threshold, or delete the case without replacing it with an equivalent guard. The one deliberate exception is the strict-xfail wrong-source ranking case documented below, which pins a known ranking defect rather than a parity divergence.

The contract now has four layers, from the lowest-level tuple up to user-visible diagnostics:

1. **Alignment tuples** — `tests/test_alignment_rust_parity.py` compares raw `cite_right._core` entry points against `SmithWatermanAligner` element-for-element.
2. **Backend status and coverage** — `tests/test_backend_status_parity.py` compares whole `SpanCitations` results across Python/Rust aligners, Python/Rust prepare, and a custom-tokenizer corpus, including the two native citation builders.
3. **Status semantics and diagnostics** — `tests/test_status_reasons.py` with `tests/status_reason_fixtures.py` pins `status`, `status_reason`, `contradiction_checks`, and `possible_source` across backends and across the one-shot and prepared entry points, on and off.
4. **Tokenizer and alias semantics** — `tests/test_tokenizer_rust_parity.py` pins Rust prepare against the Python tokenizer across normalization flags and changed-quantity controls, while `tests/test_paraphrase_alias_fixtures.py` with `tests/paraphrase_fixtures.py` and `tests/test_term_aliases.py` pin caller-declared term aliases across all four backend/prepare combinations.

```mermaid
flowchart TD
  A["Same answer, sources, and config"] --> B["Python aligner on Python corpus"]
  A --> C["Rust aligner and builders on Python or Rust corpus"]
  B --> D{"Status, offsets, coverages, and diagnostics equal?"}
  C --> D
  D -->|"yes"| E["Backends interchangeable"]
  D -->|"no"| F["Contract regression — fix the change, do not weaken the test"]
```

The diagram shows the four-layer comparison: lower layers pin tuples and token IDs, upper layers pin the status and diagnostics users observe.

## Alignment Tuple Parity

The tests assert that for the same query sequence, candidate sequence, and scoring parameters, the Rust entry point returns exactly the same tuple the Python aligner returns. Every parity test uses `match_score=2`, `mismatch_score=-1`, `gap_score=-1` — the defaults of both `SmithWatermanAligner` and `RustSmithWatermanAligner`. The `match_blocks` tests additionally construct both aligners with `return_match_blocks=True`.

The contract is enforced on the full `*_details` surface declared in `src/cite_right/_core.pyi`, not only on the three headline entry points:

- `align_pair_details` — pair alignment, six integers plus a match count.
- `align_pair_blocks_details` — the same six integers plus `match_blocks`, the tuple expected by `CitationConfig(multi_span_evidence=True)`.
- `align_batch_details` and `align_batch_blocks_details` — one query against a candidate list, results in input order, with and without `match_blocks`.
- `align_best_details` — best-candidate selection across a list, as a seven-element tuple with deterministic tie-breaking.
- `align_topk_details` — the top-k slice of the same selection ordering; `align_best_details` must equal its first element.

The contract also requires:

- Empty candidate lists return `None` from `align_best` and `align_best_details`.
- The `RustSmithWatermanAligner` wrapper exposes the same `align_best_details` tuple shape as the raw extension.
- The `RustSmithWatermanAligner` `align_batch` returns alignments in input order.
- Collecting `match_blocks` does not change which alignment is chosen; the first six tuple elements of `align_pair_blocks_details` must equal the `align_pair_details` tuple on the same input.

### Tuple Shape

The tuple shape is the same on both backends and is what the tests compare element-for-element.

- `align_pair_details` returns `(score, token_start, token_end, query_start, query_end, matches)`. Six integers. `token_start` / `token_end` are the half-open span in `seq2`; `query_start` / `query_end` are the half-open span in `seq1`.
- `align_pair_blocks_details` returns the same six integers followed by `match_blocks: list[tuple[int, int]]` — a list of `(token_start, token_end)` runs in `seq2` for the exact matches that participated in the selected alignment.
- `align_batch_details` returns a list of the six-integer pair tuples in input order; `align_batch_blocks_details` returns the blocks form of each.
- `align_best_details` returns `(score, index, token_start, token_end, query_start, query_end, matches)`, where `index` is the position in the input candidate list, or `None` for an empty candidate list.
- `align_topk_details` returns a list of those seven-element tuples, best first, truncated to `top_k`.

The `Alignment` dataclass returned by the Python `SmithWatermanAligner.align` has the same field names: `score`, `token_start`, `token_end`, `query_start`, `query_end`, `matches`, and optionally `match_blocks`. Tests unpack the Rust tuple and the Python `Alignment` and assert element-wise equality.

### Tie-Breaking Contract

When two alignments score the same number of points, the Python and Rust backends must agree on which one is best. The Python tie-breaker is implemented in `_fill_matrix_reduced_state` (and the block-collecting `_fill_matrix`) in `src/cite_right/core/aligner_py.py` and is encoded into a key in `tests/test_alignment_rust_parity.py` for the `align_best_details` and `align_topk_details` parity tests.

The key, in priority order, is:

1. Higher `score` wins.
2. Higher `matches` wins.
3. Smaller `token_start` wins (earlier start in `seq2`).
4. Larger span length (`token_end - token_start`) wins — longer coverage first.
5. Smaller `query_start` wins.
6. Original `index` in the candidate list wins.
7. `token_end` and `query_end` are the final tie-breakers for the single-pair case.

The equal-score coverage regression test (`test_rust_parity_for_equal_score_more_matches_case`) targets rule 2 in particular: when two cells have the same score, the one with more matches must win, and the Rust traceback must agree. The sequences `[0, 1, 0]` against `[0, 1, 1, 1, 0]` is the canonical regression case for that rule. A second test, `test_rust_align_best_prefers_more_matches_on_equal_scores`, pins the same rule at the best-candidate level rather than inside one pair.

### Alignment Test Map

Each test below lives in `tests/test_alignment_rust_parity.py`.

#### `test_rust_parity`

Verifies that the six-element `align_pair_details` tuple from Rust equals the Python `Alignment` tuple element-for-element on a small set of representative cases. Skips via `requires_rust`. The three cases cover a clean repeat, a match embedded in a longer candidate, and a no-overlap case:

- `([1, 2], [1, 2, 1, 2])` — both tokens of `seq1` appear twice in `seq2`. The best alignment covers all of `seq1` and the first two tokens of `seq2`.
- `([1, 2, 3], [0, 1, 2, 3, 4])` — a contiguous sub-match at positions 1..4 in `seq2`.
- `([1, 2], [3, 4])` — no match, score is 0 and the aligner returns the empty alignment.

#### `test_rust_parity_for_equal_score_more_matches_case`

Verifies the equal-score coverage regression. Skips via `requires_rust_blocks`. The Python aligner is constructed with `return_match_blocks=True` so its `Alignment` includes `match_blocks`; the Rust call uses `align_pair_blocks_details`. Both must return the same seven-tuple plus the same `match_blocks` list. The sequences are `seq1 = [0, 1, 0]` and `seq2 = [0, 1, 1, 1, 0]`. A previous Rust version picked the lower-coverage endpoint on equal-score cells, producing a different `token_start` / `token_end` / `match_blocks` from the Python side; the test fails the build if that regression returns.

#### `test_rust_align_best_matches_python_selection`

Verifies that `align_best_details` on the Rust side picks the same candidate the Python selector would pick, applying the eight-element sort key from `_python_alignment_sort_key`. Skips via `requires_rust`. The Python side iterates every candidate, calls `SmithWatermanAligner().align`, builds the key, and keeps the minimum key. The candidate set is `[[3, 4], [1, 2, 1, 2], [1, 2], [0, 1, 2, 3]]` and the claim is `[1, 2]`; the expected winner is index 1 with score 4, span `[0, 2)` in `seq2`, span `[0, 2)` in `seq1`, and 2 matches.

#### `test_rust_align_best_empty_returns_none`

Verifies that the Rust entry points return `None` (not an empty tuple, not a crash) when the candidate list is empty. Skips via `requires_rust`. Both `align_best` and `align_best_details` are checked.

#### `test_rust_wrapper_align_best_details_matches_extension`

Verifies the `RustSmithWatermanAligner.align_best_details` wrapper exposes the same tuple shape and the same selection as the raw `cite_right._core.align_best_details`. Skips via `requires_rust`. The expected value is `(4, 1, 0, 2, 0, 2, 2)` for the same `claim = [1, 2]` and candidate list used in the raw-extension test.

#### `test_rust_wrapper_align_batch_matches_python_ordered_results`

Verifies the `RustSmithWatermanAligner.align_batch` wrapper preserves input order. Skips via `requires_rust_blocks`. Both aligners use `return_match_blocks=True`; the Rust side calls `align_batch_blocks_details` under the wrapper and the test asserts the rebuilt `Alignment` list equals the Python list element-for-element. The candidate set is `[[0, 1, 2, 3, 4], [1, 2, 9, 3], [8, 9, 10]]` against the claim `[1, 2, 3]`.

#### `test_rust_align_batch_extension_preserves_input_order`

The raw-extension counterpart: `align_batch_details` must equal repeated Python `align` calls in candidate order, without the wrapper. Skips via `requires_rust`.

#### `test_rust_align_pair_blocks_details_matches_python_blocks`

Verifies that `align_pair_blocks_details` matches the Python blocks output on a clean two-block case. Skips via `requires_rust_blocks`. Sequences are `seq1 = [1, 2, 3, 4]` and `seq2 = [1, 2, 9, 9, 3, 4]`; the expected `match_blocks` are two runs: `[0, 2)` and `[4, 6)` in `seq2`. Any divergence on `match_blocks` is a contract failure even when the six-tuple matches.

#### `test_rust_block_and_non_block_entrypoints_share_alignment`

Verifies that the choice of alignment does not depend on whether `match_blocks` are being collected. Skips via `requires_rust_blocks`. The test asserts `with_blocks[:6] == without_blocks` on the same input; only the `match_blocks` element is allowed to differ. A regression here would silently change citation offsets when `multi_span_evidence` is enabled.

#### `test_rust_align_topk_matches_python_selection` and `test_rust_align_best_matches_topk_first_item`

`align_topk_details` must return the Python-sorted candidate list truncated to `top_k`, and `align_best_details` must equal the first element of `align_topk_details(..., 1, ...)`. Together they pin that best-selection and top-k selection are one ordering, not two implementations that can drift apart.

## Backend Status And Coverage Parity

`tests/test_backend_status_parity.py` lifts the contract from tuples to whole spans. Its `test_builders_agree` is parametrized over reordered paraphrases, stopword-only answers, the full manual-replay fixture set from `tests/paraphrase_fixtures.py`, and two regression answers, and compares five executions against the Python reference (`python` backend on a Python corpus): the Rust backend on the same Python corpus, the Python backend on a Rust-prepared corpus, Rust on Rust, and both backends on a corpus built with a custom `ProtocolTokenizer`. The test asserts the prepared corpus really is Rust-backed exactly when `use_rust=True`, that a custom tokenizer forces the Python prepare path (`rust_corpus is None`), that every span's `status` matches, and that each citation's `source_id`, `answer_coverage`, and `content_coverage` match to `1e-9`.

Two companion tests pin the admission rule that the native builders must mirror:

- `test_native_builders_admit_reordered_claim` monkeypatches both native entry points to prove which builder ran. A Rust-prepared corpus must dispatch to `PreparedCorpus.build_citations` and a custom-tokenizer corpus to the legacy `rust_build_citations_fast`, in that order — asserting `calls == ["prepared", "legacy"]`. Both must admit the reordered claim as `partial` with `answer_coverage == 4/11` and `content_coverage == 5/6`, so a reordered paraphrase is demoted rather than dropped as unsupported.
- `test_punctuation_only_overlap_does_not_admit_citation` appends trailing symbols (`.`, `⁉️`, `、︀`, `❓`, `❗`) through a custom tokenizer on both backends and requires `unsupported` with no citations: punctuation overlap alone never admits. Its sibling `test_arabic_ratio_sign_counts_as_content` pins the converse — Arabic-Indic ratio signs `٪`, `؉`, `؊` count as content tokens and produce a citation with `content_coverage == 2/3`.

`test_reversed_temporal_claim_is_partial` ties this layer to status semantics: on Python, legacy-native, and prepared-native paths, a `before`/`after` reversal is `partial` with reason `contradiction` and check `has_temporal_polarity_mismatch`, while the equivalent reordering stays supported with no checks. It also pins that the stricter native `min_answer_coverage` still suppresses the possible-source hint (see below).

## Status Semantics And Diagnostics

`tests/test_status_reasons.py`, driven by `tests/status_reason_fixtures.py`, is the contract for what a status *means* on every path. The fixtures declare eight source passages, eight restatements each paired with its expected source and reason (`supported`, `below_coverage`, or `no_candidate`), generic spans that must never receive a hint, and quantity twins that differ only in a changed or negated number.

### The status mapping

Status is derived in two steps in `src/cite_right/core/span_support.py`. `citation_status_reason` classifies the best citation, and `build_span_citations` maps the reason to the public `SpanStatus` through `_STATUS_BY_REASON`:

```mermaid
flowchart TD
  A["No citation"] --> R1["no_candidate"] --> S1["unsupported"]
  B["Contradiction check fires on full passage"] --> R2["contradiction"] --> S2["partial"]
  C["Coverage gate passes and no contradiction"] --> R3["supported"] --> S3["supported"]
  D["Citation exists but gate fails"] --> R4["below_coverage"] --> S2
```

The diagram shows the four `StatusReason` values and how each maps onto the three public statuses. The precedence is the contract: no citation is `no_candidate`; any fired contradiction check on the full candidate passage is `contradiction` before coverage is even considered; otherwise `supported` requires `answer_coverage` at or above `supported_answer_coverage` and, when term aliases are enabled, `content_coverage == 1.0`; everything else with a citation is `below_coverage`.

`report_possible_source` does not change classification. `build_span_citations` stores `status_reason` only when the flag is on; `SpanCitations` serialization drops the three diagnostic fields (`status_reason`, `contradiction_checks`, `possible_source`) entirely when they are `None`, so the off-serialization is byte-identical to a result built without diagnostics. The possible-source hint itself is only computed for non-supported spans with a non-empty candidate ranking, and only when the span is not short-or-boilerplate, at least two non-stopword content tokens anchor to the top passage, and lexical or embedding score clears its threshold.

### What the tests pin

- **Restatement sources and reasons** (`test_restatement_source`): every fixture answer lands on its declared source with its declared reason, on both backends and both entry points (one-shot `align_citations` and `PreparedCitationCorpus.align`). A supported span has `possible_source is None`; a below-coverage or no-candidate span carries a hint naming the declared source over its full character range. Turning diagnostics on must not change the base result: `model_dump(exclude=_DIAGNOSTIC_FIELDS)` is identical on and off.
- **Exact diagnostic parity** (`test_diagnostics_have_exact_backend_and_entry_point_parity`): for every restatement and generic span, the three diagnostic fields from a Rust-prepared corpus on the Python backend must equal, field for field, those from the other four combinations — Python corpus/Python, Python corpus/Rust, Rust corpus/Rust, and one-shot Python and Rust.
- **Alias-aware diagnostics** (`test_alias_diagnostics_have_backend_and_entry_point_parity`): with `polish`/`buff` and `ceramic`/`porcelain` declared, an unmatched alias word stays `below_coverage` at `content_coverage == 0.75`, negation and reversed timing become `contradiction` with their specific check names, and equivalent-entity or equivalent-timing rewrites reach `supported` at full content coverage. Evidence must remain the exact source slice.
- **Generic spans abstain** (`test_generic_spans_have_no_hint`, `test_generic_spans_abstain_even_with_multiple_shared_words`, `test_hint_distinguishes_boilerplate_from_a_specific_claim`): overviews, titles, revision metadata, and safety-instruction boilerplate never receive a hint — including short, title-case, all-caps, markdown-decorated, and setext-heading forms — while specific claims that merely begin with similar words (`Here is the overview panel selected by default.`) still do. The hint scorer's tokenization must also skip tokenizer whitespace offsets (`test_function_word_anchors_skip_tokenizer_whitespace`).
- **Quantity and polarity twins** (`test_quantity_and_polarity_twins`, `test_multiple_contradiction_checks_use_the_full_passage`): a changed number is `contradiction` with `has_number_mismatch`; a negated number collects both `has_negation_mismatch` and `has_number_context_mismatch`; multiple checks accumulate in order against the full passage, not the aligned excerpt.
- **Off means off** (`test_off_preserves_result_and_config_serialization`, `test_supported_and_no_sources_have_reasons_but_no_hint`): with diagnostics off, all three fields are `None` and absent from both `model_dump()` and `model_dump_json()`; the config field itself is omitted from the off payload, validated when given a non-boolean, and round-trips through JSON when on. Supported spans and empty-source unsupported spans carry a reason but never a hint.
- **Hint geometry and ordering independence** (`test_hint_uses_existing_cosine_and_absolute_chunk_offsets`, `test_hint_score_is_independent_of_retrieval_sum_order`, `test_hint_respects_declared_chunk_bounds`): the hint score is the existing embedding cosine (or max of lexical/embedding), offsets are absolute document offsets honoring `SourceChunk` bases, out-of-bounds chunks yield `no_candidate` with no hint, and the lexical hint score is identical whether tokens are summed left-to-right or with compensated summation — float summation order must not leak into the hint.

## Term Aliases And Paraphrase Fixtures

`tests/paraphrase_fixtures.py` defines the corpus for this layer: passages, restated answers, changed-detail twins, candidate alias pairs, realistic full-sentence restatements with their own alias tuples, and closed deployment guards adapted from PR #88. `BASE_POSITIVE_STATUSES` snapshots what each positive restatement scores *without* aliases, so adding aliases is a deliberate, reviewable change to that table rather than silent drift.

`tests/test_paraphrase_alias_fixtures.py` runs every fixture through all four combinations of `use_rust` (prepare) and `backend`, with and without a fixture embedder, skipping via `requires_rust`. The contract it pins:

- With aliases declared, the positive restatement is `supported` on all four paths; without aliases it reproduces `BASE_POSITIVE_STATUSES` exactly. Every changed-detail twin stays not-supported on every path — aliases must never bless a changed quantity, polarity, actor, or label.
- All four paths produce identical `(status, source_index, answer_coverage, content_coverage)` observations, citations always point at the fixture source, and `evidence` is always the exact slice `passage[char_start:char_end]`.
- Dispatch is proven, not assumed: monkeypatching records `legacy` calls for the Python-prepared corpus and `prepared` calls for the Rust-prepared corpus, `(1 + len(twins))` of each, so the four-way equality cannot pass by silently routing everything through one builder.
- With the deployment config and all alias pairs, every closed guard in `DEPLOYMENT_GUARDS` (quantity, polarity, role, object, action, wrong-source, partial-claim, generic-advice) is `partial` on all four paths, and the long polishing claim with an added `soft` modifier is never `supported` even on the Python path.
- `test_wrong_source_ranks_agreeing_passage_first` is a strict xfail: the contradictory `before` passage currently outranks the agreeing one. It documents a known ranking defect; when the ranking is fixed the strict xfail fails and the marker must be removed rather than the assertion weakened.

`tests/test_term_aliases.py` pins the alias *mechanism* itself. Invalid groups raise `ValueError` naming the offending term: empty or multi-word terms, terms that are not already normalized (uppercase, fullwidth, numeric, Roman-numeral forms), function words (`never`, `supports`, `DON'T`), and `before`/`after` pairs that would equate opposite timing markers. Valid aliases must normalize coverage identically on Python, legacy-native, and prepared-native paths (`ß`/`storehouse`, apostrophe entities, trailing-dash tokens, stopword pairs in both directions), must leave the tokenizer vocabulary unchanged, and must serialize canonically — reordering groups or reversing a pair yields byte-identical config JSON and replayed results. An unused alias must not displace a literal candidate, and alias resolution must preserve curly-apostrophe negation (`don’t buff …` stays `partial` with the real negation check firing) without inventing negation from non-negating compatibility glyphs such as `nº`. Empty aliases are omitted from the JSON payload entirely.

## Tokenizer Prepare Parity

`tests/test_tokenizer_rust_parity.py` is the contract that Rust prepare tokenizes exactly like the Python `SimpleTokenizer`. It parametrizes all eight combinations of `normalize_numbers`, `normalize_percent`, and `normalize_currency` over a corpus of grouped numbers, percent signs, currency symbols, and compatibility forms (fullwidth digits and symbols, Arabic-Indic digits, `﹩`, `﹪`, `￡`):

- `test_rust_vocab_matches_python_tokenizer_vocab`: the Rust vocabulary from `rust_tokenize_and_prepare` equals the Python tokenizer's vocabulary set per flag combination.
- `test_rust_prepared_source_ids_match_answer_tokenizer_ids`: candidate token IDs fetched from the Rust corpus equal the IDs the Python tokenizer assigns the same text, so answer-side and source-side IDs are interchangeable.
- `test_default_rust_prepare_matches_python_prepare` and `test_fee_restatement_matches_on_both_prepare_paths`: with default flags, status, `matches`, and evidence agree between the Rust prepare path and a non-`SimpleTokenizer` wrapper that forces Python prepare.

Above the token level, the same file pins quantity semantics end-to-end on both prepare paths: grouped-number, percent, and currency restatements (`2,410.12`/`2410.12`, `25﹪`/`25 percent`, `$10`/`10 EUR`-style equivalences, en-dash ranges) stay `supported`, while every changed-quantity control — different amount, flipped sign, spaced negative, decimal comma, percent dropped or relabeled as percentage points, second amount changed, direction or label swapped — is `partial`, never `supported`, on both backends. A tokenizer change that normalizes too much therefore fails here just as surely as one that normalizes too little.

## Skip Decorators And Fixtures

Tests skip cleanly when the Rust extension is missing or out of date. The skip mechanism lives in `tests/conftest.py`; see [Pytest Markers](pytest-markers.md) for the full marker reference.

- `requires_rust` — skips the test if `cite_right._core` cannot be imported. Reason: "Rust extension not built".
- `requires_rust_blocks` — additionally skips if `cite_right._core` does not expose `align_pair_blocks_details`. Reason: "Rust extension missing align_pair_blocks_details".

Two fixtures return the imported module, skipping the same way:

- `rust_core` — returns the `cite_right._core` module, skips on `ImportError`.
- `rust_core_with_blocks` — returns the same module, additionally skips if `hasattr(_core, "align_pair_blocks_details")` is false, with reason "Rust extension is missing align_pair_blocks_details (rebuild required)".

`requires_rust` tests call the raw extension entry points directly. `requires_rust_blocks` tests call `align_pair_blocks_details` and the `RustSmithWatermanAligner(return_match_blocks=True)` wrapper. The wrapper also checks for `align_pair_blocks_details` and `align_batch_blocks_details` at construction time and raises `RuntimeError` with a rebuild message if either is missing. The status, alias, and tokenizer suites gate differently but to the same effect: a `backend` fixture that `importorskip`s `cite_right._core` for the Rust parameter, `pytest.param(..., marks=requires_rust)` on Rust-only cases, and corpus assertions (`rust_corpus is not None`) that prove the intended prepare path actually ran instead of silently falling back.

## Pointers

- `tests/test_alignment_rust_parity.py` — tuple, batch, best, and top-k parity against the Python aligner, including the equal-score tie-breaks.
- `tests/test_backend_status_parity.py` — whole-span status and coverage parity across aligner, prepare, custom tokenizers, and both native builders.
- `tests/test_status_reasons.py` and `tests/status_reason_fixtures.py` — status, reason, contradiction-check, and possible-source semantics on and off, across backends and entry points.
- `tests/test_paraphrase_alias_fixtures.py` and `tests/paraphrase_fixtures.py` — alias precision/recall controls, deployment guards, and the known wrong-source ranking xfail.
- `tests/test_term_aliases.py` — alias validation, normalization, corpus reuse, and serialization rules.
- `tests/test_tokenizer_rust_parity.py` — Rust-vs-Python tokenization across all normalization flag combinations, plus quantity restatement controls.
- `tests/conftest.py` — `requires_rust`, `requires_rust_blocks`, `rust_core`, `rust_core_with_blocks`.
- `src/cite_right/core/span_support.py` — `citation_status_reason`, the `_STATUS_BY_REASON` mapping, and the possible-source hint eligibility rules.
- `src/cite_right/core/aligner_py.py` — `SmithWatermanAligner`, the matrix fill, the tie-breaker, the traceback that produces `match_blocks`.
- `src/cite_right/core/aligner_rust.py` — `RustSmithWatermanAligner`, the wrapper that picks the right `_core` entry point based on `return_match_blocks` and the construction-time check that the `*_details` entry points exist.
- `src/cite_right/_core.pyi` — the type stub for the `cite_right._core` extension: `align_pair`, `align_pair_details`, `align_pair_blocks_details`, `align_best`, `align_best_details`, `align_topk_details`, `align_batch_details`, `align_batch_blocks_details`, the native citation builders, `AliasRemap`, and `PreparedCorpus`.
- `rust_core/` — the Rust extension source. `Cargo.toml` and `rust_core/src/`.
- [Rust Acceleration](../advanced/rust-acceleration.md) — the public-facing Rust extension guide, including the `backend="auto" | "python" | "rust"` switch and the fallback when `_core` is missing.
- [How It Works](../concepts/how-it-works.md) — where Smith-Waterman and status assignment sit in the pipeline.
- [Pytest Markers](pytest-markers.md) — the other testing reference page, covering the optional-dependency markers (`rust`, `spacy`, `embeddings`, `tiktoken`, `huggingface`, `pysbd`, `slow`).
