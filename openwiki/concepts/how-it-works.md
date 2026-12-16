---
type: concept
title: How It Works
description: End-to-end pipeline orientation for Cite-Right 0.5.0 — answer segmentation, source passage windowing, one-tokenizer tokenization, index-first candidate selection, Smith-Waterman localization, offset rebase, ranking, span-support classification, contradiction checks, secondary demotion, and status assignment, including term aliases, the default Rust path, the lexical fallback path, and the embedder path.
tags: [how-it-works, pipeline, segmenter, tokenizer, passage-window, inverted-index, candidate-selection, smith-waterman, alignment, content-coverage, term-aliases, structured-field, contradiction, ranking, status, span-support, diagnostics, char-offsets, rust, fallback, embedder]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-ad97420c2a0900f616ed0fef
    resource: repo://src/cite_right/contradiction.py
  - id: openwiki-source-376cf838d701ccf9f40efc03
    resource: repo://src/cite_right/core/citation_config.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-5efe25e83718d5c05dbced26
    resource: repo://src/cite_right/core/span_support.py
  - id: openwiki-source-550db9930b2cb7cc86a30bd9
    resource: repo://src/cite_right/text/content_coverage.py
  - id: openwiki-source-64eba7506278a1c3adec867d
    resource: repo://src/cite_right/text/term_aliases.py
  - id: openwiki-source-ccf29287cebbf95d80aebc2f
    resource: repo://src/cite_right/text/tokenizer.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# How It Works

Cite-Right takes a generated answer plus a set of source documents and returns per-span citations with character-accurate offsets into the source. `align_citations` in `src/cite_right/citations.py` builds a `PreparedCitationCorpus` (helpers in `src/cite_right/core/prepared_corpus.py`) and delegates per-span processing to it; ranking, contradiction classification, and status assignment live in `src/cite_right/citations.py` and `src/cite_right/core/span_support.py`. Span status is exactly one of `"supported"`, `"partial"`, or `"unsupported"` — the literal is `"partial"`, never `"partially_supported"`.

This page is the end-to-end orientation. The I/O surface (`SourceDocument`, `SourceChunk`, `SpanCitations`, `char_start` / `char_end`) is on [Citation Alignment](citation-alignment.md). The advanced knobs (multi-span evidence, embedder recall, the Rust extension) have their own pages: [Multi-Span Evidence](../advanced/multi-span-evidence.md), [Embedding Retrieval](../advanced/embedding-retrieval.md), [Rust Acceleration](../advanced/rust-acceleration.md), and [Performance Tuning](../advanced/performance-tuning.md).

## A Small Run

A minimal call exercises the whole pipeline.

```python
from cite_right import SourceDocument, align_citations

answer = "The company reported record revenue in Q4."
sources = [
    SourceDocument(
        id="earnings_call",
        text="During the earnings call, the CEO announced that the company reported record revenue in Q4 of 2024.",
    )
]

results = align_citations(answer, sources)
for result in results:
    print(result.answer_span.text, result.status)
    for citation in result.citations:
        print(citation.evidence, citation.char_start, citation.char_end)
```

`align_citations` builds a `PreparedCitationCorpus` from the sources and calls `corpus.align(...)`, which segments the answer, selects candidate windows per span, runs Smith-Waterman, ranks and classifies the survivors, and assigns a status. The offsets on each `Citation` are half-open into the source text: `source.text[citation.char_start:citation.char_end] == citation.evidence`.

## End-To-End Pipeline

```mermaid
sequenceDiagram
    participant A as Answer text
    participant AS as AnswerSegmenter
    participant PC as PreparedCitationCorpus
    participant IDX as Inverted index / Rust corpus
    participant SEL as _select_candidates
    participant SW as Smith-Waterman
    participant RANK as Rank and classify
    participant CON as iter_contradiction_checks
    participant OUT as SpanCitations

    A->>AS: segment into spans
    AS-->>PC: list[AnswerSpan]
    PC->>IDX: build passages, tokenize, IDF, index
    IDX-->>PC: candidates
    loop for each answer span
        PC->>SEL: select candidates
        SEL->>IDX: rare-token intersect (or lexical fallback)
        SEL-->>SW: candidate windows
        SW-->>RANK: localized alignments
        RANK-->>CON: primary + secondaries vs full passage
        CON-->>OUT: status from best citation
    end
```

The block-level steps below follow the same sequence. The default Rust path uses the inverted-index intersect in step 4; the fallback path replaces it with lexical selection. Either way, Smith-Waterman still localizes.

### Step 1: Answer Segmentation

`PreparedCitationCorpus.align` calls the answer segmenter to split the answer into spans. The default is `SimpleAnswerSegmenter`; the source segmenter is `SimpleSegmenter` by default and is the one used for passage creation. Segmenter choice is granularity: finer segments produce more spans, each with its own status and citations. See [Segmenters](../configuration/segmenters.md) for the alternatives (`SpacySegmenter`, `PySBDSegmenter`).

### Step 2: Source Passage Creation

Each source is windowed into overlapping passages, controlled by `CitationConfig.window_size_sentences` and `window_stride_sentences` (both default to 1). A 3-sentence window with stride 1 puts each sentence in multiple windows, which improves the chance that a good alignment exists. Windowing happens during prepare (`PreparedCitationCorpus.from_sources`): in Rust on the default path, and via `generate_passages` on the Python fallback path.

### Step 3: Tokenization With One Tokenizer

Both the answer spans and the source passages run through the same tokenizer instance (the default `SimpleTokenizer`). The tokenizer applies Unicode NFKC normalization and case-folding (plus punctuation and, when configured, number/percent/currency normalization), so superficially different tokens map to the same ID. Each token keeps its `(start_char, end_char)` in the original text, so once Smith-Waterman matches tokens, the offsets can be re-expressed as character positions.

With the default `SimpleTokenizer` and `SimpleSegmenter`, the internal Rust prepare binding handles tokenization and windowing using the Python tokenizer's normalization flags. The Python tokenizer then loads the Rust vocabulary so the answer-side tokens map to the same IDs as the source-side tokens. A custom tokenizer or segmenter takes the Python fallback path.

When `term_aliases` are configured, prepare does not mutate the shared vocabulary: each align call forks the `SimpleTokenizer` and compiles call-local alias groups against that fork and the prepared postings (Rust `get_candidate_postings`, or a Python posting map built from candidate token sets). The prepared index keeps its original vocabulary and postings, so the same corpus can be replayed under different alias configurations.

### Step 4: Index-First Candidate Selection

Candidate selection reduces the search space before alignment. On the default Rust path, an inverted index built over source passage windows maps tokens to passages, and candidate selection intersects the rare-token posting lists for each answer span (`rust_corpus.query_index`). Only those hits move on to Smith-Waterman. `max_candidates_lexical` (default 200) caps how many seeds the index can keep.

When the answer contains a term declared in `CitationConfig.term_aliases`, lexical retrieval instead combines postings for equivalent spellings before applying the candidate caps (`TermAliases.lexical_scores`). Each alignment call resolves the groups against its token IDs.

The index is a recall shortcut. Smith-Waterman still localizes every citation. The index chooses which windows get aligned; alignment is not skipped.

When the index returns no hits, the older lexical prefilter is the fallback: for each candidate passage, an IDF-weighted overlap with the answer tokens is computed and the top scoring passages move on. The lexical prefilter is also the candidate-selection path when the Rust extension is missing or when a custom tokenizer/segmenter is in use, because then `PreparedCitationCorpus.from_sources` leaves `inverted_index=None` and `rust_corpus=None`.

When an embedder is set, `_add_embedding_candidates` can add non-index windows to the candidate set before alignment. Those extras still need Smith-Waterman. Lexical scores are filled only for inverted-index seeds (or from the alias lexical scores when alias retrieval is active), so embedding-only extras keep `lexical_score == 0.0`. `retrieval_support` is the channel for passages that the index or embedder selected but Smith-Waterman could not localize; it is not a `Citation` and never flips status (see step 7 for demoted secondaries, which also land there).

```mermaid
flowchart TD
    S["Answer span tokens"] --> IDX["Inverted-index intersect"]
    IDX -->|"has hits"| SEEDS["Index seeds"]
    IDX -->|"no hits"| LEX["Lexical prefilter"]
    EMB["Embedding index top-k"] --> MERGE["Merge"]
    SEEDS --> MERGE
    LEX --> MERGE
    MERGE --> CAP["Cap to max_candidates_total"]
    CAP --> SW["Smith-Waterman on each window"]
```

### Step 5: Smith-Waterman Alignment

Each surviving candidate is aligned to the answer span by Smith-Waterman, a dynamic-programming local-alignment algorithm. The implementation in `src/cite_right/core/aligner_py.py` is the reference; the Rust equivalent is exposed by `RustSmithWatermanAligner` in `src/cite_right/core/aligner_rust.py`. The Rust backend reproduces the Python traceback exactly, including match counts and floating-point rounding, so the two backends agree on status and offsets on the same input.

On both backends, declared aliases count as equal token IDs in alignment and content coverage: answer and passage token IDs are remapped to canonical IDs (in Python, or via the native `AliasRemap` on the Rust fast paths). The original token positions still determine the evidence. See [Caller-supplied term aliases](../configuration/citation-config.md#caller-supplied-term-aliases).

The alignment returns a score plus the token range within the candidate passage. Two coverage signals are then computed on the same alignment:

- **Answer coverage**: the fraction of answer tokens that appear in the alignment. This is the primary signal.
- **Evidence coverage**: the fraction of aligned evidence tokens that match. Penalizes over-long evidence that merely contains the answer.

A citation is emitted when the alignment score clears `min_alignment_score`, the token range is non-empty, and either the sequential answer coverage or the content-word coverage on the same passage clears `min_answer_coverage`. All citation builders identify stopword IDs from the answer token text and character offsets (excluding alias groups that contain a stopword), and a candidate with no non-stopword overlap with the answer cannot produce a citation. Sequential Smith-Waterman coverage is the main path; content-word overlap is what keeps grounded how-to and news paraphrases from being tagged `"unsupported"` when the shared content words are reordered.

For structured field:value sources (Data2txt hours, amenities, business attributes), a second Smith-Waterman pass runs per uncited matching candidate with `gap_score=0` on the answer text alone, retokenizing the source with the Python tokenizer. Faithful rewrites of hours or amenities can then localize as `"supported"` or `"partial"`. Invented fields that do not match any field line stay `"unsupported"`. En/em/minus range dashes in the answer are split into spaces so "Monday–Friday" tokenizes as two day names; ASCII hyphens stay put.

### Step 6: Offset Rebase

The token range inside the candidate passage has to be turned back into a half-open character range inside the source document. Each candidate carries the absolute `doc_char_start` / `doc_char_end` of its passage plus a per-token `(start_char, end_char)` relative to that passage. A `SourceChunk` further adds a `base_doc_offset` so chunk-local offsets can be lifted to the original document. The final `char_start` / `char_end` on each `Citation` is the sum of the document offset, the passage offset, and the token-level offset inside the passage. `evidence` is the slice of source text at that exact range, and `source.text[citation.char_start:citation.char_end] == citation.evidence` holds.

When `multi_span_evidence=True`, the alignment can return disjoint `match_blocks` that are merged into a list of `EvidenceSpan` objects. The legacy `evidence` / `char_start` / `char_end` fields stay a single contiguous enclosing span for backward compatibility; precise attribution should use `evidence_spans`. See [Multi-Span Evidence](../advanced/multi-span-evidence.md).

### Step 7: Ranking, Contradiction Check, and Status

After alignment, the best-ranked citation determines the span status. The flow in `_classify_and_limit_citations` sorts first, classifies the primary citation before any limiting, and — only on a supported span — rechecks the secondaries before applying the citation limits.

**Ranking.** The sort key is built by `_citation_sort_key` in `src/cite_right/citations.py`. The primary key is `-citation.score`. Ties break on `prefer_source_order`:

- Default (`prefer_source_order=True`): earlier `source_index`, then earlier `char_start`, then longer evidence span, then `candidate_index`.
- `prefer_source_order=False`: earlier `char_start`, then longer evidence span, then `source_index`, then `candidate_index`.

After support filtering, the ranked citations are deduplicated by source and evidence-span tuple. `max_citations_per_source` caps how many citations any one source contributes, and `top_k` caps the list for the span. `retrieval_support` is ranked independently by `retrieval_score` and trimmed to `max_retrieval_support`.

**Contradiction.** `iter_contradiction_checks` in `src/cite_right/contradiction.py` checks the full candidate passage (`candidates[citation.candidate_index].passage.text`, falling back to the citation evidence). The alignment excerpt can omit tokens that reveal a mismatch, such as "BC" or "of which came in the first half". The checks fire and are reported in evaluation order:

- Negation mismatch: one side has a negation marker, the other does not.
- Number mismatch: quantities in the answer are missing from the candidate (with currency restatements allowed).
- Entity swap compares casefolded names in corresponding local roles. Declared aliases count as equivalent names. Capitalized headings and interface labels alone do not establish a name role.
- Temporal or polarity mismatch covers paired markers such as BC and ago, as well as reversed `before` and `after` between matching clauses.
- Leftover n-gram slot: a shared number attaches to different content words in each side.
- Control target mismatch compares labels in click, press, or tap steps. It uses nearby instruction wording to tell steps apart and treats declared aliases as equivalent labels.

When any of those fire against the best-ranked citation, the span status is forced to `"partial"`. The status is never forced to `"unsupported"` by contradiction: there is evidence, it just conflicts with the claim. So source "The vaccine is safe and effective." and answer "The vaccine is not safe." resolves to `"partial"` with citations, not to `"unsupported"`. Shared tokens that would otherwise bless a contradictory statement as `"supported"` are downgraded for the same reason.

**Status.** `citation_status_reason` in `src/cite_right/core/span_support.py` classifies the primary citation; `_STATUS_BY_REASON` maps the reason to the public status.

- The span is `"supported"` if the best citation's answer coverage meets `supported_answer_coverage` (default `0.6`) and no contradiction fired. With aliases enabled, the best citation must also have `content_coverage == 1.0` across its candidate passage.
- All other cited spans are `"partial"` (reason `below_coverage` or `contradiction`).
- Spans without a surviving citation are `"unsupported"` (reason `no_candidate`).

On a `"supported"` span, each secondary citation has to pass the same coverage and contradiction checks as the primary. The pipeline demotes secondaries that fail, so a lower-ranked supporting citation can fill the available slot. Each demoted entry uses the citation's weighted `score` as `retrieval_score` and competes for a slot under `max_retrieval_support`. A contradicted or below-coverage primary is never replaced this way: the secondaries stay as citations and the span stays `"partial"`.

`retrieval_support` is intentionally outside the status decision: a high embedding score that never localizes is evidence-of-interest, not a grounded citation. It is the diagnostic that a recall signal fired but Smith-Waterman could not pin a span.

With `report_possible_source=True`, the result exposes the reason for the status (`status_reason`), all contradiction checks that fired (`contradiction_checks`, empty when none), and — for a partial or unsupported span — the location of the top-ranked retrieval candidate (`possible_source`) when the score and shared content pass the eligibility checks. The hint requires at least two distinct shared content anchors, a non-boilerplate span, and either lexical score `>= min_answer_coverage` or embedding score `>= min_embedding_similarity`; it uses the existing retrieval scores and prepared tokens and does not change status or citations. See [Status diagnostics](../configuration/citation-config.md#status-diagnostics).

## Scoring Components

The final citation `score` is a weighted sum over the components in `Citation.components`, exposed in `src/cite_right/citations.py` (`_compute_final_score`):

```
score = w_alignment   * normalized_alignment
      + w_coverage_a  * answer_coverage
      + w_coverage_e  * evidence_coverage
      + w_lexical     * lexical_score
      + w_embedding   * max(0, embedding_score)
```

The default weights live on `CitationWeights` (`alignment=1.0`, `answer_coverage=1.0`, `evidence_coverage=0.0`, `lexical=0.5`, `embedding=0.5`). The Smith-Waterman score, the matched-token count, `content_coverage`, and the per-evidence-span geometry are all included as components for inspection and tuning. Applications that need high precision can raise `w_alignment` and `w_coverage_a`; applications that tolerate paraphrase can lean on `w_embedding`.

## Three Paths Through The Pipeline

The same `align_citations` call can take three routes. The route is decided by what is on the classpath and on the call.

**Default / Rust path.** `SimpleTokenizer` + `SimpleSegmenter` and `cite_right._core` present. `_from_sources_rust` builds the inverted index, IDF, and passage windows in Rust and keeps per-passage token data on the Rust `PreparedCorpus` for on-demand fetches. The Python tokenizer's vocabulary is then synchronized from Rust. The candidate selector calls `rust_corpus.query_index` for the conjunctive rare-token intersect. Smith-Waterman still localizes.

**Fallback path.** Rust extension missing, or a custom tokenizer or segmenter is supplied. `PreparedCitationCorpus.from_sources` runs the Python prepare path, leaving `inverted_index=None` and `rust_corpus=None`. `_select_candidates` falls back to lexical prefilter (and still to embedding extras when an embedder is set). Smith-Waterman still localizes on `SmithWatermanAligner`. If a Rust aligner is available for a Python-prepared corpus, the legacy JSON builder uses the same coverage admission rule as the Rust prepared-corpus and Python builders.

**Embedder path.** An `Embedder` is passed. The candidate selector queries the index first; `_add_embedding_candidates` then adds high-cosine-similarity passages that the index may have missed. Those extras still go through Smith-Waterman. The embedding index is built on the prepared candidates. Embedding-only `retrieval_support` still respects `min_embedding_similarity`. Rust prepare still runs in this case when `SimpleTokenizer` and `SimpleSegmenter` are in use; the 0.3.x skip of Rust prepare on the embedder path is gone.

## Determinism

Given the same inputs and configuration, Cite-Right produces identical outputs across runs. The pure-Python aligner is the reference; the Rust extension reproduces its behavior exactly, including tie-breaking order and floating-point rounding. Contract tests compare the two backends for status, offsets, and `evidence_spans` on a corpus of inputs. That property matters for debugging, regression tests, and any downstream system that fingerprints outputs.

## Performance Characteristics

The pipeline is shaped to avoid Smith-Waterman on the entire source corpus:

- Tokenization is linear in text length (`SimpleTokenizer` is a single pass through the input).
- Index-first retrieval makes candidate selection proportional to posting-list intersection on rare tokens, not to `answer_spans * passages`.
- Smith-Waterman remains quadratic in the length of the sequences being aligned, but it runs only on index hits (plus optional embedding extras), not on every passage.

On the 50-case pack with no embedder, 0.4.0 p50 wall time is about 12.4ms versus about 175.8ms in 0.3.1, roughly 14×. Sentence-per-passage (spp) is 81.3% versus 83.4%. RAGTruth test quality on 2,675 answers matched 0.3.1. Released wheels are abi3 (`abi3-py311`) and include linux/aarch64 plus an sdist. Install with `pip install cite-right==0.5.0`. The optional embedder adds encoding cost on top of the no-embedder numbers. See [Performance Tuning](../advanced/performance-tuning.md) and [Rust Acceleration](../advanced/rust-acceleration.md) for the knobs that move those numbers.
