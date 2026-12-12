---
type: getting-started-guide
title: Quickstart
description: Build a complete citation pipeline in a few lines — call align_citations on a generated answer plus sources, read per-span status and evidence, handle multiple sources, and reuse a PreparedCitationCorpus for repeated queries.
tags: [quickstart, getting-started, align-citations, prepared-citation-corpus, source-document, status, supported, partial, unsupported, answer-coverage, evidence, char-offsets, retrieval-support, status-diagnostics, possible-source]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-ad97420c2a0900f616ed0fef
    resource: repo://src/cite_right/contradiction.py
  - id: openwiki-source-376cf838d701ccf9f40efc03
    resource: repo://src/cite_right/core/citation_config.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-32f69dac67cf7ab0d63041c2
    resource: repo://src/cite_right/core/results.py
  - id: openwiki-source-5efe25e83718d5c05dbced26
    resource: repo://src/cite_right/core/span_support.py
  - id: openwiki-source-6fc570bfec40572da4df203c
    resource: repo://src/cite_right/text/answer_segmenter_spacy.py
  - id: openwiki-source-dac6ef0fde0d1e9a4af0de06
    resource: repo://src/cite_right/text/answer_segmenter.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Quickstart

This page walks through the basic Cite-Right pattern, the shape of what `align_citations` returns, what the three status values mean, how to feed multiple sources, and how to reuse a prepared corpus when you have a fixed source set and many answers to score against it.

For installation and the optional extras, see [Installation](installation.md). For the I/O contract and what each field on `SpanCitations` and `Citation` means, see [Citation Alignment](../concepts/citation-alignment.md). For the end-to-end pipeline, see [How It Works](../concepts/how-it-works.md). For tuning, see [Citation Config](../configuration/citation-config.md).

## The Basic Pattern

Cite-Right takes a generated answer and a collection of source documents, and returns character-accurate citations for each span of the answer. The default tokenizer is `SimpleTokenizer`, the default answer segmenter is `SimpleAnswerSegmenter`, and the default source segmenter is `SimpleSegmenter`.

```python
from cite_right import SourceDocument, align_citations

answer = "Acme Corporation reported revenue of 5.2 billion dollars in 2024."

sources = [
    SourceDocument(
        id="annual_report",
        text=(
            "Acme Corporation reported revenue of 5.2 billion dollars in 2024, "
            "representing a 12% increase over the previous year."
        ),
    )
]

results = align_citations(answer, sources)
print(results[0].status)
print(results[0].citations[0].evidence)
```

`sources` also accepts plain `str` and `SourceChunk` objects; mixing forms in one call is fine. Plain strings are assigned `source_id` values by position — `"0"`, `"1"`, and so on. Real pipelines should pass named `SourceDocument` or `SourceChunk` so citations carry stable `source_id` values.

## Reading The Results

`align_citations` returns a `list[SpanCitations]`, one per answer segment. Each result carries the answer span, a ranked list of citations, optional `retrieval_support`, and a `status`.

```python
for result in results:
    span = result.answer_span
    print(f"Answer text: {span.text!r}")
    print(f"Position: characters {span.char_start} to {span.char_end}")
    print(f"Status: {result.status}")

    for citation in result.citations:
        print(f"  Source: {citation.source_id}")
        print(f"  Evidence: {citation.evidence!r}")
        print(f"  Score: {citation.score:.3f}")
```

`result.answer_span.char_start` and `result.answer_span.char_end` are the half-open character offsets of the segment inside the full answer string. The same half-open convention applies to `citation.char_start` and `citation.char_end` inside the source document, and the invariant `source.text[citation.char_start:citation.char_end] == citation.evidence` always holds after chunk rebasing. The same applies to `EvidenceSpan` in multi-span mode, where `citation.evidence` is the enclosing contiguous span and `citation.exact_evidence` / `citation.evidence_spans` give the precisely matched pieces.

`citation.score` is a weighted sum of components (`alignment_score`, `normalized_alignment`, `answer_coverage`, `evidence_coverage`, `lexical_score`, `embedding_score`, and others), weighted by `CitationWeights`. `citation.components["answer_coverage"]` is the fraction of answer tokens that the alignment matched, and it is the value that drives `status` (together with the contradiction and content-coverage gates described below).

## Status Values

`status` is one of three literals: `"supported"`, `"partial"`, or `"unsupported"`. The literal is exactly `"partial"`, never `"partially_supported"`. Status comes from the best exact citation's `answer_coverage` and the contradiction check, not from embedding similarity.

`"supported"` means the top-ranked citation's `answer_coverage` is at least `supported_answer_coverage` (default `0.6`), the contradiction check did not fire, and — when `term_aliases` are enabled — every content word of the answer matched (`content_coverage == 1.0`). The claim is well-grounded in sources.

`"partial"` means citations exist but coverage is below `supported_answer_coverage` (or full content coverage is missing when aliases are enabled), **or** the contradiction check fired. The literal is `"partial"`, never `"partially_supported"`. The evidence exists; the span just does not clear the supported threshold, or the claim conflicts with what the source actually says. Source `"The vaccine is safe and effective."` paired with answer `"The vaccine is not safe."` resolves to `"partial"` with citations, not to `"unsupported"`.

`"unsupported"` means no citation survived filtering. The span may be hallucinated, paraphrased beyond recognition, or simply outside the provided sources. `"unsupported"` is "no localized citation survived," not a high-precision hallucination label. On RAGTruth test (2,675 answers), unsupported precision is about 14%, so `"unsupported"` overflags relative to gold hallucination labels.

The thresholds live on `CitationConfig`. The supported threshold is `supported_answer_coverage` (default `0.6`); the lower gate that decides whether a candidate even becomes a `Citation` is `min_answer_coverage` (default `0.2`).

```python
from cite_right import CitationConfig, align_citations

results = align_citations(
    answer,
    sources,
    config=CitationConfig(supported_answer_coverage=0.6, top_k=3),
)
```

## Working With Multiple Sources

Real applications retrieve several documents. Cite-Right scores against every source and returns the best matches across the whole list.

```python
sources = [
    SourceDocument(
        id="earnings_call",
        text=(
            "During the Q4 earnings call, CEO Jane Smith noted that revenue "
            "reached 5.2 billion dollars, exceeding analyst expectations."
        ),
    ),
    SourceDocument(
        id="press_release",
        text=(
            "Acme Corporation today announced fourth quarter revenue of "
            "5.2 billion dollars, a new company record."
        ),
    ),
    SourceDocument(
        id="market_analysis",
        text=(
            "Industry analysts had predicted Acme would report between 4.8 "
            "and 5.0 billion in revenue for the quarter."
        ),
    ),
]

answer = "Revenue reached 5.2 billion dollars, exceeding expectations."
results = align_citations(answer, sources)

for result in results:
    print(f"{result.answer_span.text!r} -> {result.status}")
    for citation in result.citations:
        print(f"  From {citation.source_id}: {citation.evidence!r}")
```

By default, up to `top_k` citations are returned per answer span (default `top_k=3`). Use `max_citations_per_source` (default `2`) to cap how many citations any one source can contribute to a single span. `retrieval_support` lists selected passages that did not localize into a citation, plus passages from secondary citations demoted after failing the support checks when the top citation is supported. It is informational and does not change the span status.

## Handling Multi-Sentence Answers

Multi-sentence answers are segmented first, and each segment is processed independently. The default `SimpleAnswerSegmenter` splits on sentence boundaries within paragraphs; `SpacyAnswerSegmenter(split_clauses=True)` can split coordinated clauses further (clause splitting is opt-in — `split_clauses` defaults to `False`).

```python
answer = """Acme Corporation reported record revenue in Q4.
The company attributed growth to its new product line.
European sales exceeded expectations."""

sources = [
    SourceDocument(
        id="financial",
        text="Q4 revenue hit a record high at 5.2 billion dollars.",
    ),
    SourceDocument(
        id="products",
        text="The new product line launched in March drove significant growth.",
    ),
    SourceDocument(
        id="regional",
        text="Sales in Europe surpassed all projections by 15%.",
    ),
]

results = align_citations(answer, sources)

for result in results:
    print(f"\n{result.answer_span.text}")
    print(f"  Status: {result.status}")
    if result.citations:
        best = result.citations[0]
        print(f"  Best match from {best.source_id!r}: {best.evidence!r}")
```

Each segment carries its own `answer_span` with `char_start` and `char_end` back into the full answer, and its own status. The `kind` field on `AnswerSpan` reports whether the segmenter produced a `"sentence"`, `"clause"`, or `"paragraph"`.

## Reusing A Prepared Corpus

`align_citations` builds a fresh `PreparedCitationCorpus` from the sources on every call — passages, candidates, IDF, and (on the Rust path) the prepared corpus, plus an embedding index when an embedder is passed. When the same source set is queried many times, build a `PreparedCitationCorpus` once and call `corpus.align(answer)` against it.

```python
from cite_right import (
    CitationConfig,
    PreparedCitationCorpus,
    SourceDocument,
)

sources = [
    SourceDocument(
        id="annual_report",
        text=(
            "Acme Corporation reported revenue of 5.2 billion dollars in 2024, "
            "representing a 12% increase over the previous year."
        ),
    ),
    SourceDocument(
        id="press_release",
        text=(
            "Acme Corporation today announced fourth quarter revenue of "
            "5.2 billion dollars, a new company record."
        ),
    ),
]

corpus = PreparedCitationCorpus.from_sources(
    sources, config=CitationConfig(top_k=3)
)

answers = [
    "Acme Corporation reported revenue of 5.2 billion dollars in 2024.",
    "Revenue increased during fiscal year 2024.",
    "The press release announced record quarterly revenue.",
]

for answer in answers:
    for result in corpus.align(answer):
        print(f"{result.answer_span.text!r} -> {result.status}")
```

`PreparedCitationCorpus.from_sources` returns the same corpus type whether the optional Rust extension is present or not. On the default / Rust path (with `SimpleTokenizer` and `SimpleSegmenter`), tokenization, passages, candidates, and IDF are prepared in Rust and the index lives inside the Rust corpus object; `inverted_index` stays `None`. When the Rust extension is missing or fails, `use_rust=False`, or you supply a custom tokenizer or segmenter, the Python fallback also leaves `inverted_index=None` (and `rust_corpus=None`), and the candidate selector falls back to lexical prefilter. In both cases, `align` returns the same `SpanCitations` shape and the same status values.

If an embedder is set on `from_sources`, the corpus also builds an embedding index on top of the prepared candidates. `_add_embedding_candidates` can add non-index windows before alignment; those extras still go through Smith-Waterman, and any passage that does not localize into a `Citation` lands in `retrieval_support`. Embedding-only `retrieval_support` still respects `min_embedding_similarity`. The same prepared corpus can be reused for every answer in a session.

## What Status Comes From

Status comes from the top-ranked exact citation. Coverage at or above
`supported_answer_coverage` gives `"supported"` when the contradiction checks
are clear (and, with `term_aliases`, when `content_coverage == 1.0`). Low
coverage or a filled conflict slot gives `"partial"`: reasons
`"below_coverage"` and `"contradiction"` both map to `"partial"`, never to
`"unsupported"` — the evidence exists, it just does not fully support the
claim or conflicts with it. When no citation survives, the status is
`"unsupported"` (reason `"no_candidate"`).

The contradiction checks — negation, number, number-context (a shared number
in a different slot), entity swap, temporal/polarity markers, and
control-target substitution — run against the full candidate passage, not
just the truncated Smith-Waterman evidence, so a conflict anywhere in the
passage downgrades the span to `"partial"`.

Set `CitationConfig(report_possible_source=True)` to see each span's reason
and which contradiction checks fired. Diagnostics do not change the status,
citations, or retrieval support:

```python
results = align_citations(
    answer,
    sources,
    config=CitationConfig(report_possible_source=True),
)

span = results[0]
print(span.status_reason)         # "supported" | "below_coverage" | "contradiction" | "no_candidate"
print(span.contradiction_checks)  # e.g. ["has_negation_mismatch"], or [] when none fired
print(span.possible_source)       # PossibleSourceMatch | None
```

With diagnostics off (the default), `status_reason` and
`contradiction_checks` are `None` and all three diagnostic fields are omitted
from serialized results. Partial and unsupported spans can also return a
`possible_source` — the location and retrieval score of the top-ranked
qualifying passage — for inspection; it does not establish support. See
[Status diagnostics](../configuration/citation-config.md#status-diagnostics).

## Next Steps

[Citation Alignment](../concepts/citation-alignment.md) covers the full I/O contract: `SourceDocument` and `SourceChunk` inputs, `SpanCitations` and `Citation` outputs, and the half-open offset convention. [How It Works](../concepts/how-it-works.md) walks the pipeline end to end, including the index-first candidate selector, the Smith-Waterman localizer, and the contradiction check. [Citation Config](../configuration/citation-config.md) is the reference for every knob on `CitationConfig`, including the status thresholds, candidate caps, multi-span evidence, and the `strict`, `permissive`, `fast`, and `balanced` presets. [Embedding Retrieval](../advanced/embedding-retrieval.md) and [Rust Acceleration](../advanced/rust-acceleration.md) cover the embedder path and the Rust extension that powers the default pipeline.
