---
type: concept
title: Citation Alignment
description: Inputs, outputs, and offset conventions for align_citations — SourceDocument and SourceChunk inputs, SpanCitations results, half-open char offsets, and the opt-in possible-source diagnostics.
tags: [citation-alignment, align-citations, source-document, source-chunk, span-citations, citation, char-offsets, status, retrieval-support, possible-source]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-376cf838d701ccf9f40efc03
    resource: repo://src/cite_right/core/citation_config.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-32f69dac67cf7ab0d63041c2
    resource: repo://src/cite_right/core/results.py
  - id: openwiki-source-5efe25e83718d5c05dbced26
    resource: repo://src/cite_right/core/span_support.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# Citation Alignment

Citation alignment is the operation that takes a generated answer and a set of source documents, and returns character-accurate citations showing where each span of the answer is grounded. This page covers the public I/O contract: what you hand to `align_citations`, what comes back, and how to interpret the offsets.

For the end-to-end pipeline (index-first retrieval, Smith-Waterman localization, contradiction checks, embedder path) see [How It Works](how-it-works.md). For the precise attribution view with non-contiguous evidence, see [Multi-Span Evidence](../advanced/multi-span-evidence.md).

## Quick Example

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

The entry point is `align_citations` in `src/cite_right/citations.py`. It returns a list of `SpanCitations`, one per answer segment, with localized citations and a per-span status.

## Input Types

The `sources` argument accepts three forms, reflecting different retrieval patterns: plain `str`, `SourceDocument`, or `SourceChunk`. Mixing them in one call is fine; each is normalized into the same internal candidate list.

### SourceDocument

`SourceDocument(id, text, metadata=...)` is a full document. Use it when your retrieval system returns whole documents and you want Cite-Right to handle passage creation internally.

```python
from cite_right import SourceDocument

doc = SourceDocument(
    id="annual_report_2024",
    text="The full text of the annual report...",
    metadata={"year": 2024, "type": "financial"},
)
```

The `id` becomes the `source_id` on every `Citation` and `RetrievalSupport` that resolves to that document.

### SourceChunk

`SourceChunk(source_id, text, doc_char_start, doc_char_end, ...)` is a pre-chunked excerpt. Use it when you have already chunked your documents and you want citation offsets to point at positions in the original full document, not the chunk itself.

```python
from cite_right import SourceChunk

chunk = SourceChunk(
    source_id="annual_report_2024",
    text="This is a specific passage from the document.",
    doc_char_start=1500,
    doc_char_end=1548,
)
```

`doc_char_start` and `doc_char_end` are absolute offsets into the parent document (half-open, like every other offset in the system). Internally, Cite-Right rebases chunk-local alignment offsets back onto the original document so that `source.text[citation.char_start:citation.char_end] == citation.evidence` still holds. The rebasing only needs the chunk range — you do not have to pass the full document text. If you do pass `document_text`, `SourceChunk` validates that the slice matches `text` at construction time.

### Plain Strings

A bare `str` is normalized with an auto-assigned `source_id` of `str(index)` (`"0"`, `"1"`, ...). Use it for ad hoc tests and quick experiments. Real pipelines should pass named `SourceDocument` or `SourceChunk` objects so citations carry stable `source_id` values.

## Output Structure

`align_citations` returns `list[SpanCitations]`, one entry per answer segment. The structure is defined in `src/cite_right/core/results.py`.

### SpanCitations

By default a `SpanCitations` exposes four fields. Set `report_possible_source=True` (below) to populate three additional diagnostic fields.

`answer_span` is the `AnswerSpan` this set of citations belongs to. It carries the segment text plus `char_start` / `char_end` in the full answer string, and a `kind` of `"sentence"`, `"clause"`, or `"paragraph"`.

`citations` is a list of `Citation` objects, ranked best first. Empty when no citation met the minimum thresholds. Each `Citation` is exact and localized: a `source_id`, a half-open `char_start` / `char_end` into the source, and an `evidence` string that slices cleanly from the source.

`retrieval_support` is a list of `RetrievalSupport` objects. It can include passages retrieved without an admitted citation and secondary passages demoted for failing the support checks on a `supported` span.

`status` is one of `"supported"`, `"partial"`, or `"unsupported"`. It comes from the best exact `Citation`, never from embedding similarity. A high embedding score that never localizes is a `RetrievalSupport`, not a `Citation`, and it does not flip the status. The model validator on `SpanCitations` enforces that `"unsupported"` requires an empty `citations` list, and that `"supported"` or `"partial"` requires at least one.

### Opt-In Diagnostics: `report_possible_source`

`CitationConfig(report_possible_source=True)` adds three fields to every `SpanCitations` and excludes them from serialization otherwise:

- `status_reason` — the internal reason behind `status`: `"supported"`, `"below_coverage"`, `"contradiction"`, or `"no_candidate"`. It maps to status via `"supported" → "supported"`, `"below_coverage" / "contradiction" → "partial"`, and `"no_candidate" → "unsupported"`.
- `contradiction_checks` — the names of every contradiction check that fired against the best citation's full candidate passage (e.g. `"has_negation_mismatch"`, `"has_number_mismatch"`), or `[]` when none fired. Checks run against the full passage text, not just the localized evidence slice.
- `possible_source` — a `PossibleSourceMatch` (`source_id`, `source_index`, half-open `char_start` / `char_end`, and `score`) for the top-ranked candidate passage when the span is not `supported` and that passage qualifies as a likely source. It is a hint only: a related passage can be the likely source of a claim it does not establish, so it never upgrades status. It stays `None` for `supported` spans, for boilerplate or very short spans (≤3 tokens, title-case/upper-case headings and similar non-claim spans), when fewer than two distinct content-word anchors are shared, and when the passage fails both the lexical (`>= min_answer_coverage`) and embedding (`>= min_embedding_similarity`) thresholds. Chunk offsets are rebased absolute, and a hint that would exceed the declared chunk end is dropped.

With diagnostics on, `status_reason` and `contradiction_checks` are present on every span (`contradiction_checks` is `[]` when nothing fired); `possible_source` is omitted from serialization when it is `None`. Turning diagnostics on does not change `status`, `citations`, or `retrieval_support`.

```python
from cite_right import CitationConfig, align_citations

results = align_citations(
    answer,
    sources,
    config=CitationConfig(report_possible_source=True),
)
for result in results:
    print(result.status, result.status_reason, result.contradiction_checks)
    print(result.possible_source)  # PossibleSourceMatch or None
```

### Status Rules

`"supported"` means the top-ranked citation meets `supported_answer_coverage` (default 0.6) and no contradiction check fired. When `term_aliases` is configured, its `content_coverage` (the fraction of answer content tokens matched in the full candidate passage) must also equal `1.0`, so an unmatched content word keeps the span `"partial"` even at full `answer_coverage`.

`"partial"` means a citation exists and fails one or more of the support checks — coverage below the supported threshold, contradiction fired, or (with aliases) incomplete content coverage. Contradiction downgrades to `"partial"`, not `"unsupported"`, because the evidence exists — it just conflicts with the claim. The literal is `"partial"`, never `"partially_supported"`.

`"unsupported"` means no citation survived filtering. The span may be hallucinated, or it may be content from outside the provided sources. `"unsupported"` is "no localized citation survived," not a high-precision hallucination label.

### Citation

Each `Citation` carries the matched text and where it came from.

```python
for result in results:
    for citation in result.citations:
        print(citation.source_id, citation.evidence)
        print(citation.char_start, citation.char_end)
        print(citation.score, citation.components)
```

`source_id` is the document identifier. `source_index` is the position in the input list. `char_start` and `char_end` are the half-open offsets of the legacy contiguous evidence view in the source. `evidence` is the text sliced by that range. `components` includes alignment metrics, lexical and embedding scores, and `content_coverage`, the fraction of answer content tokens matched in the full candidate passage.

When `CitationConfig(multi_span_evidence=True)`, `evidence_spans` carries the precise non-contiguous regions and `exact_evidence` joins them with `" ... "`. The legacy `char_start` / `char_end` / `evidence` stay a contiguous enclosing span in that mode. See [Multi-Span Evidence](../advanced/multi-span-evidence.md).

## Character Offset Convention

All character offsets in Cite-Right are Python half-open intervals: `char_start` is inclusive, `char_end` is exclusive, and `text[char_start:char_end]` is the slice the offset pair refers to. This holds for `AnswerSpan`, `Citation`, and `EvidenceSpan`.

The rule that ties inputs and outputs together is the evidence equality invariant: after chunk rebasing, `source.text[citation.char_start:citation.char_end] == citation.evidence`. This is what makes the offsets safe to feed directly to a Python slicer, a highlighter, or an offset map in your UI. The same applies to `EvidenceSpan` in multi-span mode. `PossibleSourceMatch` ranges follow the same half-open convention and are validated as non-negative and non-empty.

`SourceChunk` keeps the same rule. Internally, alignment runs against the chunk text; the chunk's `doc_char_start` is added to the resulting offsets before they are exposed on the `Citation`, so the public offsets are absolute in the parent document.

## What Status Comes From

Status is driven by the best exact citation's `answer_coverage` (plus `content_coverage` when `term_aliases` is configured) and the contradiction check, which inspects the citation's full candidate passage. Embedding similarity, lexical overlap, and the inverted index are used to **select** candidate passages; they are not what flips a span to `"supported"`. A passage that scores well on embedding but never localizes into a `Citation` lands in `retrieval_support` and does not change the status.

Concretely, the per-span classifier in `citation_status_reason` (`src/cite_right/core/span_support.py`, called from `_classify_and_limit_citations`) returns a `StatusReason`: `"no_candidate"` when there is no primary citation, `"contradiction"` when any check fires on the full passage, `"supported"` when `answer_coverage >= supported_answer_coverage` and (with aliases) `content_coverage == 1.0`, otherwise `"below_coverage"`. `build_span_citations` maps that reason to the public `status`. When the primary citation is `"supported"`, secondary citations that fail the same support checks are demoted to `retrieval_support` rather than kept as citations.

## How Candidates Get Chosen

`align_citations` does not run Smith-Waterman over every passage window. On the default / Rust path, `PreparedCitationCorpus.from_sources` builds the index inside the Rust corpus (`inverted_index=None` on the Python wrapper, with the index queried via `rust_corpus.query_index`) and rare-token intersect chooses the windows worth aligning. Smith-Waterman still localizes the citation; the index only chooses which windows to localize on. If the optional Rust extension is missing, or you supply a custom tokenizer or segmenter, prepare falls back to Python candidates with `inverted_index=None` and no `rust_corpus`, and `_select_candidates` falls back to lexical selection.

When an embedder is provided, `_add_embedding_candidates` can add non-index windows to the candidate set. Those extras still need Smith-Waterman to produce a `Citation`. Rust prepare still runs in that case — the embedding index is built on the prepared candidates. The full pipeline is in [How It Works](how-it-works.md). The embedder-specific behavior is in [Embedding Retrieval](../advanced/embedding-retrieval.md).

## When Citations Stay Exact

Two paraphrasing paths let spans that would otherwise overflag to `"unsupported"` still emit a `Citation`.

Content-word overlap on the candidate passage (`content_coverage` over non-stopword answer tokens, with multiplicity) can emit a citation when sequential Smith-Waterman coverage is low, as long as content coverage is positive and meets `min_answer_coverage`. Grounded how-to and news paraphrases that share content words in different order are not dropped just because the alignment score is low. Stopword-only hits do not count.

Structured field:value sources (Data2txt hours, amenities, and similar) get a second Smith-Waterman pass per matching candidate with `gap_score=0`. Faithful rewrites of known fields can land on `"supported"` or `"partial"`. Invented fields stay `"unsupported"`.

Both paths still require an exact, localized evidence slice. They do not produce embedding-only citations.

## Backend, Tokenizer, and Segmenter

`align_citations` exposes the same backend, tokenizer, and segmenter knobs as the underlying pipeline. Defaults are Rust when available (`backend="auto"`), `SimpleTokenizer`, and `SimpleAnswerSegmenter` / `SimpleSegmenter`.

```python
results = align_citations(
    answer,
    sources,
    backend="auto",            # "auto" | "python" | "rust"
    tokenizer=HuggingFaceTokenizer.from_pretrained("bert-base-uncased"),
    answer_segmenter=SpacyAnswerSegmenter(split_clauses=True),
    source_segmenter=SpacySegmenter(),
    embedder=SentenceTransformerEmbedder("all-MiniLM-L6-v2"),
)
```

A custom tokenizer or segmenter disables the Rust prepare fast path: `from_sources` builds Python candidates with `inverted_index=None` and no `rust_corpus`, and candidate selection falls back to lexical prefilter. Smith-Waterman still runs on whatever the fallback picks.

## Custom Sources

If you have a non-standard retrieval layer, you can build `SourceDocument` and `SourceChunk` directly from your own data, or use the dictionary adapter. The offsets you pass to `SourceChunk.doc_char_start` / `doc_char_end` are the contract that lets citation offsets rebase onto your full document. See [Custom Sources](../integrations/custom-sources.md).
