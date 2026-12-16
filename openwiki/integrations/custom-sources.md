---
type: integration-guide
title: Custom Sources
description: How to feed non-framework retrieval into Cite-Right — build SourceDocument and SourceChunk directly, use from_dicts for plain dictionaries, and pass the result to align_citations. Covers chunk-rebase offsets, the document_text validation, and the evidence equality invariant.
tags: [custom-sources, source-document, source-chunk, from-dicts, align-citations, char-offsets, chunk-rebase, evidence-equality, retrieval]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-32f69dac67cf7ab0d63041c2
    resource: repo://src/cite_right/core/results.py
  - id: openwiki-source-5efe25e83718d5c05dbced26
    resource: repo://src/cite_right/core/span_support.py
  - id: openwiki-source-6bdbae01887b73d94b8375db
    resource: repo://src/cite_right/integrations.py
  - id: openwiki-source-e7ea83755eccd303a72448ec
    resource: repo://tests/test_error_conditions.py
  - id: openwiki-source-fa870c43cb320c9eee84e785
    resource: repo://tests/test_integrations.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# Custom Sources

Not every retrieval layer is LangChain or LlamaIndex. If your pipeline already produces documents, chunks, or plain dictionaries, you can hand them to Cite-Right directly. The public inputs are `SourceDocument` and `SourceChunk`; the convenience adapter for dictionaries is `from_dicts`. Once you have a list of those, you call `align_citations` as usual.

This page covers the three integration shapes (whole documents, pre-chunked excerpts, raw dicts), the chunk-rebase offset contract that makes citation highlights point at the original document, and the validation that protects the offsets from drifting. The end-to-end pipeline and the offset convention are in [Citation Alignment](../concepts/citation-alignment.md). The data-model fields that come back are in [Citation Alignment](../concepts/citation-alignment.md) and the API reference.

## The Three Input Shapes

`align_citations` (in `src/cite_right/citations.py`) accepts a sequence of any of:

- `SourceDocument(id, text, metadata=...)` — a full document.
- `SourceChunk(source_id, text, doc_char_start, doc_char_end, ...)` — a pre-chunked excerpt with offsets into a parent document.
- plain `str` — auto-assigned an id of `"0"`, `"1"`, and so on, equal to its position in the sequence.

Everything is first funneled through `normalize_sources` (in `src/cite_right/core/prepared_corpus.py`, called at the top of `PreparedCitationCorpus.from_sources`), which turns each item into a `NormalizedSource` before any segmentation, indexing, or Smith-Waterman runs:

- `str` → `base_doc_offset=0`, `full_text` is the string itself, and `source_id` is the stringified position (`"0"`, `"1"`, ...). Note this is the bare index, not a `"source_N"` prefix.
- `SourceDocument` → `base_doc_offset=0`, `full_text` is the document text, `source_id` is `item.id`.
- `SourceChunk` → `base_doc_offset=item.doc_char_start`, `full_text=item.document_text` (which may be `None` if you did not supply the parent text), `source_id=item.source_id`, and `declared_doc_char_end=item.doc_char_end` is remembered for later bound checks. A `SourceChunk` may also carry an explicit `source_index`; if it is `None`, the position in the input sequence is used.

Mixing all three types in a single call is fine — normalization makes the candidates uniform, and this mixed shape is exercised directly in the test suite (`SourceDocument` + `SourceChunk` in one `align_citations` call in `tests/test_citations_api.py`).

## Building SourceDocument Directly

When you have whole documents, build `SourceDocument` and call `align_citations`. This is the simplest path and the one you use for any retrieval system that already returns complete texts (a database, a search index, an object store, an in-memory list).

```python
from cite_right import SourceDocument, align_citations

sources = [
    SourceDocument(
        id="annual_report_2024",
        text=(
            "Acme Corporation reported revenue of 5.2 billion dollars in 2024, "
            "representing a 12% increase over the previous year."
        ),
        metadata={"year": 2024, "type": "financial"},
    ),
    SourceDocument(
        id="press_release",
        text=(
            "Acme Corporation today announced fourth quarter revenue of "
            "5.2 billion dollars, a new company record."
        ),
    ),
]

answer = "Acme Corporation reported revenue of 5.2 billion dollars in 2024."
results = align_citations(answer, sources)
for result in results:
    print(result.status, result.answer_span.text)
    for citation in result.citations:
        print(citation.source_id, citation.evidence)
```

`id` is the stable identifier that will be returned on every `Citation.source_id` and `RetrievalSupport.source_id` that resolves to that document. Use IDs that are meaningful in your application — database keys, file paths, URLs, or hashes — so the citation metadata can be tied back to the source row.

`text` is the full document text. The pipeline will segment it into passage windows, build the inverted index, and run Smith-Waterman against the answer.

`metadata` is optional, defaults to `{}`, and is preserved on the `SourceDocument`. Cite-Right does not read it during alignment (the model docstrings in `src/cite_right/core/results.py` say so explicitly for both `SourceDocument` and `SourceChunk`), but your application code can read it back off the `SourceDocument` you built, or attach it to the citation through your own lookup.

### Reusing a Prepared Corpus

If you align many answers against the same sources, build a `PreparedCitationCorpus` once from your custom sources and call `.align(...)` repeatedly — normalization, passage building, tokenization, and IDF all happen once at construction:

```python
from cite_right import PreparedCitationCorpus, SourceDocument

corpus = PreparedCitationCorpus.from_sources(sources)
results = corpus.align(answer, backend="python")
```

`from_sources` accepts the same mixed `str | SourceDocument | SourceChunk` sequence (plus optional `config`, `source_segmenter`, `tokenizer`, `embedder`, `use_rust`), so custom-source inputs work unchanged with corpus reuse. See the [Quickstart](../getting-started/quickstart.md) for the reuse pattern.

## Building SourceChunk For Pre-Chunked Content

If your retrieval system already divides documents into chunks and stores each chunk's position in the parent (most vector databases do this), build `SourceChunk` instead of `SourceDocument`. The pipeline uses the offsets to rebase every resulting `Citation` back onto the original document.

```python
from cite_right import SourceChunk, align_citations

sources = [
    SourceChunk(
        source_id="report_2024",
        text="This is the text of chunk 1.",
        doc_char_start=0,
        doc_char_end=28,
    ),
    SourceChunk(
        source_id="report_2024",
        text="This is the text of chunk 2.",
        doc_char_start=29,
        doc_char_end=57,
    ),
]

results = align_citations(answer, sources)
for result in results:
    for citation in result.citations:
        # char_start and char_end are absolute in the parent document
        print(citation.source_id, citation.char_start, citation.char_end)
        print(citation.evidence)
```

`source_id` identifies the parent document. Multiple chunks that came from the same parent share a `source_id`; the citation offsets will be absolute in the same parent. Each chunk still gets its own `source_index` (its position in the input list, unless you set `source_index` explicitly — the framework chunk adapters do), which is what `Citation.source_index` reports and what ranking uses as a tie-breaker.

`doc_char_start` and `doc_char_end` are the chunk's half-open character offsets in the parent. They are added to whatever the local alignment produces so the public `Citation.char_start` / `Citation.char_end` are absolute in the parent, not in the chunk. `doc_char_start` becomes the normalized source's `base_doc_offset` (see above).

### When To Use Chunks Versus Whole Documents

Use `SourceChunk` when you already know each excerpt's position in the original — vector databases, text splitters that emit offsets, sliding-window retrievers — and you do not want to (or cannot) materialize the whole parent document just to hand it over. You send only the retrieved excerpts, and the offsets come out already aligned with the parent.

Use `SourceDocument` when you have complete texts and want each one treated as a standalone document with its own id.

One nuance: chunks are **not** exempt from passage building. `build_source_passages` runs `generate_passages` over every normalized source's `text` — chunk text included — using the configured segmenter and window size/stride, in chunk-local coordinates. A one-sentence chunk yields one passage; a long chunk is windowed just like a whole document. The only differences normalization introduces for chunks are `base_doc_offset`, `full_text`, and `declared_doc_char_end`. The Rust fast path in `PreparedCitationCorpus.from_sources` does the same per-source windowing when the default segmenter/tokenizer are in use.

## Chunk Rebase And The Evidence Equality Invariant

The central contract when feeding `SourceChunk` is the **evidence equality invariant**: after chunk rebasing,

```
parent_text[citation.char_start:citation.char_end] == citation.evidence
```

and likewise `parent_text[span.char_start:span.char_end] == span.evidence` for each `EvidenceSpan`. `citation.char_start` and `citation.char_end` are absolute in the parent, regardless of which chunk the evidence was located in.

The rebase happens in two places:

1. `normalize_sources` (above) sets `base_doc_offset = item.doc_char_start` for chunks and `full_text = item.document_text` when supplied.
2. In `src/cite_right/citations.py`, `_create_evidence_span` adds the base offset and the chunk-local passage offset to every token span before it lands on an `EvidenceSpan`:

```python
abs_start = candidate.source.base_doc_offset + candidate.passage.doc_char_start + seg_char_start
abs_end   = candidate.source.base_doc_offset + candidate.passage.doc_char_start + seg_char_end
return EvidenceSpan(
    char_start=abs_start,
    char_end=abs_end,
    evidence=_slice_source_text(candidate.source, abs_start, abs_end),
)
```

Note `passage.doc_char_start` appears in **both** lines: `seg_char_start`/`seg_char_end` come from `_token_span_to_char_span`, which returns offsets relative to the passage start, so the passage start is the correct anchor for the end too. (The enclosing `Citation.char_start`/`char_end` are the min/max over the evidence spans, and `RetrievalSupport` passage ranges use the same rebase: `base_doc_offset + passage.doc_char_start/doc_char_end`.)

Evidence text itself is re-sliced by `_slice_source_text`:

```python
def _slice_source_text(source, abs_start, abs_end):
    if source.full_text is not None:
        return source.full_text[abs_start:abs_end]
    local_start = abs_start - source.base_doc_offset
    local_end = abs_end - source.base_doc_offset
    return source.text[local_start:local_end]
```

So the invariant holds in two flavors:

- **With `document_text`:** evidence is sliced directly from the parent text at the absolute offsets — `document_text[char_start:char_end] == evidence`.
- **Without `document_text`:** evidence is sliced from the chunk text after subtracting the base offset — `chunk.text[char_start - doc_char_start : char_end - doc_char_start] == evidence`. You do not have to pass the full parent document for the rebase to work; the chunk range alone is enough. (Both flavors are covered in `tests/test_citations_multi_span.py`: `test_align_citations_multi_span_evidence_respects_sourcechunk_offsets` with `document_text`, and `test_align_citations_sourcechunk_without_document_text_slices_locally` without it.)

Two related details in multi-span mode: `Citation.evidence` is the *enclosing* span from min `char_start` to max `char_end` and may include bridge text that was not matched directly; use `citation.exact_evidence` (the evidence spans joined with `" ... "`) or `citation.evidence_spans` for precise attribution. And `declared_doc_char_end` is not decorative: when a `PossibleSourceMatch` hint is built for an unsupported span, `_source_match` in `src/cite_right/core/span_support.py` drops the hint if the rebased passage end would exceed the chunk's declared `doc_char_end`.

### Optional document_text Validation

`SourceChunk.document_text` is optional. **When you pass it**, the model validator `_validate_document_text_alignment` in `src/cite_right/core/results.py` enforces three things:

1. `doc_char_start >= 0` and `doc_char_end >= doc_char_start`.
2. `doc_char_end <= len(document_text)`.
3. `document_text[doc_char_start:doc_char_end] == text`.

(with a dedicated test, `TestSourceChunkValidation` in `tests/test_error_conditions.py`). When you do **not** pass `document_text`, the validator returns immediately — the range fields are still required constructor arguments, but a negative or inconsistent range is not checked, and a wrong `doc_char_start` will silently shift every rebased offset. If the parent text is known (you have it in memory, your retrieval API returned it, you are about to feed it back to a frontend), pass it as `document_text` to catch drift between the chunk text and the parent slice at construction.

```python
full_text = open("report_2024.txt").read()
chunk = SourceChunk(
    source_id="report_2024",
    text=full_text[1500:1548],
    doc_char_start=1500,
    doc_char_end=1548,
    document_text=full_text,  # enables the slice-equality check
)
```

The framework chunk adapters use the same field, with different opt-ins: `from_langchain_chunks` (in `src/cite_right/integrations.py`) only passes `document_text` when you explicitly give it a `full_text_key` naming the metadata key that holds the parent text — by default (`full_text_key=None`) it omits `document_text`; `from_llamaindex_chunks` never sets `document_text` (it also defaults a missing start to `0` and a missing end to `start + len(content)`, tolerating `None` metadata values).

## Using from_dicts For Plain Dictionaries

When the upstream system hands you plain dictionaries (an API response, a JSON file, a search index's wire format), `from_dicts` converts each one to a `SourceDocument`. It is exported from the top-level `cite_right` package (and is also importable from `cite_right.integrations`).

```python
from cite_right import align_citations, from_dicts

api_response = [
    {"id": "result_1", "text": "First document text.", "score": 0.95},
    {"id": "result_2", "text": "Second document text.", "score": 0.87},
]

sources = from_dicts(api_response)
results = align_citations(answer, sources)
```

`from_dicts` (in `src/cite_right/integrations.py`) takes two keyword-only knobs:

- `text_key` (default `"text"`) — the dictionary key that holds the document text. The value is read with `doc.get(text_key, "")` and coerced to `str` before being put on the `SourceDocument`. A missing key therefore yields an empty document, not a fallback to some other key.
- `id_key` (default `"id"`) — the dictionary key that holds the document ID, coerced to `str`. If the key is missing, the index (`"0"`, `"1"`, ...) is used.

Any other key in the dictionary is copied into the `SourceDocument.metadata` mapping, except for the `text_key` and `id_key` keys themselves — this is the whole round-trip mechanism (covered by `TestFromDicts` in `tests/test_integrations.py`).

```python
# Renaming fields is one explicit call
sources = from_dicts(
    api_response,
    text_key="content",
    id_key="doc_id",
)
```

`from_dicts` does not do a multi-key fallback. If your payload uses `"body"` or `"page_content"`, either rename the key in Python or pass the right `text_key`. That is the whole contract.

```python
# Standardize first, then convert
standardized = [
    {"text": d["body"], "id": d["url"]}
    for d in raw_payload
]
sources = from_dicts(standardized)
```

If you also need chunk offsets, build `SourceChunk` directly with the offsets your retrieval layer already knows. There is no `from_dicts` variant that emits `SourceChunk`s; the dict adapter is for whole documents.

## Mixing Source Types

You can mix `SourceDocument`, `SourceChunk`, and plain `str` in one call. The pipeline normalizes each, so candidates from a whole document and candidates from a pre-chunked excerpt sit in the same list and compete on equal footing.

```python
sources = [
    SourceDocument(id="full_doc", text="Complete document text..."),
    SourceChunk(
        source_id="chunked_doc",
        text="Chunk text...",
        doc_char_start=100,
        doc_char_end=200,
    ),
]

results = align_citations(answer, sources)
```

This is useful for hybrid retrieval: one set of results comes back from a vector store with offset metadata (build `SourceChunk`s), another set comes back as complete blobs from a database (build `SourceDocument`s). Pass them both in one call and the citations will carry the right `source_id` and the right absolute offsets in each parent.

## Custom Sources In A RAG Pipeline

The typical shape: retrieve a set of documents or chunks, build the right input type for each, call `align_citations` on the generated answer. Here is the pattern with a search index that returns whole documents.

```python
from cite_right import SourceDocument, align_citations


def search_and_cite(query, answer, index):
    hits = index.search(query, top_k=10)
    sources = [
        SourceDocument(
            id=hit["id"],
            text=hit["text"],
            metadata={
                "score": hit["score"],
                "title": hit.get("title"),
            },
        )
        for hit in hits
    ]
    return align_citations(answer, sources)
```

If your store already splits into chunks with offsets, swap `SourceDocument` for `SourceChunk` and add the offsets your store tracks. If your store returns JSON, `from_dicts` does the conversion in one line — `sources = from_dicts(json_response)` and the rest of the pipeline is unchanged.

## What Cite-Right Does Not Touch

`metadata` is opaque to Cite-Right. Cite-Right does not index it, does not score on it, and does not emit it on `Citation` results. It is your handle for round-tripping the original document back to the user. The same is true of any framework-specific extras (retrieval scores, file paths, page numbers) — they belong in `SourceDocument.metadata` or `SourceChunk.metadata` and you read them off after the call returns.

`from_dicts` makes the round-trip automatic: every dictionary key that is not the `text_key` or the `id_key` ends up in `metadata`. That is the only place Cite-Right looks at your data outside the text.

## Common Pitfalls

- **Do not pass plain `str` in production.** Plain strings get positional ids `"0"`, `"1"`, and so on (the bare index, with no prefix), and you will lose the ability to map citations back to your real source identifiers. Build `SourceDocument` or `SourceChunk` so the `source_id` is meaningful.
- **Do not forget the chunk range when building `SourceChunk`.** `doc_char_start` and `doc_char_end` are required fields — omitting them fails construction — but the *range* is only validated when you also pass `document_text`. Without it, a wrong `doc_char_start` silently shifts every rebased offset.
- **Do not pass `document_text` that does not actually contain the chunk text.** The slice-equality check will raise at construction, which is the point. If the parent text is not available, omit the field and the rebase still produces correct absolute offsets.
- **Do not expect `from_dicts` to fall through to `content` or `body`.** It only reads the configured `text_key` (default `"text"`). If the key is missing, the text defaults to `""` and the document is effectively empty.
- **Do not assume overlapping chunks are deduplicated.** Downstream, `_limit_ranked_citations` drops a citation only when an identical `(source_id, evidence span ranges)` key has already been emitted (subject also to `max_citations_per_source` and `top_k`). Two overlapping chunks that localize *different* spans can each produce a citation showing overlapping evidence. Deduplicate at the retrieval layer if that matters to you.

## See Also

- [Citation Alignment](../concepts/citation-alignment.md) — full I/O contract, the half-open offset convention, the evidence equality invariant, and the rules behind `status`.
- [LangChain Integration](langchain.md) — `from_langchain_documents` and `from_langchain_chunks` for LangChain retrievers.
- [LlamaIndex Integration](llamaindex.md) — `from_llamaindex_nodes` and `from_llamaindex_chunks` for LlamaIndex retrievers.
- [Quickstart](../getting-started/quickstart.md) — the basic `align_citations` call and `PreparedCitationCorpus` reuse.
