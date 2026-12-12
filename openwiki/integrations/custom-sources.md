---
type: integration-guide
title: Custom Sources
description: How to feed non-framework retrieval into Cite-Right — build SourceDocument and SourceChunk directly, use from_dicts for plain dictionaries, and pass the result to align_citations. Covers chunk-rebase offsets, the document_text validation, and the evidence equality invariant.
tags: [custom-sources, source-document, source-chunk, from-dicts, align-citations, char-offsets, chunk-rebase, evidence-equality, retrieval]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-32f69dac67cf7ab0d63041c2
    resource: repo://src/cite_right/core/results.py
  - id: openwiki-source-6bdbae01887b73d94b8375db
    resource: repo://src/cite_right/integrations.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Custom Sources

Not every retrieval layer is LangChain or LlamaIndex. If your pipeline already produces documents, chunks, or plain dictionaries, you can hand them to Cite-Right directly. The public inputs are `SourceDocument` and `SourceChunk`; the convenience adapter for dictionaries is `from_dicts`. Once you have a list of those, you call `align_citations` as usual.

This page covers the three integration shapes (whole documents, pre-chunked excerpts, raw dicts), the chunk-rebase offset contract that makes citation highlights point at the original document, and the validation that protects the offsets from drifting. The end-to-end pipeline and the offset convention are in [Citation Alignment](../concepts/citation-alignment.md).

## The Three Input Shapes

`align_citations` accepts a `Sequence[str | SourceDocument | SourceChunk]` and mixes all three in a single call. Before any segmentation or indexing, `PreparedCitationCorpus.from_sources` calls `normalize_sources`, which maps each item to a `NormalizedSource`:

| Input | `source_id` | `base_doc_offset` | `full_text` |
|---|---|---|---|
| `str` | `str(index)` (`"0"`, `"1"`, …) | `0` | the string itself |
| `SourceDocument` | `item.id` | `0` | `item.text` |
| `SourceChunk` | `item.source_id` | `item.doc_char_start` | `item.document_text` (`None` when omitted) |

A chunk also carries `declared_doc_char_end=item.doc_char_end` (used only for the `possible_source` diagnostics bound) and `source_index` from `item.source_index` when set, otherwise its list position. Whole documents and plain strings use their list position as `source_index`.

```mermaid
flowchart TD
    A["align_citations or PreparedCitationCorpus.from_sources"] --> B["normalize_sources"]
    B --> C["build_source_passages over source.text"]
    C --> D["build_candidates and index"]
    D --> E["Smith-Waterman alignment"]
    E --> F["Rebase by base_doc_offset plus passage offset"]
    F --> G["Citation and EvidenceSpan in parent coordinates"]
```

Normalization, internal windowing, and chunk rebasing from custom sources to parent-document citations.

Mixing shapes is fine: candidates from whole documents and from pre-chunked excerpts sit in the same list and compete on equal footing, distinguished only by `source_id`, `source_index`, and the rebased offsets.

## Building SourceDocument Directly

When you have whole documents, build `SourceDocument` and call `align_citations`. This is the simplest path for any retrieval system that already returns complete texts (a database, a search index, an object store, an in-memory list).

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

`id` is the stable identifier returned on every `Citation.source_id`, `RetrievalSupport.source_id`, and `PossibleSourceMatch.source_id` for that document. Use IDs that are meaningful in your application — database keys, file paths, URLs, or hashes — so citation metadata can be tied back to the source row.

`text` is the full document text. The pipeline segments it into passage windows (sentence windows by default, configured via `window_size_sentences` / `window_stride_sentences`), builds the inverted index, and runs Smith-Waterman against the answer.

`metadata` is optional, defaults to `{}`, and stays on the `SourceDocument` you built. It is not copied into `NormalizedSource`, is not read during alignment, and is not emitted on `Citation` results — keep your own reference to the source objects (or a lookup by `id`) if you need the metadata back after the call.

## Building SourceChunk For Pre-Chunked Content

If your retrieval system already divides documents into chunks and stores each chunk's position in the parent (most vector databases do this), build `SourceChunk` instead of `SourceDocument`. The pipeline uses the offsets to rebase every resulting `Citation` and `EvidenceSpan` back onto the original document.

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

`source_id` identifies the parent document. Multiple chunks from the same parent share a `source_id`; citation offsets are absolute in that same parent.

`doc_char_start` and `doc_char_end` are the chunk's half-open character offsets in the parent. `doc_char_start` becomes the `base_doc_offset` added to every local offset; `doc_char_end` is retained as `declared_doc_char_end` and bounds the `possible_source` diagnostics. An optional explicit `source_index` overrides the chunk's list position in `Citation.source_index`; the framework chunk adapters set it automatically.

### When To Use Chunks Versus Whole Documents

Use `SourceChunk` when you already know each excerpt's position in the original — vector databases, text splitters that emit offsets, sliding-window retrievers. The only thing it saves is supplying the full parent text: alignment still runs on `chunk.text` alone.

Note that chunk text is **not** exempt from internal windowing. `build_source_passages` segments every normalized source's `text` — documents and chunks alike — into sentence-window passages, so a chunk keeps the chunk boundaries you supplied but passages inside it follow the configured `window_size_sentences` / `window_stride_sentences`. Use `SourceDocument` when you have complete texts and want the pipeline to derive passages from the whole document.

## Chunk Rebase And The Evidence Equality Invariant

The central contract when feeding `SourceChunk` is the **evidence equality invariant**: after chunk rebasing,

```
source.text[citation.char_start:citation.char_end] == citation.evidence
```

`source.text` here is the parent document's text. `citation.char_start` and `citation.char_end` are absolute in the parent, regardless of which chunk the evidence was located in. The same rule applies to each `EvidenceSpan` in multi-span mode. `RetrievalSupport` passage offsets are rebased the same way (`base_doc_offset + passage.doc_char_start / doc_char_end`).

The rebase happens at evidence construction. `_create_evidence_span` converts a token span to passage-relative character offsets, then adds both the passage's chunk-local start and the chunk's `base_doc_offset` (token spans are already passage-relative, so the passage start is used for both ends):

```python
abs_start = candidate.source.base_doc_offset + candidate.passage.doc_char_start + seg_char_start
abs_end   = candidate.source.base_doc_offset + candidate.passage.doc_char_start + seg_char_end
return EvidenceSpan(char_start=abs_start, char_end=abs_end, evidence=_slice_source_text(...))
```

`_slice_source_text` produces the evidence string: it slices `full_text` at the absolute offsets when `full_text` is present (whole documents, plain strings, and chunks built with `document_text`), and otherwise falls back to chunk-local slicing — subtracting `base_doc_offset` and slicing `source.text`:

```python
def _slice_source_text(source, abs_start, abs_end):
    if source.full_text is not None:
        return source.full_text[abs_start:abs_end]
    return source.text[abs_start - source.base_doc_offset : abs_end - source.base_doc_offset]
```

Because evidence is re-sliced this way, the equality holds even though alignment ran on chunk-local coordinates. In multi-span mode, `Citation.evidence` and `char_start`/`char_end` describe the enclosing span from the first to the last evidence span (which may include unmatched bridge text); use `exact_evidence` or `evidence_spans` for the precisely matched text.

You do not have to pass the full parent document for the rebase to work — the chunk range alone is enough, and the same rebased slicing applies via the chunk-local fallback. If you do pass `document_text`, you also get a slice-equality check at construction time.

### Optional document_text Validation

`SourceChunk.document_text` is optional. When it is `None`, the model validator `_validate_document_text_alignment` returns immediately — no range checks run at construction, and callers are trusted to supply sensible offsets. When you do pass `document_text`, the validator enforces three things:

1. `doc_char_start >= 0` and `doc_char_end >= doc_char_start`.
2. `doc_char_end <= len(document_text)`.
3. `document_text[doc_char_start:doc_char_end] == text`.

If the parent text is known (you have it in memory, your retrieval API returned it, you are about to feed it back to a frontend), pass it as `document_text` to catch drift between the chunk text and the parent slice at construction. If you do not have it on hand, omit `document_text` and the rebase still produces correct absolute offsets — `_slice_source_text` falls back to chunk-local slicing.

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

The framework chunk adapters treat the field differently: `from_langchain_chunks` passes `document_text` only when its opt-in `full_text_key` (default `None`) names a metadata key holding the parent text; `from_llamaindex_chunks` omits `document_text` because LlamaIndex nodes do not always carry the parent. See [LangChain Integration](langchain.md) and [LlamaIndex Integration](llamaindex.md).

## Using from_dicts For Plain Dictionaries

When the upstream system hands you plain dictionaries (an API response, a JSON file, a search index's wire format), `from_dicts` converts each one to a `SourceDocument`. It is exported from the top-level `cite_right` package alongside the framework adapters, and also lives in `cite_right.integrations`.

```python
from cite_right import align_citations, from_dicts

api_response = [
    {"id": "result_1", "text": "First document text.", "score": 0.95},
    {"id": "result_2", "text": "Second document text.", "score": 0.87},
]

sources = from_dicts(api_response)
results = align_citations(answer, sources)
```

`from_dicts` takes two keyword-only knobs:

- `text_key` (default `"text"`) — the dictionary key holding the document text. The value is read with `doc.get(text_key, "")` and coerced with `str(...)` before being put on the `SourceDocument`.
- `id_key` (default `"id"`) — the dictionary key holding the document ID, coerced with `str(...)`. If the key is missing, the index (`"0"`, `"1"`, …) is used.

Every other key in the dictionary is copied into `SourceDocument.metadata`, except the `text_key` and `id_key` keys themselves — this is how scores, titles, and other round-trip fields survive conversion (on the returned `SourceDocument`s, not on citations).

```python
# Renaming fields is one explicit call
sources = from_dicts(
    api_response,
    text_key="content",
    id_key="doc_id",
)
```

`from_dicts` does a single-key lookup with no multi-key fallback. If your payload uses `"body"` or `"page_content"`, either rename the key in Python or pass the right `text_key`:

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

You can mix `SourceDocument`, `SourceChunk`, and plain `str` in one call to either `align_citations` or `PreparedCitationCorpus.from_sources`. Normalization makes candidates from each shape sit in the same list and compete on equal footing.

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

If your store already splits into chunks with offsets, swap `SourceDocument` for `SourceChunk` and add the offsets your store tracks. If your store returns JSON, `from_dicts` does the conversion in one line — `sources = from_dicts(json_response)` and the rest of the pipeline is unchanged. For repeated alignment against a fixed source set, build a `PreparedCitationCorpus.from_sources(sources)` once and call `.align(answer)` per answer; normalization and passage building happen once at preparation.

## What Cite-Right Does Not Touch

`metadata` is opaque to Cite-Right. It is stored on the `SourceDocument` / `SourceChunk` you built, but normalization drops it: it is not indexed, not scored on, not copied into `NormalizedSource`, and not emitted on `Citation` results. Keep your own reference to the source objects — or a lookup keyed by `id` / `source_id` — to round-trip scores, file paths, page numbers, and other retrieval extras back to the user.

`from_dicts` makes the round-trip automatic up to the `SourceDocument`: every dictionary key that is not the `text_key` or the `id_key` ends up in that document's `metadata`. That is the only place Cite-Right looks at your data outside the text.

## Common Pitfalls

- **Do not pass plain `str` in production.** Plain strings get auto-assigned ids `"0"`, `"1"`, and so on (their list index), and you will lose the ability to map citations back to your real source identifiers. Build `SourceDocument` or `SourceChunk` so the `source_id` is meaningful.
- **Do not forget the chunk range when building `SourceChunk`.** `doc_char_start` and `doc_char_end` are required fields — without them the model rejects the construction, and the pipeline has no way to rebase the offsets. Note the range is only validated against the parent when `document_text` is also supplied.
- **Do not pass `document_text` that does not actually contain the chunk text.** The slice-equality check will raise and you will know immediately, which is the point. If the parent text is not available, omit the field and the rebase still produces correct absolute offsets via chunk-local slicing.
- **Do not expect `from_dicts` to fall through to `content` or `body`.** It only reads the configured `text_key` (default `"text"`). If the key is missing, the text defaults to `""` and the document is effectively empty.
- **Do deduplicate exact repeats, but watch overlapping chunks.** Ranking drops citations whose `(source_id, evidence_spans)` key is an exact repeat and caps citations per `source_id` at `max_citations_per_source` (default 2), but two *different* spans from overlapping chunks of the same parent are distinct keys and can both be returned. Deduplicate or merge overlapping chunks at the retrieval layer if duplicate evidence would confuse your UI.

## See Also

- [Citation Alignment](../concepts/citation-alignment.md) — full I/O contract, the half-open offset convention, the evidence equality invariant, and the rules behind `status`.
- [LangChain Integration](langchain.md) — `from_langchain_documents` and `from_langchain_chunks` for LangChain retrievers.
- [LlamaIndex Integration](llamaindex.md) — `from_llamaindex_nodes` and `from_llamaindex_chunks` for LlamaIndex retrievers.
- [Quickstart](../getting-started/quickstart.md) — the basic `align_citations` call and `PreparedCitationCorpus` reuse.
