---
type: integration-guide
title: LangChain Integration
description: How to feed LangChain retrievers into Cite-Right — convert langchain_core Document lists to SourceDocument with from_langchain_documents, preserve chunk offsets with from_langchain_chunks, and call align_citations. Covers the id_key fallback, start_index handling, and LANGCHAIN_AVAILABLE.
tags: [langchain, integration, from-langchain-documents, from-langchain-chunks, source-document, source-chunk, langchain-document, start-index, align-citations, rag, retriever, lcel, is-langchain-available]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-0d7249770abeac51acffd6d9
    resource: repo://src/cite_right/__init__.py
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
  - id: openwiki-source-6bdbae01887b73d94b8375db
    resource: repo://src/cite_right/integrations.py
  - id: openwiki-source-fa870c43cb320c9eee84e785
    resource: repo://tests/test_integrations.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# LangChain Integration

LangChain retrievers hand back `Document` objects from `langchain_core.documents` with a `page_content` string and a `metadata` dict. Cite-Right ships two adapter functions that turn those into `SourceDocument` and `SourceChunk` so you can call `align_citations` on the result without rewriting your pipeline. The adapters live in `src/cite_right/integrations.py` and are also exported from the top-level `cite_right` package.

This page walks the two conversions, the `id_key` and `start_key` / `end_key` knobs, what happens when offsets are missing, and the full pattern for a LangChain RAG pipeline plus an LCEL post-processing step. The underlying I/O contract is in [Citation Alignment](../concepts/citation-alignment.md); the chunk-rebase offset convention is in [Custom Sources](custom-sources.md).

## Install The Optional Extra

The LangChain adapters import `langchain_core.documents` at module load. If that package is not present, the import paths are still exported but resolve to `None`, the `LANGCHAIN_AVAILABLE` flag is `False`, and the adapter functions raise `ImportError` with a hint.

```bash
pip install "cite-right[langchain]==0.5.0"
```

The extra is `langchain-core>=0.3.0` (see `pyproject.toml`). You do not need the full `langchain` distribution; `langchain-core` is enough to use the adapters with any LangChain-compatible retriever (FAISS, Chroma, Pinecone, the `langchain_community` integrations, etc.).

You can check whether the import succeeded without trying an adapter call:

```python
from cite_right import is_langchain_available, LANGCHAIN_AVAILABLE

if is_langchain_available():
    # langchain_core is importable; the adapters will work
    ...
```

`LANGCHAIN_AVAILABLE` is also exposed as a module-level boolean. `is_langchain_document(obj)` is the type guard for retriever results: it returns `True` for real `langchain_core.documents.Document` instances and `False` for anything else, including plain dicts and strings that happen to have a `page_content` attribute.

## Converting Documents

`from_langchain_documents(documents, *, id_key="source")` takes a sequence of LangChain `Document` objects and returns a list of `SourceDocument`. The text comes from `doc.page_content`, the metadata is passed through unchanged, and the `id` is read from `doc.metadata[id_key]` — falling back to the document's integer index stringified when that key is missing.

```python
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from cite_right import align_citations
from cite_right.integrations import from_langchain_documents

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local("my_index", embeddings)
retriever = vectorstore.as_retriever()

query = "What were the Q4 results?"
lc_docs = retriever.invoke(query)

sources = from_langchain_documents(lc_docs)
answer = generate_answer(query, lc_docs)  # your generation step
results = align_citations(answer, sources)
```

The function calls `_require_langchain()` first, so a missing `langchain-core` install fails fast with a clear message rather than producing a half-built list.

### The id_key Fallback

LangChain `Document` does not have a required `id` field, and most loaders do not set one — the metadata usually has `"source"`, `"source_path"`, or a loader-specific name. The adapter reads `doc.metadata[id_key]` and only falls back to the index when that key is missing. The default `id_key="source"` matches the convention used by LangChain's `PyPDFLoader`, `TextLoader`, `UnstructuredFileLoader`, and most file-based loaders, so for those retrievers you get the original filename or path as the `source_id` on every `Citation`.

```python
from langchain_core.documents import Document
from cite_right.integrations import from_langchain_documents

# With "source" in metadata: that value becomes the SourceDocument id
docs = [Document(page_content="...", metadata={"source": "annual_report.pdf"})]
sources = from_langchain_documents(docs)
assert sources[0].id == "annual_report.pdf"

# Without the key: the index stringifies to "0", "1", ...
docs = [Document(page_content="...")]
sources = from_langchain_documents(docs)
assert sources[0].id == "0"
```

If your loader uses a different metadata key, pass it explicitly:

```python
# A retriever that puts the document id under "doc_id"
sources = from_langchain_documents(docs, id_key="doc_id")

# A retriever that uses LangChain's "id" key
sources = from_langchain_documents(docs, id_key="id")
```

The resulting `id` is what every `Citation.source_id` will carry, so a stable identifier here is what makes it possible to map a citation back to the source row in your retrieval layer.

### Metadata Preservation

The full `Document.metadata` dict is copied onto the resulting `SourceDocument.metadata`. Cite-Right does not read it during alignment — it is opaque to the pipeline — but your application code can read it back to recover anything the retriever attached: page numbers, file paths, retrieval scores, timestamps, custom tags.

```python
sources = from_langchain_documents(lc_docs)
for source in sources:
    page = source.metadata.get("page")
    score = source.metadata.get("relevance_score")
    path = source.metadata.get("source")
```

Metadata survives conversion onto the returned `SourceDocument`, but it does not round-trip through `align_citations`: normalization into `NormalizedSource` drops it, and `Citation` results carry no metadata field. Keep your own list of the converted sources (keyed by `id`) if you need scores, paths, or page numbers after the call, and surface them through your application code rather than expecting them on citations.

## Converting Chunks With Offsets

LangChain text splitters (`RecursiveCharacterTextSplitter`, `CharacterTextSplitter`, `TokenTextSplitter`, and others) split a `Document` into smaller chunks. When you pass `add_start_index=True` to the splitter, each resulting chunk's metadata has a `"start_index"` field with the character offset of the chunk in the parent document. `from_langchain_chunks` reads that offset and produces `SourceChunk` objects whose `doc_char_start` / `doc_char_end` point at the parent. Citation offsets then come out absolute in the original document, not in the chunk.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from cite_right.integrations import from_langchain_chunks

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    add_start_index=True,  # writes "start_index" into each chunk's metadata
)

full_doc = Document(page_content=long_text, metadata={"source": "report.pdf"})
chunks = splitter.split_documents([full_doc])

sources = from_langchain_chunks(chunks)
results = align_citations(answer, sources)

for chunk in sources:
    print(f"Chunk from {chunk.source_id}")
    print(f"Position in original: {chunk.doc_char_start} to {chunk.doc_char_end}")
```

The function signature is:

```python
from_langchain_chunks(
    documents,
    *,
    id_key="source",
    start_key="start_index",
    end_key="end_index",
    full_text_key=None,
) -> list[SourceChunk]
```

`start_key` and `end_key` default to `"start_index"` and `"end_index"`, matching the LangChain splitter convention. If the chunk has `start_index` but no `end_index`, the adapter computes the end as `start + len(doc.page_content)`, so a single-key splitter still produces a valid `SourceChunk` range.

### Passing the Full Document For Slice Validation

If you have the original document text in memory, pass its metadata key as `full_text_key`. The adapter then sets `SourceChunk.document_text` to that value, which enables the slice-equality check inside `SourceChunk` (`_validate_document_text_alignment` in `src/cite_right/core/results.py`) and lets `_slice_source_text` re-slice every citation's `evidence` directly from the full parent rather than from the chunk-local coordinates.

```python
chunks = splitter.split_documents([full_doc])
sources = from_langchain_chunks(chunks, full_text_key="full_text")
```

Without `full_text_key`, the rebase still produces correct absolute offsets — `_slice_source_text` falls back to chunk-local slicing (`source.text[abs - base_doc_offset]`) when `full_text` is not supplied. The rebase contract is in [Custom Sources](custom-sources.md#chunk-rebase-and-the-evidence-equality-invariant).

`from_langchain_chunks` also sets each chunk's `source_index` to its position in the input sequence, so `Citation.source_index`, `RetrievalSupport.source_index`, and `PossibleSourceMatch.source_index` identify the chunk within the converted list. `declared_doc_char_end` (the chunk's `doc_char_end`) additionally bounds the `possible_source` diagnostics in `span_support.py`, so an out-of-range `end_index` can suppress a would-be hint rather than producing a citation outside the declared chunk.

```mermaid
flowchart TD
    A["LangChain retriever and splitter"] --> B["from_langchain_documents or from_langchain_chunks"]
    B --> C["SourceDocument or SourceChunk list"]
    C --> D["normalize_sources"]
    D --> E["PreparedCitationCorpus passages and candidates"]
    E --> F["Smith-Waterman alignment"]
    F --> G["Rebase offsets and slice parent text"]
    G --> H["Citation and EvidenceSpan results"]
```

LangChain conversion followed by the shared normalization, alignment, and rebasing path.

### Missing Offsets

Not every splitter sets `start_index`. If you forget `add_start_index=True`, or use a loader that does not track offsets, `doc.metadata.get("start_index", 0)` returns `0` and `end` is computed as `start + len(doc.page_content)`. The resulting `SourceChunk` is well-formed, but the offsets no longer point at the original document — they point at the chunk. If you need parent-absolute offsets, configure the splitter to emit them. There is no post-hoc recovery.

## End-To-End RAG Pipeline

The typical flow: retrieve from a vector store, build a context string, generate the answer with your LLM, then convert the retrieved documents and align citations. Cite-Right fits in after the LLM step; the retrieval and generation layers are unchanged.

```python
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from cite_right import align_citations, check_groundedness
from cite_right.integrations import from_langchain_documents

embeddings = HuggingFaceEmbeddings()
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

llm = Ollama(model="llama2")
prompt = PromptTemplate.from_template("""
Answer the question based on the following context:

{context}

Question: {question}
Answer:""")


def rag_with_citations(question: str) -> dict:
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    answer = llm.invoke(prompt.format(context=context, question=question))

    sources = from_langchain_documents(docs)
    citations = align_citations(answer, sources)
    metrics = check_groundedness(answer, sources)

    return {
        "answer": answer,
        "citations": citations,
        "groundedness": metrics.groundedness_score,
        "sources": docs,
    }


result = rag_with_citations("What were the company's key achievements?")
print(f"Answer: {result['answer']}")
print(f"Groundedness: {result['groundedness']:.1%}")
```

The same pattern works with any LangChain retriever, prompt template, or chat model. The integration boundary is the `from_langchain_documents(docs)` call — everything before it is plain LangChain; everything after is plain Cite-Right.

## LangChain Expression Language (LCEL)

For LCEL chains, citation computation is a post-processing step on the chain's output. Wrap the conversion in a `RunnableLambda` and add the result to the chain's output dict.

```python
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


def add_citations(data: dict) -> dict:
    sources = from_langchain_documents(data["documents"])
    citations = align_citations(data["answer"], sources)
    return {**data, "citations": citations}


chain = (
    {"documents": retriever, "question": RunnablePassthrough()}
    | RunnablePassthrough.assign(answer=generation_chain)
    | RunnableLambda(add_citations)
)

result = chain.invoke("What is the return policy?")
```

The `add_citations` step keeps the functional style of LCEL: it takes the previous step's dict, computes a new field, and returns the same dict plus that field. Downstream steps see `data["citations"]` and never need to know the documents are LangChain objects.

## Error Handling

The adapters are permissive on the input side and strict on the integration boundary. The behavior, in order of failure detection:

1. **Missing `langchain-core`.** `from_langchain_documents` and `from_langchain_chunks` call `_require_langchain()`, which raises `ImportError` with the install hint. The function never returns a half-built list.
2. **Missing `id_key` metadata.** Falls back to `str(idx)`, where `idx` is the document's position in the input sequence. You get a stable id per call but no connection to your real source row. Pass `id_key` explicitly when the loader uses a non-default name.
3. **Missing offsets in chunk conversion.** Falls back to `0` and `start + len(page_content)`. The resulting `SourceChunk` is valid but its offsets do not point at the parent. There is no post-hoc recovery.
4. **Empty documents.** A `Document(page_content="")` produces a `SourceDocument` with empty text. `align_citations` will not produce a citation against an empty source, but it will not crash either. Filter empty documents at the retrieval layer if you want to skip them entirely.

For production pipelines, validate the conversion result before calling `align_citations`:

```python
sources = from_langchain_documents(docs)
if not sources:
    raise ValueError("No valid source documents retrieved.")
if not any(s.text.strip() for s in sources):
    raise ValueError("All retrieved documents are empty.")
```

The `is_langchain_document(obj)` guard is also useful at the boundary between your retriever and the adapter, so you can detect retriever outputs that are not LangChain `Document` instances (some retrievers return dicts or other types) and route them to `from_dicts` instead.

## What Cite-Right Does Not Touch

`metadata` is opaque to the alignment pipeline. Cite-Right does not index it, does not score on it, and does not emit it on the resulting `Citation` or `SpanCitations`. Round-trip retrieval scores, file paths, and page numbers back to the user through your own application code. The same is true of the `id` you used to build the `SourceDocument` — that is your handle for joining citations back to your retrieval layer.

The adapter does not segment, tokenize, or index anything by itself. It is a one-line mapping from `Document` to `SourceDocument` (or `SourceChunk`); all of the alignment work happens inside `align_citations` on the same path described in [Citation Alignment](../concepts/citation-alignment.md).

## Common Pitfalls

- **Do not pass a `Document` whose `id_key` is not set without an explicit `id_key` argument.** The default `id_key="source"` is right for the file-based loaders but not for every retriever. If you see `"0"`, `"1"`, ... as the `source_id` on your citations, the metadata key is wrong.
- **Do not forget `add_start_index=True` on the splitter.** Without it, the chunk adapter falls back to chunk-local offsets and citations will not point at the parent document.
- **Do not pass `Document` objects with empty `page_content` and expect citations to come back.** They will not, and the resulting `SourceDocument` will be useless to the alignment pipeline. Filter or skip them at the retrieval layer.
- **Do not rely on `metadata` for citation output.** The pipeline does not surface it on `Citation` or `SpanCitations`. If you need to expose the source path or page number in your final answer, carry it through your own code.
- **Do not pass `from_langchain_documents` the same `Document` twice.** The adapter does not deduplicate. Two copies produce independent list entries with the same `id` (or different fallback ids) and the same text. Alignment ranking does drop exact-repeat citations keyed by `(source_id, evidence_spans)` and caps citations per `source_id` at `max_citations_per_source` (default 2), so an exact duplicate is unlikely to surface twice in results — but two *different* spans from overlapping chunks of the same parent are distinct keys and can both be returned. Deduplicate or merge overlapping chunks at the retrieval layer if duplicate evidence would confuse your UI.

## Tests

`tests/test_integrations.py` covers the LangChain surface:

- **Without the library installed**, `test_from_langchain_documents_raises_without_library` and `test_from_langchain_chunks_raises_without_library` assert that both adapters raise `ImportError` matching "langchain-core is required" rather than returning a partial list; the `TestTypeChecksWithoutLibraries` cases assert `is_langchain_document` returns `False` for plain dicts and strings.
- **With `langchain-core` installed** (the `TestLangChainIntegration` class is skipped otherwise), `test_from_langchain_documents_basic`, `test_from_langchain_documents_custom_id_key`, `test_from_langchain_documents_fallback_to_index`, and `test_from_langchain_documents_preserves_metadata` exercise the `id_key` lookup, the index fallback, and metadata preservation; `test_from_langchain_chunks_with_offsets` and `test_from_langchain_chunks_custom_offset_keys` exercise `start_key` / `end_key`; and `test_is_langchain_document_with_real_type` / `test_is_langchain_document_with_non_document` exercise the type guard.
- **End to end**, `test_langchain_with_align_citations` converts a `Document` with `from_langchain_documents` and asserts that `align_citations` returns a citation whose `source_id` matches the metadata-derived id.

There is no dedicated test for the `full_text_key` → `document_text` validation path or for chunk rebasing through `from_langchain_chunks` into parent-absolute `Citation` offsets; the rebase itself is exercised by the custom-sources tests. Splitter-produced `start_index` metadata is likewise covered only indirectly, through hand-built `Document` objects with explicit offsets.

## See Also

- [Citation Alignment](../concepts/citation-alignment.md) — `SourceDocument` and `SourceChunk` I/O, `SpanCitations` and `Citation` results, the half-open offset convention, and the rules that drive `status`.
- [Custom Sources](custom-sources.md) — building `SourceDocument` and `SourceChunk` directly, the chunk-rebase offset contract, the evidence equality invariant, and the `from_dicts` adapter for plain dictionaries.
- [LlamaIndex Integration](llamaindex.md) — `from_llamaindex_nodes` and `from_llamaindex_chunks` for the LlamaIndex equivalent of the same workflow.
- [Quickstart](../getting-started/quickstart.md) — the basic `align_citations` call, reading the result, multiple sources, and `PreparedCitationCorpus` reuse.
