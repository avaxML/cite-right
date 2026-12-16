---
type: configuration
title: Segmenters
description: Sentence and answer segmenter options for the citation alignment pipeline — SimpleSegmenter / SimpleAnswerSegmenter default, SpacySegmenter / SpacyAnswerSegmenter, PySBDSegmenter. How segmenters shape the source passages, when the lexical fallback path is forced, and how the spaCy and pysbd extras enable the optional segmenters.
tags: [configuration, segmenter, simple-segmenter, spacy-segmenter, pysbd-segmenter, answer-segmenter, simple-answer-segmenter, spacy-answer-segmenter, paragraph, sentence, clause, passage-window, lexical-fallback, inverted-index, rust-prepare]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-5e3251d7fd54ced7f7fb97fd
    resource: repo://rust_core/src/lib.rs
  - id: openwiki-source-f762c80deee345dbca7f4201
    resource: repo://rust_core/src/prepare.rs
  - id: openwiki-source-0d7249770abeac51acffd6d9
    resource: repo://src/cite_right/__init__.py
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-2239349d0f5307d9d0756d4c
    resource: repo://src/cite_right/convenience.py
  - id: openwiki-source-376cf838d701ccf9f40efc03
    resource: repo://src/cite_right/core/citation_config.py
  - id: openwiki-source-70a6feac670e6bc0185a21c7
    resource: repo://src/cite_right/core/interfaces.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-32f69dac67cf7ab0d63041c2
    resource: repo://src/cite_right/core/results.py
  - id: openwiki-source-6fc570bfec40572da4df203c
    resource: repo://src/cite_right/text/answer_segmenter_spacy.py
  - id: openwiki-source-dac6ef0fde0d1e9a4af0de06
    resource: repo://src/cite_right/text/answer_segmenter.py
  - id: openwiki-source-2c3fe456888c78aee68ed254
    resource: repo://src/cite_right/text/passage.py
  - id: openwiki-source-0fe20dd2f783e447ead4ce9f
    resource: repo://src/cite_right/text/segmenter_pysbd.py
  - id: openwiki-source-476081e91c3d48f452514c18
    resource: repo://src/cite_right/text/segmenter_simple.py
  - id: openwiki-source-1c49c2ae33f936a2decb45c7
    resource: repo://src/cite_right/text/segmenter_spacy.py
  - id: openwiki-source-080e59970ba842db8a5af39c
    resource: repo://tests/test_segmenter.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# Segmenters

Segmenters split text into the units the alignment pipeline operates on. There are two interfaces, both defined in `src/cite_right/core/interfaces.py`:

- `Segmenter` for source text. `segment(text) -> list[Segment]` returns raw sentence-shaped segments with `text`, `doc_char_start`, and `doc_char_end` (absolute 0-based half-open offsets in the document).
- `AnswerSegmenter` for the answer. `segment(text) -> list[AnswerSpan]` returns sentence or clause spans with `text`, `char_start`, `char_end`, `kind` (`"sentence"`, `"clause"`, or `"paragraph"`), `paragraph_index`, and `sentence_index` (offsets in the answer string).

The default / Rust path runs `SimpleAnswerSegmenter` on the answer and `SimpleSegmenter` on sources. The optional spaCy segmenters swap into either role; `PySBDSegmenter` is source-side only. Any class that exposes the right `segment` method conforms to the corresponding `Protocol`, so a custom segmenter is also a legal value for the `answer_segmenter` and `source_segmenter` arguments.

Two import facts to keep straight. `SimpleSegmenter`, `SimpleAnswerSegmenter`, `Segmenter`, and `AnswerSegmenter` are **not** re-exported from the top-level `cite_right` package (its `__all__` lists only `PySBDSegmenter`, `SpacyAnswerSegmenter`, and `SpacySegmenter` among segmenters) — import the defaults from `cite_right.text.segmenter_simple` / `cite_right.text.answer_segmenter` and the protocols from `cite_right.core.interfaces`. And on the Rust prepare path the source side is segmented by Rust code (`prepare::simple_segment`), not by Python `SimpleSegmenter`; the two implementations diverge in ways that matter (see [The Lexical Fallback](#the-lexical-fallback)).

This page covers the four built-in segmenters and what changes when you swap one in. For the passage-window knobs that control how segments group into candidates, see [Citation Config](./citation-config.md). For the index-first path that depends on the segmenter choice, see [How It Works](../concepts/how-it-works.md). For the embedder interaction, see [Embedding Retrieval](../advanced/embedding-retrieval.md).

## A Small Run

You rarely construct a segmenter by hand; `align_citations` and `PreparedCitationCorpus.from_sources` default to the simple ones. Pass an explicit segmenter only when you need spaCy's clause splitting or pySBD's edge-case handling.

```python
from cite_right import (
    PreparedCitationCorpus,
    PySBDSegmenter,
    SourceDocument,
    SpacyAnswerSegmenter,
    SpacySegmenter,
    align_citations,
)

answer = "Apple revenue is up and stocks are down."
sources = [
    SourceDocument(
        id="earnings",
        text="Intro filler. Apple revenue is up. Outro filler.",
    ),
    "stocks are down. Extra filler follows.",
]

# spaCy clause splitting on the answer; source-side spaCy also splits clauses
results = align_citations(
    answer,
    sources,
    answer_segmenter=SpacyAnswerSegmenter(split_clauses=True),
    source_segmenter=SpacySegmenter(),
)
for result in results:
    print(result.answer_span.text, result.status, result.answer_span.kind)
```

For long-lived corpora, build the prepared corpus once with a non-default source segmenter and reuse it for many answers:

```python
corpus = PreparedCitationCorpus.from_sources(
    sources,
    source_segmenter=PySBDSegmenter(language="en"),
)
for later_answer in [answer, "Stocks fell after the report."]:
    print(corpus.align(later_answer)[0].status)
```

## SimpleSegmenter And SimpleAnswerSegmenter

`SimpleSegmenter` and `SimpleAnswerSegmenter` are the defaults. They live in `src/cite_right/text/segmenter_simple.py` and `src/cite_right/text/answer_segmenter.py` and have no extra dependencies.

`SimpleSegmenter` is a rule-based sentence splitter. It walks the text and cuts on `.`, `?`, or `!` when followed by whitespace (or at end of text, absorbing a run of trailing `.!?` characters), on `;`, and on `\n` when `split_on_newlines=True` (default). The abbreviation guard is narrow: a `.` is not a boundary when the preceding token, case-folded, is in `{dr, mr, mrs, ms, prof, sr, jr, st, vs, etc, e.g, i.e}` or tokenizes to two-or-more single-letter parts (e.g. `U.S.`). The guard applies in `SimpleAnswerSegmenter` too (via `SimpleSegmenter(split_on_newlines=False)`), but it does **not** apply on the Rust prepare path, where `Dr.` *does* cut. It does not require a model and runs in a single pass. Construct one with `SimpleSegmenter()` for the default; pass `split_on_newlines=False` if you want sentences only.

`SimpleAnswerSegmenter` is the answer-side wrapper. It first splits the answer into paragraphs on two-or-more consecutive line breaks (regex `\n[ \t]*\n+`, trimmed of surrounding whitespace), then runs `SimpleSegmenter(split_on_newlines=False)` on each paragraph so the line break is treated as a paragraph boundary rather than a sentence cut. The output is `AnswerSpan` objects with `kind="sentence"`, the paragraph's `paragraph_index`, and a global `sentence_index` across paragraphs.

Note the indexing asymmetry in both answer segmenters: `paragraph_index` counts *non-empty* paragraphs (whitespace-only blocks are dropped before enumeration), while `sentence_index` is a single global counter across the whole answer — it is not reset per paragraph. `AnswerSpan.text` satisfies `answer[char_start:char_end] == text`; `Segment` similarly satisfies `text[doc_char_start:doc_char_end] == text`.

```python
# Not top-level exports: import from their defining modules.
from cite_right.text.answer_segmenter import SimpleAnswerSegmenter
from cite_right.text.segmenter_simple import SimpleSegmenter

source_segmenter = SimpleSegmenter()            # default; cuts on \n
source_segmenter = SimpleSegmenter(split_on_newlines=False)  # sentence-only

answer_segmenter = SimpleAnswerSegmenter()      # default
```

Because both are the defaults, calling `align_citations(answer, sources)` with no segmenter arguments uses them. Caveat: `SimpleSegmenter()` uses `split_on_newlines=True`, but the Rust prepare path ignores that flag entirely (Rust `simple_segment` never cuts on newlines), so the default source segmentation differs between the Rust and Python prepare paths. Passing `SimpleSegmenter(split_on_newlines=False)` does not change the Rust path either — the gate only checks `isinstance`, and Rust still runs its own rules.

## SpacySegmenter And SpacyAnswerSegmenter

`SpacySegmenter` and `SpacyAnswerSegmenter` wrap a spaCy language model (default `en_core_web_sm`). They require the `spacy` extra and the model itself. Install both before importing:

```bash
pip install "cite-right[spacy]==0.5.0"
python -m spacy download en_core_web_sm
```

The constructor raises `RuntimeError` with a clear message if `spacy` is not importable or if the named model is not installed. Pass `model="..."` to use a different spaCy pipeline.

`SpacySegmenter` (source-side) runs `self._nlp(text)` and **always** clause-splits — there is no sentence-only mode. After spaCy's sentence boundary detection, `_split_sentence` walks the dependency parse to find coordinating conjunction tokens (`and`, `or`, `but`, dependency `cc`) that connect clauses. The clause splitter only cuts at a conjunction whose head is a `VERB`, `AUX`, or `ADJ` (checked via the head/root/`conj` structure) and where the conjunction sits strictly inside the sentence (`start > sent.start_char` and `end < sent.end_char`), so lists like `"Apples, oranges, and pears are tasty."` stay as one segment. The result is a list of `Segment` objects that mix sentence-level and clause-level boundaries, suitable for source-side passage generation.

`SpacyAnswerSegmenter` wraps the same logic for the answer. It splits paragraphs on two-or-more line breaks (same `\n[ \t]*\n+` regex, trimmed), runs spaCy per paragraph, and emits `AnswerSpan` objects with `kind="sentence"` when `split_clauses=False` (the default) — one span per sentence, the same shape as `SimpleAnswerSegmenter`. Pass `split_clauses=True` (keyword-only) to run `_split_sentence` per sentence; **every** resulting span is then labelled `kind="clause"`, including a sentence that produced a single unsplit piece. There is no fallback to `kind="sentence"` in clause mode, so downstream consumers that branch on `kind` see clauses for compound and simple sentences alike. `sentence_index` increments per emitted span in paragraph-major order (so in clause mode it counts clauses, not original sentences).

```python
from cite_right import SpacyAnswerSegmenter, SpacySegmenter

# Source-side spaCy always clause-splits; there is no sentence-only mode.
source_segmenter = SpacySegmenter()                       # sentence + clause (always)
source_segmenter = SpacySegmenter(model="en_core_web_md") # different model

answer_segmenter = SpacyAnswerSegmenter()                         # kind="sentence"
answer_segmenter = SpacyAnswerSegmenter(split_clauses=True)       # all spans kind="clause"
answer_segmenter = SpacyAnswerSegmenter(model="en_core_web_md")
```

Reuse one segmenter instance across calls; each constructor loads the spaCy pipeline.

## PySBDSegmenter

`PySBDSegmenter` is a rule-based sentence segmenter built on pySBD (Python Sentence Boundary Disambiguation). It handles abbreviations, URLs, emails, decimal numbers, and other edge cases that a simple rule-based splitter gets wrong. It is significantly faster than spaCy while staying rule-based, and it does not need a language model download.

Install the extra before importing:

```bash
pip install "cite-right[pysbd]==0.5.0"
```

`PySBDSegmenter` only implements the `Segmenter` protocol (source side). It is not used as an answer segmenter; `SimpleAnswerSegmenter` or `SpacyAnswerSegmenter` cover that role.

The constructor takes `language` (default `"en"`) and `clean` (default `False`). `clean=False` preserves the original text offsets, so each returned `Segment` is re-locatable in the input string; `clean=True` asks pySBD to pre-normalize the text first, which can break offset integrity. Leave `clean=False` unless you have a specific reason to enable it.

Segmentation is wrapped in an `lru_cache(maxsize=2000)` keyed on `(text, language, clean)`, so repeated calls with the same text and configuration are effectively free.

```python
from cite_right import PySBDSegmenter

source_segmenter = PySBDSegmenter()                  # English
source_segmenter = PySBDSegmenter(language="de")     # German rules
```

Use `PySBDSegmenter` when you want better sentence boundaries than `SimpleSegmenter` without paying the spaCy load cost. Pair it with `SimpleAnswerSegmenter` on the answer side.

## The Lexical Fallback

Candidate selection has two engines. On the Rust prepare path the corpus owns an inverted index (inside `rust_corpus`, queried conjunctively via `query_index`); off that path `_select_candidates` in `src/cite_right/citations.py` falls back to a lexical prefilter — IDF-weighted overlap between the answer token set and each `Candidate.token_set`, precomputed by `_initial_lexical_scores`/`_lexical_prefilter` — plus optional embedding extras from the embedding index. Note that `inverted_index` is `None` on **both** paths (on the Rust path the index lives in `rust_corpus`, per the comment in `_from_sources_rust`); the branch that matters is `rust_corpus is None`.

Which path you get is decided once, at prepare time, by `PreparedCitationCorpus.from_sources` (`src/cite_right/core/prepared_corpus.py`). The gate is:

```python
use_rust and RUST_PREPARE_AVAILABLE
and isinstance(tokenizer, SimpleTokenizer)
and isinstance(source_segmenter, SimpleSegmenter)
```

The first failing condition (or a Rust exception, which is caught, printed to stderr, and retried in Python) sends you to the Python prepare path: passages are built by `generate_passages` with your segmenter, candidates are tokenized in Python, and `rust_corpus` stays `None`. A non-default **source** segmenter — `SpacySegmenter`, `PySBDSegmenter`, or any custom class — therefore forces the lexical fallback. So does a non-`SimpleTokenizer` tokenizer (including a thin wrapper around `SimpleTokenizer`, which fails the `isinstance` check) or `use_rust=False`. The **answer** segmenter is not part of the gate: it is only consulted later, in `PreparedCitationCorpus.align`, so `SpacyAnswerSegmenter(split_clauses=True)` over default-prepared sources keeps the Rust index.

Smith-Waterman localization is unchanged either way. On the Python path `_build_python_citations` aligns the answer tokens against each selected candidate and `_create_evidence_span` converts the winning `token_start`/`token_end` to absolute `char_start`/`char_end` via `base_doc_offset + passage.doc_char_start + token_span`. The segmenter choice changes which windows exist and how they are *selected*; it does not change how evidence is localized inside a window.

One caveat on the Rust path: it does not call Python `SimpleSegmenter` at all. `rust_tokenize_and_prepare` segments with Rust `prepare::simple_segment`, which only cuts on `.`/`!`/`?` followed by whitespace (or text end), suppresses a cut only when the preceding character is an uppercase letter, and ignores `split_on_newlines`, semicolons, and the named-abbreviation list. Concretely, `"Dr. Smith went home. He slept."` is one segment in Python but two in Rust (cut after `Dr.`), while `"a;b"` splits in Python and not in Rust. If you are debugging a boundary case, check `corpus.rust_corpus is None` first and compare `SimpleSegmenter` against `simple_segment`.

A practical consequence: a non-default source segmenter forces the lexical fallback on the prepared corpus. The citation pipeline still works, and offsets are still correct, but the per-candidate selection step is no longer index-accelerated. For long-lived corpora with a custom segmenter, this is usually fine; for one-shot align calls, prefer the defaults unless you specifically need spaCy or pySBD boundaries.

```python
from cite_right import PreparedCitationCorpus, PySBDSegmenter

# Forces the lexical fallback path: rust_corpus=None (inverted_index is None either way)
corpus = PreparedCitationCorpus.from_sources(
    sources,
    source_segmenter=PySBDSegmenter(),
)
```

`align_citations` (`src/cite_right/citations.py`) and `PreparedCitationCorpus.from_sources` both accept `source_segmenter` (and `tokenizer`, `embedder`, `config`) as keyword-only parameters; `align_citations` forwards `source_segmenter` and `tokenizer` into `from_sources`, so its fallback behaviour follows the same `isinstance` gate. `answer_segmenter` is separate: `align_citations` passes it to `PreparedCitationCorpus.align`, which defaults to `SimpleAnswerSegmenter()` when `None`. The convenience helpers `check_groundedness` and `annotate_answer` in `src/cite_right/convenience.py` expose both segmenter arguments and thread them through `align_citations` the same way.

```mermaid
flowchart TD
    A["PreparedCitationCorpus.from_sources"] --> B{"use_rust and RUST_PREPARE_AVAILABLE"}
    B -->|no| P["Python prepare: generate_passages, build_candidates, rust_corpus is None"]
    B -->|yes| C{"isinstance tokenizer SimpleTokenizer and source_segmenter SimpleSegmenter"}
    C -->|no| P
    C -->|yes| R["Rust prepare: prepare::simple_segment, index inside rust_corpus"]
    R -->|exception| P
    P --> S["_select_candidates: lexical prefilter over Candidate.token_set and IDF, plus embedding extras"]
    R --> Q["_select_candidates: rust_corpus.query_index conjunctive seeding"]
    S --> W["_build_python_citations: Smith-Waterman token offsets to char_start and char_end"]
    Q --> W
```
The prepare-time gate decides the candidate-selection engine; Smith-Waterman localization runs the same way on both.

## Passage Windows

Segmenter output feeds `generate_passages` in `src/cite_right/text/passage.py`. A `Passage` is a window of `window_size_sentences` consecutive segments sliding by `window_stride_sentences` segments. Default `window_size_sentences=1` and `window_stride_sentences=1` mean each sentence is its own window. Larger windows group sentences for cross-sentence alignment, at the cost of more candidates; stride larger than `1` skips windows and trades recall for speed.

A finer-grained segmenter (clauses from spaCy, sentence-level from pySBD) produces more passages per source. With the default `window_size_sentences=1`, more segments means more candidates; Smith-Waterman runs on each one. If your non-default segmenter produces many more segments than `SimpleSegmenter` would, consider `CitationConfig(window_size_sentences=2, window_stride_sentences=1)` to group them back into sentence-pair windows, or `CitationConfig.fast()` to cap the candidate pool.

## Custom Segmenters

Any class that implements `segment(text) -> list[Segment]` conforms to the `Segmenter` protocol, and any class that implements `segment(text) -> list[AnswerSpan]` conforms to the `AnswerSegmenter` protocol. Both are `runtime_checkable` `Protocol`s in `src/cite_right/core/interfaces.py`, so `isinstance(obj, Segmenter)` works as a sanity check — but note `runtime_checkable` only verifies that a method *exists*, not its signature or return types. A custom **source** segmenter takes the lexical fallback path described above (`rust_corpus` stays `None`); a custom **answer** segmenter does not affect prepare at all. The public API is unchanged: pass the segmenter to `align_citations` or `PreparedCitationCorpus.from_sources` (source side) / `align_citations` or `PreparedCitationCorpus.align` (answer side).

```python
from cite_right import Segment, align_citations
from cite_right.core.interfaces import Segmenter


class RegexSegmenter:
    def segment(self, text: str) -> list[Segment]:
        # Return Segment objects with absolute 0-based half-open offsets.
        ...


assert isinstance(RegexSegmenter(), Segmenter)  # method-presence check only
results = align_citations(answer, sources, source_segmenter=RegexSegmenter())
```

Keep offsets half-open and re-slicable from the original text (`text[seg.doc_char_start:seg.doc_char_end] == seg.text`); the citation pipeline relies on that invariant to keep `Citation.char_start` / `Citation.char_end` rebasable onto the source after chunk rebasing.

## Choosing A Segmenter

Reach for the simple defaults unless you have a concrete reason to change. Both `SimpleSegmenter` and `SimpleAnswerSegmenter` are dependency-free, fast, and keep the inverted-index path on.

Reach for `SpacySegmenter` or `SpacyAnswerSegmenter` when you want finer-grained boundaries. The main use is `SpacyAnswerSegmenter(split_clauses=True)`, which lets a compound sentence produce one citation per clause. Source-side spaCy is useful when source sentences are long and you want clause-level passages; the cost is the spaCy model load on first call and a forced lexical fallback on the prepared corpus.

Reach for `PySBDSegmenter` when you want better sentence boundaries than the simple rule-based splitter without the spaCy load cost. It is well suited to source text that mixes URLs, decimals, and abbreviations. It is source-side only; pair it with `SimpleAnswerSegmenter` on the answer.

Reach for a custom segmenter when the built-in rules do not fit your domain (legal, scientific, multilingual) and you need full control. Remember the lexical fallback: a custom **source** segmenter (or a thin tokenizer wrapper) turns off the Rust prepare path (`rust_corpus is None`), so for very large corpora you may want to keep the simple defaults and post-process the answer instead. A custom **answer** segmenter costs nothing at prepare time.
