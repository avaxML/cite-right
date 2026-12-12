---
type: configuration
title: Segmenters
description: Sentence and answer segmenter options for the citation alignment pipeline — SimpleSegmenter / SimpleAnswerSegmenter defaults, SpacySegmenter / SpacyAnswerSegmenter, and PySBDSegmenter. How the source segmenter (but not the answer segmenter) gates the Rust prepare path, when the lexical fallback is forced, and where the Rust simple segmenter diverges from the Python one.
tags: [configuration, segmenter, simple-segmenter, spacy-segmenter, pysbd-segmenter, answer-segmenter, simple-answer-segmenter, spacy-answer-segmenter, paragraph, sentence, clause, passage-window, lexical-fallback, inverted-index, rust-prepare, split-on-newlines, use-rust]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-f762c80deee345dbca7f4201
    resource: repo://rust_core/src/prepare.rs
  - id: openwiki-source-0d7249770abeac51acffd6d9
    resource: repo://src/cite_right/__init__.py
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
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
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Segmenters

Segmenters split text into the units the alignment pipeline operates on, and the two sides are not interchangeable. There are two interfaces, both `runtime_checkable` `Protocol`s in `src/cite_right/core/interfaces.py`:

- `Segmenter` for source text. `segment(text) -> list[Segment]` returns segments with `text`, `doc_char_start`, and `doc_char_end` — absolute 0-based half-open offsets in the document.
- `AnswerSegmenter` for the answer. `segment(text) -> list[AnswerSpan]` returns spans with `text`, `char_start`, `char_end`, `kind` (`"sentence"`, `"clause"`, or `"paragraph"`), `paragraph_index`, and `sentence_index` — offsets in the answer string.

The defaults are constructed independently on each side: `PreparedCitationCorpus.from_sources` substitutes a `SimpleSegmenter()` when no `source_segmenter` is passed, and `PreparedCitationCorpus.align` substitutes a `SimpleAnswerSegmenter()` when no `answer_segmenter` is passed. `align_citations` forwards `source_segmenter` to `from_sources` and `answer_segmenter` to `corpus.align`. Note that `from_sources` has no `answer_segmenter` parameter at all — the answer segmenter is only applied at align time, which matters for the Rust gate below.

| Role | Default | Built-in alternatives | Set where |
|------|---------|----------------------|-----------|
| Source | `SimpleSegmenter` | `SpacySegmenter`, `PySBDSegmenter`, custom | `align_citations(source_segmenter=...)`, `PreparedCitationCorpus.from_sources(source_segmenter=...)` |
| Answer | `SimpleAnswerSegmenter` | `SpacyAnswerSegmenter`, custom | `align_citations(answer_segmenter=...)`, `corpus.align(answer_segmenter=...)` |

One import trap: `SimpleSegmenter` and `SimpleAnswerSegmenter` are **not** re-exported from the `cite_right` top level (the top-level segmenter exports are `PySBDSegmenter`, `SpacyAnswerSegmenter`, and `SpacySegmenter`), and neither are the protocols. Import the defaults from their submodules and the protocols from `cite_right.core.interfaces`:

```python
from cite_right.core.interfaces import AnswerSegmenter, Segmenter
from cite_right.text.answer_segmenter import SimpleAnswerSegmenter
from cite_right.text.segmenter_simple import SimpleSegmenter
```

This page covers the four built-in segmenters and what changes when you swap one in. For the passage-window knobs that control how segments group into candidates, see [Citation Config](./citation-config.md). For the index-first path that depends on the segmenter choice, see [How It Works](../concepts/how-it-works.md). For the tokenizer half of the same Rust gate, see [Tokenizers](./tokenizers.md).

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

# spaCy clause splitting on the answer; SpacySegmenter always clause-splits sources too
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

`SimpleSegmenter` is a rule-based sentence splitter. It walks the text and cuts on `.`, `?`, or `!` when followed by whitespace (or at end of text), consuming a run of trailing `.!?` characters as one boundary; on `;`; and on `\n` when `split_on_newlines=True` (the default). The abbreviation list is small (`dr`, `mr`, `mrs`, `ms`, `prof`, `sr`, `jr`, `st`, `vs`, `etc`, `e.g`, `i.e`) plus any all-single-letter initial pattern such as `U.S.`. Because a period only cuts when whitespace follows, decimals like `19.99` and dots inside URLs do not split. Segments are whitespace-trimmed, and `text[seg.doc_char_start:seg.doc_char_end] == seg.text` by construction. It needs no model and runs in a single pass.

`SimpleAnswerSegmenter` is the answer-side wrapper. It first splits the answer into paragraphs on two-or-more consecutive line breaks (the regex `\n[ \t]*\n+`, so a blank line may contain spaces or tabs), then runs `SimpleSegmenter(split_on_newlines=False)` on each paragraph so a single line break inside a paragraph is not a sentence cut. The output is `AnswerSpan` objects with `kind="sentence"`, the paragraph's `paragraph_index`, and a global `sentence_index` counted across paragraphs.

```python
from cite_right.text.answer_segmenter import SimpleAnswerSegmenter
from cite_right.text.segmenter_simple import SimpleSegmenter

source_segmenter = SimpleSegmenter()            # default; cuts on \n
source_segmenter = SimpleSegmenter(split_on_newlines=False)  # sentence-only

answer_segmenter = SimpleAnswerSegmenter()      # default
```

Because both are the defaults, calling `align_citations(answer, sources)` with no segmenter arguments uses them — with one caveat about which implementation actually segments the sources, next.

### The Rust Mirror Is Not Identical

The Rust prepare path does not call your `SimpleSegmenter` instance. `_from_sources_rust` passes only the source texts, the window size/stride, and the tokenizer's normalization flags to `rust_tokenize_and_prepare`, and the Rust side segments each source with its own `prepare::simple_segment`. That Rust segmenter is a narrower approximation of the Python rules:

- It cuts only on `.`, `!`, or `?` followed by whitespace or end-of-text. It never cuts on `;` or `\n`.
- Its abbreviation guard is only "period preceded by an uppercase letter", so `Dr.` and `Mr.` **do** split in Rust even though the Python splitter's abbreviation list protects them.

Two consequences follow. First, `split_on_newlines=False` is silently ignored on sources whenever the Rust prepare path runs: the gate is `isinstance(source_segmenter, SimpleSegmenter)`, and the flag is never read on that path, so semicolon/newline-separated sources segment differently than the same instance would in Python. Second, subclassing `SimpleSegmenter` and overriding `segment()` has no effect on sources under Rust prepare, because the instance's method is never called there. The answer side is unaffected — `SimpleAnswerSegmenter` always runs its Python logic at align time.

If you need the exact Python boundaries on sources, build the corpus with `PreparedCitationCorpus.from_sources(..., use_rust=False)`, which forces the Python prepare path and actually calls your segmenter. `align_citations` does not expose `use_rust`, so for a one-shot call the equivalent is to build such a corpus yourself and call `corpus.align(answer)`.

## SpacySegmenter And SpacyAnswerSegmenter

`SpacySegmenter` and `SpacyAnswerSegmenter` wrap a spaCy language model (default `en_core_web_sm`). They require the `spacy` extra and the model itself. Install both before importing:

```bash
pip install "cite-right[spacy]==0.5.0"
python -m spacy download en_core_web_sm
```

The constructor raises `RuntimeError` if `spacy` is not importable ("spaCy is not installed. Install with 'cite-right[spacy]'.") or if the named model is not installed. Pass `model="..."` to use a different spaCy pipeline. Each constructor calls `spacy.load(model)`, so construct one instance and reuse it across calls.

The two classes are asymmetric in clause behavior:

- `SpacySegmenter` (source side) has **no** clause flag — its constructor accepts only `model`, and `segment()` always runs every sentence through `_split_sentence`. After spaCy sentence detection, `_split_sentence` walks the dependency parse for coordinating-conjunction tokens (`and`, `or`, `but` with dependency label `cc`) and cuts at a conjunction only when its head is a `VERB`, `AUX`, or `ADJ` (directly, through a `conj` dependent of the root, or as `ROOT`) and the conjunction sits strictly inside the sentence. Lists like `"Apples, oranges, and pears are tasty."` therefore stay as one segment, while `"Apple revenue is up and stocks are down."` becomes two segments. The conjunction token itself is dropped from both pieces.
- `SpacyAnswerSegmenter` (answer side) splits paragraphs on two-or-more line breaks, runs spaCy per paragraph, and gates the same `_split_sentence` helper behind `split_clauses=False` (the default). With `split_clauses=False` it emits one `AnswerSpan` with `kind="sentence"` per spaCy sentence. With `split_clauses=True` it emits every piece returned by `_split_sentence` with `kind="clause"` — including a sentence that produced a single unsplit piece, which still gets `kind="clause"`. The `sentence_index` is a single counter incremented per emitted span, clauses included.

```python
from cite_right import SpacyAnswerSegmenter, SpacySegmenter

source_segmenter = SpacySegmenter()                       # always sentence + clause
source_segmenter = SpacySegmenter(model="en_core_web_md") # different model

answer_segmenter = SpacyAnswerSegmenter()                         # sentence
answer_segmenter = SpacyAnswerSegmenter(split_clauses=True)       # clause
answer_segmenter = SpacyAnswerSegmenter(model="en_core_web_md")
```

Source-side spaCy forces the Python prepare path (it is not a `SimpleSegmenter` instance); answer-side spaCy alone does not, as explained under [How Segmenter Choice Selects The Prepare Path](#how-segmenter-choice-selects-the-prepare-path).

## PySBDSegmenter

`PySBDSegmenter` is a rule-based sentence segmenter built on pySBD (Python Sentence Boundary Disambiguation). It handles abbreviations, URLs, emails, decimal numbers, and other edge cases that a simple rule-based splitter gets wrong. It is significantly faster than spaCy while staying rule-based, and it does not need a language model download.

Install the extra before importing:

```bash
pip install "cite-right[pysbd]==0.5.0"
```

`PySBDSegmenter` implements only the source-side `Segmenter` protocol: its `segment()` returns `Segment` objects, not `AnswerSpan`s, and there is no built-in answer-side counterpart. Do not pass it as `answer_segmenter` — the align step expects `AnswerSpan` fields (`char_start`, `char_end`, `kind`) that `Segment` does not have. Pair it with `SimpleAnswerSegmenter` or `SpacyAnswerSegmenter` on the answer side. The constructor raises `RuntimeError` if `pysbd` is not installed.

The constructor takes `language` (default `"en"`) and `clean` (default `False`). `clean=False` preserves the original text offsets, so each returned `Segment` is re-locatable in the input string. With `clean=True`, pySBD pre-normalizes the text before segmenting; the wrapper then re-locates each returned sentence in the original text with `find()` and silently drops any sentence it cannot relocate. Leave `clean=False` unless you have a specific reason to enable it.

Segmentation is wrapped in a module-level `lru_cache(maxsize=2000)` keyed on `(text, language, clean)`, shared across instances, so repeated calls with the same text and configuration are effectively free.

```python
from cite_right import PySBDSegmenter

source_segmenter = PySBDSegmenter()                  # English
source_segmenter = PySBDSegmenter(language="de")     # German rules
```

Use `PySBDSegmenter` when you want better sentence boundaries than `SimpleSegmenter` without paying the spaCy load cost.

## How Segmenter Choice Selects The Prepare Path

The Rust prepare path in `PreparedCitationCorpus.from_sources` runs only when **all** of these hold:

1. `use_rust=True` (the default on `from_sources`),
2. the Rust extension is importable (`RUST_PREPARE_AVAILABLE`), and
3. `isinstance(tokenizer, SimpleTokenizer)` **and** `isinstance(source_segmenter, SimpleSegmenter)`.

If the Rust prepare call itself raises, the exception is caught, a warning is printed to stderr, and `from_sources` falls back to the Python path. The answer segmenter plays no part in this gate: it is not a `from_sources` parameter and is only consulted in `align()`. So `SpacyAnswerSegmenter(split_clauses=True)` with default sources keeps the Rust prepare path and changes only answer granularity, while any non-`SimpleSegmenter` source segmenter (spaCy, pySBD, custom) forces Python preparation.

```mermaid
flowchart TD
    A["PreparedCitationCorpus.from_sources"] --> B{"use_rust and Rust extension available"}
    B -->|"no"| PY["Python prepare with supplied segmenter"]
    B -->|"yes"| C{"SimpleTokenizer and SimpleSegmenter instances"}
    C -->|"yes"| RU["Rust prepare, index inside rust_corpus"]
    C -->|"no"| PY
    PY --> SEL["Lexical prefilter over Candidate.token_set"]
    RU --> IDX["Index intersect seeds"]
    IDX -->|"no hits"| SEL
    SEL --> SW["Aligner localizes evidence offsets"]
    IDX --> SW
```

The diagram shows prepare-path selection: the source segmenter and tokenizer decide Rust vs. Python preparation, while evidence localization runs either way.

On the Python path, `from_sources` builds passages with the supplied segmenter (`build_source_passages` → `generate_passages`), tokenizes each source once and slices tokens into per-passage `Candidate`s with populated `token_ids`/`token_spans`/`token_set`, computes IDF, and leaves `inverted_index=None` and `rust_corpus=None`. On the Rust path the Python-side candidates are lightweight shells with empty token data fetched on demand from `rust_corpus` — and `inverted_index` is **also** `None` there, because the index lives inside the Rust corpus object. (The legacy `inverted_index` branch in `_select_candidates` is only reachable with a manually constructed corpus; neither constructor path populates it.)

Candidate selection then branches in `_select_candidates`. With term-alias retrieval active it seeds from alias lexical scores. With a `rust_corpus` it queries the Rust index for conjunctive seeds and backfills their lexical scores, falling back to the lexical prefilter if the index finds nothing. Otherwise — the path a custom source segmenter lands on — it uses the lexical prefilter alone: `_initial_lexical_scores` computes an IDF-weighted overlap (`sum(idf[overlap]) / sum(idf[answer_set])`) over each `Candidate.token_set`, and `_add_lexical_candidates` keeps the top `max_candidates_lexical`. Embedding extras from `_add_embedding_candidates` are added on top in all branches when an embedder is configured.

Either way, selection only chooses windows. The aligner still runs on every selected candidate, and its token range is rebased through passage and chunk offsets into `Citation.char_start` / `char_end` — the prepare path changes how candidates are built and picked, not how evidence is localized.

```python
from cite_right import PreparedCitationCorpus, PySBDSegmenter

# Non-default source segmenter: Python prepare, inverted_index=None, rust_corpus=None
corpus = PreparedCitationCorpus.from_sources(
    sources,
    source_segmenter=PySBDSegmenter(),
)
```

## Passage Windows

Segmenter output feeds `generate_passages` in `src/cite_right/text/passage.py` on the Python path (the Rust path uses an equivalent `generate_passages` in `rust_core/src/prepare.rs` over Rust-computed segments). A `Passage` is a window of `window_size_sentences` consecutive **segments** sliding by `window_stride_sentences` segments — the knobs count segments, whatever granularity your segmenter emits. Default `window_size_sentences=1` and `window_stride_sentences=1` mean each segment is its own window. Larger windows group segments for cross-segment alignment, at the cost of more candidates; stride larger than `1` skips windows and trades recall for speed.

A finer-grained segmenter (clauses from spaCy) produces more passages per source. With the default window size of 1, more segments means more candidates and more alignments. If a non-default segmenter produces many more segments than `SimpleSegmenter` would, consider `CitationConfig(window_size_sentences=2, window_stride_sentences=1)` to group them back into pairs, or `CitationConfig.fast()` to cap the candidate pool. See [Citation Config](./citation-config.md) for the full knob list.

## Custom Segmenters

Any class that implements `segment(text) -> list[Segment]` conforms to the `Segmenter` protocol, and any class that implements `segment(text) -> list[AnswerSpan]` conforms to the `AnswerSegmenter` protocol. Both are `runtime_checkable` `Protocol`s, so `isinstance(obj, Segmenter)` works as a sanity check — but note `runtime_checkable` only verifies that a `segment` method exists, not its behavior.

The contract your implementation must uphold:

- Offsets are absolute, 0-based, and half-open, and the segment text must re-slice from the input: `text[seg.doc_char_start:seg.doc_char_end] == seg.text` for sources, and `answer[span.char_start:span.char_end] == span.text` for answers. The pipeline relies on this to keep `Citation.char_start` / `Citation.char_end` rebasable onto the source after chunk rebasing.
- Segments should be in document order and non-overlapping: passage windows take the first segment's start and the last segment's end, and token slicing assumes increasing offsets.
- For answer spans, `kind` must be `"sentence"`, `"clause"`, or `"paragraph"`, and `paragraph_index` / `sentence_index` should count consistently across the answer.

A custom **source** segmenter takes the Python prepare path described above (`inverted_index=None`, `rust_corpus=None`, lexical-prefilter selection), because it is not a `SimpleSegmenter` instance — with the trap that a *subclass* of `SimpleSegmenter` passes the `isinstance` gate and then has its override ignored by Rust prepare. A custom **answer** segmenter has no prepare-path effect at all; it only changes how the answer is split at align time. The public API is unchanged either way: pass the segmenter to `align_citations`, `PreparedCitationCorpus.from_sources` (source side), or `corpus.align` (answer side).

```python
from cite_right import Segment, align_citations
from cite_right.core.interfaces import Segmenter


class RegexSegmenter:
    def segment(self, text: str) -> list[Segment]:
        # Return Segment objects with absolute 0-based half-open offsets
        # that re-slice to seg.text, in document order.
        ...


results = align_citations(answer, sources, source_segmenter=RegexSegmenter())
```

## Choosing A Segmenter

Reach for the simple defaults unless you have a concrete reason to change. Both `SimpleSegmenter` and `SimpleAnswerSegmenter` are dependency-free, fast, and keep the Rust prepare path on — bearing in mind that on that path the *source* boundaries come from the narrower Rust segmenter, not the Python rules.

Reach for `SpacyAnswerSegmenter(split_clauses=True)` when a compound answer sentence should produce one citation per clause. This is the cheap spaCy swap: the answer side never gated Rust prepare, so only answer granularity changes. Source-side `SpacySegmenter` is the expensive swap — it always clause-splits (there is no opt-out flag) and it forces the Python prepare path with lexical candidate selection, in exchange for clause-level source passages for long source sentences.

Reach for `PySBDSegmenter` when you want better sentence boundaries than the simple rule-based splitter without the spaCy load cost. It is well suited to source text that mixes URLs, decimals, and abbreviations. It is source-side only; pair it with `SimpleAnswerSegmenter` on the answer.

Reach for a custom segmenter when the built-in rules do not fit your domain (legal, scientific, multilingual) and you need full control. Remember the asymmetry: a custom source segmenter turns off Rust prepare on the corpus, so for very large corpora you may prefer the defaults there and customize only the answer side, which is free.

## Tests

The focused coverage lives in three files. `tests/test_segmenter.py` pins Simple and pySBD offsets (including that every segment re-slices to its text), spaCy clause splitting vs. no-split comma lists, and pySBD abbreviation/URL/number handling. `tests/test_citations_spacy.py` verifies end-to-end that `SpacyAnswerSegmenter(split_clauses=True)` yields one citation per clause and that list sentences stay whole. `tests/test_optional_dependencies.py` checks that the spaCy and pySBD constructors raise their `RuntimeError` import guards when the extras are absent.
