---
type: advanced-guide
title: Multi-Span Evidence
description: How CitationConfig(multi_span_evidence=True) exposes non-contiguous evidence regions on a Citation via evidence_spans and exact_evidence, with gap merging, a max-spans limit whose behavior differs by backend path, and the legacy enclosing span kept for backward compatibility.
tags: [multi-span, evidence, citation-config, smith-waterman, match-blocks, exact-evidence, source-chunk, citation-alignment]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
  - id: openwiki-source-b1f252781b2a8b1f101b4564
    resource: repo://rust_core/src/citation_fast.rs
  - id: openwiki-source-5e3251d7fd54ced7f7fb97fd
    resource: repo://rust_core/src/lib.rs
  - id: openwiki-source-547a8756cc6b03449d99ed3f
    resource: repo://rust_core/src/prepared_corpus.rs
  - id: openwiki-source-8c2260658c1a4514202dea35
    resource: repo://rust_core/src/smith_waterman.rs
  - id: openwiki-source-0d7249770abeac51acffd6d9
    resource: repo://src/cite_right/__init__.py
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-565dc547e636f5aa89fb94bd
    resource: repo://src/cite_right/core/aligner_py.py
  - id: openwiki-source-edff227b75f84c03f46d0ad0
    resource: repo://src/cite_right/core/aligner_rust.py
  - id: openwiki-source-376cf838d701ccf9f40efc03
    resource: repo://src/cite_right/core/citation_config.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-32f69dac67cf7ab0d63041c2
    resource: repo://src/cite_right/core/results.py
  - id: openwiki-source-5efe25e83718d5c05dbced26
    resource: repo://src/cite_right/core/span_support.py
  - id: openwiki-source-81dc541c73d5fbfa6a7e1947
    resource: repo://tests/test_citations_multi_span.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Multi-Span Evidence

A standard `Citation` carries one contiguous evidence view: `char_start`, `char_end`, and `evidence` slice the source as a single region. When the answer is supported by content that lives in two or more separate places in the same source, that single enclosing span includes "bridge" text that the answer never actually matched. Multi-span evidence exposes the individual matched regions so highlighters, fact-checkers, and audit UIs can attribute precisely to what was matched.

The feature is off by default. Turn it on with `CitationConfig(multi_span_evidence=True)`.

## How It Fits The Pipeline

Multi-span evidence is a presentation layer on top of Smith-Waterman. The local aligner still produces a single best local alignment with one enclosing `token_start` / `token_end` window. When the aligner runs with `return_match_blocks=True`, it also returns the list of disjoint exact-match regions in the candidate passage (`Alignment.match_blocks`). `_alignment_to_evidence_spans` in `src/cite_right/citations.py` turns those match blocks into one or more `EvidenceSpan` objects, while the legacy `Citation.evidence` / `char_start` / `char_end` keep the enclosing slice for backward compatibility.

```mermaid
flowchart TD
    SW["Smith-Waterman with return_match_blocks"] --> MB["Alignment.match_blocks"]
    MB --> EX["Extract one span per match block"]
    EX --> MG["Merge spans when gap is within multi_span_merge_gap_chars"]
    MG --> CHK{"Post-merge count exceeds multi_span_max_spans"}
    CHK -- "no" --> OUT["Citation.evidence_spans"]
    CHK -- "yes on Python and legacy Rust JSON path" --> FB["Collapse to single enclosing span"]
    CHK -- "yes on PreparedCorpus fast path" --> TR["Truncate to first max_spans spans"]
    FB --> OUT
    TR --> OUT
```

The diagram shows the match-block to evidence-span flow, including the two different overflow behaviors described under [Max Spans And Fallback](#max-spans-and-fallback).

There are three integration paths that can produce a multi-span `Citation`, and they do not all handle the max-spans limit the same way:

- **PreparedCorpus fast path (default when a Rust corpus is prepared):** `PreparedCitationCorpus` built through the Rust prepare path, used with a `RustSmithWatermanAligner`, calls `PreparedCorpus.build_citations` in Rust. Multi-span extraction and merging happen inside Rust in `extract_evidence_spans_internal` (`rust_core/src/prepared_corpus.rs`).
- **Legacy Rust JSON path:** when the corpus fast path is not taken but a Rust aligner is in use, `_core.rust_build_citations_fast` (`rust_core/src/lib.rs`) runs `align_batch_with_match_blocks` and builds citations in `rust_core/src/citation_fast.rs`.
- **Python path:** the pure-Python aligner (`src/cite_right/core/aligner_py.py`) or the Rust aligner wrapper used through the normal aligner interface populates `Alignment.match_blocks`, and `_alignment_to_evidence_spans` in `src/cite_right/citations.py` converts them to `EvidenceSpan` objects.

## Enabling Multi-Span Evidence

```python
from cite_right import CitationConfig, SourceDocument, align_citations

answer = "The company increased revenue and reduced costs."
sources = [
    SourceDocument(
        id="report",
        text=(
            "In Q4, the company increased revenue by 15% through new product launches.\n"
            "Various cost reduction initiatives were implemented throughout the year.\n"
            "Operating costs were reduced by 8% compared to the previous quarter."
        ),
    )
]

config = CitationConfig(multi_span_evidence=True)
results = align_citations(answer, sources, config=config)
```

When the option is off, `Citation.evidence_spans` still carries a single-element list whose span matches the enclosing `evidence` field. When the option is on, the list has one entry per distinct matched region — but only when the alignment actually produced more than one disjoint match block. On the Python and legacy Rust JSON paths, `_alignment_to_evidence_spans` / `extract_evidence_spans` emit the multi-span form only when `multi_span_evidence` is on **and** there is more than one match block; a single match block (or no blocks) falls back to the single enclosing span.

## Reading The Spans

Each `EvidenceSpan` is a frozen Pydantic model with three fields, all expressed as half-open offsets in the source document (rebased through `SourceChunk` if needed):

- `char_start` and `char_end` — absolute offsets, inclusive start, exclusive end.
- `evidence` — the source substring, equivalent to `source.text[char_start:char_end]`.

```python
for result in results:
    for citation in result.citations:
        print(f"Source: {citation.source_id} ({len(citation.evidence_spans)} spans)")
        for span in citation.evidence_spans:
            print(f"  {span.char_start}:{span.char_end} -> {span.evidence!r}")
```

`Citation.exact_evidence` is a computed string that joins the ordered spans with `" ... "`. Use it for any UI that wants to show the matched regions inline without the bridge text. `Citation.evidence` is the legacy enclosing slice, and `assert source.text[citation.char_start:citation.char_end] == citation.evidence` still holds on the paths that keep the enclosing span (see the PreparedCorpus caveat under [Max Spans And Fallback](#max-spans-and-fallback)).

```python
# enclosing slice (legacy)
print(citation.evidence)

# matched regions only, joined with " ... "
print(citation.exact_evidence)

# individual regions
for span in citation.evidence_spans:
    print(span.evidence)
```

## Backward Compatibility

The legacy `evidence` / `char_start` / `char_end` fields stay a contiguous enclosing span on the Python and legacy Rust JSON paths. After chunk rebasing, `source.text[citation.char_start:citation.char_end] == citation.evidence` still holds exactly as in single-span mode. The new fields are additive:

- `citation.evidence_spans` — list of `EvidenceSpan`, one per matched region.
- `citation.exact_evidence` — `" ... "`-joined `evidence` from those spans, sorted by `(char_start, char_end)`.

For precise attribution, prefer `evidence_spans` or `exact_evidence`. Tracing, highlighting, and attribution-oriented consumers should not over-attribute bridge text by relying on the legacy `evidence` field when multi-span is on. Applications that do not need that granularity can keep using `evidence` unchanged, including code that does the half-open offset assertion above.

When `multi_span_evidence=False` (the default), `evidence_spans` contains exactly one span equal to the enclosing slice, and `exact_evidence` equals `evidence`.

## Gap Merging

Adjacent or near-adjacent match regions are merged before they leave the pipeline. The `multi_span_merge_gap_chars` knob sets the maximum gap, in source characters, between two regions that should be combined into one. On the Python and legacy Rust JSON paths, `merge_gap_chars <= 0` disables merging, so every disjoint match becomes its own span.

```python
config = CitationConfig(
    multi_span_evidence=True,
    multi_span_merge_gap_chars=30,
)
```

The default `multi_span_merge_gap_chars` is **16**. With a 16-character gap, two evidence regions separated by short connector text or punctuation combine into one span. Regions separated by more than 16 characters stay distinct. Set this higher if the source is heavy with sentence-joining connectors; set it to `0` if you want every disjoint match to be its own span for audit-style display.

Path note: the PreparedCorpus fast path merges with `gap <= merge_gap_chars as usize`. A value of `0` there still merges blocks whose character gap is `0`, and a negative value casts to a very large `usize`, which effectively merges everything. The Python and legacy JSON paths treat `<= 0` as "no merging" instead.

## Max Spans And Fallback

Even after merging, a single citation can carry many spans if the candidate passage is very fragmented. The `multi_span_max_spans` knob caps how many spans a single citation is allowed to expose (default **5**). What happens when the post-merge count exceeds the cap depends on the path:

- **Python path and legacy Rust JSON path — collapse to one span.** `_extract_multi_span_evidence` returns no spans when the merged count exceeds a positive `multi_span_max_spans`, and `_alignment_to_evidence_spans` then falls back to the single enclosing span. The Rust equivalent in `citation_fast.rs` returns `None` from `extract_multi_span_evidence`, and `extract_evidence_spans` falls back to `extract_single_span_evidence`. In both cases `evidence_spans` becomes a one-element list equal to the enclosing span and `exact_evidence` equals `evidence`. The `Citation` itself is kept — this is covered by `test_align_citations_multi_span_max_spans_falls_back_to_contiguous_span`, which asserts the status stays `"supported"`, `retrieval_support` stays empty, and the single span equals the enclosing evidence.
- **PreparedCorpus fast path — truncate, do not collapse.** `extract_evidence_spans_internal` in `rust_core/src/prepared_corpus.rs` calls `spans.truncate(max_spans)` when the merged list is too long. The citation keeps only the first `max_spans` spans, so `exact_evidence` drops the later regions, and because the enclosing `char_start` / `char_end` / `evidence` are derived from the first and last *remaining* spans, the legacy slice narrows to end at the last retained span instead of covering the full alignment window. With `multi_span_max_spans=0` the truncation empties the list, the extractor returns `None`, and that candidate produces no citation at all on this path.

```python
config = CitationConfig(
    multi_span_evidence=True,
    multi_span_max_spans=3,  # Python/legacy: >3 regions collapse to one span.
                             # PreparedCorpus: only the first 3 spans are kept.
)
```

Until the PreparedCorpus path is aligned with the collapse behavior, treat `multi_span_max_spans` as path-dependent: if you rely on the collapse-to-enclosing-span guarantee (and on `exact_evidence == evidence` after overflow), either use the Python or legacy Rust path, or keep the cap high enough that overflow does not occur.

## When It Helps

Multi-span evidence is most useful when the answer stitches together facts from non-adjacent regions of the same source document.

- **Compound claims.** A claim that says "X increased Y and reduced Z" when one paragraph covers Y and a different paragraph covers Z. Multi-span evidence exposes both regions separately.
- **Scattered entity references.** A name, role, or numeric fact that appears in one sentence and is referenced again several sentences later. The spans let you see both the entity's introduction and the matching predicate.
- **Audit and fact-check UIs.** Reviewers want to see exactly which tokens supported the claim, not a slice that includes the connective text in between.
- **Document review tools.** A reviewer clicking a citation expects to land on each region, not on the whole enclosing paragraph.

## When It Is Not Necessary

- **Single contiguous matches.** A claim that quotes a single sentence in the source. The legacy `evidence` field is already a single span and the multi-span machinery adds nothing.
- **High-throughput pipelines that only need a status.** If downstream code only reads `SpanCitations.status` and `citation.evidence` for display, leave `multi_span_evidence=False` to avoid running the extra match-block traceback. The aligner runs `return_match_blocks=True` only when the option is on.
- **Short sources.** A source that is one or two sentences long cannot produce disjoint match regions through the alignment windowing defaults. The single-span view is already precise.

## Components And Debugging

`Citation.components` carries two fields that are useful for detecting multi-span behavior, exposed regardless of whether the flag is set (they are set by `_build_citation` in `src/cite_right/citations.py` and by both Rust citation builders):

- `num_evidence_spans` — count of spans after merging and after any fallback collapse (or after truncation on the PreparedCorpus path).
- `evidence_chars_total` — sum of `span.char_end - span.char_start` across the spans actually present in `evidence_spans`.

These let you detect, without iterating the spans, whether the citation actually exposed multiple regions or collapsed to a single one. They are also convenient in tests and metrics where you want to assert multi-span behavior without relying on the underlying span objects.

## How Status Interacts

Status is decided by `citation_status_reason` in `src/cite_right/core/span_support.py`, applied to the best-ranked (primary) citation by `_classify_and_limit_citations`: no citation means `"no_candidate"` (`"unsupported"`); a fired contradiction check means `"contradiction"` (`"partial"`); otherwise `answer_coverage >= supported_answer_coverage` (plus full `content_coverage` when term aliases are configured) means `"supported"`, and anything else is `"below_coverage"` (`"partial"`). The number of evidence spans is never consulted, so multi-span does not change status and does not promote a passage that failed to localize into a `Citation` — such a passage stays a `RetrievalSupport`. The max-spans collapse on the Python and legacy paths likewise leaves status untouched.

## SourceChunk And Offset Rebasing

`SourceChunk` lets you pass a pre-chunked excerpt with offsets that point back to the original document. Multi-span evidence respects that rebasing: every `EvidenceSpan.char_start` and `EvidenceSpan.char_end` is in the parent document's coordinate system, not the chunk-local one. When `SourceChunk.document_text` is provided, the spans can be re-sliced directly from the parent text; otherwise the chunk-local text is sliced with `base_doc_offset` subtracted.

```python
from cite_right import SourceChunk, CitationConfig, align_citations

chunk = SourceChunk(
    source_id="report",
    text="Revenue grew 15%.\n\nCosts dropped 8%.",
    doc_char_start=100,
    doc_char_end=140,
    document_text=full_report_text,  # optional, enables direct reslicing
)

config = CitationConfig(multi_span_evidence=True, multi_span_merge_gap_chars=0)
results = align_citations(answer, [chunk], config=config)

for citation in results[0].citations:
    for span in citation.evidence_spans:
        # span offsets are into full_report_text
        assert full_report_text[span.char_start:span.char_end] == span.evidence
```

## Backend Parity

At the aligner level, the Python and Rust backends produce identical `match_blocks`: Python populates them through `_consolidate_match_blocks` on the detailed traceback in `src/cite_right/core/aligner_py.py`, and Rust populates them through `smith_waterman_match_blocks` / `align_batch_with_match_blocks` in `rust_core/src/smith_waterman.rs`, exposed to Python as `align_pair_blocks_details` and `align_batch_blocks_details` in `rust_core/src/lib.rs`. The parity test `test_align_citations_multi_span_python_and_rust_backends_match` (guarded by `requires_rust_blocks`) asserts end-to-end equality for a basic two-region case, and `test_rust_align_pair_blocks_details_matches_python_blocks` asserts the blocks themselves match.

End-to-end parity does **not** currently extend to the max-spans overflow case or to negative `multi_span_merge_gap_chars`, because the PreparedCorpus fast path truncates instead of collapsing (and casts the gap to `usize`) while the Python and legacy Rust JSON paths collapse and disable merging. The existing tests exercise the overflow collapse only on the Python backend (`backend="python"`), so the truncation divergence is not covered by a failing parity test today.

The Rust aligner wrapper raises at construction time if the compiled extension does not expose `align_pair_blocks_details` / `align_batch_blocks_details`, so a mismatched extension fails fast rather than producing silently empty `evidence_spans`. This check applies to the wrapper-based paths; the PreparedCorpus fast path calls Rust directly.

Rust prepare is independent of the multi-span flag: `PreparedCitationCorpus.from_sources` uses the Rust prepare path (`rust_tokenize_and_prepare`) only when the tokenizer and segmenter are the default `SimpleTokenizer` / `SimpleSegmenter`, and prepare takes no multi-span arguments. The same prepared corpus can be reused across answers and across `multi_span_evidence` settings; multi-span extraction is a per-alignment step in `build_citations`, not a per-corpus step.

## Configuration Reference

The three `CitationConfig` fields that control this feature live next to the rest of the citation tuning knobs. All three are off by default in the sense that the feature is opt-in, and the two numeric knobs take their documented defaults when the feature is on:

| Field | Default | Effect |
|-------|---------|--------|
| `multi_span_evidence` | `False` | Master switch. When off, every `Citation.evidence_spans` is a one-element list equal to the enclosing slice. |
| `multi_span_merge_gap_chars` | `16` | Maximum source-character gap between two match regions before they are merged into one span. `<= 0` disables merging on the Python and legacy Rust paths; see the PreparedCorpus note above. |
| `multi_span_max_spans` | `5` | Maximum number of spans per citation after merging. If exceeded, Python and the legacy Rust path fall back to a single contiguous span; the PreparedCorpus path keeps only the first `multi_span_max_spans` spans. |

For the wider context on how multi-span evidence slots into scoring, candidate selection, and the rest of the configuration, see [Citation Config](../configuration/citation-config.md) and [Citation Alignment](../concepts/citation-alignment.md). For the alignment stage that produces the match blocks, see [How It Works](../concepts/how-it-works.md). For the Rust extension entry points, see [Rust Acceleration](rust-acceleration.md).
