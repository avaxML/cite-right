---
type: advanced-guide
title: Multi-Span Evidence
description: How CitationConfig(multi_span_evidence=True) exposes non-contiguous evidence regions on a Citation via evidence_spans, with gap merging, a max-spans cap, and route-dependent fallback on the prepared-corpus Rust path.
tags: [multi-span, evidence, citation-config, smith-waterman, match-blocks, exact-evidence, source-chunk, citation-alignment]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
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
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# Multi-Span Evidence

A standard `Citation` carries one contiguous evidence view: `char_start`, `char_end`, and `evidence` slice the source as a single region. When the answer is supported by content that lives in two or more separate places in the same source, that single enclosing span includes "bridge" text that the answer never actually matched. Multi-span evidence exposes the individual matched regions so highlighters, fact-checkers, and audit UIs can attribute precisely to what was matched.

The feature is off by default. Turn it on with `CitationConfig(multi_span_evidence=True)`.

## How It Fits The Pipeline

Multi-span evidence is a presentation layer on top of Smith-Waterman. The local aligner still produces a single best local alignment with one enclosing `token_start` / `token_end` window. When the aligner runs with `return_match_blocks=True`, it also returns the list of disjoint exact-match regions in the candidate passage (`Alignment.match_blocks`). The Python path in `src/cite_right/citations.py` (`_alignment_to_evidence_spans`, `_extract_multi_span_evidence`, `_merge_evidence_spans`) then turns those match blocks into one or more `EvidenceSpan` objects, while the legacy `Citation.evidence` / `char_start` / `char_end` keep the enclosing slice for backward compatibility.

```mermaid
flowchart TD
    SW["Smith-Waterman with return_match_blocks=True"]
    MB["alignment.match_blocks in candidate tokens"]
    EX["_extract_multi_span_evidence in Python"]
    MG["merge by gap, at most multi_span_merge_gap_chars"]
    CHK{"spans exceed multi_span_max_spans?"}
    FB["fallback to single contiguous span, Python and legacy Rust"]
    TRUNC["truncate to first spans, prepared-corpus Rust only"]
    OUT["Citation.evidence_spans"]
    LEG["Citation.evidence and char_start/char_end stay enclosing"]
    SW --> MB
    MB --> EX
    EX --> MG
    MG --> CHK
    CHK -- "no" --> OUT
    CHK -- "yes" --> FB
    FB --> OUT
    CHK -- "prepared-corpus over cap" --> TRUNC
    TRUNC --> OUT
    EX --> LEG
```

*One traceback produces disjoint match blocks; the max-spans cap then collapses to one enclosing span on most routes, but truncates on the prepared-corpus Rust route.*

Turning the flag on also switches the aligner to its detailed traceback: `_default_aligner` passes `return_match_blocks=cfg.multi_span_evidence` for the Python, Rust, and auto-fallback constructors, so the match-block work runs only when multi-span is requested. The Rust aligner fails fast at construction time when `return_match_blocks=True` but the extension lacks `align_pair_blocks_details` or `align_batch_blocks_details`, rather than silently returning empty spans. There are three Rust routes that can build a citation — the prepared-corpus fast path (`PreparedCorpus.build_citations` in `rust_core/src/prepared_corpus.rs`), the legacy JSON fast path (`rust_build_citations_fast`, through `rust_core/src/citation_fast.rs`), and the per-alignment Rust aligner (`align_pair_blocks_details` / `align_batch_blocks_details` in `rust_core/src/lib.rs`) feeding the Python builder — and they do not all handle the max-spans cap the same way. See [Max Spans And Fallback](#max-spans-and-fallback) and [Backend Parity](#backend-parity).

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

When the option is off, `Citation.evidence_spans` still carries a single-element list whose span matches the enclosing `evidence` field. When the option is on, the list has one entry per distinct matched region.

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

`Citation.exact_evidence` is a computed string that joins the ordered spans with `" ... "`. Use it for any UI that wants to show the matched regions inline without the bridge text. `Citation.evidence` is the legacy enclosing slice and is what `assert source.text[citation.char_start:citation.char_end] == citation.evidence` is still guaranteed to hold against.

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

The legacy `evidence` / `char_start` / `char_end` fields stay a contiguous enclosing span. After chunk rebasing, `source.text[citation.char_start:citation.char_end] == citation.evidence` still holds exactly as in single-span mode. The new fields are additive:

- `citation.evidence_spans` — list of `EvidenceSpan`, one per matched region.
- `citation.exact_evidence` — `" ... "`-joined `evidence` from those spans, sorted by `(char_start, char_end)`.

For precise attribution, prefer `evidence_spans` or `exact_evidence`. Tracing, highlighting, and attribution-oriented consumers should not over-attribute bridge text by relying on the legacy `evidence` field when multi-span is on. Applications that do not need that granularity can keep using `evidence` unchanged, including code that does the half-open offset assertion above.

When `multi_span_evidence=False` (the default), `evidence_spans` contains exactly one span equal to the enclosing slice, and `exact_evidence` equals `evidence`.

## Gap Merging

Adjacent or near-adjacent match regions are merged before they leave the pipeline. The `multi_span_merge_gap_chars` knob sets the maximum gap, in source characters, between two regions that should be combined into one. `merge_gap_chars <= 0` disables merging, so every disjoint match becomes its own span.

```python
config = CitationConfig(
    multi_span_evidence=True,
    multi_span_merge_gap_chars=30,
)
```

The default `multi_span_merge_gap_chars` is **16**. With a 16-character gap, two evidence regions separated by short connector text or punctuation combine into one span. Regions separated by more than 16 characters stay distinct. Set this higher if the source is heavy with sentence-joining connectors; set it to `0` if you want every disjoint match to be its own span for audit-style display.

## Max Spans And Fallback

Even after merging, a single citation can carry many spans if the candidate passage is very fragmented. The `multi_span_max_spans` knob caps how many spans a single citation is allowed to expose. On most routes, when the post-merge count exceeds that cap the citation falls back to the legacy single contiguous slice: `evidence_spans` becomes a single-element list equal to the enclosing span, and `exact_evidence` equals `evidence`.

```python
config = CitationConfig(
    multi_span_evidence=True,
    multi_span_max_spans=3,  # if more than 3 regions match, collapse to one
)
```

The default is `5`. Setting it lower makes the citation UI simpler at the cost of losing the per-region breakdown. The fallback is automatic; there is no warning or status change. Status (`"supported"`, `"partial"`, `"unsupported"`) is computed from the same best-citation path either way, and the fallback still produces a real `Citation` rather than dropping to `retrieval_support`.

One route diverges. The prepared-corpus Rust fast path — the default route when the Rust extension is present, the corpus was prepared with the default `SimpleTokenizer` + `SimpleSegmenter`, and the aligner is a `RustSmithWatermanAligner` — does not collapse over-cap spans to one enclosing span. In `extract_evidence_spans_internal` (`rust_core/src/prepared_corpus.rs`) it keeps only the first `multi_span_max_spans` merged spans (`spans.truncate(max_spans)`), drops the rest, and then derives the enclosing `char_start` / `char_end` / `evidence` from that truncated list. The Python builder and the legacy JSON Rust builder (`rust_core/src/citation_fast.rs`, where `extract_multi_span_evidence` returns `None` and the caller falls through to the single enclosing span) both fall back instead. So for an over-cap fragmented match, the default prepared-corpus configuration loses trailing regions and narrows the legacy enclosing slice — a real behavioral difference from the documented fallback, not just an internal detail. There is no test coverage for the over-cap case on the prepared-corpus route: `tests/test_citations_multi_span.py` exercises the fallback only on the Python backend. Treat `multi_span_max_spans` on the default Rust path as a truncation cap, and pin backends explicitly if you need the collapse semantics to be reproducible.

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

`Citation.components` carries two fields that are useful when multi-span is on, populated by every builder route regardless of whether the flag is set:

- `num_evidence_spans` — count of spans after merging and after whatever the over-cap handling did (fallback collapse, or truncation on the prepared-corpus Rust route).
- `evidence_chars_total` — sum of `span.char_end - span.char_start` across the spans in `evidence_spans`.

The Python builder sets them in `_build_citation` (`src/cite_right/citations.py`), and both Rust builders set the same keys (`rust_core/src/prepared_corpus.rs`, `rust_core/src/citation_fast.rs`). These let you detect, without iterating the spans, whether the citation actually exposed multiple regions, collapsed to a single one, or was truncated. They are also convenient in tests and metrics where you want to assert multi-span behavior without relying on the underlying span objects.

## How Status Interacts

Status is determined by the best exact citation, not by the number of spans. A multi-span citation with the same `answer_coverage` and no contradiction produces the same status as a single-span citation with the same coverage. Cheap contradiction (negation, number, leftover n-gram slot, entity swap) still downgrades to `"partial"` regardless of how many spans the citation carries.

The decision lives in `citation_status_reason` (`src/cite_right/core/span_support.py`), applied to the top-ranked citation by `_classify_and_limit_citations` after sorting: a contradiction against the full passage text yields reason `"contradiction"`, `answer_coverage` at or above `supported_answer_coverage` (plus full `content_coverage` when term aliases are configured) yields `"supported"`, and any other exact citation yields `"below_coverage"`. `build_span_citations` maps reasons to status (`supported` → `"supported"`, `below_coverage` / `contradiction` → `"partial"`, `no_candidate` → `"unsupported"`). Span count and the span components never enter this decision.

If multi-span is on, the same `Citation` is still what shows up under `SpanCitations.citations` ranked by score; the difference is that the citation now has a richer view of which source regions supported it. `retrieval_support` is unchanged. A passage that did not produce a localized `Citation` is still a `RetrievalSupport`, not a `Citation` with one empty span: in the Python builder `_build_exact_citation` returns `None` when the alignment fails thresholds, and the caller falls back to `_build_retrieval_support_for_candidate`.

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

The aligners agree on match blocks, but the citation builders do not all agree on the max-spans cap, so `evidence_spans` and `exact_evidence` are not identical across every route in all cases.

Match-block production is symmetric. Python populates `match_blocks` through the detailed traceback in `src/cite_right/core/aligner_py.py` (`_traceback_details` collecting exact-match positions, consolidated by `_consolidate_match_blocks`). Rust populates them through `smith_waterman_match_blocks` (single pair) and `align_batch_with_match_blocks` (batch) in `rust_core/src/smith_waterman.rs`, both funneling into the same detailed traceback that consolidates match positions into contiguous blocks. The exposed entry points are `align_pair_blocks_details` and `align_batch_blocks_details` in `rust_core/src/lib.rs`; `RustSmithWatermanAligner` requires them when `return_match_blocks=True` and raises at construction time if the extension is too old, so a mismatched extension fails fast rather than producing silently empty `evidence_spans`. The dedicated parity test (`test_align_citations_multi_span_python_and_rust_backends_match` in `tests/test_citations_multi_span.py`, gated on `requires_rust_blocks`) asserts full `SpanCitations` equality between `backend="python"` and `backend="rust"` for an under-cap disjoint match.

The divergence is downstream of the aligner, in span extraction. The Python builder (`_extract_multi_span_evidence` returning `[]` over cap, then `_alignment_to_evidence_spans` falling through to the single enclosing span) and the legacy JSON Rust builder (`extract_multi_span_evidence` in `rust_core/src/citation_fast.rs` returning `None` over cap, then falling through to `extract_single_span_evidence`) both collapse to one enclosing span. The prepared-corpus Rust builder instead truncates, as described in [Max Spans And Fallback](#max-spans-and-fallback). Because the prepared-corpus fast path is the one taken by default on the `SimpleTokenizer` + `SimpleSegmenter` prepare path, two otherwise-identical runs — one with a Rust-prepared corpus, one forced to Python prepare — can return different `evidence_spans`, `exact_evidence`, and even different enclosing `evidence` when the merged span count exceeds `multi_span_max_spans`. Under the cap (including the default of 5 for typical cases), the routes agree.

Rust prepare, including the inverted index, still runs with multi-span on when `SimpleTokenizer` and `SimpleSegmenter` are in use: `PreparedCitationCorpus.from_sources` takes the Rust prepare path only for those exact types, and the resulting `rust_corpus` carries candidates, IDF, vocab, and the inverted index. The multi-span config tuple `(multi_span_evidence, multi_span_merge_gap_chars, multi_span_max_spans)` is passed per alignment at citation-build time — into `PreparedCorpus.build_citations` on the fast path, or into `rust_build_citations_fast` on the legacy path — not baked into the prepared corpus. The same `PreparedCitationCorpus` is reused across many answers; the multi-span extraction is a per-alignment step, not a per-corpus step, so preparing once and aligning many times still applies the multi-span settings of each call's config.

## Configuration Reference

The three `CitationConfig` fields that control this feature live next to the rest of the citation tuning knobs. All three are off by default in the sense that the feature is opt-in, and the two numeric knobs take their documented defaults when the feature is on:

| Field | Default | Effect |
|-------|---------|--------|
| `multi_span_evidence` | `False` | Master switch. When off, every `Citation.evidence_spans` is a one-element list equal to the enclosing slice. |
| `multi_span_merge_gap_chars` | `16` | Maximum source-character gap between two match regions before they are merged into a single span. `<= 0` disables merging. |
| `multi_span_max_spans` | `5` | Maximum number of spans per citation after merging. If exceeded, most routes fall back to a single contiguous span; the prepared-corpus Rust route truncates to the first spans instead. |

For the wider context on how multi-span evidence slots into scoring, candidate selection, and the rest of the configuration, see [Citation Config](../configuration/citation-config.md) and [Citation Alignment](../concepts/citation-alignment.md). For the alignment stage that produces the match blocks, see [How It Works](../concepts/how-it-works.md).
