---
type: configuration
title: Citation Config
description: "CitationConfig and CitationWeights knobs for the citation alignment pipeline: status thresholds, content-coverage admission, report_possible_source diagnostics, caller-supplied term_aliases, candidate caps, ranking and demotion, contradiction checks, multi-span evidence, embedder interaction, and presets."
tags: [configuration, citation-config, citation-weights, status, threshold, candidate-selection, multi-span, embedder, contradiction, presets, smith-waterman, scoring, diagnostics, possible-source, term-aliases, content-coverage]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-0d7249770abeac51acffd6d9
    resource: repo://src/cite_right/__init__.py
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
  - id: openwiki-source-550db9930b2cb7cc86a30bd9
    resource: repo://src/cite_right/text/content_coverage.py
  - id: openwiki-source-64eba7506278a1c3adec867d
    resource: repo://src/cite_right/text/term_aliases.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# Citation Config

`CitationConfig` is the single object that controls how the citation alignment pipeline behaves end to end. It lives in `src/cite_right/core/citation_config.py` and is the third positional-style argument accepted by `align_citations(answer, sources, *, config=...)` and `PreparedCitationCorpus.from_sources(sources, config=...)`. Both classes are public, immutable Pydantic models, so you can subclass or rebuild a config from a base preset without mutating it.

This page is a reference for every knob and how it interacts with the pipeline. For the high-level orientation, see [How It Works](../concepts/how-it-works.md). For ready-made starting points, see [Presets](./presets.md). For multi-span evidence specifics, see [Multi-Span Evidence](../advanced/multi-span-evidence.md). For the embedder path, see [Embedding Retrieval](../advanced/embedding-retrieval.md).

## A Small Run

The default config is balanced. Pass an explicit one to tune.

```python
from cite_right import CitationConfig, align_citations

config = CitationConfig(top_k=3, min_final_score=0.0)
results = align_citations(answer, sources, config=config)
```

Every field can be overridden by keyword argument. Presets are just class methods that return a pre-tuned `CitationConfig`.

```python
config = CitationConfig.strict()           # or .permissive() / .fast() / .balanced()
config = CitationConfig.balanced().model_copy(update={"top_k": 5})
```

## Status And Thresholds

Status is one of `"supported"`, `"partial"`, or `"unsupported"`. It depends on the best-ranked (primary) exact citation's `answer_coverage` and, when aliases are configured, its `content_coverage`. The overall citation `score` ranks citations and therefore chooses the primary, but the score itself does not decide `"supported"` versus `"partial"`, and neither does embedding similarity. The contradiction check uses the full candidate passage and downgrades the span to `"partial"` when it fires. So source `"The vaccine is safe and effective."` paired with answer `"The vaccine is not safe."` resolves to `"partial"` with citations.

The thresholds below decide where the line falls.

| Field | Default | Effect |
|-------|---------|--------|
| `supported_answer_coverage` | `0.6` | The best citation's `answer_coverage` must meet this threshold for the span to be `"supported"`. Contradictions and incomplete content coverage with aliases keep a cited span `"partial"`. A span without a surviving citation is `"unsupported"`. |
| `min_answer_coverage` | `0.2` | Lower gate on a candidate before it becomes a `Citation`. A candidate must clear it on sequential Smith-Waterman coverage **or** on content-word coverage over the same passage. Stopword-only SW hits never clear it. |
| `min_alignment_score` | `0` | Minimum raw Smith-Waterman score required before alignment evidence is used. |
| `min_final_score` | `0.0` | Final weighted score must clear this for a `Citation` to be emitted at all. |
| `min_embedding_similarity` | `0.3` | Cosine-similarity threshold for an embedding-only entry to surface as `retrieval_support`. Anything below is dropped. |
| `top_k` | `3` | Maximum exact citations returned per answer span. |
| `max_citations_per_source` | `2` | Maximum citations from a single source per span. |
| `max_retrieval_support` | `3` | Maximum `retrieval_support` entries per span. Independent of `top_k`. |
| `report_possible_source` | `False` | Report status reasons and contradiction checks for every returned span, plus a possible source match when a qualifying passage ranks first for a partial or unsupported span. |

Two removed options, `allow_embedding_only` and `supported_embedding_similarity`, raise on construction; the supported path is `SpanCitations.retrieval_support`, not an embedding-only `Citation`.

```python
from cite_right import CitationConfig

config = CitationConfig(
    supported_answer_coverage=0.6,
    min_answer_coverage=0.2,
    min_final_score=0.0,
    min_embedding_similarity=0.3,
    top_k=3,
    max_citations_per_source=2,
    max_retrieval_support=3,
)
```

Admission works in two steps. First, `_should_use_alignment` admits a candidate only when the raw alignment score meets `min_alignment_score`, the aligned token span is non-empty, `content_coverage` over the full candidate passage is greater than `0.0`, and the candidate meets `min_answer_coverage` either on sequential Smith-Waterman `answer_coverage` or on content-word `content_coverage`. Shared punctuation alone therefore no longer admits a citation. Second, classification (below) decides whether an admitted citation supports the span or leaves it `"partial"`.

Every citation produced by the current builders exposes `Citation.components["content_coverage"]`: the fraction of answer content tokens found in the full candidate passage, counting repeated occurrences with multiplicity. Stopwords and punctuation-only tokens are excluded based on the answer token offsets, so restated wording can be admitted on scattered content words that sequential alignment alone would miss. This component is reported whether or not aliases are configured, but it only gates `"supported"` when `term_aliases` is non-empty (see [Caller-supplied term aliases](#caller-supplied-term-aliases)). Update exact-component-key checks and stored snapshots to include it.

## Status diagnostics

`CitationConfig(report_possible_source=True)` adds diagnostic fields to each returned span without changing the underlying result. Enabling it preserves `status`, `citations`, `retrieval_support`, and evaluation scores; the equality tests compare whole results with only the diagnostic fields excluded.

- `status_reason` is `supported`, `below_coverage`, `contradiction`, or `no_candidate`. It maps to `status` as supported→`"supported"`, below_coverage and contradiction→`"partial"`, and no_candidate→`"unsupported"`. `below_coverage` means the best citation missed the answer coverage threshold or the full content coverage requirement when aliases are enabled. Contradiction takes precedence over below-coverage.
- `contradiction_checks` lists every check that fired against the best citation's passage, in evaluation order: `has_negation_mismatch`, `has_number_mismatch`, `has_entity_swap`, `has_temporal_polarity_mismatch`, `has_number_context_mismatch`, `has_control_target_mismatch`. It is an empty list when no check fired or when no citation was admitted. When diagnostics are off, classification stops at the first fired check instead of collecting all of them.
- `possible_source` (next subsection) is attached only to partial and unsupported spans; a missing hint is omitted.

With the default `report_possible_source=False`, all three fields are unset on `SpanCitations` and omitted from serialized results. The flag itself is likewise omitted from a serialized `CitationConfig` while it is `False`, and appears when it is `True`.

### Possible source hints

For partial and unsupported spans, `possible_source` points to the passage most likely to be the source: the first entry of the ranked candidate selection. Verify the claim against the passage before citing it, since a related but different claim can produce a hint. The hint never establishes support and never flips `status`.

A hint is withheld unless all of these hold:

- The answer span is not short or boilerplate. Spans of up to three tokens are skipped, as are title-case or all-caps fragments without terminal punctuation and common heading, metadata, overview, and generic-instruction forms (Markdown list, quote, emphasis, and task-list prefixes are stripped before this check). A specific claim that merely follows such a preamble can still qualify.
- The candidate passage shares at least two distinct literal word tokens with the answer that are not function words (stopwords plus `whether`) and contain a letter. Alias-only matches do not count as anchors.
- The candidate's positive lexical score meets `min_answer_coverage`, or its positive embedding cosine meets `min_embedding_similarity`. When the lexical score came from the inverted index rather than alias retrieval, it is recomputed as IDF-weighted token overlap (`fsum` over the shared token set divided by the answer total) so the hint score is stable across backends and corpus reuse; an alias-retrieval score is used as supplied. The hint reports the larger of the qualifying lexical and embedding scores.

The hint reports the source ID, source index, and half-open character range of the passage, offset by any chunk base offset and validated against the chunk's declared bounds. A hint can therefore be produced from embedding similarity alone even when `max_retrieval_support=0` leaves `retrieval_support` empty.

## Passage Windowing

Sources are split into overlapping sentence windows before indexing. Both knobs default to `1`, so each sentence is its own window.

| Field | Default | Effect |
|-------|---------|--------|
| `window_size_sentences` | `1` | Sentences per window. Larger windows add context for cross-sentence alignments. |
| `window_stride_sentences` | `1` | Stride between consecutive windows. Stride `1` produces overlapping windows. |

```python
config = CitationConfig(window_size_sentences=3, window_stride_sentences=1)
```

Larger windows improve recall on multi-sentence claims at the cost of more candidates. Stride larger than `1` skips windows and trades recall for speed.

## Candidate Selection

Candidate selection is index-first on the default / Rust path: an inverted index over source windows plus a rare-token intersect chooses which windows move on to Smith-Waterman. Smith-Waterman still localizes `char_start` / `char_end`; the index only chooses the windows.

When a query contains a declared alias term, alias retrieval takes over the lexical step instead: `TermAliases.lexical_scores` combines the postings of every member of each matching group as one term (with a log-IDF-style weight for group members present in the sources) and supplies those scores to `_select_candidates`, which caps them with `max_candidates_lexical` before adding embedding extras. If no active alias term appears in the answer, selection falls through to the normal index or lexical path.

A custom tokenizer or segmenter takes the lexical fallback path. `PreparedCitationCorpus.from_sources` then leaves `inverted_index=None` and `_select_candidates` uses the older lexical prefilter. With an embedder set, `_add_embedding_candidates` may add non-index windows to the candidate set on either path. Those extras still need Smith-Waterman.

On the inverted-index path, lexical scores are filled only for inverted-index seeds, so embedding-only extras keep `lexical_score == 0.0` and rely on `min_embedding_similarity` to surface as `retrieval_support`.

| Field | Default | Effect |
|-------|---------|--------|
| `max_candidates_lexical` | `200` | Maximum inverted-index seeds (or lexical prefilter hits) per answer span. If the index returns nothing, the lexical prefilter is the fallback and this cap still applies. |
| `max_candidates_embedding` | `200` | Maximum embedding candidates added on top of the index seeds. |
| `max_candidates_total` | `400` | Maximum total candidates after combining index seeds and embedding extras. Ranking uses `max(embedding_score, lexical_score)`, then this cap applies before Smith-Waterman. |
| `min_embedding_similarity` | `0.3` | Embedding-only `retrieval_support` threshold. Preset `permissive()` lowers this to `0.25`. |

```python
config = CitationConfig(
    max_candidates_lexical=200,
    max_candidates_embedding=100,
    max_candidates_total=300,
    min_embedding_similarity=0.4,
)
```

`CitationConfig.fast()` reduces all three caps to `50` / `50` / `100` for latency-bound workloads.

## Caller-supplied term aliases

Use `term_aliases` to declare groups of equivalent terms in your application.

```python
from cite_right import CitationConfig, align_citations

config = CitationConfig(
    term_aliases=(("bracket", "clamp"), ("unplug", "disconnect")),
)
spans = align_citations(
    "unplug the bracket",
    ["disconnect the clamp"],
    config=config,
)
```

Each group must have at least two distinct single words after NFKC normalization and casefolding. A word may appear in only one group. Numbers, negation and polarity markers are invalid. `before` and `after` must be in separate groups if both appear. Invalid groups raise `ValueError` naming the offending term, including when supplied through `model_copy(update={"term_aliases": ...})` on a frozen config, which revalidates the update. Groups and terms are stored in sorted order, so equivalent declarations serialize identically; the default `()` is omitted from serialized configurations but present in the field schema with default `[]`.

Equivalence is symmetric. An answer-only term can match a declared group member in the passage. For a query containing a declared term, lexical retrieval combines the postings for each group as one term and retains the configured candidate caps. Both backends use the same equivalence in Smith-Waterman and content coverage: answer and passage token IDs are remapped to the group's canonical (smallest) term for alignment and coverage, while evidence text and character offsets still refer to the original passage. A group containing a stopword participates in alignment but contributes no content-word overlap.

The entity check treats declared aliases as equivalent, as does the control-target check. The temporal check uses aliases when comparing the clauses on either side of literal `before` and `after` markers, and with aliases enabled the negation check recognizes typographic apostrophes. Number and number-context checks use the original words.

Declaring aliases also requires every content word of the answer to match in the best citation's candidate passage, either exactly or through a declared group. The check uses the citation's `content_coverage` over that passage. Unmatched content words keep a cited span `"partial"` even when `answer_coverage` meets the support threshold. Diagnostics report `"below_coverage"` unless a contradiction takes precedence.

Aliases require the default `SimpleTokenizer` whole-word token IDs. You can use a custom segmenter with that tokenizer, and the tokenizer is forked internally so the caller's vocabulary is not mutated; a non-`SimpleTokenizer` tokenizer raises `ValueError` when the corpus aligns. The default value is `()`.

## Ranking And Tie-Breaking

After Smith-Waterman, surviving citations are sorted by `_citation_sort_key`. The primary key is `-citation.score`. Ties break on `prefer_source_order`:

- `prefer_source_order=True` (default): earlier `source_index`, then earlier `char_start`, then longer evidence span, then `candidate_index`.
- `prefer_source_order=False`: earlier `char_start`, then longer evidence span, then `source_index`, then `candidate_index`.

The highest-ranked citation is then classified before any quotas are applied. If it is `"supported"`, every secondary citation is reclassified against the same support checks: secondaries that fail are demoted out of `citations` into `retrieval_support` (subject to `max_retrieval_support`), which frees their `top_k` or per-source slot for a lower-ranked supporting citation. If the primary is only `"partial"`, secondaries are not demoted this way; they remain citations subject to the quotas below, and the primary alone determines span status. Demoted entries are ranked with the other `retrieval_support` entries by their original citation score.

After this classification pass, citations are deduplicated by `(source_id, evidence_spans)` tuple, capped by `max_citations_per_source`, and trimmed to `top_k`. `retrieval_support` is ranked independently by `retrieval_score` and trimmed to `max_retrieval_support`.

```python
config = CitationConfig(prefer_source_order=True, top_k=3, max_citations_per_source=2)
```

## Alignment Scoring

The Smith-Waterman step scores local alignments between an answer span and a candidate window. Three integer knobs control that score; they are direct Smith-Waterman parameters, not weighted.

| Field | Default | Effect |
|-------|---------|--------|
| `match_score` | `2` | Reward for matching tokens. |
| `mismatch_score` | `-1` | Penalty when tokens differ. |
| `gap_score` | `-1` | Penalty for insertions or deletions. |

```python
config = CitationConfig(match_score=2, mismatch_score=-1, gap_score=-1)
```

Higher (less negative) gap penalties produce more compact evidence with fewer skipped tokens. Lower gap penalties allow bridging across short gaps between matching regions. The structured-field pass over Data2txt hours, amenities, and similar field:value sources runs a second Smith-Waterman pass with `gap_score=0` only on the answer text; prose candidates keep the configured gap penalty.

## Structured field rewrites

Candidates from sources that look like flattened `field:value` lines (at least two such lines among the first ten non-empty lines, and at least half of them) get a retry when the first pass produced no citation for that candidate. The retry re-aligns the answer text alone, with en/em range dashes split into spaces, using a copy of the aligner with `gap_score=0` (only when the configured gap is negative and the aligner can be copied). The same admission gates apply — alignment score, `min_answer_coverage` on sequential or content coverage with positive content coverage, `require_all_answer_tokens_in_evidence`, and `min_final_score` — so faithful rewrites that reorder field values can become citations and then classify as `"supported"` or `"partial"` like any other citation, while invented values that match no field line still fail and stay `"unsupported"` unless another citation survives. A candidate newly cited by the retry is removed from `retrieval_support`.

## Citation Weights

`CitationWeights` is a frozen Pydantic model that holds the per-component weights combined into the final citation `score`. Weights are summed directly and are not normalized, so their absolute values matter.

| Field | Default | Effect |
|-------|---------|--------|
| `alignment` | `1.0` | Influence of normalized Smith-Waterman alignment score. |
| `answer_coverage` | `1.0` | Influence of matched answer token fraction. |
| `evidence_coverage` | `0.0` | Influence of matched evidence token fraction. Penalizes over-long evidence that merely contains the answer. |
| `lexical` | `0.5` | Influence of IDF-weighted lexical overlap. |
| `embedding` | `0.5` | Influence of embedding similarity (when enabled). Negative embeddings are clipped to `0.0` before the weight is applied. |

```python
from cite_right import CitationConfig
from cite_right.core.citation_config import CitationWeights

config = CitationConfig(
    weights=CitationWeights(
        alignment=1.0,
        answer_coverage=1.0,
        evidence_coverage=0.0,
        lexical=0.5,
        embedding=0.5,
    )
)
```

High-precision tuning typically raises `alignment` and `answer_coverage`; paraphrase-heavy workloads lean on `embedding` and a higher `top_k`.

## Multi-Span Evidence

Three fields control the multi-span evidence feature. The feature is off by default; the numeric knobs only matter when it is on.

| Field | Default | Effect |
|-------|---------|--------|
| `multi_span_evidence` | `False` | Master switch. When off, `Citation.evidence_spans` is a one-element list equal to the enclosing slice. |
| `multi_span_merge_gap_chars` | `16` | Maximum source-character gap between two match regions before they are merged into one span. `<= 0` disables merging. |
| `multi_span_max_spans` | `5` | Maximum number of spans per citation after merging. If exceeded, the citation falls back to a single contiguous span. |

```python
config = CitationConfig(
    multi_span_evidence=True,
    multi_span_merge_gap_chars=16,
    multi_span_max_spans=5,
)
```

The Rust and Python backends produce identical `evidence_spans` and `exact_evidence` when the flag is on. The aligner runs `return_match_blocks=True` only when this option is set. See [Multi-Span Evidence](../advanced/multi-span-evidence.md) for the full flow.

## Contradiction Interaction

Status is decided on the best-ranked citation. The contradiction checks run over the full candidate passage (not the truncated Smith-Waterman evidence) and fire on:

- Negation mismatch (`has_negation_mismatch`): one side has a negation marker, the other does not.
- Number mismatch (`has_number_mismatch`): a normalized answer quantity — sign, grouped digits, percent or currency unit included — has no equivalent in the passage. Equivalent amounts such as `1,200` and `1200` match, and some currency denominations may be omitted in a restatement.
- Entity swap (`has_entity_swap`): casefolded names differ in corresponding local roles, or names exchange roles. Headings, interface controls, and unit codes need a name role to count; declared aliases are treated as equivalent.
- Temporal or polarity mismatch (`has_temporal_polarity_mismatch`): paired markers such as BC vs ago or oppose vs support, and reversed `before` and `after` between matching clauses (compared with declared aliases canonicalized when aliases are enabled).
- Number-context mismatch (`has_number_context_mismatch`): a shared number attaches to different content words in each side, or an amount's sign, percent marker, currency unit, label, or direction changes in a marked slot.
- Control target mismatch (`has_control_target_mismatch`): different labels in matching click, press, or tap steps, honoring declared aliases.

When any of those fire, the span is forced to `"partial"` even if `answer_coverage` clears `supported_answer_coverage` (and even if full content coverage holds with aliases). Contradiction never produces `"unsupported"`; the citation survived, it just conflicts with the claim.

## Embedder-Aware Behavior

When an embedder is passed, the candidate selector queries the index first, then `_add_embedding_candidates` adds high-cosine-similarity passages the index may have missed. Those extras still go through Smith-Waterman. Rust prepare still runs with the embedder on the default `SimpleTokenizer` + `SimpleSegmenter` path. The embedding index is built on the prepared candidates; lexical scores are filled only for inverted-index seeds.

A passage the index or embedder selected but Smith-Waterman could not localize is exposed on `SpanCitations.retrieval_support`, not as a `Citation`, and never flips `status`. So are secondaries demoted on a `"supported"` span when they fail the primary support checks. The relevant configuration levers are `min_embedding_similarity`, `max_candidates_embedding`, `max_candidates_total`, and `weights.embedding`. With diagnostics on, embedding similarity can also qualify a `possible_source` hint through `min_embedding_similarity`.

```python
from cite_right import CitationConfig, SentenceTransformerEmbedder, align_citations
from cite_right.core.citation_config import CitationWeights

embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
config = CitationConfig(
    min_embedding_similarity=0.4,
    max_candidates_embedding=100,
    max_candidates_total=250,
    weights=CitationWeights(lexical=0.3, embedding=0.7),
)
results = align_citations(answer, sources, embedder=embedder, config=config)
```

See [Embedding Retrieval](../advanced/embedding-retrieval.md) for the full embedder pipeline and `CitationConfig.permissive()` for the lower-similarity variant.

## Custom Tokenizer Or Segmenter

A custom tokenizer or segmenter takes the lexical fallback path. `PreparedCitationCorpus.from_sources` leaves `inverted_index=None` and `rust_corpus=None`, and `_select_candidates` uses the lexical prefilter plus optional embedding extras. Smith-Waterman still localizes. Citation builders identify stopwords and punctuation-only tokens from the tokenizer's answer-token offsets and report the non-stopword overlap in `Citation.components["content_coverage"]`. The public API is unchanged: `align_citations(answer, sources, config=...)` and `PreparedCitationCorpus.from_sources(sources, config=...)` work either way. One exception: `term_aliases` requires a `SimpleTokenizer` (a custom segmenter is fine), so a custom tokenizer combined with aliases raises when the corpus aligns.

## Complete Defaults

For quick reference, the default `CitationConfig()` is equivalent to:

```python
from cite_right import CitationConfig
from cite_right.core.citation_config import CitationWeights

CitationConfig(
    top_k=3,
    min_final_score=0.0,
    min_alignment_score=0,
    min_answer_coverage=0.2,
    supported_answer_coverage=0.6,
    min_embedding_similarity=0.3,
    window_size_sentences=1,
    window_stride_sentences=1,
    max_candidates_lexical=200,
    max_candidates_embedding=200,
    max_candidates_total=400,
    max_citations_per_source=2,
    max_retrieval_support=3,
    report_possible_source=False,
    require_all_answer_tokens_in_evidence=False,
    weights=CitationWeights(
        alignment=1.0,
        answer_coverage=1.0,
        evidence_coverage=0.0,
        lexical=0.5,
        embedding=0.5,
    ),
    match_score=2,
    mismatch_score=-1,
    gap_score=-1,
    prefer_source_order=True,
    multi_span_evidence=False,
    multi_span_merge_gap_chars=16,
    multi_span_max_spans=5,
    term_aliases=(),
)
```

## Presets

Four class methods return pre-tuned configs. `balanced()` is identical to the default constructor; the other three are described in detail on [Presets](./presets.md).

| Preset | `top_k` | `min_answer_coverage` | `supported_answer_coverage` | `min_final_score` | `min_embedding_similarity` | `max_candidates_lexical` | `max_citations_per_source` | `max_retrieval_support` | `require_all_answer_tokens_in_evidence` |
|--------|---------|------------------------|------------------------------|--------------------|------------------------------|----------------------------|-------------------------------|--------------------------|------------------------------------------|
| `balanced()` | 3 | 0.2 | 0.6 | 0.0 | 0.3 | 200 | 2 | 3 | `False` |
| `strict()` | 2 | 0.4 | 0.7 | 0.3 | 0.3 | 200 | 1 | 2 | `True` |
| `permissive()` | 5 | 0.15 | 0.4 | 0.0 | 0.25 | 200 | 3 | 5 | `False` |
| `fast()` | 1 | 0.2 | 0.6 | 0.0 | 0.3 | 50 | 1 | 1 | `False` |

`permissive()` still requires localized Smith-Waterman evidence for citations. Embedding similarity can contribute to retrieval support and possible source matches.
