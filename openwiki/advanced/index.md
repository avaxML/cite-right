# Files

- [Embedding Retrieval](embedding-retrieval.md) - How to enable semantic candidate expansion in Cite-Right using sentence-transformers, and how it interacts with index-first retrieval and Smith-Waterman localization.
- [Multi-Span Evidence](multi-span-evidence.md) - How CitationConfig(multi_span_evidence=True) exposes non-contiguous evidence regions on a Citation via evidence_spans, with gap merging, a max-spans cap, and route-dependent fallback on the prepared-corpus Rust path.
- [Performance Tuning](performance-tuning.md) - How Cite-Right's index-first pipeline scales, which configuration levers actually move steady-state latency, and how to reuse PreparedCitationCorpus for high-volume workloads.
- [Rust Acceleration](rust-acceleration.md) - How the optional private cite_right._core extension accelerates prepare, inverted-index retrieval, and Smith-Waterman alignment, how backend selection and the Python fallback work, and what changed in the 0.5.0 internal bindings.
