# Files

- [Rust/Python Contract Tests](contract-tests.md) - Agent-only reference for Python vs Rust parity across all three citation builders. Covers Smith-Waterman tuple parity, tokenizer prepare parity, and end-to-end parity of status, offsets, evidence_spans, components including content_coverage, status_reason diagnostics, and citation demotion.
- [Pytest Markers and Optional Dependencies](pytest-markers.md) - Agent-only reference for tests/conftest.py. Documents the seven registered markers (rust, spacy, embeddings, tiktoken, huggingface, pysbd, slow), the rust_core and rust_core_with_blocks fixtures, and the requires_rust / requires_rust_blocks skip decorators used to gate tests on the optional Rust extension and optional dependency extras.
