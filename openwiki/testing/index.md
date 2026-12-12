# Files

- [Contract Tests](contract-tests.md) - Agent-only guide to the Python/Rust parity and status-semantics contracts that keep the backends interchangeable — Smith-Waterman tuple parity, backend and status-reason parity, alias fixtures, and Rust tokenizer parity, including the status_reason mapping in span_support.py and the requires_rust skip gates.
- [Pytest Markers and Optional Dependencies](pytest-markers.md) - Agent-only reference for tests/conftest.py. Documents the seven markers registered in pytest_configure, the rust_core and rust_core_with_blocks fixtures, the requires_* skip decorators and their probes, importorskip and environment gates for optional dependencies, and the align_pair_blocks_details capability check for the Rust extension.
