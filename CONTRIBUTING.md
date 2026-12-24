# Contributing

Thank you for helping. Small, focused changes are the easiest to review.

## Before you send a change

~~~sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --all-features
~~~

Run these on Linux or WSL with Rust 1.100 or later. Tests with real models are described in the [README](README.md#-checks).

## Rules for the engine

- The reply of one build must be the same at every thread count, with and without guess-ahead.
- Every ARM kernel needs a portable version, and a test that compares the two.
- No new dependency on a vendor SDK or a graphics library in normal runs.

## Speed claims

Measure on a real device and include the results. The [benchmark method](docs/BENCHMARKS.md#method) explains how: take turns between the two versions, start each run at full clock speed, turn guess-ahead off and report medians. Say which device, model and prompt length you used.

## Licence

Contributions are accepted under the [Apache License 2.0](LICENSE). If code comes from another project, name it in the [third-party notices](THIRD_PARTY_NOTICES.md).
