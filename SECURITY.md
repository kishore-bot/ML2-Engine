# Security policy

## Supported versions

Fixes go into the `prod-release` branch and the next release. Older releases are not updated.

## Report a problem

Please do not describe a security problem in a public issue. If the Security tab of this repository offers **Report a vulnerability**, use it. If it does not, open an issue that only asks for a private contact, without details.

Include the ML2 version or commit, the device, the steps to reproduce it, and a small file that triggers it if you have one.

## What counts

- A GGUF file, saved prompt file or input text that causes a crash, a read or write out of bounds, or unbounded memory use.
- A call through the C or Kotlin interface that breaks memory safety while following the documented rules.

A wrong or unwanted reply from a model is not a security problem in the engine. Load model files only from sources you trust.
