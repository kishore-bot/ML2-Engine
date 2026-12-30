# Security policy

## Supported versions

Fixes go into the `prod-release` branch and the next release. Older releases are not updated.

## Report a problem

Please do not describe a security problem in a public issue. Use [Report a vulnerability](https://github.com/kishore-bot/ML2-Engine/security/advisories/new) in the Security tab. Only you and the owner can read it.

Include the ML2 version or commit, the device, the steps to reproduce it, and a small file that triggers it if you have one.

## How this repository is protected

- Pull requests from outside start no workflow until the owner approves the run. It then has a read-only token and no secrets.
- Workflows may only use actions by GitHub, fixed to a full commit ID.
- Pull requests to `prod-release` need the owner's review and passing checks. Its history cannot be rewritten, and neither can version tags.
- GitHub scans for secrets, blocks pushes that contain known kinds, and reports dependencies with known problems. CodeQL reads the C++, Python and workflow files.
- Packages on Maven Central are signed. Releases on GitHub have `SHA256SUMS`.

A fork is not covered by any of this. Use code or programs from a fork only if you trust its owner.

## What counts

- A GGUF file, saved prompt file or input text that causes a crash, a read or write out of bounds, or unbounded memory use.
- A call through the C or Kotlin interface that breaks memory safety while following the documented rules.

A wrong or unwanted reply from a model is not a security problem in the engine. Load model files only from sources you trust.
