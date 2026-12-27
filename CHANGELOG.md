# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Recorded experiment artifacts for *When Privacy Moves ML-Mediated Decisions On
  Device*: primary and iPinYou-parameterized runs, controller comparisons,
  pressure/visible-balance experiments and the bursty/heterogeneous robustness sweep.
- Offline generators and tests that rebuild the paper's summary numbers from the
  released results, with checks described in `VALIDATION.md`.
- `generate_track_b_paper_numbers.py --check` also compares the recomputed numbers with the committed JSON (#2).
- Links to the arXiv paper (2609.33312) and the Hugging Face dataset, and a citation.

[Unreleased]: https://github.com/sarkar-dipankar/on-device-auction-audit/commits/main
