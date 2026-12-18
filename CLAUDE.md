# CLAUDE.md

Canonical agent instructions live in [AGENT.md](AGENT.md); follow it.

Quick reference:

- Build: build the sibling core first, then
  `phpize && ./configure --with-webp --with-gif --with-avif && make -j8`. Load
  `ort_vision` after the core extension.
- Test: `bash tests/run-tests.sh` (core + vision modules already built),
  `bash tests/run-sanitizers.sh`, `bash tests/check-package-contents.sh`; fetch
  pinned weights with `bash tests/fetch-model-fixtures.sh` only for the
  real-model e2e PHPTs.
- The core bridge resolves `php_ort_get_core_api_v1` at runtime; do not link ORT
  or include ORT headers from vision source. Adapter/bridge state is
  `thread_local`.
- Keep decode budgets ahead of allocation, guard size products, and validate
  thresholds as finite and in range. New tracked files under `src/`/`tests/`
  must be listed in `package.xml`.
- ZTS is produced by the Windows release matrix only; do not claim an EP,
  model-head, threading or cross-platform result without a real target run. Tag
  only after Release CI is green.
