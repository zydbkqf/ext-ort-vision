#!/usr/bin/env bash
# Build the vision module against the sibling core checkout and run the PHPT
# suite with both modules loaded through a `-n` wrapper (so the environment's
# conf.d cannot preload another copy of the core extension and pollute EXPECT).
#
# Environment:
#   CORE_ROOT   sibling core checkout (default ../ext-onnxruntime)
#   JOBS        make parallelism (default 8)
#
# Usage: bash tests/run-tests.sh [extra run-tests.php args]

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The sibling core checkout may sit beside this extension (local spike) or
# inside the vision checkout (CI nested checkout); pick whichever has the built
# module, unless CORE_ROOT is forced explicitly.
if [[ -z "${CORE_ROOT:-}" ]]; then
  for cand in "$ROOT/../ext-onnxruntime" "$ROOT/ext-onnxruntime"; do
    if [[ -f "$cand/modules/onnxruntime.so" ]]; then
      CORE_ROOT="$cand"
      break
    fi
  done
  CORE_ROOT="${CORE_ROOT:-$ROOT/../ext-onnxruntime}"
fi
JOBS="${JOBS:-8}"

PHP_BIN="${PHP_BIN:-php}"
if ! PHP_BIN_PATH="$(command -v "$PHP_BIN")"; then
    echo "run-tests: PHP executable not found: $PHP_BIN" >&2
    exit 2
fi
PHP_BIN="$PHP_BIN_PATH"

CORE_MOD="$CORE_ROOT/modules/onnxruntime.so"
VISION_MOD="$ROOT/modules/ort_vision.so"

if [[ ! -f "$CORE_MOD" ]]; then
    echo "run-tests: core module not found: $CORE_MOD" >&2
    echo "run-tests: build the sibling core extension first" >&2
    exit 2
fi
if [[ ! -f "$VISION_MOD" ]]; then
    echo "run-tests: vision module not found: $VISION_MOD" >&2
    exit 2
fi

# Optional image-adapter extensions: load a shared gd/imagick module when it is
# not already built into the `-n` PHP and resolves by name.  The adapter PHPTs
# guard themselves with an availability probe, so a missing adapter just skips.
OPT_DL=""
for ext in gd imagick; do
  if "$PHP_BIN" -n -m | grep -qx "$ext"; then continue; fi
  if "$PHP_BIN" -n -d extension="$ext" -m 2>/dev/null | grep -qx "$ext"; then
    OPT_DL="$OPT_DL -d extension=$ext"
  fi
done

# `-n` wrapper that loads the two built modules plus any resolvable optional
# adapter.  The wrapper is the PHP executable handed to run-tests.php; its
# child processes inherit it.
WRAP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ort-vision-tests.XXXXXX")"
trap 'rm -rf "$WRAP_DIR"' EXIT
WRAP="$WRAP_DIR/php-n"
cat > "$WRAP" <<EOF
#!/bin/sh
exec "$PHP_BIN" -n \\
  -d extension="$CORE_MOD" \\
  -d extension="$VISION_MOD" \\
  $OPT_DL \\
  "\$@"
EOF
chmod +x "$WRAP"

# Sanity load: both modules resolve and the core reports its info.
"$WRAP" --ri onnxruntime >/dev/null
"$WRAP" -r '
if (!extension_loaded("ort_vision")) { fwrite(STDERR, "ort_vision not loaded\n"); exit(1); }
'

RUNTEST="$(php-config --prefix)/lib/php/build/run-tests.php"
if [[ ! -f "$RUNTEST" ]]; then
    RUNTEST="$ROOT/run-tests.php"
fi

cd "$ROOT"
TEST_PHP_EXECUTABLE="$WRAP" \
TEST_PHP_ARGS="" \
"$PHP_BIN" "$RUNTEST" -q tests/ "$@"
