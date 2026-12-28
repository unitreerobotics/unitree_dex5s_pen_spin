#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Launch deploy.py from the repository root; the DDS daemon and FP5D run separately.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
DEPLOY_PYTHON=${DEPLOY_PYTHON:-python}
exec "$DEPLOY_PYTHON" "$ROOT/deploy.py" "$@"
