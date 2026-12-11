#!/usr/bin/env bash
# Build dist/cann_bench-*.whl; every step prints, so failures are visible.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"
echo "[build] CWD=$(pwd)"

rm -rf build dist cann_bench.egg-info
python setup.py bdist_wheel
echo "[build] bdist_wheel done, rc=$?"

echo "[build] dist contents:"
ls -l dist/

shopt -s nullglob
wheels=(dist/cann_bench*.whl)
if [ "${#wheels[@]}" -eq 0 ]; then
    echo "[build] ERROR: no wheel found in dist/"
    exit 1
fi
echo "[build] OK: ${wheels[0]}"

if ! python -c "import triton" >/dev/null 2>&1; then
    echo "[build] triton missing, trying triton-ascend==3.2.1 ..."
    pip install --index-url https://mirrors.huaweicloud.com/repository/pypi/simple \
        --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple \
        triton-ascend==3.2.1 \
        && echo "[build] triton-ascend installed" \
        || echo "[build] WARNING: triton-ascend install failed (offline?), preinstall it in the env"
else
    echo "[build] triton present: $(python -c 'import triton; print(triton.__version__)' 2>/dev/null || echo unknown)"
fi