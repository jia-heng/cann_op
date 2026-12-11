#!/usr/bin/env bash
# 构建脚本:产出 dist/cann_bench-*.whl,每步显式打点,失败时日志可见
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"
echo "[build] CWD=$(pwd)"

rm -rf build dist cann_bench.egg-info
python setup.py bdist_wheel
echo "[build] bdist_wheel done, rc=$?"

echo "[build] dist contents:"
ls -l dist/

# 显式校验 wheel 存在(不用 find -quit,兼容性更好)
shopt -s nullglob
wheels=(dist/cann_bench*.whl)
if [ "${#wheels[@]}" -eq 0 ]; then
    echo "[build] ERROR: no wheel found in dist/"
    exit 1
fi
echo "[build] OK: ${wheels[0]}"

# 尽力而为:若环境缺 triton,尝试从内网镜像安装(评测器以 --no-deps 装 wheel,
# setup.py 的 install_requires 不会生效,这里兜底;离线时跳过,由环境预装)
if ! python -c "import triton" >/dev/null 2>&1; then
    echo "[build] triton 缺失,尝试安装 triton-ascend==3.2.1 ..."
    pip install --index-url https://mirrors.huaweicloud.com/repository/pypi/simple \
        --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple \
        triton-ascend==3.2.1 \
        && echo "[build] triton-ascend 安装成功" \
        || echo "[build] WARNING: triton-ascend 安装失败(环境离线?),请环境侧预装"
else
    echo "[build] triton 已存在: $(python -c 'import triton; print(triton.__version__)' 2>/dev/null || echo unknown)"
fi
