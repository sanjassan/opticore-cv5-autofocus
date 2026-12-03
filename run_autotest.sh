#!/usr/bin/env bash
# 全自動測試:按一次「Start autofocus」→ 程式自己「轉糊 → 對焦」連續做 AF_AUTOTEST 次(預設 5)。
# 轉糊方向 = 上次找到峰方向的反方向;距離在 AF_AUTOTEST_MIN~AF_AUTOTEST_DIST step 之間隨機。
# 平常使用請用 ./run_cv5.sh(按一次只對焦一次)。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export AF_AUTOTEST="${AF_AUTOTEST:-5}"
export AF_AUTOTEST_MIN="${AF_AUTOTEST_MIN:-4000}"
export AF_AUTOTEST_DIST="${AF_AUTOTEST_DIST:-12000}"
echo "[AF] 全自動測試 ${AF_AUTOTEST} 次(轉糊 ${AF_AUTOTEST_MIN}~${AF_AUTOTEST_DIST} step)"
exec ./run_cv5.sh "$@"
