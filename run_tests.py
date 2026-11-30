#!/usr/bin/env python3
"""测试运行器：支持隔离模式 ``python3 -I run_tests.py``。

``-I``（隔离模式）会忽略 PYTHONPATH 且不把当前目录加入 ``sys.path``，
因此这里先显式登记仓库根目录，再交给 unittest 发现测试。
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
