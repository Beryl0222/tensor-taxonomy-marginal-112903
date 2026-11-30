"""命令行入口：离线解析交换包并输出训练步交接记录。

用法：
    python3 -m intent_ops.cli inputs/exchange.json --step step-41 --k 5
    python3 -m intent_ops.cli inputs/exchange.json            # 全部训练步
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import process_step
from .handover import catalog_crosscheck, step_handover


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="意图目录分片交叉熵与排序算子")
    parser.add_argument("bundle", type=Path, help="交换包 JSON 路径")
    parser.add_argument("--step", help="只处理指定训练步；缺省处理全部步")
    parser.add_argument("--k", type=int, default=10, help="复核排序保留的意图数")
    parser.add_argument(
        "--crosscheck", action="store_true", help="额外输出目录同事核对视图"
    )
    args = parser.parse_args(argv)

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    step_ids = (
        [args.step]
        if args.step
        else [step["id"] for step in bundle.get("steps", [])]
    )
    payload: dict[str, dict] = {}
    for step_id in step_ids:
        result = process_step(bundle, step_id, k=args.k)
        view = step_handover(result)
        if args.crosscheck:
            view["catalog_crosscheck"] = catalog_crosscheck(result)
        payload[step_id] = view
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
