"""训练入口。用法示例: python scripts/run_train.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repromvc.utils import set_seed  # noqa: E402


def main():
    # TODO: 读 config -> 加载数据 -> 构建模型 -> Trainer.train -> 评估
    raise NotImplementedError


if __name__ == "__main__":
    main()
