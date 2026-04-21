from __future__ import annotations

import os
import sys


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(repo_root, "src")
    sys.path.insert(0, src_dir)

    from prism.training.train_ppo import main as train_main  # noqa: E402

    summary = train_main()
    print(summary)


if __name__ == "__main__":
    main()
