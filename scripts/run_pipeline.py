from __future__ import annotations

import os
import sys


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(repo_root, "src")
    sys.path.insert(0, src_dir)

    from prism.pipeline import main as pipeline_main  # noqa: E402

    pipeline_main()


if __name__ == "__main__":
    main()

