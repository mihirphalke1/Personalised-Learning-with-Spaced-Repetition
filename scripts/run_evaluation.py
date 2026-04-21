from __future__ import annotations

import argparse
import os
import sys


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(repo_root, "src")
    sys.path.insert(0, src_dir)

    parser = argparse.ArgumentParser()
    parser.add_argument("--n_learners", type=int, default=20)
    parser.add_argument("--n_concepts", type=int, default=30)
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results_dir", type=str, default="data/results")
    parser.add_argument("--prism_checkpoint", type=str, default=None)
    args = parser.parse_args()

    from prism.evaluation.evaluate import EvaluationConfig, evaluate_all  # noqa: E402

    cfg = EvaluationConfig(
        n_learners=args.n_learners,
        n_concepts=args.n_concepts,
        max_steps=args.max_steps,
        seed=args.seed,
        results_dir=args.results_dir,
    )
    summary = evaluate_all(cfg=cfg, prism_checkpoint=args.prism_checkpoint)
    print("Eval complete. Results at", args.results_dir)
    for r in summary["results"]:
        print(
            f"  {r['name']:10s}  R@7d={r['retention_7d']:.3f}  R@30d={r['retention_30d']:.3f}  "
            f"eff={r['efficiency']:+.3f}  load={r['cognitive_load']:.3f}  "
            f"goal={r['goal_alignment']:.3f}"
        )


if __name__ == "__main__":
    main()
