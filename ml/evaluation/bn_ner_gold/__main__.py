"""CLI: python -m ml.evaluation.bn_ner_gold {build,validate,agreement,finalize,evaluate} ..."""
from __future__ import annotations

import sys


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in {"build", "validate", "agreement", "finalize", "evaluate"}:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "build":
        from ml.evaluation.bn_ner_gold.build_subset import main as m
    elif cmd == "evaluate":
        from ml.evaluation.bn_ner_gold.evaluate import main as m
    else:
        from ml.evaluation.bn_ner_gold import tools
        m = {"validate": tools.main_validate, "agreement": tools.main_agreement, "finalize": tools.main_finalize}[cmd]
    return m(rest)


if __name__ == "__main__":
    raise SystemExit(main())
