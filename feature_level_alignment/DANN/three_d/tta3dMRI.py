import sys
from pathlib import Path


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


repo_root = _root()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from medseg_tta.common.legacy import run_legacy_entrypoint


if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv:
        print(Path(__file__).with_name("README.md").read_text(encoding="utf-8"))
        raise SystemExit(0)
    raise SystemExit(run_legacy_entrypoint("dann", "tta3dMRI.py"))
