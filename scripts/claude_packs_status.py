"""List open packs (PENDING, no valid answer yet) under the pack root, oldest first.

  python -I scripts/claude_packs_status.py            # summary + open pack paths
  python -I scripts/claude_packs_status.py --json     # machine-readable
"""

import argparse
import json
import os
from pathlib import Path

PACK_ROOT = Path(os.environ.get("CLAUDE_PACK_ROOT", "/private/tmp/claude-501/s/071748676948/scratchpad/claude_packs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    open_, done = [], 0
    for d in sorted(PACK_ROOT.glob("*/q*")):
        if (d / "PENDING").exists() and not (d / "answer.json").exists():
            m = json.loads((d / "meta.json").read_text())
            open_.append({"path": str(d), "sheets": m["sheets"], "pictures": m["pictures"],
                          "rejected": (d / "REJECTED.txt").exists()})
        elif (d / "answer.json").exists():
            done += 1
    if a.json:
        print(json.dumps(open_))
    else:
        print(f"open {len(open_)} (sheets {sum(o['sheets'] for o in open_)}), answered {done}")
        for o in open_:
            print(o["path"], o["sheets"], "REJECTED" if o["rejected"] else "")


if __name__ == "__main__":
    main()
