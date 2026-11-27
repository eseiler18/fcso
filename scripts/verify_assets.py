"""Check that every file listed in assets/MANIFEST.md is present with the expected SHA-256."""
import argparse
import hashlib
import re
import sys
from pathlib import Path

ROW = re.compile(r"^\| `(?P<path>[^`]+)` \| [^|]+ \| `(?P<sha>[0-9a-f]{64})` \|")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()

    rows = [m.groupdict() for line in (args.assets / "MANIFEST.md").read_text().splitlines() if (m := ROW.match(line))]
    missing, corrupted = [], []
    for row in rows:
        path = args.assets / row["path"]
        if not path.exists():
            missing.append(row["path"])
        elif sha256(path) != row["sha"]:
            corrupted.append(row["path"])

    for name in missing:
        print(f"missing:   {name}")
    for name in corrupted:
        print(f"corrupted: {name}")
    print(f"{len(rows) - len(missing) - len(corrupted)}/{len(rows)} files OK")
    sys.exit(1 if missing or corrupted else 0)


if __name__ == "__main__":
    main()
