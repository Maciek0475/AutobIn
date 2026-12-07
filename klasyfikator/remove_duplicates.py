import hashlib
import shutil
from pathlib import Path
from collections import defaultdict


def remove_duplicates(root="data", trash="duplicates_removed", dry_run=True):
    root, trash = Path(root), Path(trash)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

    def md5(p):
        return hashlib.md5(p.read_bytes()).hexdigest()

    seen = {}
    removed = {"validation": 0, "test": 0}
    conflicts = []

    for p in sorted((root / "train").rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            h = md5(p)
            if h in seen and seen[h][1] != p.parent.name:
                conflicts.append((p, seen[h]))
            seen.setdefault(h, ("train", p.parent.name))

    for split in ("validation", "test"):
        for p in sorted((root / split).rglob("*")):
            if not (p.is_file() and p.suffix.lower() in exts):
                continue
            h = md5(p)
            if h in seen:
                if seen[h][1] != p.parent.name:
                    conflicts.append((p, seen[h]))
                removed[split] += 1
                if not dry_run:
                    dst = trash / split / p.parent.name / p.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(p), dst)
            else:
                seen[h] = (split, p.parent.name)

    print("Tryb próbny:" if dry_run else "Przeniesiono:", removed)
    if conflicts:
        print(f"\nUWAGA: {len(conflicts)} identycznych zdjęć ma RÓŻNE etykiety:")
        for p, other in conflicts[:20]:
            print("  ", p, "<->", other)

def remove_label_conflicts(root="data", trash="conflicts_removed", dry_run=True):
    root, trash = Path(root), Path(trash)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

    by_hash = defaultdict(list)
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            by_hash[hashlib.md5(p.read_bytes()).hexdigest()].append(p)

    moved = 0
    for files in by_hash.values():
        if len({f.parent.name for f in files}) > 1:      # różne klasy
            for f in files:
                moved += 1
                print(f)
                if not dry_run:
                    dst = trash / f.relative_to(root)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(f), dst)
    print("Konfliktowych plików:", moved, "(przeniesiono)" if not dry_run else "(tryb próbny)")

if __name__ == "__main__":
    # remove_label_conflicts(dry_run=False)
    remove_duplicates(dry_run=False)