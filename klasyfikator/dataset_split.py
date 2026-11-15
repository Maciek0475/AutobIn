import random
import shutil
from pathlib import Path

def split_dataset(src="data/dataset/data", dst="data",
                  ratios=(0.70, 0.15, 0.15), seed=42):
    random.seed(seed)
    exts = {".jpg", ".jpeg", ".png"}

    for cls in ["glass", "paper", "plastic"]:
        files = sorted(f for f in Path(src, cls).iterdir() if f.suffix.lower() in exts)
        random.shuffle(files)

        n = len(files)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])

        splits = {
            "train": files[:n_train],
            "validation": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }

        for split_name, split_files in splits.items():
            out = Path(dst, split_name, cls)
            out.mkdir(parents=True, exist_ok=True)
            for f in split_files:
                shutil.copy2(f, out / f.name)

        print(f"{cls}: {n} zdjęć -> "
              f"train {len(splits['train'])}, "
              f"val {len(splits['validation'])}, "
              f"test {len(splits['test'])}")

if __name__ == "__main__":
    split_dataset()