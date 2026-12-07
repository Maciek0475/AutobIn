import shutil
from pathlib import Path

import tensorflow as tf
from PIL import Image

def clean_dataset(root="data", bad_dir="bad_files"):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    Path(bad_dir).mkdir(exist_ok=True)
    fixed = removed = 0

    for p in Path(root).rglob("*"):
        if p.suffix.lower() not in exts:
            continue
        try:
            tf.io.decode_image(tf.io.read_file(str(p)), channels=3, expand_animations=False)
            continue
        except Exception:
            pass
        try:
            with Image.open(p) as im:
                im.convert("RGB").save(p, format="JPEG", quality=95)
            tf.io.decode_image(tf.io.read_file(str(p)), channels=3)
            fixed += 1
            print(f"naprawiono: {p}")
        except Exception:
            shutil.move(str(p), Path(bad_dir) / f"{p.parent.name}_{p.name}")
            removed += 1
            print(f"usunięto:   {p}")

    print(f"\nNaprawione: {fixed}, przeniesione do {bad_dir}: {removed}")

if __name__ == "__main__":
    clean_dataset()