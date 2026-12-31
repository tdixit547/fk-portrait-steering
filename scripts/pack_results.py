"""
Packs what is worth taking home from an experiment folder into one file of a few dozen MB: all numbers, charts and picture
sheets, the 16-from-4 portraits, what the judges said about every preview, and the pictures of one complete run for the
viewer (the first one, so not hand-picked). The full-size pictures of the other runs stay in the experiment folder.

    python scripts/pack_results.py runs/main main.zip
    python scripts/pack_results.py runs/main main.zip --portraits    # with every finished portrait, as a JPEG
"""

import argparse
import glob
import io
import os
import zipfile

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("folder")
ap.add_argument("zip")
ap.add_argument("--portraits", action="store_true", help="with every finished portrait, as a JPEG")
args = ap.parse_args()


def as_jpeg(path: str) -> bytes:
    from PIL import Image

    file = io.BytesIO()
    Image.open(path).convert("RGB").save(file, "JPEG", quality=92)
    return file.getvalue()


first = sorted(glob.glob(os.path.join(args.folder, "runs", "two_parents", "*", "p0", "s0")))[:1]
with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as pack:
    for folder, _, files in os.walk(args.folder):
        kind, name = os.path.basename(folder), lambda file: os.path.relpath(os.path.join(folder, file), args.folder)
        whole = kind not in ("final", "thumbs") or os.path.dirname(folder) in first or "runs" not in name("").split(os.sep)
        for file in files:
            if whole:
                pack.write(os.path.join(folder, file), name(file))
            elif kind == "final" and args.portraits:
                pack.writestr(os.path.splitext(name(file))[0] + ".jpg", as_jpeg(os.path.join(folder, file)))
print(f"packed {len(pack.namelist())} files into {args.zip} ({os.path.getsize(args.zip) / 1e6:.0f} MB)")
