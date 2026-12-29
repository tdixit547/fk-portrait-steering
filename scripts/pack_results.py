"""
Packs what is worth taking home from an experiment folder into one file of a few dozen MB: all numbers, charts and picture
sheets, the 16-from-4 portraits, what the judges said about every preview, and the pictures of one complete run for the
viewer (the first one, so not hand-picked). The full-size pictures of the other runs stay in the experiment folder.

    python scripts/pack_results.py runs/main portraits.zip
"""

import glob
import os
import sys
import zipfile

out, target = sys.argv[1:3]
first = sorted(glob.glob(os.path.join(out, "runs", "two_parents", "*", "p0", "s0")))[:1]
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as pack:
    for folder, _, files in os.walk(out):
        if os.path.basename(folder) in ("final", "thumbs") and os.path.dirname(folder) not in first:
            continue
        for file in files:
            path = os.path.join(folder, file)
            pack.write(path, os.path.relpath(path, out))
print(f"packed {len(pack.namelist())} files into {target} ({os.path.getsize(target) / 1e6:.0f} MB)")
