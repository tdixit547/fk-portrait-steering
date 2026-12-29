"""
Installs insightface 0.7.3 without a C++ compiler.

It is only published as source, and what needs compiling is a 3D tool that this project doesn't use (see
import_insightface in portrait_fk/rewards/identity.py). Its Python files are enough. They go next to diffusers, so
install requirements.txt or requirements-laptop.txt first.
"""

import hashlib
import importlib.util
import io
import tarfile
import urllib.request
from pathlib import Path

URL = "https://files.pythonhosted.org/packages/0b/8d/0f4af90999ca96cf8cb846eb5ae27c5ef5b390f9c090dd19e4fa76364c13/insightface-0.7.3.tar.gz"
SHA256 = "f191f719612ebb37018f41936814500544cd0f86e6fcd676c023f354c668ddf7"

if importlib.util.find_spec("insightface") is None:
    packages = Path(importlib.util.find_spec("diffusers").origin).parents[1]
    package = urllib.request.urlopen(URL).read()
    if hashlib.sha256(package).hexdigest() != SHA256:
        raise SystemExit("insightface was not downloaded correctly; run this again")
    with tarfile.open(fileobj=io.BytesIO(package)) as archive:
        for file in archive.getmembers():
            if file.name.startswith("insightface-0.7.3/insightface/"):
                file.name = file.name.split("/", 1)[1]
                archive.extract(file, packages, filter="data")
    print("installed insightface 0.7.3")
