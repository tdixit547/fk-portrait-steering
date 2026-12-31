"""
The experiments at Kaggle, on two free T4 cards. This made the results in the README.

Make a new notebook at Kaggle and paste this into its first cell. Settings: Accelerator "GPU T4 x2", Internet on (both need a
confirmed phone number). Then "Save Version" > "Save & Run All". It runs without your computer. The results end up as zip
files under "Output".

    PART = "main"      the main experiment, about 5 hours
    PART = "light"     afterwards: four faces in one light, somebody's taste, and the portrait tool; about 2 hours
    PART = "extras"    afterwards: the diversity penalty, and steering without FaceID; about 2 hours

For the last two, first add the notebook of the main experiment under "Input". With QUICK = True, a part is tried out with a few
images, in about 15 minutes.
"""
import glob
import os
import shutil
import subprocess
import time

PART, QUICK = "main", False
CODE, MAIN, KEEP = "/tmp/code", "/tmp/results/two_parents", "/kaggle/working"
os.environ.update(PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1", QUICK="1" if QUICK else "0")
started = time.time()


def do(command, log=None):
    """Run a command, tell how it went, and go on in any case."""
    print(f"\n[{(time.time() - started) / 60:.0f} min] {command}", flush=True)
    if log:
        command = f"set -o pipefail; ({command}) 2>&1 | tee {KEEP}/{log} | grep --line-buffered -v -E '%\\||cudnn|CUDNN|engineId|newResults|^$'"
    code = subprocess.run(["bash", "-c", command]).returncode
    print(f"[{(time.time() - started) / 60:.0f} min] exit {code}", flush=True)
    return code


if PART != "main":
    finished = glob.glob("/kaggle/input/**/two_parents.zip", recursive=True)
    if not finished:
        raise SystemExit('First add the notebook of the main experiment under "Input": this part needs its two_parents.zip.')
    do(f"python -m zipfile -e {finished[0]} {MAIN}")
do("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -h | sed -n 2p; df -h /tmp /kaggle/working; python --version")
do("python -c \"import torch; print('torch', torch.__version__, 'cards', torch.cuda.device_count())\"")
do(f"git clone -q -b two-parents https://github.com/tdixit547/fk-portrait-steering.git {CODE} && git -C {CODE} log --oneline -1")
if do(f"cd {CODE} && bash scripts/setup_gpu.sh", "setup.log") == 0:
    do("python -c \"import onnxruntime as ort; print('onnxruntime', ort.__version__, ort.get_available_providers())\"")
    if PART == "main":
        do(f"cd {CODE} && bash scripts/run_two_gpus.sh {MAIN}", "run.log")
        for file in glob.glob("/tmp/results/*.zip") + glob.glob("/tmp/results/*.tgz"):
            shutil.copy(file, KEEP)
        for file in glob.glob("/tmp/results/*/images.csv"):  # the numbers themselves, in case something stopped before the packing
            shutil.copy(file, f"{KEEP}/{os.path.basename(os.path.dirname(file))}_images.csv")
    else:
        do(f"cd {CODE} && bash scripts/run_follow_up.sh {PART} {MAIN} /tmp/results/{PART}", "run.log")
        do(f"cd {CODE} && python scripts/pack_results.py /tmp/results/{PART} {KEEP}/{PART}.zip --portraits")
do(f"ls -la {KEEP}")
