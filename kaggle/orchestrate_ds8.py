"""Background orchestrator: wait for DS8 tuning, then launch the 9 DS8 pilot shards.

Every 10 min: download finished jobs (collect_and_report.download). Exit with a message if any job errored.
When all 8 DS8 tuning JSONs exist locally, add them to the bundle, publish a new bundle version on each
teammate account, wait until ready, push the 9 t2-ds8-pilot-* jobs, and exit.
"""
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect_and_report as C  # noqa: E402
from make_jobs import EVID, JOBS, OTHER, TEAM, kaggle_env, push  # noqa: E402

KAGGLE = C.KAGGLE
TUNE_DIR = C.EXP / "results" / "raw_logs" / "phase2_tuning"
SP = Path(sys.argv[1])                      # scratch dir holding kaggle_bundle/experimentation + metadata
TUNE_JOBS = [j for j in JOBS if j.startswith("t2-ds8-tune")]


def ds8_tuned() -> list[str]:
    return [m for m in EVID + OTHER if not (TUNE_DIR / f"DS8__{m}__optuna.json").exists()]


def publish_bundle() -> None:
    dst = SP / "kaggle_bundle" / "experimentation" / "results" / "raw_logs" / "phase2_tuning"
    dst.mkdir(parents=True, exist_ok=True)
    for f in TUNE_DIR.glob("DS*__optuna.json"):
        shutil.copy(f, dst)
    tar = SP / "bundle_ds8tuned.tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        t.add(SP / "kaggle_bundle" / "experimentation", arcname="experimentation")
    for user in TEAM:
        d = SP / f"pub_{user}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        shutil.copy(tar, d / "bundle.tar.gz")
        meta = (SP / "kaggle_bundle_v2" / "dataset-metadata.json").read_text()
        (d / "dataset-metadata.json").write_text(meta.replace("fahimshakiltamim/", f"{user}/"))
        r = subprocess.run([KAGGLE, "datasets", "version", "-p", str(d), "-m", "add DS8 tuning"],
                           env=kaggle_env(user), capture_output=True, text=True)
        print(user, (r.stdout + r.stderr).strip().splitlines()[-1], flush=True)
    for user in TEAM:
        while True:
            r = subprocess.run([KAGGLE, "datasets", "status", f"{user}/team2-tamim-bundle"], env=kaggle_env(user),
                               capture_output=True, text=True)
            if r.stdout.strip().endswith("ready"):
                break
            time.sleep(20)


while True:
    C.download()
    bad = [j for j in JOBS if j in TUNE_JOBS or not j.startswith("t2-ds8-pilot")]
    errs = [j for j in bad if "ERROR" in C.status(j).upper()]
    missing = ds8_tuned()
    print(time.strftime("%H:%M"), "DS8 methods still untuned:", missing, "| errors:", errs, flush=True)
    if errs:
        print("STOP: job error(s):", errs)
        raise SystemExit(2)
    if not missing:
        publish_bundle()
        for j in [j for j in JOBS if j.startswith("t2-ds8-pilot")]:
            print(j, "->", push(j), flush=True)
        print("DS8 pilots launched")
        raise SystemExit(0)
    time.sleep(600)
