"""Write one Kaggle kernel folder per job (kaggle/jobs/<name>/) from job_template.py.

Usage: python kaggle/make_jobs.py   then   python kaggle/make_jobs.py --push <name> [...]  (uses that job's account)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
USER = "fahimshakiltamim"
# Team accounts (each owner agreed); token files are local only, never in the repo. 5 CPU sessions per account.
TOKENS = {"fahimshakiltamim": "~/.kaggle/access_token", "tamim2500": "~/.kaggle_acct2/access_token",
          "shegufatasnim": "~/.kaggle_acct3/access_token", "zaimataheri1704054": "~/.kaggle_acct4/access_token"}
TEAM = ["tamim2500", "shegufatasnim", "zaimataheri1704054"]
PILOT = "phases/phase_2_pilot_ds1/run_pilot.py"
TUNE = "phases/phase_2_pilot_ds1/tune_ds1.py"
EVID = ["TMC", "ETMC", "RCML", "DBF"]
OTHER = ["TMUR", "B1", "B2-Concat", "B2-MCD"]


def pilot(ds, splits=None, trains=None):
    a = [PILOT, "--dataset", ds, "--device", "cpu", "--allow-unfrozen"]
    a += ["--split-seeds", *map(str, splits)] if splits else []
    return a + (["--train-seeds", *map(str, trains)] if trains else [])


JOBS = {
    "t2-ds1-pilot": {"steps": [pilot("DS1")], "kernels": []},
    "t2-ds4-tune-pilot": {"steps": [[TUNE, "--dataset", "DS4", "--device", "cpu"], pilot("DS4")], "kernels": []},
    "t2-ds8-tune-a": {"steps": [[TUNE, "--dataset", "DS8", "--device", "cpu", "--methods", *EVID]], "kernels": []},
    "t2-ds8-tune-b": {"steps": [[TUNE, "--dataset", "DS8", "--device", "cpu", "--methods", *OTHER]], "kernels": []},
}
# DS8 tuning, one method per job (parallel on the teammate accounts; t2-ds8-tune-a/b on account 1 are the slower
# sequential copies started first -- whichever finishes first supplies the tuning JSON, the trials are seeded).
for i, m in enumerate(EVID + OTHER):
    JOBS[f"t2-ds8-tune-{m.lower()}"] = {"steps": [[TUNE, "--dataset", "DS8", "--device", "cpu", "--methods", m]],
                                        "kernels": [], "user": "tamim2500" if i % 2 == 0 else "shegufatasnim"}

# DS8 pilot: one job per (split seed, train seed) so each stays far below Kaggle's 12 h limit.
# Spread over the two teammate accounts; DS8 tuning JSONs are added to each account's bundle beforehand.
DS8_SHARDS = [(s, t) for s in (42, 123, 999) for t in (0, 1, 2)]
for i, (s, t) in enumerate(DS8_SHARDS):
    JOBS[f"t2-ds8-pilot-s{s}-t{t}"] = {"steps": [pilot("DS8", [s], [t])], "kernels": [],
                                       "user": TEAM[i % 3]}

def kaggle_env(user: str) -> dict:
    import os
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = Path(TOKENS[user]).expanduser().read_text().strip()
    return env


def push(name: str) -> str:
    import subprocess
    user = JOBS[name].get("user", USER)
    r = subprocess.run([str(HERE.parent.parent / ".venv" / "bin" / "kaggle"), "kernels", "push", "-p",
                        str(HERE / "jobs" / name)], env=kaggle_env(user), capture_output=True, text=True)
    return (r.stdout + r.stderr).strip().splitlines()[-1]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--push":
        for n in sys.argv[2:]:
            print(n, "->", push(n))
        raise SystemExit(0)
    tpl = (HERE / "job_template.py").read_text()
    for name, job in JOBS.items():
        d = HERE / "jobs" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.py").write_text(tpl.replace("__JOB__", name).replace("__STEPS__", json.dumps(job["steps"])))
        user = job.get("user", USER)
        meta = {"id": f"{user}/{name}", "title": name, "code_file": "job.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
                "dataset_sources": [f"{user}/team2-tamim-bundle"], "competition_sources": [],
                "kernel_sources": job["kernels"]}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        print(name, len(job["steps"]), "steps")
