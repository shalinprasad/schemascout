"""Write notebooks/team_colab.ipynb (JOB = p1) and one copy per person in data/team_send/.

Run from the repo root: python team/make_notebooks.py. The per-person copies differ only
in the JOB line, so each teammate opens their notebook and runs it without editing.
"""

import json
import shutil
from pathlib import Path

JOBS = {
    "p1": "Person 1", "p2": "Person 2", "p3": "Person 3", "p4": "Person 4",
    "merge": "Shalin, at the end",
}


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(True)}


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def notebook(job: str, commit: str) -> dict:
    cells = [
        md(f"""
# SchemaScout — team run, job `{job}` ({JOBS[job]})

Your instructions are in the README that came with this notebook. In short:
1. `Runtime → Change runtime type → T4 GPU` (job `p4` and `merge`: CPU is enough).
2. The shared folder `schemascout_runs` must be in your Drive: *Shared with me* →
   right-click → *Organize → Add shortcut → My Drive*.
3. Run the cells **one at a time**, top to bottom, and read each output first.
   Cell 5 must print `PREFLIGHT OK` before you run cell 6.
4. After a disconnect, run cells 1–6 again: finished runs are skipped.
"""),
        code(f"""
# 1. Settings (already filled in for you: do not change)
import os

from google.colab import drive

JOB = '{job}'
EXPECT = '{commit}'   # the code version everyone runs
drive.mount('/content/drive')
SAVE = '/content/drive/MyDrive/schemascout_runs'   # the shared folder (shortcut)
TEAM = f'{{SAVE}}/team'          # your results go to team/<JOB>/ only
REPO = '/content/schemascout'
LOCAL = '/content/local'       # SQLite data on the Colab disk (fast)
PY = f'{{REPO}}/.venv/bin/python -W ignore'
os.environ.update(JOB=JOB, TEAM=TEAM, MPLBACKEND='Agg')
os.makedirs(f'{{TEAM}}/{{JOB}}', exist_ok=True)
print('job', JOB, '| shared folder found:', os.path.exists(f'{{SAVE}}/code/schemascout.bundle'))
"""),
        code("""
# 2. Code, inputs from the shared folder, and where results go
import shutil
import subprocess

if not os.path.exists(REPO):
    !git clone -q "$SAVE/code/schemascout.bundle" "$REPO"
else:
    !cd "$REPO" && git fetch -q "$SAVE/code/schemascout.bundle" main
    !cd "$REPO" && git merge -q --ff-only FETCH_HEAD


def link(rel, target):
    # Point REPO/rel at target (a folder that survives on Drive, or the local disk).
    os.makedirs(target, exist_ok=True)
    path = f'{REPO}/{rel}'
    if os.path.islink(path):
        os.remove(path)
    else:
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.symlink(target, path)


if JOB == 'merge':   # the final results go into Shalin's main results folders
    for rel in ['results/runs', 'results/tuning', 'results/error_analysis', '.cache']:
        link(rel, f'{SAVE}/{rel}')
else:                # each person writes only into team/<JOB>/
    link('results/runs', f'{TEAM}/{JOB}/runs')
    link('results/tuning', f'{TEAM}/{JOB}/tuning')
    link('.cache', f'{TEAM}/{JOB}/cache')   # LLM answers: kept across disconnects
    link('results/error_analysis', f'{LOCAL}/error_analysis')
# Same indexes and JAR data for everyone (copied from the shared folder, a few MB).
link('indexes', f'{LOCAL}/indexes')
!cp -rn "$SAVE/indexes/." "$LOCAL/indexes/"
link('data/jar', f'{LOCAL}/jar')
!cp -rn "$SAVE/data/jar/." "$LOCAL/jar/"
# BIRD and Spider on the Colab disk: SQLite reads over Drive are far too slow.
for name in ['bird', 'bird_train', 'spider']:
    link(f'data/{name}', f'{LOCAL}/{name}')
if JOB in ('p3', 'p4', 'merge') and not os.path.exists(f'{LOCAL}/spider/spider_UNION.txt'):
    !cp -r "$SAVE/data/spider/." "$LOCAL/spider/"
# Tuned weights: beta, lambda, hops, reranker from the shared folder. Person 1 adds
# gamma and k; persons 2 and 3 pick that version up later by themselves.
tuned = f'{REPO}/configs/tuned.yaml'
if os.path.islink(tuned) or os.path.exists(tuned):
    os.remove(tuned)
source = f'{TEAM}/p1/tuned.yaml'
if JOB != 'p1' or not os.path.exists(source):
    source = f'{SAVE}/tuned.yaml'
shutil.copy(source, tuned)
print('tuned.yaml from', source)
if JOB == 'p1' and not os.path.exists(f'{TEAM}/p1/tuning/bird_train_tune.json'):
    shutil.copy(f'{SAVE}/results/tuning/bird_train_tune.json', f'{TEAM}/p1/tuning/')
# Old runs tracked in git now sit behind the links: let git skip them (clean tree).
%cd $REPO
!git ls-files -z results/runs results/tuning | xargs -0 -r git update-index --skip-worktree
!git log --oneline -1 && git status --short --untracked-files=no | head -3
!ls -la data results
"""),
        code("""
# 3. Python 3.11 + the exact package versions (about 3-5 min)
%cd $REPO
!pip -q install uv
!uv venv --python 3.11 .venv
!uv pip install --python .venv/bin/python -r requirements.txt
!uv pip install --python .venv/bin/python --no-deps -e .
!.venv/bin/python -c "import torch, mip, schemascout; print('GPU:', torch.cuda.is_available())"
"""),
        code("""
# 4. Ollama + Qwen2.5-7B-Instruct (jobs p1, p2, p3; p4 and merge skip this)
import time
import urllib.request

if JOB in ('p1', 'p2', 'p3'):
    !apt-get -qq install -y zstd > /dev/null
    !curl -fsSL https://ollama.com/install.sh | sh > /dev/null
    log = open('/content/ollama.log', 'w')
    subprocess.Popen(['ollama', 'serve'], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(30):
        try:
            urllib.request.urlopen('http://127.0.0.1:11434')
            break
        except Exception:
            time.sleep(1)
    !ollama pull qwen2.5:7b-instruct > /dev/null 2>&1
    !ollama list
else:
    print('job', JOB, 'needs no LLM')
"""),
        code("""
# 5. Preflight: run cell 6 only if this prints PREFLIGHT OK
problems = []
gpu = subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True,
                     capture_output=True, text=True).stdout.strip()
print('GPU:', gpu or 'none')
os.environ['SCHEMASCOUT_DEVICE'] = 'cuda' if gpu else 'cpu'
if not gpu and JOB in ('p1', 'p2', 'p3'):
    problems.append('no GPU: Runtime -> Change runtime type -> T4 GPU (or Colab usage limit)')
head = subprocess.run('git rev-parse --short HEAD', shell=True, capture_output=True,
                      text=True, cwd=REPO).stdout.strip()
dirty = subprocess.run('git status --short --untracked-files=no', shell=True,
                       capture_output=True, text=True, cwd=REPO).stdout.strip()
print('code:', head, '| clean:', not dirty)
if not head.startswith(EXPECT) or dirty:
    problems.append(f'code is {head} (clean: {not dirty}), expected {EXPECT}')
tests = subprocess.run('.venv/bin/pytest -q', shell=True, capture_output=True, text=True,
                       cwd=REPO)
print('tests:', tests.stdout.strip().splitlines()[-1])
if tests.returncode:
    problems.append('tests failed')
n_idx = len([d for d in os.listdir(f'{REPO}/indexes') if
             os.path.exists(f'{REPO}/indexes/{d}/index_meta.json')])
print('indexes copied:', n_idx)
if n_idx < 6:
    problems.append(f'only {n_idx} indexes copied (want 6)')
if JOB in ('p3', 'p4', 'merge'):
    union = open(f'{REPO}/data/spider/spider_UNION.txt').read().splitlines()
    dbs = sorted({line.split('.', 1)[0] for line in union if line.strip()})
    gone = [d for d in dbs if not os.path.exists(f'{REPO}/data/spider/database/{d}/{d}.sqlite')]
    print('SpiderUnion DBs', len(dbs), '| missing', len(gone))
    if gone:
        problems.append(f'Spider DBs missing: {gone[:5]}')
if JOB in ('p1', 'p2', 'p3') and gpu:
    !pip -q install ollama
    import ollama
    # A full-size prompt (about 7,000 tokens, context 8,192 as the agent uses), sent to
    # Ollama directly so nothing goes into the LLM cache. Twice: load, then warm.
    ddl = 'CREATE TABLE t (id INTEGER, name TEXT, value REAL);\\n'
    for label, extra in (('first (loads the model)', ''), ('warm', ' ')):
        t0 = time.time()
        ollama.Client(timeout=600).generate(
            model='qwen2.5:7b-instruct', prompt=ddl * 450 + 'Count rows of t.' + extra,
            options={'temperature': 0, 'num_ctx': 8192, 'num_predict': 64}, keep_alive='30m')
        secs = time.time() - t0
        print(f'full-size prompt, {label}: {secs:.1f} s')
    ps = subprocess.run('ollama ps', shell=True, capture_output=True, text=True).stdout
    print(ps.strip())
    if '100% GPU' not in ps:
        problems.append('Qwen is not fully on the GPU')
    if secs > 60:
        problems.append(f'one warm full-size call took {secs:.0f} s (the limit is 120 s)')
print('PREFLIGHT OK' if not problems else 'PREFLIGHT FAILED: ' + '; '.join(problems))
"""),
        code("""
# 6. Your job (scripts/team_run.sh). Stops at the first error; re-running skips finished
#    runs. The log is saved next to your results: team/<JOB>/run.log
%cd $REPO
!bash scripts/team_run.sh 2>&1 | tee -a "$TEAM/$JOB/run.log"
"""),
        code("""
# 7. When cell 6 printed "Done": what you hand back (it is already in the shared folder)
%cd $REPO
!ls "$TEAM/$JOB/runs" | grep -c jsonl
!ls -la "$TEAM/$JOB"
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    import subprocess

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    out = Path("notebooks/team_colab.ipynb")
    out.write_text(json.dumps(notebook("p1", "COMMIT"), indent=1) + "\n")
    send = Path("data/team_send")
    shutil.rmtree(send, ignore_errors=True)
    for job in JOBS:
        folder = send / job
        folder.mkdir(parents=True)
        nb = json.dumps(notebook(job, commit), indent=1) + "\n"
        (folder / f"schemascout_{job}.ipynb").write_text(nb)
        readme = Path(f"team/{job}.md")
        if readme.exists():
            shutil.copy(readme, folder / "README.md")
    print("notebooks for commit", commit, "->", send)


if __name__ == "__main__":
    main()
