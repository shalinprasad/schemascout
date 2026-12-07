"""Write the one shared team notebook (Colab, "Run all") with the code inside it.

Run from the repo root after committing: python team/make_notebooks.py
- notebooks/team_colab.ipynb: the template in git (no code inside, placeholders);
- data/team_send/schemascout_team.ipynb: the notebook to upload to Colab and share. It
  carries a git bundle of HEAD (base64) and the BIRD-train tuned weights. Every job saves
  into the shared drive "schemascout_team"; the jobs wait for each other through it and
  the last one to finish merges (scripts/team_run.sh).
"""

import base64
import json
import subprocess
from pathlib import Path

# beta, lambda, hops, reranker chosen by scripts/tune.py on BIRD train (Colab run of
# 2026-12-06, commit 58697b1); the same text tune.py wrote to Shalin's tuned.yaml.
TUNED_BASE = """# Written by scripts/tune.py (beta, lambda, hops, reranker) and scripts/tune_e2e.py
# (gamma, k) from the BIRD train tune split. Trials: results/tuning/.
full_method: full_rerank
fusion:
  beta: 0.25
structure:
  fk_lambda: 0.1
  max_path_hops: 3
"""


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(True)}


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def notebook(commit: str, bundle_b64: str) -> dict:
    cells = [
        md("""
# SchemaScout team run: read this first

Everyone presses **Run all** once. Results save themselves in the shared drive
**schemascout_team**; nothing to download or send. The jobs pass the baton through it:

| Job | What it runs (T4 GPU; p4 CPU) | Status |
|---|---|---|
| `p1` | tune γ, k on BIRD train; end-to-end seed 42 | done |
| `p2` | BIRD dev retrieval, budget + legacy documents | |
| `p3` | SpiderUnion retrieval, E4, B5 CRUSH4SQL | |
| `p4` | B6 JAR (CPU is enough) | |
| `p5` | bird_pooled retrieval, budget + legacy (part of p2) | |
| `p6` | end-to-end seed 43 (part of p2) | |
| `p7` | end-to-end seed 44 (part of p3) | |

Shalin tells each person which job to run. One machine per job, never two.

Whoever finishes **last** combines everything (checks, analysis, report) into
`schemascout_team/schemascout_results.zip`. Nobody has to do it by hand.

**What you do**
1. `File → Save a copy in Drive`, and work in that copy (in this shared notebook Colab
   turns Run all off, and everyone shares the JOB box).
2. `Runtime → Change runtime type → T4 GPU` → Save (p4: CPU).
3. Cell 1: set **JOB** to your job.
4. `Runtime → Run all`. Allow access to Google Drive when asked.
5. Keep the tab open until the last cell prints **ALL DONE**.

**How it runs**
- Cells 1–4 set up by themselves (~15 min): code, Python packages, the Qwen 7B model.
- Cell 5 is a safety check. If it says **PREFLIGHT FAILED**, nothing else runs: send
  Shalin a screenshot.
- Cell 7 is the long run: one line per step; every finished part is saved at once in
  `schemascout_team/`.
- At **FINISHED SUCCESSFULLY** (a box of `####`), message Shalin.
- Colab disconnected or hit a usage limit? Open the notebook and Run all again: finished
  work is skipped. Please do not edit any code.
"""),
        code("""
# 1. Your job: pick it from the list
JOB = 'p1'  #@param ['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'merge']
import os
import subprocess

assert JOB in ('p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'merge'), JOB
from google.colab import drive

drive.mount('/content/drive')
TEAM = '/content/drive/Shareddrives/schemascout_team'     # the shared drive
if not os.path.isdir(TEAM):
    raise SystemExit('Shared drive schemascout_team not found: ask Shalin to add you, '
                     'then Runtime -> Disconnect and delete runtime, and Run all again')
REPO = '/content/schemascout'
LOCAL = '/content/local'                                  # SQLite data: Colab disk
WORK = f'{TEAM}/{JOB}'                                    # this job's files
# p5 and p6 are parts of p2, p7 of p3: their run files go into the parent's runs folder.
RUNS = f"{TEAM}/{dict(p5='p2', p6='p2', p7='p3').get(JOB, JOB)}/runs"
LLM_JOBS = ('p1', 'p3', 'p6', 'p7')                      # jobs that call Qwen
GPU_JOBS = ('p1', 'p2', 'p3', 'p5', 'p6', 'p7')
os.makedirs(WORK, exist_ok=True)
os.environ.update(JOB=JOB, WORK=WORK, TEAM=TEAM, MPLBACKEND='Agg')
print('job', JOB, '-> results in', RUNS if JOB != 'merge' else TEAM)
"""),
        code(f"""
# 2. The code (inside this notebook: commit {commit}) and where everything goes
import base64
import shutil

BUNDLE = '{bundle_b64}'
TUNED_BASE = '''{TUNED_BASE}'''
if not os.path.exists(REPO):
    with open('/content/schemascout.bundle', 'wb') as fh:
        fh.write(base64.b64decode(BUNDLE))
    !git clone -q /content/schemascout.bundle {{REPO}}


def link(rel, target):
    # REPO/rel -> target (your Drive for results, the Colab disk for data)
    os.makedirs(target, exist_ok=True)
    path = f'{{REPO}}/{{rel}}'
    if os.path.islink(path):
        os.remove(path)
    else:
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.symlink(target, path)


if JOB != 'merge':          # the merge works on this machine's disk
    link('results/runs', RUNS)
    link('results/tuning', f'{{WORK}}/tuning')
    link('.cache', f'{{WORK}}/cache')          # LLM answers, kept across disconnects
    link('indexes', f'{{WORK}}/indexes')
    link('results/error_analysis', f'{{LOCAL}}/error_analysis')
for name in ['bird', 'bird_train', 'spider', 'jar']:
    link(f'data/{{name}}', f'{{LOCAL}}/{{name}}')
# Tuned weights: tuned_base.yaml (beta, lambda, hops, reranker) for every retrieval run;
# tuned.yaml adds gamma and k for the end-to-end runs.
open(f'{{REPO}}/configs/tuned_base.yaml', 'w').write(TUNED_BASE)
tuned = f'{{REPO}}/configs/tuned.yaml'
if os.path.islink(tuned) or os.path.exists(tuned):
    os.remove(tuned)
if JOB == 'p1':       # tune_e2e.py adds gamma and k here; p2 and p3 wait for them
    if not os.path.exists(f'{{WORK}}/tuned.yaml'):
        open(f'{{WORK}}/tuned.yaml', 'w').write(TUNED_BASE)
    os.symlink(f'{{WORK}}/tuned.yaml', tuned)
%cd {{REPO}}
!git ls-files -z results/runs results/tuning | xargs -0 -r git update-index --skip-worktree
!git log --oneline -1 && git status --short --untracked-files=no | head -3
"""),
        code("""
# 3. Python 3.11 + the exact package versions (about 3-5 min)
%cd {REPO}
!pip -q install uv
!uv venv -q --python 3.11 .venv
!uv pip install -q --python .venv/bin/python -r requirements.txt
!uv pip install -q --python .venv/bin/python --no-deps -e .
!.venv/bin/python -c "import torch, mip, schemascout; print('GPU:', torch.cuda.is_available())"
"""),
        code("""
# 4. Ollama + Qwen2.5-7B-Instruct (only jobs that call it; about 5 min)
import time
import urllib.request

if JOB in LLM_JOBS:
    !apt-get -qq install -y zstd > /dev/null
    !curl -fsSL https://ollama.com/install.sh | sh > /dev/null
    subprocess.Popen(['ollama', 'serve'], stdout=open('/content/ollama.log', 'w'),
                     stderr=subprocess.STDOUT)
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
        code(f"""
# 5. Preflight: stops "Run all" here if anything is wrong
problems = []
gpu = subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True,
                     capture_output=True, text=True).stdout.strip()
print('GPU:', gpu or 'none')
os.environ['SCHEMASCOUT_DEVICE'] = 'cuda' if gpu else 'cpu'
if not gpu and JOB in GPU_JOBS:
    problems.append('no GPU: Runtime -> Change runtime type -> T4 GPU (or Colab usage limit)')
head = subprocess.run('git rev-parse --short HEAD', shell=True, capture_output=True,
                      text=True, cwd=REPO).stdout.strip()
dirty = subprocess.run('git status --short --untracked-files=no', shell=True,
                       capture_output=True, text=True, cwd=REPO).stdout.strip()
print('code:', head, '| clean:', not dirty)
if head != '{commit}' or dirty:
    problems.append(f'code is {{head}} (clean: {{not dirty}}), expected {commit}')
tests = subprocess.run('.venv/bin/pytest -q', shell=True, capture_output=True, text=True,
                       cwd=REPO)
print('tests:', tests.stdout.strip().splitlines()[-1])
if tests.returncode:
    problems.append('tests failed')
if JOB in LLM_JOBS and gpu:
    !pip -q install ollama
    import ollama
    # A full-size prompt (about 7,000 tokens, context 8,192 as the agent uses), sent to
    # Ollama directly so nothing goes into the LLM cache: once to load, once warm.
    ddl = 'CREATE TABLE t (id INTEGER, name TEXT, value REAL);\\n'
    for label, extra in (('first (loads the model)', ''), ('warm', ' ')):
        t0 = time.time()
        ollama.Client(timeout=600).generate(
            model='qwen2.5:7b-instruct', prompt=ddl * 450 + 'Count rows of t.' + extra,
            options={{'temperature': 0, 'num_ctx': 8192, 'num_predict': 64}}, keep_alive='30m')
        secs = time.time() - t0
        print(f'full-size prompt, {{label}}: {{secs:.1f}} s')
    ps = subprocess.run('ollama ps', shell=True, capture_output=True, text=True).stdout
    print(ps.strip())
    if '100% GPU' not in ps:
        problems.append('Qwen is not fully on the GPU')
    if secs > 60:
        problems.append(f'one warm full-size call took {{secs:.0f}} s (the limit is 120 s)')
if problems:
    raise SystemExit('PREFLIGHT FAILED: ' + '; '.join(problems))
print('PREFLIGHT OK')
"""),
        code("""
# 6. Your job (scripts/team_run.sh): long, keep this tab open. Stops at the first error;
#    Run all again skips everything already finished. Log: schemascout_team/<job>/run.log
%cd {REPO}
LOG = f'{WORK}/run.log'
!bash -c 'set -o pipefail; bash scripts/team_run.sh 2>&1 | tee -a "{LOG}"; echo $? > /tmp/rc'
rc = open('/tmp/rc').read().strip()
if rc != '0':
    raise SystemExit(f'the job stopped with an error (exit {rc}): send Shalin a screenshot')
"""),
        code("""
# 7. Where things are
for p in ['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7']:
    done = any(os.path.exists(f'{TEAM}/{p}/{m}') for m in ('DONE', 'PART_DONE'))
    print(p, 'finished' if done else 'not finished yet')
if os.path.exists(f'{TEAM}/schemascout_results.zip'):
    print('All results merged:', 'schemascout_team/schemascout_results.zip')
print('ALL DONE: your part is saved in schemascout_team/' + JOB + '. You can close this tab.')
"""),
    ]
    return {"cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main() -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    Path("notebooks/team_colab.ipynb").write_text(
        json.dumps(notebook("COMMIT", "BUNDLE"), indent=1) + "\n")
    send = Path("data/team_send")
    send.mkdir(parents=True, exist_ok=True)
    bundle = send / "schemascout.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "HEAD", "main"], check=True,
                   capture_output=True)
    b64 = base64.b64encode(bundle.read_bytes()).decode()
    out = send / "schemascout_team.ipynb"
    out.write_text(json.dumps(notebook(commit, b64), indent=1) + "\n")
    print(f"{out} for commit {commit} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
