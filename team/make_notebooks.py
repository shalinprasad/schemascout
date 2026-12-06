"""Write the one shared team notebook (Colab, "Run all") with the code inside it.

Run from the repo root after committing: python team/make_notebooks.py
- notebooks/team_colab.ipynb: the template in git (no code inside, placeholders);
- data/team_send/schemascout_team.ipynb: the notebook to upload to Colab and share. It
  carries a git bundle of HEAD (base64) and the BIRD-train tuned weights, so the people
  running it need no files and no shared folder: each picks a job and presses Run all.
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
# SchemaScout — team run (choose your job, then Run all)

| Job | Who | Runtime | What it runs |
|---|---|---|---|
| `p1` | Person 1 | **T4 GPU** | tune γ and k on BIRD train, then end-to-end seed 42 |
| `p2` | Person 2 | **T4 GPU** | BIRD + pooled retrieval, legacy docs; round 2: end-to-end seed 43 |
| `p3` | Person 3 | **T4 GPU** | Spider retrieval, E4, B5 CRUSH4SQL; round 2: end-to-end seed 44 |
| `p4` | Shalin | CPU is enough | B6 JAR |
| `merge` | Shalin, at the end | CPU | collects everyone's zips, checks, report |

**How to run**
1. `Runtime → Change runtime type → T4 GPU` (p4 and merge: CPU is fine).
2. In cell 1 pick **your job** from the list. Leave γ and k alone.
3. `Runtime → Run all`. Allow access to **your own** Google Drive when asked (your
   results are kept there, in `My Drive/schemascout_<job>/`, so a disconnect loses
   nothing: just Run all again).
4. It stops by itself if a check fails: send Shalin a screenshot.
5. At the end your browser downloads `schemascout_<job>_results.zip`: send it to Shalin.

**p2 and p3, round 2:** when person 1 is done, Shalin writes γ and k into cell 1. Reload
the notebook and Run all again: your finished runs are skipped and the end-to-end run starts.
"""),
        code("""
# 1. Your job (pick from the list). GAMMA and K: only Shalin fills them, from person 1.
JOB = 'p1'  #@param ['p1', 'p2', 'p3', 'p4', 'merge']
GAMMA = ''  #@param {type:'string'}
K = ''  #@param {type:'string'}
import os
import subprocess

assert JOB in ('p1', 'p2', 'p3', 'p4', 'merge'), JOB
from google.colab import drive

drive.mount('/content/drive')
REPO = '/content/schemascout'
LOCAL = '/content/local'                                  # SQLite data: Colab disk
WORK = f'/content/drive/MyDrive/schemascout_{JOB}'        # your results: your Drive
if JOB == 'merge':
    WORK = '/content/drive/MyDrive/schemascout_runs'      # Shalin's main folder
os.makedirs(WORK, exist_ok=True)
os.environ.update(JOB=JOB, WORK=WORK, MPLBACKEND='Agg', TEAM='/content/team')
print('job', JOB, '-> results in', WORK)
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


if JOB == 'merge':
    for rel in ['results/runs', 'results/tuning', 'results/error_analysis', '.cache', 'indexes']:
        link(rel, f'{{WORK}}/{{rel}}')
else:
    link('results/runs', f'{{WORK}}/runs')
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
if JOB == 'p1':       # tune_e2e.py adds gamma and k; kept on your Drive
    if not os.path.exists(f'{{WORK}}/tuned.yaml'):
        open(f'{{WORK}}/tuned.yaml', 'w').write(TUNED_BASE)
    os.symlink(f'{{WORK}}/tuned.yaml', tuned)
elif JOB in ('p2', 'p3') and GAMMA.strip() and K.strip():
    open(tuned, 'w').write(TUNED_BASE.replace(
        'fusion:\\n', f'fusion:\\n  gamma: {{float(GAMMA)}}\\n') + f'k: {{int(K)}}\\n')
    print('round 2: gamma', GAMMA, 'k', K)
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
# 4. Ollama + Qwen2.5-7B-Instruct (p1, p2, p3 only; about 5 min)
import time
import urllib.request

if JOB in ('p1', 'p2', 'p3'):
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
if not gpu and JOB in ('p1', 'p2', 'p3'):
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
if JOB in ('p1', 'p2', 'p3') and gpu:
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
# 6. Merge only (Shalin): unzip everyone's results from My Drive/schemascout_runs/team_zips/
if JOB == 'merge':
    for p in ['p1', 'p2', 'p3', 'p4']:
        z = f'{WORK}/team_zips/schemascout_{p}_results.zip'
        if not os.path.exists(z):
            raise SystemExit(f'missing {z}: put the four zips in schemascout_runs/team_zips/')
        !rm -rf /content/team/{p} && mkdir -p /content/team/{p}
        !unzip -q "{z}" -d /content/team/{p}
    !ls /content/team/*
"""),
        code("""
# 7. Your job (scripts/team_run.sh): long, keep this tab open. Stops at the first error;
#    Run all again skips everything already finished. Log: <your results folder>/run.log
%cd {REPO}
LOG = f'{WORK}/run.log'
!bash -c 'set -o pipefail; bash scripts/team_run.sh 2>&1 | tee -a "{LOG}"; echo $? > /tmp/rc'
rc = open('/tmp/rc').read().strip()
if rc != '0':
    raise SystemExit(f'the job stopped with an error (exit {rc}): send Shalin the last lines')
"""),
        code("""
# 8. Your results zip (also kept in your Drive): send it to Shalin
import zipfile

from google.colab import files

if JOB == 'merge':
    out = f'{WORK}/schemascout_results.zip'
    parts = ['results/runs', 'results/tuning', 'results/error_analysis',
             'results/fk_stats.json', 'results/summary.csv', 'results/figures',
             'docs/results.md', 'configs/tuned.yaml']
    root = REPO
else:
    out = f'/content/schemascout_{JOB}_results.zip'
    parts = ['runs', 'tuning', 'tuned.yaml', 'run.log']
    root = WORK
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
    for part in parts:
        base = os.path.join(root, part)
        paths = [base] if os.path.isfile(base) else [
            os.path.join(d, f) for d, _, fs in os.walk(base, followlinks=True) for f in fs]
        for path in paths:
            zf.write(path, os.path.relpath(path, root))
print(out, os.path.getsize(out) // 1024, 'KB')
if JOB != 'merge':
    shutil.copy(out, WORK)
files.download(out)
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
