# Shalin — merge everyone's results and build the report (CPU)

## Your job

Run this **only after all four jobs printed `Done`** (check that
`schemascout_runs/team/p1 … p4/` each have a `runs` folder and a `run.log` ending in `Done`).

It copies every run into `results/runs/` (and stops if two people produced the same
file), takes Person 1's `tuned.yaml` and tuning files, then runs the checks
(1/2/3+ breakdown, 1 − C@10, legacy vs budget), missing-FK statistics, the error
analysis and the report, and writes `schemascout_runs/schemascout_results.zip`.
Older runs with the same file names are moved to `results/runs_superseded/`, never
overwritten. Download the zip and tell Claude where it is: it unzips it into the
project and regenerates the report on the laptop.

Rough time: ~30 min. Depends on: everyone.

The shared folder is your own, so skip step 1 below.

## Before you start (once, 5 min)

1. Shalin has shared the Drive folder `schemascout_runs` with you. In Google Drive open
   **Shared with me**, right-click `schemascout_runs` → **Organize → Add shortcut →
   My Drive**. (Colab only sees folders in My Drive.)
2. Open <https://colab.research.google.com> → **File → Upload notebook** → choose
   `schemascout_merge.ipynb` from this folder.
3. **Runtime → Change runtime type → CPU** is enough.

## Run it

Run the cells **one at a time**, top to bottom (click a cell, press Shift+Enter, wait
for it to finish, read the output):

| Cell | What it does | You should see |
|---|---|---|
| 1 | mounts your Drive (allow access when asked) | `job merge \| shared folder found: True` |
| 2 | gets the code and copies the inputs | a commit line, then `data` and `results` listings |
| 3 | installs Python packages (3–5 min) | `GPU: False` (fine) |
| 4 | nothing | `job merge needs no LLM` |
| 5 | **preflight** checks | **`PREFLIGHT OK`** — if it says `PREFLIGHT FAILED`, stop and send Shalin a screenshot |
| 6 | **your job** (long: keep the tab open) | `===== [merge] ...` step lines, and finally `===== [merge] Done` |
| 7 | lists what you produced | the number of run files |

Your results are saved in `schemascout_runs/team/merge/` **as they finish**, so you do
not need to send any files: tell Shalin when cell 6 printed `Done`.

## If something goes wrong

- **Colab disconnected, or "usage limit"**: reconnect (later, if it is the limit), then
  run cells 1–6 again. Finished runs are skipped and LLM answers are cached, so it
  continues where it stopped.
- **An error in cell 6**: the job stops at the first error on purpose. Send Shalin a
  screenshot of the last lines, or the file `schemascout_runs/team/merge/run.log`.
- Do not change any code, setting or file. Do not run other people's notebooks.
