# Colab T4 run of the report notebook (full study)

Results archive from one Run all of `notebooks/fp4_experiments.ipynb` with `FULL_STUDY = True`, on a
Tesla T4, at commit 2ed0ca9 (see `run.json`). Copied unchanged except that model checkpoints (`.npz`)
are left out. `commands.jsonl` lists every command the notebook ran; `extended/verdicts.md` holds the
pre-registered verdicts and `extended/*.csv` the per-epoch accuracies they are computed from.

Recompute the verdicts from the CSVs:

    python apps/fp4_stats.py docs/results/colab_t4_full_study/extended --out /tmp/verdicts.md
