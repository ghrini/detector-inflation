# Calibrate Before You Celebrate

Code, detector scores and result files for the paper *Calibrate Before You Celebrate: How Factuality Detectors Misjudge
the Gains of Summary Selection and Deletion* (Ghrini Sai Jella, 2026).

Detectors are often used to pick or edit summaries and then to report the improvement. We compare those reported gains
with gains computed from existing human labels, for best-of-K selection and detect-and-delete.

## Quick start (CPU only)

All detector scores are included, so no GPU is needed to reproduce the results. Python 3.12.

```bash
pip install -r requirements.txt
python code/download_data.py      # raw benchmarks, checked by SHA-256
python code/prep_data.py          # FRANK, RAGTruth, SummEval
python code/prep_falke.py         # candidates from one model
python code/prep_helpsteer.py
bash code/run_analyses.sh         # all analyses, figures, tables and numbers
```

Each `prep_*.py` should print `all sentence ids match the released scores`. To check a run against the released files,
copy them first and compare afterwards:

```bash
cp -r results /tmp/ref_results && cp -r paper /tmp/ref_paper
bash code/run_analyses.sh
python code/compare_results.py /tmp/ref_results /tmp/ref_paper
```

## Where things are

| Paper | Script | Output |
|---|---|---|
| AUROC, document clustering | `code/analyze_meta.py` | `results/meta.csv`, `condcorr_*.csv`, `errcorr_*.csv` |
| Best-of-K selection | `code/analyze_selection.py` | `results/selection_*.csv`, `best_system_*.csv` |
| Near-ties, train/test split, side effects | `code/analyze_extra.py` | `results/extra_*.csv` |
| Label budget, transfer | `code/analyze_budget.py` | `results/budget*.csv` |
| Detect-and-delete | `code/analyze_deletion.py` | `results/deletion_*.csv` |
| Candidates from one model (Appendix D) | `code/analyze_samemodel.py` | `results/samemodel*.csv` |
| Other estimators, refit bootstrap, PPI++ | `code/analyze_checks.py` | `results/checks_*` |
| Sensitivity to fold assignment | `code/fold_sensitivity.py` | `results/fold_sensitivity.csv` |
| Simulations of the propositions | `code/simulate_theory.py` | `results/theory_simulation.txt` |
| Figures, tables, quoted numbers | `code/make_figs_tables.py` | `paper/figs/`, `paper/tables/`, `paper/numbers.tex` |

`code/common.py` holds loading, aggregation and the estimators (fixed, tuned and rate-matched thresholds; isotonic and
document-aware calibration), cross-fitted over document folds and averaged over 20 fold assignments. Most numbers quoted
in the paper are LaTeX macros in `paper/numbers.tex`. The numerical checks in the implementation appendix, dataset facts,
some rounded ranges and figures cited from other papers were typed by hand.

## Scores

`results/scores*/<detector>.parquet` has `pair_id` and `score` (higher = more supported), one row per document-sentence
pair. Detectors: `mc_roberta`, `mc_deberta`, `mc_ft5` (MiniCheck), `factcg`, `alignscore`, `summac_zs`, `qwen_judge`
(Qwen2.5-3B-Instruct) and `qwen_judge_7b` (robustness check, main benchmarks only). `data/pair_ids/` maps ids to
hashes of the sentences (see `data/README.md`).

To re-run the detectors (one GPU; the exact model revisions are in `code/score.py`):

```bash
pip install -r requirements-scoring.txt
python -m venv .venv-summac && .venv-summac/bin/pip install -r requirements-summac.txt
FORCE=1 PY=python SUMMAC_PY=.venv-summac/bin/python bash code/run_scoring.sh
```

Without `FORCE=1`, detectors whose score file exists are skipped. Re-scored values can differ slightly from the released
ones (hardware, batch sizes, library versions); the paper's implementation appendix reports the differences we measured.
Optional settings for a shared GPU: `MEMFRAC` (memory cap), `BSMULT` (batch-size multiplier), `KV_TOKEN_BUDGET` (judge cache).

## Checks

| File | What it compares |
|---|---|
| `code/check_independent.py` | separate reimplementation against the result files (`results/check_independent_full.txt`); run from the top folder |
| `code/check_samemodel.py` | the same for the one-model datasets (`results/samemodel_check.txt`) |
| `code/replication/` | second reimplementation, written from the paper's text, with its own folds (`run.sh` writes `results/replication/numbers.txt`) |
| `results/amp_check.txt` | bf16 against fp32 scores |
| `results/check_encoders_v4.txt`, `check_judge_v4.txt` | detectors under transformers 4.46.3 |
| `results/check_summac_official.txt` | SummaC-ZS against the authors' code |
| `results/qwen_cache_check.txt` | judge with a cached document prefix against full prompts |

## Licence

Code: MIT (`LICENSE`). `code/score.py` follows the inference procedures and prompts of MiniCheck (Apache-2.0), FactCG (MIT),
AlignScore (MIT) and SummaC (Apache-2.0). Models and datasets keep their own licences (`data/README.md`).

## Citation

```bibtex
@misc{jella2026calibrate,
  title  = {Calibrate Before You Celebrate: How Factuality Detectors Misjudge the Gains of Summary Selection and Deletion},
  author = {Jella, Ghrini Sai},
  year   = {2026},
  url    = {https://github.com/ghrini/detector-inflation}
}
```
