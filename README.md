# Top-k Lazy FCA for purchase prediction

This project predicts whether an online shopping session ends in a purchase.
I compare a Lazy FCA classifier with different candidate rankings and top-k
selection strategies, and with four standard classification models.

The dataset is Online Shoppers Purchasing Intention from UCI. It contains
12,330 sessions, 17 predictors and the binary target Revenue. The original CSV
is included in data/raw. About 15.5% of sessions are purchases.

Dataset: https://doi.org/10.24432/C5F88Q

## Run

Python 3.12 was used for the experiment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python run_experiments.py --seeds 42 137 2026
python run_extensions.py
python run_extra_variants.py
python plot_results.py
python build_concept_lattice.py
```

Completed main runs are reused. Add `--force` to the first experiment command
to recompute all three splits. On Windows, activate the environment with
`.venv\Scripts\activate`.

Open the notebooks in this order:

1. `notebooks/01_eda.ipynb`: data summary and distributions
2. `notebooks/02_baselines.ipynb`: standard classifiers and saved results
3. `notebooks/03_topk_lazy_fca.ipynb`: rankings, top-k selection and explanations

Each notebook runs independently. Saved main runs are reused by default.
Set `RERUN = True` in the experiment notebooks to recompute them.

Tests can be run with:

```bash
python -m unittest discover -s tests -v
```

## Files

- `src/data.py`: data loading and grouped splits
- `src/descriptions.py`: descriptions and their meet
- `src/pattern_structure.py`: preprocessing and pattern coverage
- `src/candidate_generation.py`: local candidates and the Lazy FCA classifier
- `src/ranking_metrics.py`: candidate ranking scores
- `src/topk_selection.py`: top-k strategies and weighted voting
- `src/baselines.py`: standard classifiers
- `src/evaluation.py`: evaluation metrics and threshold selection
- `src/concept_lattice.py`: exact local pattern concepts and Hasse covers
- `data/raw/`: the original CSV
- `data/processed/`: reserved for derived data; preprocessing is fitted in memory
- `run_experiments.py`: the main comparison on three splits
- `run_extensions.py`: coverage timing and abstention
- `run_extra_variants.py`: the extra ranking score and the 12-condition filter
- `plot_results.py`: plots and readable CSV tables for the five examples
- `build_concept_lattice.py`: the local concept lattice and its full concept table
- `results/`: split indices, selected settings, predictions and numerical results
- `figures/`: plots used in the report and notebook
- `reports/`: report.pdf and presentation.pdf

The split is approximately 60% training, 20% validation and 20% test. Exact
duplicate predictor rows stay together. The ranking, pool, k and threshold
are chosen on validation. The main metric is purchase-class F1.

Selected Lazy FCA has mean test F1 0.652, compared with 0.608 for the starting
version and 0.686 for Random Forest. Further results and limitations are in
the report.

## Concept lattice

The third notebook includes an exact pattern concept lattice for five training
sessions from seed 42. The objects are sources of retained candidates C7, C1,
C8, C2 and C9 for the saved query at CSV row 228. Their labels are o1 to o5.
CSV row numbers start at zero. Revenue is used only as an annotation.

The lattice uses all 17 predictors and the existing training-fitted intervals
and categories. It has 26 concepts and 57 Hasse covers, including an empty
extent with a formal empty box. The diagram is exact for this restricted object
set; it is not the full dataset lattice or necessarily a sublattice of it.
The classifier does not use this illustration to make its predictions.

The figure is in `figures/concept_lattice.png`. Full extents,
intents and source rows are in `results/lattice_concepts.csv` and
`results/lattice_objects.csv`; `results/lattice_edges.csv` lists the covers.
The report contains an additional page explaining the construction.
