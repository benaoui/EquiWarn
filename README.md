# EquiWarn

Code and results for the article:

> A. Benaoui, "EquiWarn: Group- and Class-Conditional Conformal Guarantees for Multi-Horizon Early Warning of At-Risk Students", submitted to the *International Journal of Intelligent Engineering and Systems* (IJIES), 2026.

EquiWarn is a multi-horizon early warning framework for at-risk students. At each decision week, it scores the students who are still enrolled, then calibrates the scores with **group- and class-conditional (Mondrian) conformal prediction**, so that the coverage guarantee holds for the at-risk students of every group. It also issues **alerts whose false-alert rate is controlled** with the Learn-then-Test procedure.

## Repository structure

```
EquiWarn/
├── notebooks/equiwarn_pilot.ipynb   # complete pipeline as a notebook (features, models, conformal sets, alerts)
├── src/
│   ├── run_models.py                # step 1: features, LR / RF / LightGBM, AUC per week
│   ├── run_conformal.py             # step 2: marginal, Mondrian group, EquiWarn sets; LTT and naive alerts
│   ├── make_results.py              # step 3: summaries, Wilcoxon tests, Figures 2-4
│   └── fig1_framework.py            # Figure 1
├── results/                         # outputs used in the article
├── figures/                         # figures of the article
├── data/README.md                   # how to obtain OULAD
├── requirements.txt
└── LICENSE
```

## Data

The experiments use the Open University Learning Analytics Dataset (OULAD), released under a CC-BY 4.0 licence (Kuzilek, Hlosta and Zdrahal, *Scientific Data*, 4:170171, 2017). It is not included here because of its size. See [`data/README.md`](data/README.md).

## How to reproduce

Python 3.10 or later is required.

```bash
pip install -r requirements.txt
# place the 7 OULAD CSV files in data/oulad/ (see data/README.md)
python src/run_models.py      # about 5 to 10 minutes on a laptop CPU
python src/run_conformal.py   # about 10 to 15 minutes
python src/make_results.py    # a few seconds
python src/fig1_framework.py
```

The OULAD folder can also be given with an environment variable: `OULAD_DIR=/path/to/oulad python src/run_models.py`.

Main settings: decision weeks 2, 4, 6, 8, 10 and 12; training on the 2013 presentations and testing on 2014; 100 calibration/test resamplings grouped by student (50 for the alternative models); alpha = 0.10 for prediction sets; alpha = 0.10 or 0.20 and delta = 0.10 for alerts. Demographic attributes are used only for calibration and auditing, never as model inputs.

The notebook comments are in French; the scripts reproduce every number and figure of the article.

## Licence

The code is released under the MIT licence. OULAD remains under its own CC-BY 4.0 licence.
