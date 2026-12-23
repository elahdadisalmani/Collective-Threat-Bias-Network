# NATN: Neuro-inspired Adaptive Threat Network

Simulation code, precomputed results, figures, and tables for the article

> M. Elahdadi Salmani and M. Nahtani. *A Neuro-Inspired Adaptive Network Model of Collective Threat Bias: Sensitization, Bistability, and Hysteresis in a Minimal Agent-Based Framework.* [journal, year, DOI to be added]

NATN is an agent-based model in which every agent carries threat activation, accumulated threat bias, sensitivity, cognitive regulation, and (optionally) social homeostatic capacity, and in which social ties adapt to the biases of the agents they connect. The model description following the ODD protocol is in [`docs/ODD.md`](docs/ODD.md).

## Contents

| Path | Content |
|:--|:--|
| `natn_model.py` | the agent-based model (`simulate`); `psi=0` is the model of the main experiments |
| `run_all.py` | experiments E1-E8 |
| `run_psi.py` | experiment E9 (erosion of social homeostatic capacity) |
| `mean_field.py`, `mf_tests.py` | mean-field reduction and agent-based tests of its predictions (E10) |
| `make_figs.py`, `make_figs_psi.py`, `make_fig_mf.py` | Figures 1-9 (600 dpi TIFF, written to `figs/`) |
| `make_tables.py` | Tables 2-5 and Supplementary Tables S1-S3 (written to `tables/`) |
| `results/*.json` | precomputed simulation results (30 seeds unless stated in the article) |
| `figs/` | the figures of the article |
| `tables/` | the tables of the article as CSV and Markdown |
| `docs/ODD.md` | model description (ODD protocol) |

## Which script produces which item of the article

| Item of the article | Script | Input |
|:--|:--|:--|
| Figure 1 (CTA, CTB, F_c versus eta) | `make_figs.py` | `results/exp1.json` |
| Figure 2 (CTB map; hysteresis gap) | `make_figs.py` | `results/exp1.json`, `exp2.json` |
| Figure 3 (hysteresis) | `make_figs.py` | `results/exp2.json` |
| Figure 4 (persistence, recovery) | `make_figs.py` | `results/exp3.json` |
| Figure 5 (topology) | `make_figs.py` | `results/exp4.json` |
| Figure 6 (spread under local exposure) | `make_figs.py` | `results/exp5.json` |
| Figure 7 (ablation, sensitivity) | `make_figs.py` | `results/exp6.json`, `exp7.json` |
| Figure 8, Table 4 | `make_figs_psi.py` | `results/psi1.json`, `psi2.json`, `psi3.json` |
| Figure 9 | `make_fig_mf.py` | `results/meanfield.json`, `exp2.json`, `mf_tests.json` |
| Tables 2, 3, 4, 5, S1, S2, S3 | `make_tables.py` | `results/*.json` |

## Reproducing the results

Python 3.10 or later; install the requirements with `pip install -r requirements.txt`.

Rebuild the figures and tables from the precomputed results (a few minutes):

    python make_figs.py
    python make_figs_psi.py
    python mean_field.py
    python make_fig_mf.py
    python make_tables.py

Rerun all simulations (about 20-25 minutes for `run_all.py`, 13 minutes for `run_psi.py`, a few minutes for the mean-field scripts, on one CPU core):

    python run_all.py exp1 exp3 exp4 exp6 exp7 exp8 exp5 exp2
    python run_psi.py e1 e3 e2
    python mean_field.py
    python mf_tests.py

then rebuild the figures and tables as above.

Simulations are deterministic given the random seed. Seeds 0-29 are used for the experiments with 30 realizations; the number of seeds of the other experiments is stated in Section 2.6 of the article. Experiment E7 uses one seed per Latin-hypercube sample.

## Notes

- The parameter values are exploratory and are not estimates from data (see the article).
- Figure and table files follow the numbering of the article.
- Please cite the article (see `CITATION.cff`) when you use the code.

## License

MIT (see `LICENSE`). The authors can replace the license before publishing the repository.
