# Dependency-aware evaluation of mixed cardiopulmonary sound classification under source-waveform reuse

Code and results for the article of the same title by Nabira Naveed (Shaheed Zulfikar Ali Bhutto Institute of Science and Technology, Islamabad) and Sohail Khalid (University of Management and Technology, Lahore).

![Main results of the article](docs/overview.png)

Public corpora of heart and lung sounds can hold the same waveform in several files, under different recording roles, or inside a computed mixture. The waveform audit in this repository finds these dependencies from the decoded samples. The experiments then measure how classifier performance changes when linked files are kept on one side of every split.

| | HLS-CMDS | Heart-sound corpus of Yaseen et al. |
| --- | --- | --- |
| Data | 535 files: 145 mixed recordings, their 290 source files, and 100 standalone recordings | 1,000 files in five classes |
| Audit | 344 distinct waveforms, 28 dependency components of the mixed recordings, 36 mixtures that are computed sums of their source files | no identical files, but 986 files share an excerpt or a nearly identical waveform with another file; 123 components |
| Evaluation | pulmonary AUROC 0.962 and 0.954 on computed mixtures, 0.756 and 0.755 on recorded mixtures; cardiac AUROC of the isolated sources 0.828 and 0.855 with triplet folds, 0.636 and 0.639 with component folds | five-class accuracy 0.981 and 0.989 with random folds, 0.730 and 0.749 with component folds |

The two values belong to elastic-net logistic regression and to a support vector machine. AUROC is the area under the receiver operating characteristic curve.

## Reuse of the components

Two tables are enough to keep linked files together in other studies:

* [`results/case_table.csv`](results/case_table.csv): the 145 mixed recordings of HLS-CMDS with their component, folds, provenance (`computed`), and digests.
* [`results/corpus2_files.csv`](results/corpus2_files.csv): the 1,000 files of the second corpus with their component, folds, and digest.

```python
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

files = pd.read_csv("results/corpus2_files.csv")
folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
for train, test in folds.split(files, files["class"], groups=files["component"]):
    assert not set(files["component"][train]) & set(files["component"][test])
```

All columns are described in [`results/README.md`](results/README.md).

## Audit of another corpus

```
python code/audit_folder.py FOLDER_WITH_WAV_FILES --out components.csv
```

The script links files that hold the same samples, share an excerpt sample by sample, or have a largest absolute normalized cross-correlation above 0.9 over all shifts with at least 1 s of overlap. The output lists the digest and the component of every file. The files must be mono 16-bit recordings with one sampling rate. The defaults of `--threshold` and `--overlap` are the settings used for the second corpus; for other recordings, pairs near the threshold should be inspected first.

## Installation

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The results were computed with Python 3.13.18. The pinned versions should be kept: scikit-learn 1.10 no longer accepts the `penalty` argument that the logistic models use. The two network scripts also need PyTorch and were run in a second environment (`requirements-cnn.txt`, Python 3.14.11).

## Check of the archived results

```
python code/check_results.py
```

This call needs no audio and takes a few seconds. It recomputes the main numbers of the article from the archived digests, folds, and out-of-fold predictions and verifies `CHECKSUMS.sha256`.

The figures and the supplementary tables can also be made from the archived results, except Figs. S1 and S4, which show waveforms:

```
python code/s12_figures.py         # writes PDF files to figures/
python code/s13_tables.py          # writes LaTeX files to tables/
```

## Reproduction of all results

Download the two corpora and place them as described in [`data/README.md`](data/README.md). Then run

```
python code/run_all.py --skip-cnn
python code/check_results.py --compare results_new
```

All outputs go to `results_new`, so that the archived files stay unchanged. Without the networks, the run takes about 20 min on two processor cores. With the pinned versions on Linux, a run from a fresh copy of this repository gave files that are identical to the archived ones; other processors or library versions can change the last digits.

The networks add about 90 min. They run with

```
python code/run_all.py --cnn-python PATH_TO_THE_SECOND_ENVIRONMENT/bin/python
```

or, if PyTorch is installed in the same environment, without the option.

Single scripts read their inputs from and write their outputs to the folder given by the environment variable `HLS_OUT`. Its default is `results`; a copy of that folder keeps the archived files unchanged.

## Scripts

| Script | Content | Article |
| --- | --- | --- |
| `s01_audit.py` | digests, dependency components, mixture provenance, folds | Table 2, Fig. 2 |
| `s02_features.py` | window features and log-Mel spectrograms | |
| `s03_similarity.py` | shared excerpts and correlation screen of HLS-CMDS | Table 2, Fig. 2 |
| `s04_nested.py` | nested evaluation of the two primary models | Table 3, Fig. 3 |
| `s05_added.py` | isolated sources, provenance, withheld sound types, controls, exploratory models | Table 4, Figs. 3 to 5 |
| `s06_cnn.py` | convolutional network on HLS-CMDS | Fig. 3 |
| `s07_resampling.py` | repeated partitions, permutations, leave-pair-out | Table 4 |
| `s08_intervals.py` | bootstrap intervals, source exposure, fold diagnostics | Tables 3 and 4, Figs. 3 to 5 |
| `s09_corpus2_audit.py` | audit of the second corpus | Fig. 6 |
| `s10_corpus2_eval.py` | random and component-grouped evaluation of the second corpus | Fig. 6 |
| `s11_corpus2_cnn.py` | convolutional network on the second corpus | Fig. 6 |
| `s12_figures.py` | figures as PDF | Figs. 1 to 6 |
| `s13_tables.py` | tables of the supplementary material as LaTeX | |
| `hls_core.py`, `hls_ncc.py`, `hls_eval.py`, `hls_boot.py` | shared functions: decoding and components, correlation, nested evaluation, bootstrap | Eqs. 1 to 4 |
| `run_all.py`, `check_results.py`, `audit_folder.py` | runner, check of the results, audit of another corpus | |

The scripts stop if a corpus does not hold the expected files, if case identifiers and arrays do not match, if a feature is not finite, or if a component is split between development and test data where the design excludes it.

## Citation

If the components, partitions, or scripts are used, please cite the article of the same title and this repository ([`CITATION.cff`](CITATION.cff)). The full reference of the article will be added after publication. Please also cite the sources of the audio:

* Y. Torabi, S. Shirani, J.P. Reilly, Descriptor: Heart and lung sounds dataset recorded from a clinical manikin using digital stethoscope (HLS-CMDS), IEEE Data Descr. 2 (2025) 133–140, https://doi.org/10.1109/IEEEDATA.2025.3566012. Data: https://doi.org/10.17632/8972jxbpmp.3
* Yaseen, G.-Y. Son, S. Kwon, Classification of heart sound signal using multiple features, Appl. Sci. 8 (2018) 2344, https://doi.org/10.3390/app8122344

## License

The code is available under the MIT License ([`LICENSE`](LICENSE)). The result files in `results/` are available under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); they contain file names and labels of HLS-CMDS, which is distributed under the same license. The audio of both corpora remains with its authors and is not included.

The code was written with the assistance of a generative AI tool (Claude, Anthropic).
