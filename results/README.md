# Result files

All tables are comma-separated text with one header line. Cases of HLS-CMDS are identified by their Mixed Sound ID (M0001 to M0145) and always kept in this order.

## Components and partitions for reuse

### `case_table.csv`: one row per mixed recording of HLS-CMDS

| Column | Meaning |
| --- | --- |
| `id` | Mixed Sound ID |
| `heart_source`, `lung_source` | Heart Sound ID and Lung Sound ID of the triplet (`Mix.csv`) |
| `heart_type`, `lung_type` | released sound types |
| `site`, `sex_label` | released columns Location and Gender |
| `cardiac_abnormal`, `pulmonary_abnormal` | binary endpoints; 0 is the released type Normal |
| `state` | joint label: `both` abnormal, only the pulmonary sound normal (`ponly`), only the cardiac sound normal (`conly`), or both normal (`none`) |
| `component` | dependency component, DC001 to DC028 by decreasing size |
| `t1_group` | nominal triplet; M0111 and M0126 are the same triplet |
| `t1_fold`, `t2_fold`, `t3_fold` | outer fold in which the case is a test case under T1, T2, and T3 |
| `computed` | True if the mixture equals the scaled sum of its two source files in every sample |
| `heart_sha256`, `lung_sha256`, `mixture_sha256` | SHA-256 digests of the decoded samples |

### `corpus2_files.csv`: one row per file of the second corpus

| Column | Meaning |
| --- | --- |
| `class` | N normal, AS aortic stenosis, MR mitral regurgitation, MS mitral stenosis, MVP mitral valve prolapse |
| `file` | file name without extension |
| `samples` | number of samples (8 kHz) |
| `sha256_pcm` | SHA-256 digest of the decoded samples |
| `component` | component of files that share an excerpt or have a correlation above 0.9 |
| `fold_random`, `fold_component` | test fold under random and under component-grouped folds |

## Abbreviations

* `target`: T1 groups by nominal triplet, T2 by dependency component, T3 by auscultation site.
* `endpoint`: cardiac or pulmonary; `y = 1` means abnormal.
* `model`: LR elastic-net logistic regression, SVM support vector machine with a radial basis function kernel, GB histogram gradient boosting, MLP perceptron, CNN convolutional network, L2 logistic regression with fixed settings, lookup class of the development file with the largest correlation.
* `raw`: score of the recording; `cal`: calibrated probability of the abnormal class; `thr`: threshold of the outer fold; `lab`: predicted class; `fold`: outer test fold.
* `value`, `lo`, `hi`, `valid`: estimate, limits of the 95% bootstrap interval over components, and number of bootstrap draws that contain both classes.
* `rho`: largest absolute normalized cross-correlation over all shifts (Eq. 2 of the article); `lag` or `shift`: the shift in samples at which it occurs.

## HLS-CMDS

| File | Content |
| --- | --- |
| `file_digests.csv` | format and SHA-256 digest of all 535 files |
| `mixture_provenance.csv` | test of Eq. (3) for every mixture: `n_dev_*` samples that differ from the scaled sum of the sources and `max_dev_*` the largest difference in 16-bit units (single and double precision), `peak` largest absolute sample, `gain` scaling factor of the sum, `rms_dbfs` and `peak_dbfs` levels, `coef_*` and `r2` least-squares fit of the mixture to its sources |
| `conversion_rules.csv` | samples of the computed mixtures that differ under four ways of converting the sum to 16-bit integers |
| `locked_folds.json` | outer folds of T1, T2, and T3: `train` and `test` hold positions in `ids`, `inner` holds the inner fold of every training case |
| `similarity_pairs.npz` | `rho` of all pairs of distinct waveforms: `own` for a computed mixture and its source, `other` for the remaining pairs |
| `similarity_top_pairs.csv` | pairs with the largest `rho` |
| `similarity_positive_control.csv` | rescaled, inverted, and shifted copy of every distinct waveform and the `rho` that the screen returned |
| `similarity_shared_excerpts.csv` | pairs of distinct waveforms that share an excerpt (none) |
| `similarity_thresholds.csv` | components after adding links above a correlation threshold; `single` components with one case, `cardiac_normal` and `pulmonary_normal` components with a normal recording |
| `similarity_declared_sources.csv` | `rho` of every mixture with its declared sources and the share of the other sources with a smaller value |
| `oof_predictions.csv` | out-of-fold predictions of LR and SVM for T1, T2, and T3 |
| `main_metrics.csv` | performance of these predictions: `auroc` pooled, `auroc_fold` within folds, `ap_abn` and `ap_norm` average precision with the abnormal and with the normal class as positive, `bacc` balanced accuracy, `sens`, `spec`, `mcc`, `brier`, and the counts of the confusion matrix |
| `fold_models.json` | selected settings, inner AUROC, calibration map, and threshold of every fold model |
| `oof_added.csv` | out-of-fold predictions of the further analyses; `analysis` names them: models developed on recorded or on computed mixtures, level-normalized audio, isolated source as input, amplitude descriptors only, without the RMS features, without the cross-role recordings |
| `oof_unseen_types.csv` | scores when one pulmonary sound type is withheld from development |
| `oof_exploratory.csv`, `oof_cnn.csv` | scores of GB and MLP, and of the CNN with its five seeds |
| `cnn_models.json` | selected settings of the CNN |
| `repeated_partitions.csv` | AUROC of L2 for 20 partitions; `computed` and `recorded` are the values on the two kinds of mixtures |
| `permutation_null.csv` | AUROC for 1,000 permutations within the test folds; draw -1 is the observed value |
| `leave_pair_out.csv` | every abnormal-normal pair scored by a model without the components of the two cases; `normal` and `abnormal` are positions in `case_table.csv` (from 0), `win` is 1, 0.5, or 0 |
| `intervals.csv` | all estimates with their intervals |
| `exposure.csv` | AUROC of the T1 test recordings whose source waveform is in development (`exposed`) and of the others |
| `unseen_types.csv` | AUROC for each pulmonary sound type when it is known and when it is withheld |
| `fold_diagnostics.csv` | settings, score range, calibration slope, threshold, and AUROC of every outer fold |
| `calibration.csv` | mean, range, and slope of the calibrated probabilities, and a forecast by the prevalence in development |

## Second corpus

| File | Content |
| --- | --- |
| `corpus2_similarity.npz` | `rho` and `lag` of all 499,500 pairs: upper triangle of the matrix in the order of `corpus2_files.csv` |
| `corpus2_shared_excerpts.csv` | the 487 pairs of files that agree in every sample of a common excerpt, with shift and overlap in seconds |
| `corpus2_positive_control.csv` | rescaled, inverted, and trimmed copy of every file and the `rho` that the screen returned |
| `corpus2_thresholds.csv` | linked pairs and components for thresholds from 1.0 (shared excerpts only) downwards |
| `corpus2_oof.csv`, `corpus2_oof_cnn.csv` | predicted class of every file; `unit` is the grouping of the folds, and `exposed` marks files with a linked file in development |
| `corpus2_models.json` | selected settings of the fold models |
| `corpus2_partitions.csv` | accuracy of L2 for 20 partitions, random or grouped by the components at each threshold |
| `corpus2_results.csv` | accuracy, recall, and differences with their intervals |

The feature files `features.npz`, `corpus2_features.npz`, and `corpus2_logmel.npz` are not included because of their size. `code/s02_features.py` and `code/s10_corpus2_eval.py` write them.
