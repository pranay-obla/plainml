# Benchmark

How plainml compares with AutoGluon, CatBoost and LightGBM on 38 public datasets, including where it loses.

**In short:** AutoGluon's best preset is still the most accurate. plainml gets 99.2% of the improvement it
makes over a do-nothing baseline on the median dataset, in 37 seconds instead of about five minutes, and
usually beats AutoGluon's medium preset and the two libraries at their defaults. It is weakest with three
or more classes.

These are results for the code that will follow plainml 1.2.0 (labelled 1.3.0.dev1), which isn't released
yet. [Version 1.1.1](#what-changed-since-111) did worse.

## Results

38 datasets with 500 to 20,000 rows, 3 train/test splits each:

| System | Median share of AutoGluon best's gain | Mean rank of 5 | Beats the baseline | Median training time | Failed runs |
|---|---:|---:|---:|---:|---:|
| AutoGluon 1.6.3, best preset | 100.0% | 1.47 | 38 of 38 | 303.8 s | 0 |
| **plainml 1.3.0.dev1** | **99.2%** | **2.34** | **38 of 38** | **37.2 s** | **0** |
| AutoGluon 1.6.3, medium preset | 97.0% | 3.08 | 37 of 38 | 28.4 s | 0 |
| CatBoost 1.2.10, defaults | 96.7% | 3.53 | 36 of 38 | 1.5 s | 0 |
| LightGBM 4.7.0, defaults | 93.4% | 4.58 | 36 of 38 | 1.2 s | 0 |

**Share of AutoGluon best's gain** is how much of the improvement AutoGluon's best preset makes over
knowing nothing a system also makes: 0% is no better than the baseline, 100% matches AutoGluon.

plainml against each one, dataset by dataset:

| Against | Wins | Ties | Losses |
|---|---:|---:|---:|
| AutoGluon, best preset | 9 | 1 | 28 |
| AutoGluon, medium preset | 27 | 0 | 11 |
| CatBoost, defaults | 30 | 2 | 6 |
| LightGBM, defaults | 34 | 0 | 4 |

## Where plainml is weak

- **Three or more classes.** plainml's median share is 96.0% on these 10 datasets, against 99.9% for two
  classes and 98.5% for numbers. It lost all 10 to AutoGluon's best preset and split them 5–5 with the
  medium one.
- **Some datasets by a wide margin.** Its share was under 90% on six: `quake` (0.3%),
  `GesturePhaseSegmentationProcessed` (83.9%), `cmc` (86.5%), `vehicle` (88.4%), `socmob` (88.6%) and
  `abalone` (88.8%). On `quake` nobody did much: AutoGluon's best preset improved on the average by
  under 1%.
- **Speed.** It takes about 25 times as long as one CatBoost model, and a little longer than AutoGluon's
  medium preset.

## Read these results with care

- **One win doesn't count for much.** On `Brazilian_houses` plainml's error is hundreds of times smaller
  than anyone's, because the target is nearly the sum of other columns, which a linear model finds and
  trees don't. Without it, plainml's share is 99.1%.
- **The new version was built after seeing 1.1.1's results here.** The weighted ensemble is a general
  method, not tuned to these datasets, but this is no longer a blind test for plainml.
- **Small differences are noise.** This is 3 of the 10 official splits, on one laptop.
- **Medium isn't AutoGluon at its best.** That preset keeps some rows back for validation and doesn't
  retrain on them; plainml does.
- **CatBoost and LightGBM are untuned.** With tuning, they would do better.
- **Only small and medium tables.** These results say nothing about more than 20,000 rows.

## What changed since 1.1.1

| | 1.1.1 | 1.3.0.dev1 |
|---|---:|---:|
| Median share of AutoGluon best's gain | 97.7% | 99.2% |
| … with three or more classes | 89.3% | 96.0% |
| Mean rank of 5 | 2.62 | 2.34 |
| Wins–losses against AutoGluon's medium preset | 19–19 | 27–11 |
| Wins–ties–losses against AutoGluon's best preset | 9–1–28 | 9–1–28 |
| Median training time | 40.2 s | 37.2 s |
| Failed runs | 3 of 114 | 0 of 114 |

- **The gain** comes mostly from mixing the models into a weighted ensemble, which was the final pick in
  113 of the 114 runs.
- **The three failures** were all on `segment`: training crashed when CatBoost won with three or more
  classes. The benchmark found that bug, and 1.2.0 fixed it.
- **Split by split,** the new version was better on 67, the same (within 0.1%) on 23 and worse on 21,
  besides the 3 that used to crash.

## How it was run

The rules were fixed before any model was trained: every task in the
[AutoML Benchmark](https://openml.github.io/automlbenchmark/)'s two OpenML suites
([271](https://www.openml.org/s/271) and [269](https://www.openml.org/s/269)) with 500 to 20,000 rows and
at most 100 columns, on its first 3 official splits. None was dropped for its scores. plainml and AutoGluon
had 5 minutes per run, on the same 8-core laptop, one run at a time. A run that failed scored the same as
the baseline. Scores are ROC AUC for two classes, log loss for more and RMSE for numbers.

The code, every individual result and the steps to rerun it are in
[`benchmarks/`](https://github.com/pranay-obla/plainml/tree/main/benchmarks).

## Every dataset

Averages over the 3 splits, best in bold. ↑ means higher is better, ↓ lower.

| Task | Rows | Metric | plainml | AutoGluon (best) | AutoGluon (medium) | CatBoost (defaults) | LightGBM (defaults) | Do-nothing baseline |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [Australian](https://www.openml.org/t/146818) | 690 | AUC ↑ | 0.9341 | 0.9298 | 0.9335 | **0.9341** | 0.9182 | 0.5 |
| [eucalyptus](https://www.openml.org/t/359954) | 736 | log loss ↓ | 0.6794 | **0.6012** | 0.6431 | 0.7131 | 1.041 | 1.571 |
| [blood-transfusion-service-center](https://www.openml.org/t/359955) | 748 | AUC ↑ | 0.7755 | **0.7766** | 0.7661 | 0.7612 | 0.694 | 0.5 |
| [vehicle](https://www.openml.org/t/190146) | 846 | log loss ↓ | 0.4208 | **0.2945** | 0.3987 | 0.5139 | 0.6462 | 1.386 |
| [credit-g](https://www.openml.org/t/168757) | 1,000 | AUC ↑ | **0.7906** | 0.7878 | 0.779 | 0.7848 | 0.7713 | 0.5 |
| [qsar-biodeg](https://www.openml.org/t/359956) | 1,055 | AUC ↑ | 0.9345 | 0.9341 | **0.9365** | 0.9214 | 0.9052 | 0.5 |
| [pc4](https://www.openml.org/t/359958) | 1,458 | AUC ↑ | 0.944 | 0.946 | 0.9372 | 0.9394 | **0.9507** | 0.5 |
| [cmc](https://www.openml.org/t/359959) | 1,473 | log loss ↓ | 0.9261 | **0.9039** | 0.9152 | 1.01 | 1.051 | 1.069 |
| [yeast](https://www.openml.org/t/2073) | 1,484 | log loss ↓ | 1.013 | **0.9924** | 1.036 | 1.141 | 1.671 | 1.738 |
| [car](https://www.openml.org/t/359960) | 1,728 | log loss ↓ | 0.007671 | **0.0003237** | 0.02565 | 0.02279 | 0.03946 | 0.8324 |
| [steel-plates-fault](https://www.openml.org/t/168784) | 1,941 | log loss ↓ | 0.4494 | **0.4316** | 0.4724 | 0.468 | 0.6152 | 1.666 |
| [kc1](https://www.openml.org/t/359962) | 2,109 | AUC ↑ | 0.8397 | **0.8503** | 0.835 | 0.8372 | 0.8009 | 0.5 |
| [segment](https://www.openml.org/t/359963) | 2,310 | log loss ↓ | 0.1456 | **0.1297** | 0.1591 | 0.1651 | 0.207 | 1.946 |
| [ozone-level-8hr](https://www.openml.org/t/190137) | 2,534 | AUC ↑ | 0.9323 | **0.9432** | 0.9397 | 0.9342 | 0.9195 | 0.5 |
| [kr-vs-kp](https://www.openml.org/t/359965) | 3,196 | AUC ↑ | 0.9996 | **0.9997** | 0.9993 | 0.9992 | 0.9997 | 0.5 |
| [ada](https://www.openml.org/t/190411) | 4,147 | AUC ↑ | 0.9258 | **0.9273** | 0.9228 | 0.9258 | 0.9192 | 0.5 |
| [wilt](https://www.openml.org/t/146820) | 4,839 | AUC ↑ | 0.996 | **0.9967** | 0.9912 | 0.9949 | 0.9943 | 0.5 |
| [wine-quality-white](https://www.openml.org/t/359974) | 4,898 | log loss ↓ | 0.6877 | **0.6828** | 0.7726 | 0.8268 | 0.8556 | 1.286 |
| [churn](https://www.openml.org/t/359968) | 5,000 | AUC ↑ | 0.9186 | 0.9149 | **0.92** | 0.9127 | 0.9065 | 0.5 |
| [Satellite](https://www.openml.org/t/359975) | 5,100 | AUC ↑ | 0.9951 | **0.9962** | 0.9797 | 0.9881 | 0.9841 | 0.5 |
| [sylvine](https://www.openml.org/t/359972) | 5,124 | AUC ↑ | 0.9882 | **0.9906** | 0.9862 | 0.9867 | 0.9854 | 0.5 |
| [phoneme](https://www.openml.org/t/168350) | 5,404 | AUC ↑ | **0.974** | 0.9734 | 0.9663 | 0.9564 | 0.9572 | 0.5 |
| [first-order-theorem-proving](https://www.openml.org/t/359969) | 6,118 | log loss ↓ | 1.051 | **1.021** | 1.046 | 1.066 | 1.082 | 1.595 |
| [GesturePhaseSegmentationProcessed](https://www.openml.org/t/359970) | 9,873 | log loss ↓ | 0.8091 | **0.6725** | 0.793 | 0.8228 | 0.8672 | 1.521 |
| [PhishingWebsites](https://www.openml.org/t/359971) | 11,055 | AUC ↑ | 0.9975 | **0.9976** | 0.9974 | 0.996 | 0.9961 | 0.5 |
| [boston](https://www.openml.org/t/359950) | 506 | RMSE ↓ | 2.188 | 2.099 | 2.438 | **2.084** | 2.596 | 7.968 |
| [sensory](https://www.openml.org/t/359931) | 576 | RMSE ↓ | 0.6485 | **0.6416** | 0.6526 | 0.6607 | 0.6717 | 0.7356 |
| [socmob](https://www.openml.org/t/359932) | 1,156 | RMSE ↓ | 14.86 | 12.78 | 12.51 | **11.78** | 13.31 | 31.05 |
| [Moneyball](https://www.openml.org/t/167210) | 1,232 | RMSE ↓ | **20.57** | 20.75 | 20.91 | 21.84 | 22.61 | 90.17 |
| [house_prices_nominal](https://www.openml.org/t/359951) | 1,460 | RMSE ↓ | 2.145e+04 | 2.225e+04 | 2.448e+04 | **2.142e+04** | 2.358e+04 | 8.258e+04 |
| [quake](https://www.openml.org/t/359930) | 2,178 | RMSE ↓ | 0.1815 | **0.1804** | 0.1829 | 0.1874 | 0.1869 | 0.1815 |
| [space_ga](https://www.openml.org/t/359933) | 3,107 | RMSE ↓ | 0.1007 | **0.09088** | 0.1033 | 0.104 | 0.1067 | 0.1941 |
| [abalone](https://www.openml.org/t/359944) | 4,177 | RMSE ↓ | 2.185 | **2.053** | 2.088 | 2.154 | 2.132 | 3.235 |
| [wine_quality](https://www.openml.org/t/359935) | 6,497 | RMSE ↓ | **0.5767** | 0.5865 | 0.5978 | 0.6362 | 0.6501 | 0.8685 |
| [colleges](https://www.openml.org/t/359942) | 7,063 | RMSE ↓ | 0.1375 | **0.1374** | 0.139 | 0.142 | 0.1431 | 0.2269 |
| [Brazilian_houses](https://www.openml.org/t/359938) | 10,692 | RMSE ↓ | **7.363** | 3,236 | 3,983 | 8,176 | 9,251 | 6,816 |
| [pol](https://www.openml.org/t/359946) | 15,000 | RMSE ↓ | 3.312 | **2.834** | 3.53 | 4.893 | 4.907 | 41.26 |
| [elevators](https://www.openml.org/t/359936) | 16,599 | RMSE ↓ | 0.002012 | **0.001775** | 0.001822 | 0.001982 | 0.002227 | 0.006867 |
