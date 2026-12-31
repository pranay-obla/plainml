# Benchmark

plainml 1.2.0 against AutoGluon, CatBoost and LightGBM on 65 public datasets: 38 with 500 to 20,000 rows and 27
with 20,001 to 1,000,000.

On the smaller ones, plainml comes second to AutoGluon's best preset. On the median dataset it gets 99.1% of the
improvement that preset makes over a do-nothing baseline, in 35 seconds of training where AutoGluon takes about
five minutes, and it usually beats AutoGluon's medium preset and the two libraries at their defaults.

On the larger ones it falls behind both AutoGluon presets and about level with a single CatBoost model, which trains
ten times faster. It finished every dataset inside 10 GB of memory, but it lost badly on some of them.

## Smaller tables

38 datasets with 500 to 20,000 rows, 3 train/test splits each:

| System | Median share of AutoGluon best's gain | Mean rank of 5 | Beats the baseline | Median training time | Failed runs |
|---|---:|---:|---:|---:|---:|
| AutoGluon 1.6.3, best preset | 100.0% | 1.47 | 38 of 38 | 303.8 s | 0 |
| plainml 1.2.0 | 99.1% | 2.37 | 38 of 38 | 35.0 s | 0 |
| AutoGluon 1.6.3, medium preset | 97.0% | 3.11 | 37 of 38 | 28.4 s | 0 |
| CatBoost 1.2.10, defaults | 96.7% | 3.47 | 36 of 38 | 1.5 s | 0 |
| LightGBM 4.7.0, defaults | 93.4% | 4.58 | 36 of 38 | 1.2 s | 0 |

The share of AutoGluon best's gain says how much of the improvement AutoGluon's best preset makes over the baseline
a system also makes. 0% is no better than the baseline and 100% matches AutoGluon.

plainml against each one, dataset by dataset (a difference under 0.1% is a tie):

| Against | Wins | Ties | Losses |
|---|---:|---:|---:|
| AutoGluon, best preset | 9 | 1 | 28 |
| AutoGluon, medium preset | 28 | 0 | 10 |
| CatBoost, defaults | 28 | 2 | 8 |
| LightGBM, defaults | 34 | 0 | 4 |

By kind of target, as the median share of AutoGluon best's gain:

| Target | Datasets | plainml | AutoGluon (medium) | CatBoost | LightGBM |
|---|---:|---:|---:|---:|---:|
| Two classes | 15 | 99.7% | 99.0% | 99.0% | 97.6% |
| Three or more classes | 10 | 97.1% | 94.9% | 85.4% | 74.2% |
| Numbers | 13 | 98.5% | 96.3% | 94.6% | 91.5% |

## Larger tables

27 datasets with 20,001 to 1,000,000 rows, one split each:

| System | Median share of AutoGluon best's gain | Mean rank of 5 | Beats the baseline | Median training time | Failed runs |
|---|---:|---:|---:|---:|---:|
| AutoGluon 1.6.3, best preset | 100.0% | 2.13 | 24 of 27 | 307.9 s | 3 |
| AutoGluon 1.6.3, medium preset | 99.7% | 2.19 | 27 of 27 | 277.5 s | 0 |
| plainml 1.2.0 | 97.2% | 3.04 | 27 of 27 | 227.3 s | 0 |
| CatBoost 1.2.10, defaults | 98.9% | 3.17 | 26 of 27 | 21.7 s | 1 |
| LightGBM 4.7.0, defaults | 93.4% | 4.48 | 23 of 27 | 2.1 s | 0 |

| Against | Wins | Ties | Losses |
|---|---:|---:|---:|
| AutoGluon, best preset | 7 | 1 | 19 |
| AutoGluon, medium preset | 9 | 0 | 18 |
| CatBoost, defaults | 15 | 0 | 12 |
| LightGBM, defaults | 22 | 0 | 5 |

By kind of target:

| Target | Datasets | plainml | AutoGluon (medium) | CatBoost | LightGBM |
|---|---:|---:|---:|---:|---:|
| Two classes | 11 | 99.5% | 99.9% | 99.8% | 97.9% |
| Three or more classes | 9 | 91.6% | 99.4% | 95.4% | 72.1% |
| Numbers | 7 | 98.0% | 99.8% | 98.5% | 96.6% |

A run that failed counts as a loss, scored like the baseline. AutoGluon's best preset was stopped on `dionis`,
`covertype` and `porto-seguro` for using more than 10 GB of memory. CatBoost produced nothing on `dionis`. So three
of plainml's 7 wins over the best preset, and one of its 15 over CatBoost, come from the other tool failing. The
shares leave out those three datasets, because there is no gain by AutoGluon's best preset to compare with.

plainml had the best score of all on `Click_prediction_small`, `shuttle`, `porto-seguro` and
`nyc-taxi-green-dec-2016`.

## Where plainml is weak

- Large tables with many classes. On `dionis` (355 classes, 416,188 rows) its log loss was 1.92 against 0.29 for
  AutoGluon's medium preset. A linear model was the best it could finish, and it ran 14 seconds over its
  five minutes. On `covertype` (7 classes, 581,012 rows) it was 0.58, against 0.16 for that preset and
  0.36 for one LightGBM model at its defaults. Five-fold cross-validation is expensive at this size, and few models
  finish in five minutes.
- `albert` (425,240 rows), where it was the worst of the five: an AUC of 0.711, when LightGBM alone got 0.771. No
  boosted model finished in the time and memory it had, so a logistic regression won.
  An earlier build got 0.761 there, before plainml became more careful with memory.
- The two board games. On `jungle_chess_2pcs_raw_endgame_complete` and `connect-4` it got about 76% and 77% of AutoGluon best's gain.
- Columns with many different categories. On `Amazon_employee_access`, where every column is a category, it got an
  AUC of 0.878 against 0.912 for CatBoost. plainml gives the 25 most common values of a column their own place and
  puts the rest together.
- Three or more classes in general. It lost to AutoGluon's best preset on all 10 of the smaller datasets.
- Some smaller datasets. Its share was under 90% on `quake` (0.3%), `GesturePhaseSegmentationProcessed` (83.9%),
  `cmc` (86.5%), `vehicle` (88.4%), `socmob` (88.6%) and `abalone` (88.8%). On `quake` nobody did much: AutoGluon's
  best preset improved on the average by under 1%.
- Speed. On the smaller tables it takes over 20 times as long as one CatBoost model, and a little longer than
  AutoGluon's medium preset.

## What changed since 1.1.2

The same 38 smaller datasets, with version 1.1.2 installed from PyPI:

| | 1.1.2 | 1.2.0 |
|---|---:|---:|
| Median share of AutoGluon best's gain | 97.9% | 99.1% |
| The same, with three or more classes | 91.2% | 97.1% |
| Mean rank of 5 | 2.59 | 2.37 |
| Wins, ties and losses against AutoGluon's medium preset | 19, 0, 19 | 28, 0, 10 |
| Wins, ties and losses against AutoGluon's best preset | 9, 1, 28 | 9, 1, 28 |
| Median training time | 39.5 s | 35.0 s |
| Failed runs | 0 of 114 | 0 of 114 |

1.2.0 was better on 24 datasets, the same on 3 and worse on 11. Split by split, it was better on 77, the same on 4 and
worse on 33. The weighted ensemble was the final pick in 110 of the 114 runs, and the average of the top three that
it replaced was picked in 76.

The datasets where 1.2.0 lost the most ground are `wilt`, `kr-vs-kp`, `Satellite`, `churn` and `pc4`. All five have two
classes, and the scores were already high, so the drops are under 0.01 of AUC.

The larger tables were only run with 1.2.0.

## Read these results with care

- plainml was improved using this benchmark. The weighted ensemble was built after seeing 1.1.1's results on the
  smaller tables. The memory limits and the order models are trained in were changed after earlier builds ran out of
  memory or time on the larger ones. None of it is tuned to a particular dataset, but this is no blind test
  for plainml.
- One smaller dataset flatters plainml. On `Brazilian_houses` its error is hundreds of times smaller than anyone's,
  because the target is nearly the sum of other columns. A linear model finds that and trees don't. Without that
  dataset, plainml's median share is still 99.1%.
- Small differences are noise. The smaller tables use 3 of the 10 official splits and the larger ones only 1, on one
  laptop.
- The other tools' results on the smaller tables come from an earlier session on the same laptop and the same
  splits. They weren't run again for 1.2.0.
- AutoGluon's medium preset isn't AutoGluon at its best. It keeps some rows back for validation and doesn't retrain
  on them, and plainml does.
- CatBoost and LightGBM are untuned, and would do better with tuning. They also had no time limit: CatBoost took 17
  minutes on `albert`.
- Five minutes suits small tables better than large ones. With more time, every tool would do better on the larger
  ones, and the order could change.

## How it was run

The datasets are the tasks in the [AutoML Benchmark](https://openml.github.io/automlbenchmark/)'s two OpenML suites
([271](https://www.openml.org/s/271) and [269](https://www.openml.org/s/269)). The smaller set has every task with
500 to 20,000 rows and at most 100 columns, on its first 3 official splits. The larger set follows the same rule with
20,001 to 1,000,000 rows, on the first split only. Both sets were fixed before any of their scores existed, and no
dataset was dropped for its scores.

plainml and AutoGluon had 5 minutes per run. Everything ran on the same 8-core laptop, one run at a time, and a run
was stopped if it used more than 10 GB of memory. That limit was added during the larger run, after an earlier
plainml build filled the laptop's 16 GB on `dionis`. A run that failed scored the same as the baseline.

Scores are ROC AUC for two classes, log loss for three or more, and RMSE for numbers, averaged over the splits.
plainml saw only the training part of each split and did its own cross-validation inside it.

The code, every individual result and the steps to rerun it are in
[`benchmarks/`](https://github.com/pranay-obla/plainml/tree/main/benchmarks).

## Every smaller dataset

Averages over the 3 splits, best in bold. ↑ means higher is better, ↓ lower.

| Task | Rows | Metric | plainml | AutoGluon (best) | AutoGluon (medium) | CatBoost (defaults) | LightGBM (defaults) | Do-nothing baseline |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [Australian](https://www.openml.org/t/146818) | 690 | AUC ↑ | 0.9341 | 0.9298 | 0.9335 | **0.9341** | 0.9182 | 0.5 |
| [eucalyptus](https://www.openml.org/t/359954) | 736 | log loss ↓ | 0.6794 | **0.6012** | 0.6431 | 0.7131 | 1.041 | 1.571 |
| [blood-transfusion-service-center](https://www.openml.org/t/359955) | 748 | AUC ↑ | 0.7755 | **0.7766** | 0.7661 | 0.7612 | 0.694 | 0.5 |
| [vehicle](https://www.openml.org/t/190146) | 846 | log loss ↓ | 0.4208 | **0.2945** | 0.3987 | 0.5139 | 0.6462 | 1.386 |
| [credit-g](https://www.openml.org/t/168757) | 1,000 | AUC ↑ | **0.7906** | 0.7878 | 0.779 | 0.7848 | 0.7713 | 0.5 |
| [qsar-biodeg](https://www.openml.org/t/359956) | 1,055 | AUC ↑ | 0.9345 | 0.9341 | **0.9365** | 0.9214 | 0.9052 | 0.5 |
| [pc4](https://www.openml.org/t/359958) | 1,458 | AUC ↑ | 0.9421 | 0.946 | 0.9372 | 0.9394 | **0.9507** | 0.5 |
| [cmc](https://www.openml.org/t/359959) | 1,473 | log loss ↓ | 0.9261 | **0.9039** | 0.9152 | 1.01 | 1.051 | 1.069 |
| [yeast](https://www.openml.org/t/2073) | 1,484 | log loss ↓ | 1.005 | **0.9924** | 1.036 | 1.141 | 1.671 | 1.738 |
| [car](https://www.openml.org/t/359960) | 1,728 | log loss ↓ | 0.006225 | **0.0003237** | 0.02565 | 0.02279 | 0.03946 | 0.8324 |
| [steel-plates-fault](https://www.openml.org/t/168784) | 1,941 | log loss ↓ | 0.4493 | **0.4316** | 0.4724 | 0.468 | 0.6152 | 1.666 |
| [kc1](https://www.openml.org/t/359962) | 2,109 | AUC ↑ | **0.8564** | 0.8503 | 0.835 | 0.8372 | 0.8009 | 0.5 |
| [segment](https://www.openml.org/t/359963) | 2,310 | log loss ↓ | 0.1456 | **0.1297** | 0.1591 | 0.1651 | 0.207 | 1.946 |
| [ozone-level-8hr](https://www.openml.org/t/190137) | 2,534 | AUC ↑ | 0.9287 | **0.9432** | 0.9397 | 0.9342 | 0.9195 | 0.5 |
| [kr-vs-kp](https://www.openml.org/t/359965) | 3,196 | AUC ↑ | 0.9996 | **0.9997** | 0.9993 | 0.9992 | 0.9997 | 0.5 |
| [ada](https://www.openml.org/t/190411) | 4,147 | AUC ↑ | 0.9258 | **0.9273** | 0.9228 | 0.9258 | 0.9192 | 0.5 |
| [wilt](https://www.openml.org/t/146820) | 4,839 | AUC ↑ | 0.9947 | **0.9967** | 0.9912 | 0.9949 | 0.9943 | 0.5 |
| [wine-quality-white](https://www.openml.org/t/359974) | 4,898 | log loss ↓ | 0.6934 | **0.6828** | 0.7726 | 0.8268 | 0.8556 | 1.286 |
| [churn](https://www.openml.org/t/359968) | 5,000 | AUC ↑ | 0.9086 | 0.9149 | **0.92** | 0.9127 | 0.9065 | 0.5 |
| [Satellite](https://www.openml.org/t/359975) | 5,100 | AUC ↑ | 0.9926 | **0.9962** | 0.9797 | 0.9881 | 0.9841 | 0.5 |
| [sylvine](https://www.openml.org/t/359972) | 5,124 | AUC ↑ | 0.9882 | **0.9906** | 0.9862 | 0.9867 | 0.9854 | 0.5 |
| [phoneme](https://www.openml.org/t/168350) | 5,404 | AUC ↑ | **0.974** | 0.9734 | 0.9663 | 0.9564 | 0.9572 | 0.5 |
| [first-order-theorem-proving](https://www.openml.org/t/359969) | 6,118 | log loss ↓ | 1.044 | **1.021** | 1.046 | 1.066 | 1.082 | 1.595 |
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

## Every larger dataset

One split, best in bold. A score equal to the baseline's in another column means that run failed.

| Task | Rows | Metric | plainml | AutoGluon (best) | AutoGluon (medium) | CatBoost (defaults) | LightGBM (defaults) | Do-nothing baseline |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [Amazon_employee_access](https://www.openml.org/t/359979) | 32,769 | AUC ↑ | 0.8779 | 0.9106 | 0.9101 | **0.912** | 0.8608 | 0.5 |
| [Click_prediction_small](https://www.openml.org/t/359992) | 39,948 | AUC ↑ | **0.7116** | 0.7012 | 0.6985 | 0.6933 | 0.6875 | 0.5 |
| [jungle_chess_2pcs_raw_endgame_complete](https://www.openml.org/t/359981) | 44,819 | log loss ↓ | 0.2466 | **0.02776** | 0.062 | 0.2636 | 0.2912 | 0.9349 |
| [bank-marketing](https://www.openml.org/t/359982) | 45,211 | AUC ↑ | 0.9413 | **0.9423** | 0.9408 | 0.9417 | 0.9351 | 0.5 |
| [adult](https://www.openml.org/t/359983) | 48,842 | AUC ↑ | 0.9325 | 0.9327 | **0.9328** | 0.9317 | 0.9318 | 0.5 |
| [okcupid-stem](https://www.openml.org/t/359993) | 50,789 | log loss ↓ | 0.5683 | 0.5622 | **0.5617** | 0.5651 | 0.5764 | 0.7788 |
| [shuttle](https://www.openml.org/t/359987) | 58,000 | log loss ↓ | **0.0006268** | 0.0008224 | 0.0009312 | 0.0009331 | 3.245 | 0.6652 |
| [helena](https://www.openml.org/t/359984) | 65,196 | log loss ↓ | 2.605 | **2.464** | 2.497 | 2.552 | 31.99 | 4.142 |
| [connect-4](https://www.openml.org/t/359977) | 67,557 | log loss ↓ | 0.4238 | **0.3005** | 0.3108 | 0.425 | 0.4523 | 0.8445 |
| [kick](https://www.openml.org/t/359991) | 72,983 | AUC ↑ | 0.7922 | **0.7929** | 0.7914 | 0.7882 | 0.7685 | 0.5 |
| [jannis](https://www.openml.org/t/211979) | 83,733 | log loss ↓ | 0.6754 | **0.6574** | 0.6603 | 0.6782 | 0.6907 | 1.109 |
| [numerai28.6](https://www.openml.org/t/167120) | 96,320 | AUC ↑ | 0.5234 | 0.5253 | 0.5225 | 0.5089 | **0.5256** | 0.5 |
| [Diabetes130US](https://www.openml.org/t/211986) | 101,766 | log loss ↓ | 0.8445 | 0.8327 | 0.8334 | **0.8303** | 0.8542 | 0.9452 |
| [MiniBooNE](https://www.openml.org/t/359990) | 130,064 | AUC ↑ | 0.9847 | 0.9858 | **0.9868** | 0.9845 | 0.9819 | 0.5 |
| [dionis](https://www.openml.org/t/189355) | 416,188 | log loss ↓ | 1.925 | 5.857 | **0.2858** | 5.857 | 28.3 | 5.857 |
| [albert](https://www.openml.org/t/189356) | 425,240 | AUC ↑ | 0.7111 | 0.7763 | 0.7778 | **0.7855** | 0.771 | 0.5 |
| [airlines](https://www.openml.org/t/189354) | 539,383 | AUC ↑ | 0.7211 | 0.7273 | **0.7304** | 0.7259 | 0.7219 | 0.5 |
| [covertype](https://www.openml.org/t/7593) | 581,012 | log loss ↓ | 0.5771 | 1.205 | **0.161** | 0.3003 | 0.3615 | 1.205 |
| [porto-seguro](https://www.openml.org/t/360113) | 595,212 | AUC ↑ | **0.639** | 0.5 | 0.6306 | 0.6325 | 0.6301 | 0.5 |
| [Higgs](https://www.openml.org/t/360114) | 1,000,000 | AUC ↑ | 0.822 | 0.8247 | **0.8365** | 0.8315 | 0.8108 | 0.5 |
| [house_sales](https://www.openml.org/t/359949) | 21,613 | RMSE ↓ | 1.02e+05 | **9.52e+04** | 9.694e+04 | 9.873e+04 | 1.032e+05 | 3.311e+05 |
| [house_16H](https://www.openml.org/t/359952) | 22,784 | RMSE ↓ | 2.905e+04 | **2.743e+04** | 2.801e+04 | 2.948e+04 | 2.985e+04 | 5.092e+04 |
| [OnlineNewsPopularity](https://www.openml.org/t/359941) | 39,644 | RMSE ↓ | 1.543e+04 | **1.543e+04** | 1.546e+04 | 1.553e+04 | 1.558e+04 | 1.555e+04 |
| [diamonds](https://www.openml.org/t/233211) | 53,940 | RMSE ↓ | 473.7 | **467.8** | 475.7 | 472.2 | 500 | 3,936 |
| [black_friday](https://www.openml.org/t/359937) | 166,821 | RMSE ↓ | 3,414 | 3,426 | **3,399** | 3,441 | 3,456 | 5,047 |
| [nyc-taxi-green-dec-2016](https://www.openml.org/t/359943) | 581,835 | RMSE ↓ | **1.527** | 1.627 | 1.538 | 1.685 | 1.696 | 2.679 |
| [Buzzinsocialmedia_Twitter](https://www.openml.org/t/233213) | 583,250 | RMSE ↓ | 197.4 | 175.5 | 168.9 | 173.7 | **154.7** | 595.9 |
