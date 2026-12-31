# FAQ

## Getting started

**Do I need to know Python or machine learning?**
No. Use [plainml.vercel.app](https://plainml.vercel.app), `plainml web`, or guided mode (`plainml` on its own).
Each of them asks what you want to find out and explains the result in plain English.

**Can I try it without installing anything?**
Yes: open [plainml.vercel.app](https://plainml.vercel.app). plainml runs inside your browser, so your data isn't
uploaded anywhere. The first visit downloads about 50 MB of Python libraries.

**How much data do I need?**
Training works from 10 usable rows, but a score measured on a couple of rows means nothing. plainml warns below
50 rows. A few hundred is a more sensible start, with at least a few dozen of the rarest class. The ± beside each
score shows how much it moves between folds, and a wide one means you need more rows.

**My data has blanks, text, dates, currency symbols…**
plainml handles them, and the saved model handles them the same way for new data. Run `plainml profile DATA` to
see how each column was understood, or `plainml clean` for a tidy copy.

**A column was ignored. Why?**
It looked like an ID (a different value in almost every row) or it was constant or empty. The report and
`plainml profile` say which. Use an ID-like column anyway with `--keep COLUMN`.

**plainml picked the wrong kind of task.**
Whole numbers with at most 10 different values, such as a rating from 1 to 5, are treated as classes. Add
`--task regression` to predict them as numbers, or `--task classification` for the reverse.

## Reading the results

**Which metric should I use?**
The defaults are F1 for classification, which is fair when classes are uneven, and RMSE for regression, the
error in your target's units. Change them with `--metric` when your problem calls for it:

| Metric | When |
|---|---|
| `roc_auc` | you care about ranking, such as who is most likely to churn |
| `recall` | missing a positive is costly (fraud, disease) |
| `precision` | a false alarm is costly |
| `log_loss` | you'll use the probabilities themselves |
| `mae` | big misses shouldn't count extra |
| `r2` | you want a unit-free "share explained" |

**Why is there a "baseline" model?**
It ignores the columns and always gives the average, or the class shares. If the best model barely beats it, the
columns probably don't contain the information needed, and a more complicated model won't help.

**Which score should I quote?**
The one on the held-out test rows. The cross-validated score chose the winner, so it's slightly flattering.

**My score is suspiciously good. Why?**
Check the warnings for a leak: a column that is calculated from the target, or only known after the outcome
(such as `refund_amount` when predicting `will_refund`). Drop it with `--drop COLUMN`. One column that accounts
for most of the importance is another hint. If your data has several rows per customer, or builds up over time,
retrain with `--group` or `--time`: a random split can flatter those a lot.

**What does "big train/test gap" mean?**
The model scores much better on rows it trained on than on new rows, so it has memorised some of them. Tree
ensembles often do this and still work well on new data. Judge by the cross-validated and test scores.

**Can I trust the probabilities?**
Check the calibration card in the report: rows given "70%" should be positive about 70% of the time. If it says
poorly calibrated, retrain with `--calibrate`.

**Does an important column cause the outcome?**
Not necessarily. Importance and effect curves describe patterns the model found. Changing the column in real
life may not change the outcome.

**Which feature importance method should I use?**
`plainml importance` runs several and combines them, and the report shows where they disagree. Filters (mutual
information, F-test) are fast but judge columns one at a time. Model-based and permutation importance see
columns working together. Searches (RFE, Boruta, forward and backward selection) test sets of columns directly
but take longer. `--methods all` runs all 19.

## Speed and size

**It's slow.**
Use `--quick`, `--time-budget 5m`, `--models rf,lightgbm`, or `--sample 50000`. Models that are too slow for the
size of your data are skipped automatically, with the reason. `--thorough` is the slow option: it adds more
models and a stacked ensemble.

**Can I stop training early?**
Press Ctrl-C once and plainml finishes with the models trained so far. Press it again to quit.

**My file is too big.**
Files over 200 MB load faster with the `fast` extra (polars). Train on a sample (`--sample 200000`), then predict
on the whole file in pieces: `plainml predict latest huge.csv -o predictions.csv --chunk-size 200000`.

**It uses too much memory, or skips a model because of memory.**
Above 20,000 rows, plainml estimates what each model needs and stays within half the computer's memory. Set
`PLAINML_MEMORY_GB=4` to use less, or a higher number to allow more. A sample helps too.

**Does it use my GPU?**
Only for the two neural networks. TabPFN uses one when it finds it (NVIDIA or Apple silicon). The PyTorch network
uses one when you set `PLAINML_TORCH_DEVICE=cuda` or `mps`.

**Does it do deep learning?**
Install the `torch` extra and a PyTorch neural network joins the `--thorough` models, or run it alone with
`--models torch`. On spreadsheet-style data, gradient boosting usually wins, and the network helps most inside
ensembles. plainml doesn't work with images or audio.

**How accurate is it?**
On 38 public datasets of 500 to 20,000 rows, it came second to AutoGluon's best preset and ahead of AutoGluon's medium
preset, CatBoost and LightGBM at their defaults. On 27 larger ones, up to a million rows, AutoGluon was clearly better and plainml was
about level with CatBoost. The [benchmark](benchmark.md) has every score, including the datasets where it loses badly.

## Using a model

**How do I use the model in production?**

- `plainml serve MODEL` starts a REST API. Add `--api-key` to require a key.
- `plainml deploy MODEL` writes a Docker build folder for that API, with pinned library versions, a non-root
  user and a health check. Build it and run it anywhere containers run, with `-e PLAINML_API_KEY=...`. Add `--go`
  for a much smaller image that runs the model without Python.
- In Python, `joblib.load("model.joblib").predict(dataframe)` works on raw rows.
- For other languages, `plainml export MODEL` writes ONNX. `--format mlflow` saves it for an MLflow model
  registry.

Only load model files you trust: loading a joblib or pickle file can run code.

**Why can't I export my model to ONNX?**
ONNX export covers scikit-learn models without free-text columns. The usual winner is an ensemble, which can't be
exported. Retrain with `--models rf,extratrees,linear --no-ensemble`. For other languages, a deployed API works
with every model.

**A model won't load, or warns about versions.**
Model files depend on the versions of scikit-learn and the other libraries they were saved with. plainml prints
which ones differ and the `pip install` command that matches them. Retraining also fixes it.

**How do I know when to retrain?**
Without labels, run `plainml drift MODEL recent_data.csv`: it shows which columns have shifted from the training
data, and how much the model relies on them. `plainml predict` also warns when new rows look clearly different.
With labels, `plainml evaluate MODEL recent_labelled_data.csv` compares today's scores with the ones at training
time.

**Is it reproducible?**
Seeds are fixed, and each run saves its settings, library versions and a fingerprint of the data.
`plainml train --config runs/<run>/config.yaml` repeats it, and `plainml compare` warns when two runs used
different data. With `--time-budget`, a faster or busier computer may get through different models, so leave it
out when you need the exact same result.

**How do I clear out old runs?**
`plainml runs --prune --keep 10` keeps the ten newest, and `--older-than 30d` deletes by age. With both, a run has
to be outside the newest ten and older than 30 days. It asks before deleting.

## Privacy and sharing

**Does my data leave my computer?**
No. Training and predicting happen on your machine, with no account, and plainml has no usage tracking of its own.
It goes online only for things that need it: reading data from a link or a remote database, downloading TabPFN's
weights on first use, or logging to an MLflow server you've set up. The optional libraries it can use, such as
TabPFN and MLflow, have their own policies.

**How do I share results without sharing the data?**
Train with `--private` (also on `cluster`, `anomaly` and `importance`). The report, run folder and model then keep
only file names, column names and summary numbers: no example rows, raw values or data paths. Read the report
before sending it, because column names and category names can still be revealing.

**Can other people use the website?**
`plainml web` listens only on your machine. To share it on a network, start it with
`plainml web --host 0.0.0.0 --token SOMETHING-LONG` and send people the address and token. Anyone with the token
can upload data and run jobs, so only do this on a network you trust, or behind HTTPS. Pages on other websites
can't post to it, whether it's local or shared: see
[Requests from other websites](website.md#requests-from-other-websites).

**Can I put the website online?**
Yes, for free. `plainml web --export site` writes a version that runs plainml inside each visitor's browser, as
plain files. Host them on Vercel (the repository's `vercel.json` does it, docs included), GitHub Pages or a
Hugging Face Static Space. Visitors' data never leaves their computer. For very large files or long jobs, run the
server version on Render, Railway or Fly.io with the included Dockerfile. See [Hosting](hosting.md).

**What does it cost?**
Nothing. plainml is open source under the MIT license.
