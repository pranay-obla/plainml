# Changelog

## 1.2.2 (January 1, 2027)

- **Fixed: dates on working days were treated as daily.** Month-end closing prices, the third Friday of each month
  and business quarters or years were forecast 30 steps ahead as if they were days, with no yearly season. They now
  count as months, quarters and years.
- **plainml now needs pandas 2.2 or newer** (it was 2.1). With pandas 2.1, a forecast for dates on the last working
  day of each year started a year late, because pandas added an empty year at the end.
- **Fixed: plain scikit-learn models couldn't predict a file with extra columns**, such as an ID or the answer.
- **Fixed: a semicolon-separated CSV over 200 MB loaded as a single column** when polars is installed. Large files
  that polars can't read, such as ones that aren't UTF-8, are now read with pandas.
- **Fixed: clearer errors** for predicting a file with no rows in chunks, for a `horizon` or `groups` of the wrong
  type in the prediction API, and for a number of clusters that isn't a number on the website.
- The website's packages are updated, among them Next.js to 16.5 and three.js to 0.188.
- Many more tests: every task on the website, the prediction API, all time steps in forecasting, and what happens
  when a model, a report or a file is broken.

## 1.2.1 (December 31, 2026)

- **Fixed: the package didn't include the licences of the website's fonts and libraries.** The built website inside
  the package contains three fonts and JavaScript by others (React, Next.js, three.js and more), whose licences
  ask for their text to come along. `npm run build` now collects them in `licenses.txt`. It ships in the package and
  is linked at the bottom of the website.
- A code of conduct, a support page that says where to ask what, and a citation file (**Cite this repository** on
  GitHub).
- The README's link to the contributing guide now works on PyPI too.
- Models, results and commands are the same as in 1.2.0.

## 1.2.0 (December 31, 2026)

- **A weighted ensemble replaces the average of the top three.** Every model's predictions on the rows it
  didn't train on are kept, and the best models (up to ten) are mixed one at a time, always adding the one
  that helps most: greedy ensemble selection, as AutoGluon does it. The leaderboard shows each model's
  share. The mix is scored from the kept predictions, so it costs almost no extra training time.
- **`plainml deploy --go`: a Docker image without Python.** A small Go server answers the same API with the
  same predictions, from a model file of plain numbers instead of a pickle. It checks itself against
  Python's answers when the image is built and every time it starts. For classification and regression;
  Docker compiles it, so Go doesn't need to be installed.
- **TabPFN**, with the new `tabpfn` extra: a network pretrained on millions of made-up tables, often the
  most accurate model on small ones. plainml uses TabPFN-2, whose weights need no account. It runs on up to
  10,000 rows and 10 classes, and needs a GPU above 1,000 rows. Built with PriorLabs-TabPFN.
- **Fixed: a segmentation fault on macOS** when PyTorch ran before LightGBM or XGBoost in the same process,
  which could happen on the website after a run with the PyTorch network. Each brings its own OpenMP;
  plainml now runs the boosters' once first, after which any order is safe.
- **Fixed: large tables could fill the computer's memory and freeze it.** Above 20,000 rows, plainml now
  estimates what each model needs. It trains fewer folds at once when memory is short, and skips a random
  forest that can't fit, saying how much it would need. It uses up to half the computer's memory; set
  `PLAINML_MEMORY_GB` to change that. Found by the benchmark, on 416,188 rows with 355 classes. Processes
  that train folds are replaced when they hold on to a lot of memory, and plainml lets go of them, and of
  the model it tested, before it trains the final one.
- **Faster on text columns with few different values.** Numbers stored as text, such as "0" and "1", were
  converted one cell at a time. Each different value is now converted once, with the same result: one
  baseline fold on a table with 581,012 rows went from 29 to 4 seconds. The do-nothing baseline no longer
  prepares columns it never looks at.
- **With `--time-budget`, tables of 4,000 training rows or more start with the boosted models** (histogram
  gradient boosting, XGBoost, LightGBM, CatBoost), which usually win there. Simple models come next, and
  the slowest last.
- **Fixed: `--time-budget` could be overrun by minutes on large tables.** A model still training when time
  runs out is now stopped, and the budget leaves time for retraining, explaining and saving. With many
  classes, just testing how slow each model is could use up most of the budget; that now takes seconds.
  Ensembles were retrained on a single core, and now use them all. At least one model is always trained,
  however short the budget.
- **Imbalanced classes are only weighted when that helps the metric:** F1 (the default), balanced accuracy,
  precision and recall. For log loss, ROC AUC and accuracy, `--balance auto` now leaves the weights out: on
  23 imbalanced tables they made log loss worse on 20, ROC AUC on 19 and accuracy on 21. `--balance weights`
  still forces them.
- Feature importance stays quick for slow models: it uses fewer rows and repeats when one prediction takes
  seconds.
- A benchmark against AutoGluon, CatBoost and LightGBM on 65 OpenML tasks: 38 with up to 20,000 rows and 27 with
  up to a million. The code to rerun it is in `benchmarks/` and the results, losses included, in
  `docs/benchmark.md`. On the median one of the 38 smaller tables, 1.2.0 gets 99.1% of the improvement that
  AutoGluon's best preset makes over a do-nothing baseline, up from 97.9% for 1.1.2.
- **The documentation says much more.** The README, every page of the docs and the command help were rewritten
  with the rules and limits plainml uses (when a column counts as a number, date or ID, which models are skipped
  and why, how time and memory are shared out), the environment variables it reads, and what it isn't good at.
- CONTRIBUTING.md, issue and pull request templates, and a security policy.

## 1.1.2 (December 15, 2026)

- **Honest scores when rows belong together.** Two new `plainml train` options, also in config files, the
  Python API and the website's advanced settings:
  - `--group COLUMN` for several rows per customer, patient or store: each one's rows stay on one side, in
    the test set and in every cross-validation fold, so scores are for ones the model hasn't seen. Before,
    a model could score well just by recognising customers it had met.
  - `--time COLUMN` for data that builds up over time: the test set is the latest rows, and each
    cross-validation fold trains on earlier rows and scores later ones.
  - The data check suggests them when a column looks like a repeating ID or holds dates, and the report,
    model card and `run.json` (`split.method`, `split.by`) say how the rows were split. `plainml tune`
    keeps the split of the run it tunes.
- **`plainml web` turns away requests from other websites.** Your browser will send requests to the
  local site for any page you visit; until now the site answered them when no token was set.
  - Uploads, jobs and sign-ins must come from the site's own pages, so a page on another site can't
    upload files or start jobs on your machine. Scripts that call the API directly are unaffected.
  - The site answers only to this machine's own names (`localhost`, `127.0.0.1`, `[::1]`) and the
    `--host` address, which stops DNS rebinding. `--allow-host NAME` adds a name. With `--host 0.0.0.0`
    it answers to any name unless names are listed.
  - Behind an HTTPS proxy, the sign-in cookie is marked `Secure`.
  - **For code that embeds the site:** `create_app()` answers to this machine's own names by default.
    Pass `allowed_hosts=[...]`, or `allowed_hosts=None` for any name.
- **Fixed: training crashed when CatBoost won with three or more classes.** CatBoost returns its
  predictions as a column rather than a flat list, and the final scoring couldn't store that. CatBoost now
  goes through the same wrapper as XGBoost, which flattens them. Found by the OpenML benchmark, where it
  failed every split of the `segment` task.

## 1.1.1 (December 1, 2026)

- **New colours: navy, cream and coral.** The website, the 3D views and the HTML reports move from
  cardinal and gold to a 60/30/10 palette: cream does most of the work, navy carries the brand, and coral
  goes only on what you press and on the winning result. Built in OKLCH, with every text colour checked
  for contrast in light and dark.
  - The winning model is now **coral-copper metal** among matte bars, in the 3D views and on the home page,
    where it turns to metal as it is crowned.
  - Group colours in the 3D views were reordered so neighbouring groups stay distinct, including for
    colour-blind readers; coral comes last, so it rarely colours a group.
- **One light runs through the home page.**
  - The navy hero has a slow, drifting light: cool high on the left, warm low behind the 3D.
  - When the winning model is crowned, a light passes across its copper face, its warm glow spreads over
    the floor, and a sheen crosses the Upload button.
  - Below the hero, the navy dawns through a dusty blue and a peach horizon into the page's cream, and at
    the foot of the page it turns back to night. With reduced motion, everything stays still.
- **A clearer 3D hero.**
  - The simple guess is a steel-blue bar you can see against the navy; it was close to invisible before.
  - Only the winner and the simple guess are named, so the labels no longer pile up as the scene turns;
    every bar is still named on hover.
  - Every bar in the 3D views shades from its foot to its top.
  - The caption and Pause sit on a frosted strip over the foot of the scene.
  - On a phone the stage is taller, and the scene keeps its full width.
- **Smaller touches on the home page:**
  - In dark mode, cards sit a step lighter than the page.
  - The band's gradient blends in OKLCH.
  - The spreadsheet fades at its edge on phones while there is more to scroll.
  - "Copy" turns into "Copied" with a soft blur.
  - The nav's Upload button is drawn in outline, so the hero's own button is the only coral one on the
    first screen.
- **Fix:** on touch phones, the nav no longer shows the author's name squeezed beside the Upload button.

## 1.1.0 (November 25, 2026)

- **A new home page.** A personal project page, built on real results:
  - The hero holds plainml's own **3D model comparison**, live, on a cardinal band; drag to turn it.
    Each model's bar rises in turn, then the winner turns gold (still, with reduced motion).
  - **Before and after:** churn.csv's rows next to what plainml says about them.
  - **The held-out test as a machine:** an animated card sorter locks every fifth row card in a drawer
    that only the winning model opens, once.
  - **The jobs:** pick one to turn its real 3D result.
  - **Where it runs:** in the browser, with pip, or as an API.
  - It ends with a short letter from the author.
- **Uploading moved to `/new/`.** The upload box, the example datasets and your recent results are
  there, and every "New" and "Start over" link goes to it.
- **Scores in plain words.** A run page's headline tiles now read "Score on unseen rows", "Score while
  comparing" and "A simple guess", each with a line saying what the number is and whether higher or
  lower is better, instead of "Test F1", "Cross-validated F1" and "Simple baseline". The 3D chart's
  caption and baseline line use the same words.
- **Clearer upload errors.** An empty file or one that doesn't read as a table now says so in plain words,
  with what to do next, and no longer shows the server's path to the file.
- **Calmer app pages.** The glows behind buttons, badges and selected cards are gone, and the footer
  names the author.
- **Fix:** a long column name no longer makes an app page wider than a phone's screen.

## 1.0.1 (November 22, 2026)

- **Reports match the website.** The HTML reports use the same cardinal and gold, on cream or near-black,
  instead of blue, so the report embedded on a run page no longer clashes with the page around it.
- The landing page no longer has a scrolling banner.

## 1.0.0 (November 21, 2026)

- **A new website.** Rebuilt in Next.js and React with a USC-inspired look: cardinal and gold, light and
  dark, on phones too. The same site runs as `plainml web` and fully in the browser.
  - **A landing page** with a 3D hero (a spreadsheet's rows sorting themselves into groups), a ticker,
    scroll-revealed sections, and the example datasets next to the upload box.
  - **3D results**, which you can turn, zoom and hover: every model's score with the baseline, which
    columns matter, customer groups, unusual rows, forecast lanes and drift by column. Each has a table
    view too.
  - Python loads in the background while you read the page, with its progress in the header.
  - Pages have their own addresses (`/runs/`, `/run/?name=…`, `/predict/`…), so the back button and
    bookmarks work.
- **API:** `GET /api/runs/{name}` includes a `visual` field with the data behind the 3D view. Cluster
  runs save a third projected axis, and anomaly runs save where every flagged row (and a sample of the
  rest) sits.
- **For contributors:** the website lives in `frontend/` and needs Node.js 20.9+ to build; packages
  from PyPI include it already. `plainml web` explains how to build it when it's missing.
- **Fix:** the website's live log no longer fills with terminal color codes when `FORCE_COLOR` is set.
- **Fix:** no more pandas deprecation warnings for `dayofweek` and `dayofyear`.
- The tests work with Starlette 1.10's test client (`httpx2`).
- CI and the release workflow install the built wheel in a fresh environment and check the website
  loads from it, and a test keeps `frontend/package.json` on the same version as the package.

## 0.1.2 (November 20, 2026)

- **Example datasets in one click.** The website's home page offers the six example datasets. Clicking
  one loads it and fills in the task and settings that suit it, so new visitors can try plainml without
  their own data.
  - The datasets now ship inside the package: `plainml.datasets.path("churn")`.
  - A new API route, `POST /api/samples/{name}`, starts from one as if it had been uploaded.
- **Fix:** the website no longer shows a stray "null" on results pages without key findings, such as
  anomaly runs.

## 0.1.1 (September 29, 2026)

- **The website runs in the browser.** `plainml web --export DIR` writes the website as static files
  that run plainml in the visitor's browser with Pyodide: no server, and data never leaves their
  computer.
  - Runs are kept in the browser between visits.
  - Every task works, including LightGBM and XGBoost.
  - `vercel.json` publishes it with the documentation (docs under `/docs`), and it also works as a free
    Hugging Face Static Space.
- **Live at [plainml.vercel.app](https://plainml.vercel.app)**, with the documentation at `/docs`. The package's
  home page and documentation links now point there.
- **Fix:** progress bars no longer need a background thread, which browsers don't allow.
- **CI** now tests every Python from 3.10 to 3.14 on Linux, macOS and Windows (15 combinations).

## 0.1.0 (September 28, 2026)

First release of plainml, which grew out of [curdrice](https://github.com/pranay-obla/curdrice-v2).

### Training

- `plainml train` detects classification, regression, multi-label and multi-output tasks.
  - It profiles the data first: types, blanks, IDs, leaks, imbalance.
  - Then it compares models with cross-validation and a held-out test set, against a do-nothing baseline.
  - It explains the winner in plain English, and saves a run folder with the model, an HTML report, a
    model card and a config to reproduce it.
- **Models:** 22 for classification and 30 for regression.
  - Every run tries up to 17: linear models, KNN, SVMs, trees, forests, boosting (including XGBoost,
    LightGBM and CatBoost with the `boost` extra), MLPs, LDA, Bayesian ridge and Huber, plus an ensemble
    of the top three.
  - `--thorough` adds QDA, AdaBoost, bagging, SGD, linear SVMs, Gaussian processes, Theil-Sen, RANSAC,
    Poisson, Gamma and Tweedie regression, kernel ridge, PLS and a stacked ensemble.
  - An optional PyTorch network (`torch` extra) joins them.
  - Models that don't suit the data are skipped with a reason. With `--time-budget`, slow models are timed
    on a small sample first.
- **Rare classes:** class weights, SMOTE, and decision-threshold tuning.
- **Calibration:** a reliability curve, Brier score and ECE in every classification report, and
  `--calibrate` to fix probabilities that are off.
- **Other options:** `--quick`, `--thorough`, `--log-target`, `--config` YAML files (`plainml init`), and
  Ctrl-C to stop early and keep the models trained so far.

### Beyond training

- `plainml forecast`: backtested models against simple baselines, with an 80% range.
  - `--group` makes one forecast per series.
  - `--inputs` and `--future` take planned inputs such as promotions.
  - `--country` adds public holidays.
- `plainml cluster`: K-Means, agglomerative, Gaussian mixtures and HDBSCAN, with each group described.
- `plainml anomaly`: four detectors combined into one score, with a reason for every flagged row.
- `plainml importance`: 19 methods and a consensus ranking.
  - Filters, width-corrected tree and linear importances, permutation, drop-column and SHAP.
  - Searches: RFE, forward, backward, exhaustive, Boruta and stability selection.
  - A score-by-column-count curve and redundant groups. `select` uses the same engine.
- `plainml drift`: which columns have shifted since training, and how much the model relies on them.
  `predict` warns automatically.
- `plainml profile`, `clean`, `tune` (Optuna or random search), `explain` (including SHAP and single rows),
  `evaluate` and `report`.

### Using and sharing models

- **The website (`plainml web`):**
  - upload a file, run any task and watch a live log
  - read the findings and the report, and download each result file individually
  - a runs gallery, a predict page, light and dark themes, phone layouts, and an access token for
    sharing it
- **`predict`:** raw rows in, predictions out. `--chunk-size` handles files too big for memory, and
  `confidence` is the probability of the predicted answer.
- **`serve`:** a FastAPI REST API. `--api-key` requires an `X-API-Key` header.
- **`deploy`:** a Docker build folder with pinned requirements, a non-root user and a health check.
- **`export`:** ONNX (checked against the original model) or an MLflow model. `train --mlflow` logs runs.
- **Model cards:** `model_card.md` in every training and forecasting run.
- **`--private`:** keeps raw data values out of reports, run folders and models.
- **Housekeeping:** `runs --prune`, `compare`, `models`.

### Data handling

- **Sources:** CSV, TSV, Excel, Parquet, JSON, Feather, URLs and databases.
- **Messy values:** numbers stored as text, day-first and month-first dates, mixed time zones, free text
  (TF-IDF).
- **Exports:** Excel's UTF-8 files, older Windows encodings, and multi-sheet workbooks (the largest sheet,
  named in a warning).
- **Prediction time:** saved models apply the same preparation to new rows. Models saved with other library
  versions explain how to load them.
- **Clear errors** for impossible targets (one value everywhere, or a different value in every row) and
  ambiguous run names.

### Ways to use it

- A guided mode (`plainml` with no arguments), grouped help with examples, "did you mean" suggestions and
  friendly errors.
- A Python API: `plainml.train`, `predict`, `explain`, `forecast`, `cluster`, `feature_importance`,
  `check_drift` and more.

### Project

- 162 tests, ruff, mypy and pre-commit.
- CI on Python 3.10–3.14 across Linux, macOS and Windows, with every extra (PyTorch included), the oldest
  supported and pre-release library versions, and a docs build.
- Releases publish to PyPI with Trusted Publishing (`RELEASING.md`).
- A documentation site (MkDocs) for Vercel or GitHub Pages.
- A Hugging Face Space setup for the website (`hosting/`), and six example datasets.
