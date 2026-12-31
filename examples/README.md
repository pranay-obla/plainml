# Examples

Six small, synthetic datasets (no real people) to try every part of plainml. They're deliberately a bit
messy, like real exports: blank cells, prices stored as text, day-first dates, ID columns, free-text notes.
Regenerate them with `python examples/make_datasets.py`. A copy of each ships inside plainml, which is how the
website offers them in one click. From an installed plainml, find one with:

```bash
python -c "import plainml; print(plainml.datasets.path('churn'))"
```

| File | Rows | Try it with |
|---|---|---|
| `churn.csv` | 1,500 | classification: will a subscriber cancel? (imbalanced: 18% yes) |
| `house_prices.csv` | 1,200 | regression: what will a house sell for? |
| `customers.csv` | 600 | clustering: which customer segments exist? |
| `transactions.csv` | 3,000 | anomaly detection: which payments look suspicious? (`is_fraud` marks the truth) |
| `daily_sales.csv` | 912 days | forecasting: how many units will sell next month? |
| `store_sales.csv` | 3 stores × 546 days | forecasting many series, with planned promotions and holidays |

Run the commands below from the repository root. Each one prints its findings and saves a run folder in `runs/`.
`--open` also opens the report in your browser.

## Classification: churn

```bash
plainml profile examples/churn.csv --target churned     # look before you leap
plainml train examples/churn.csv --target churned --open
```

Things to notice:

- `customer_id` is set aside automatically (it's an ID), `monthly_charges` ("$59.00") is read as a number,
  `signup_date` (day/month/year) is split into date parts, and `last_feedback` is treated as free text.
- The classes are imbalanced, so plainml weights the rare "yes" class and tunes the decision threshold.
- The report explains what drives churn. More support calls make it more likely, and monthly contracts churn more.
- The leaderboard has a baseline that ignores the columns. The gap between it and the winner is what the columns
  are worth.
- The model card in the run folder has the scores for each class. The rare "yes" class is harder to predict than
  "no".

Then:

```bash
plainml explain latest examples/churn.csv --row 0     # why this customer got their prediction
plainml tune latest --trials 30                       # try to beat the default settings
plainml predict latest examples/churn.csv -o predictions.csv --proba
plainml importance examples/churn.csv -t churned --open  # which columns matter, by 8 methods and a consensus
```

## Regression: house prices

```bash
plainml train examples/house_prices.csv -t price --metric mae
plainml select examples/house_prices.csv -t price -o reduced.csv   # keep only the columns that matter
```

The first command ranks models by mean absolute error, so the score is the typical miss in the price's own units.
Effects read like *"neighborhood = 'lakeview' gives the highest predicted price"*. The second ranks the columns with
eight methods and writes a smaller file with the ones that clearly help.

## Clustering: customers

```bash
plainml cluster examples/customers.csv -o segments.csv --open
```

Three segments are hidden in the data: young app users, big-spending store shoppers, and frequent web visitors.
plainml should find them and describe each one. `member_id` is ignored automatically. Real customers rarely fall
into groups this clean, so on your own data look at the separation score in the report too, and try a few group
counts with `-k`.

To put new customers into the same groups:

```bash
plainml predict latest new_customers.csv -o assigned.csv
```

## Anomaly detection: transactions

```bash
plainml anomaly examples/transactions.csv --label is_fraud     # score the detectors against the truth
plainml anomaly examples/transactions.csv --drop is_fraud --contamination 1%   # as if you had no labels
```

Each flagged row comes with a reason, such as *"amount = 5,120 (38× the usual spread above typical)"*. The first
command shows how well each detector finds the known fraud and keeps the best. The second flags the most unusual 1%,
which is the more common situation: nobody has marked the bad rows yet.

## Forecasting: daily sales

```bash
plainml forecast examples/daily_sales.csv -t units_sold --horizon 30 --open
```

The history has an upward trend, busy weekends and a yearly cycle; the report shows the backtests and the
forecast with its 80% range. Two simple rules, "same as last period" and "same as last season", are tested beside the
models, so you can see what the models add. To forecast further ahead with the same model:

```bash
plainml predict latest --horizon 60 -o next_two_months.csv
```

## Forecasting many series: store sales

```bash
plainml forecast examples/store_sales.csv -t sales --group store --inputs promo --country US --horizon 14 --open
```

Three stores, each with its own size and growth. Promotions lift sales by about a third, and public
holidays cut them. The last 14 rows of each store have a promotion planned but no sales yet. plainml reads
those rows as plans, so the forecast jumps on the planned promotion days. The report shows the total and a
chart for each store, and `forecast.csv` has one row per store and day.

The holidays need the `forecast` extra (`pip install "plainml[forecast]"`).

## Drift

There's no "before and after" pair among these files, but you can make one by comparing the older sales with the
newer ones:

```bash
head -n 457 examples/daily_sales.csv > older.csv
(head -n 1 examples/daily_sales.csv; tail -n 456 examples/daily_sales.csv) > newer.csv
plainml drift older.csv newer.csv
```

Sales grow over time, so `units_sold` should show up as shifted, and the dates fall outside the older period.

## Everything in the browser

```bash
pip install "plainml[web]"
plainml web
```

Click any of these datasets next to the drop zone (or drag the file onto the page): the task and its
settings are filled in, so you only press **Run**, then download whichever result files you want. Or,
with nothing to install, open [plainml.vercel.app](https://plainml.vercel.app) and do the same there.

## Deploy

```bash
plainml train examples/churn.csv -t churned --models rf,linear --no-ensemble
plainml serve latest                          # then open http://localhost:8000/docs
plainml export latest -o churn.onnx           # needs: pip install "plainml[onnx]"
plainml deploy latest                         # a Docker build folder for the API, with a README
```

`serve` needs the `serve` extra, and building the image needs Docker. For a far smaller image without Python, add
`--go` to `deploy`.

## From Python

[python_api.py](python_api.py) does the same things from a script.
