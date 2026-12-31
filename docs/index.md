# plainml

From a spreadsheet to a trained, explained, deployable machine learning model in one command.

```bash
pip install plainml
plainml train examples/churn.csv --target churned
```

plainml checks your data, picks classification or regression, and compares up to 17 models (30 with
`--thorough`) using cross-validation, a held-out test set and a do-nothing baseline. It explains the winner in
plain English and saves it with an HTML report and a model card.

It does more than train:

- forecasts one series or hundreds, with planned inputs and public holidays
- finds groups of similar rows, and rows that are unusual
- ranks columns with 19 importance methods
- profiles and cleans data
- tunes models, and explains single predictions
- checks new data for drift
- serves models as an API, packages them for Docker (with or without Python), and exports them to ONNX or MLflow

If you'd rather click, [try plainml in your browser](https://plainml.vercel.app) with nothing to install, or run
`plainml web` for the same website on your own machine. One click loads an example dataset.

## Where to go next


- New here? Start with the [README quickstart](https://github.com/pranay-obla/plainml#30-second-quickstart),
  run `plainml` for guided mode, or `plainml web` for the website.
- [The website](website.md): upload, run and download in the browser.
- [Command reference](commands.md): every command and option.
- [Python API](python-api.md): use plainml from scripts and notebooks.
- [How it works](how-it-works.md): every step, rule and limit, and what plainml isn't good at.
- [Benchmark](benchmark.md): how it compares with AutoGluon, CatBoost and LightGBM on 65 datasets, losses included.
- [Hosting](hosting.md): the website on Vercel, a Hugging Face Space or a server, and a model's API anywhere.
- [FAQ](faq.md): metrics, leaks, speed, memory, privacy and more.
- [Changelog](https://github.com/pranay-obla/plainml/blob/main/CHANGELOG.md): what changed in each version.
