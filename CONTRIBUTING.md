# Contributing to plainml

Thanks for taking the time. Bug reports, datasets that trip plainml up, and small fixes are the most
useful contributions right now. Please follow the [code of conduct](CODE_OF_CONDUCT.md).

## Reporting a bug

Open an issue with the **Bug report** form. The most helpful reports include:

- the command or code you ran, and the full output (`plainml --debug ...` shows the traceback)
- `plainml --version`, your Python version and operating system
- a small dataset that shows the problem, if you can share one. A few made-up rows with the same
  column types are fine: plainml's problems usually come from the *shape* of the data, not its values.

Please don't paste data you aren't allowed to share.

## Suggesting a change

Open an issue with the **Feature request** form before writing a large change, so we can agree on the
approach first. plainml aims to stay easy for people new to machine learning, so new options need a
sensible default, and new output needs to be plain English.

## Making a change

```bash
git clone https://github.com/pranay-obla/plainml && cd plainml
pip install -e ".[all,dev]"
pre-commit install
pytest
```

The website lives in `frontend/` (Node.js 20.9 or newer): `cd frontend && npm ci && npm run build`. The
README's [Development](README.md#development) section shows where everything lives.

Some tests are skipped when an optional library isn't installed, and `pytest -k forecasting` runs one part while
you work. CI runs everything on Python 3.10 to 3.14 on Linux, macOS and Windows, so a pull request also finds
problems you can't see on your own computer.

Before opening a pull request:

1. Add a test. A bug fix comes with a test that fails without it (`tests/test_regressions.py` collects
   these). A new feature comes with tests for its main path and its edge cases.
2. Run the checks: `pytest`, `ruff check plainml tests`, `ruff format plainml tests` and `mypy plainml`.
   If you changed a command's options, run `python docs/generate_commands.py` too.
3. Update the docs: the README, `docs/` and the command help, wherever the behaviour is described.
   Add a line under the newest heading of `CHANGELOG.md`.
4. Keep it to one thing. One change per pull request is easier to review and to undo.

Writing style for anything a user reads (messages, reports, docs): short sentences, everyday words, and
say what to do next. "Column 'age' has 12% missing values; they'll be filled with the median" beats
"Imputation strategy applied to feature with NaNs".

### Adding a model

Models are listed in `plainml/registry.py`, each with its name, the tasks it handles, the library it needs, any
limits on rows, and the settings worth tuning. A new entry is picked up by training, tuning, `plainml models` and
the website. Say in the pull request what it adds: a model that never wins or helps the ensemble only makes every
run slower. If the model can't run in the Go server, `plainml deploy --go` should say so (`plainml/portable.py`).

### Adding a dependency

The basic install is kept small. A library that only some people need goes in an extra in `pyproject.toml`, and
the code that uses it calls `require(...)`, which tells the user what to install.

## Benchmarks

`benchmarks/` holds the OpenML benchmark behind the accuracy numbers in the docs. If you change how
models are chosen or combined, rerunning a few tasks there shows whether it helped. Its README explains
how.

## License

By contributing, you agree that your contribution is licensed under the [MIT License](LICENSE).
