# Security

plainml runs on your own machine. The parts that listen on a network are `plainml serve` (the prediction
API) and `plainml web` (the website). Both listen only on your own machine (127.0.0.1) unless you pass
`--host`.

## What to know when using it

- Model files (`model.joblib`) are pickles. Loading one can run code, so only load files you trust. The
  `model.plainml` file made by `plainml deploy --go` is plain numbers and can't.
- `plainml serve` and `plainml web` have no password until you set one: `--api-key` (or `PLAINML_API_KEY`) for the
  API, `--token` (or `PLAINML_WEB_TOKEN`) for the website. Set one before using `--host 0.0.0.0`, and prefer the
  environment variables, which stay out of your shell history.
- Neither encrypts its traffic. Put them behind an HTTPS proxy on any network you don't trust.
- `/health` and the API's `/docs` page answer without a key.
- The website turns away uploads and jobs sent by other websites, and answers only to names it knows. Details are
  in the [website guide](https://plainml.vercel.app/docs/website/#requests-from-other-websites).
- Reports and run folders can contain values from your data. Train with `--private` before sharing them.

## Reporting a vulnerability

Please report security problems privately through GitHub: open the repository's **Security** tab and
choose **Report a vulnerability**. Don't open a public issue for them.

Please include the version (`plainml --version`), what an attacker could do, and the steps to reproduce it.

Only the newest release gets security fixes.
