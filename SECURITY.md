# Security

plainml runs on your own machine. The parts that listen on a network are `plainml serve` (the prediction
API) and `plainml web` (the website). Both listen only on your own machine (127.0.0.1) unless you pass
`--host`.

## Reporting a vulnerability

Please report security problems privately through GitHub: open the repository's **Security** tab and
choose **Report a vulnerability**. Don't open a public issue for them.

Only the newest release gets security fixes.
