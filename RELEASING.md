# Releasing plainml

Releases go to [PyPI](https://pypi.org/project/plainml/) through GitHub Actions
(`.github/workflows/python-publish.yml`), using PyPI's Trusted Publishing: no API token is stored
anywhere.

## One-time setup

1. **PyPI account.** Sign up at [pypi.org](https://pypi.org), verify your email and turn on two-factor
   authentication (PyPI requires it).
2. **Trusted publisher.** On PyPI, go to **Your account → Publishing → Add a new pending publisher**. Use
   *pending* before the first release, since the project doesn't exist yet. Enter:

   | Field | Value |
   |---|---|
   | PyPI project name | `plainml` |
   | Owner | `pranay-obla` |
   | Repository name | `plainml` |
   | Workflow name | `python-publish.yml` |
   | Environment name | `pypi` |

   After the first release it becomes a normal publisher under the project's **Publishing** settings.
3. **Optional approval step.** On GitHub, open **Settings → Environments → pypi** (created on the first
   run, or create it yourself) and add yourself as a required reviewer. Every publish then waits for your
   click.

## Each release

1. Update the version in `plainml/__init__.py` (for example `__version__ = "1.0.1"`). The package reads its version
   from there.
   Change it in `frontend/package.json`, `frontend/package-lock.json` (twice, at the top) and `CITATION.cff` (with the
   release date) too. A test fails if they differ.
2. In `CHANGELOG.md`, give the release a date and list what changed. Set `PLAINML_VERSION` in
   `hosting/docker/Dockerfile` to the new version. The README is shown on PyPI and can't be changed there after the
   release, so check it too.
3. Check everything locally:

   ```bash
   pytest -q
   ```

   ```bash
   python docs/generate_commands.py --check
   ```

4. Commit on a branch, push it and open a pull request. `main` is protected: nobody can push to it directly, and a
   pull request can only be merged once every CI job has passed. Merge it, then release from `main`. If you rename,
   add or remove a CI job, update the list of required checks too (**Settings → Branches**), or pull requests will
   wait for a job that no longer exists.
5. On GitHub, go to **Releases → Draft a new release**, create the tag `1.0.1` (it must match
   `__version__`; a leading `v` also works), paste the changelog entry and **Publish release**.
6. The *Upload Python Package* workflow then:
   - runs the tests on Python 3.10 and 3.14
   - checks the tag matches the version
   - builds the website (`frontend/`, with Node.js), which ships inside the package
   - builds the wheel and source archive, checks them (including installing the wheel in a fresh environment and loading the website from it), and
     publishes them

   Follow it under the **Actions** tab. If you set up the approval step, it stops before publishing: open the run,
   choose **Review deployments**, tick `pypi` and approve.
7. Check the result in a fresh environment:

   ```bash
   python -m venv /tmp/plainml-check
   ```

   ```bash
   /tmp/plainml-check/bin/pip install "plainml[web]==1.0.1"
   ```

   ```bash
   /tmp/plainml-check/bin/plainml --version
   ```

8. The Vercel site rebuilds from `main` by itself. If you host the website elsewhere, update it: re-run
   `plainml web --export` and re-upload (Hugging Face Static Space), or rebuild the image in `hosting/docker/`
   (server version).

PyPI never accepts the same version twice. If something is wrong with a release, fix it and publish the
next version (e.g. `1.0.2`); a broken release can be *yanked* on PyPI so installs skip it.

## Publishing by hand (fallback)

If Actions is unavailable, create an API token on PyPI (**Account settings → API tokens**, scoped to the
`plainml` project), then build the website first, since it ships inside the package:

```bash
cd frontend && npm ci && npm run build && cd ..
```

```bash
python -m pip install --upgrade build twine
```

```bash
rm -rf dist && python -m build
```

```bash
twine check dist/*
```

```bash
twine upload dist/*
```

Use `__token__` as the username and the `pypi-…` token as the password.

TestPyPI isn't an option for practice runs: the name `plainml` is already taken there by an unrelated
project. Test the built wheel in a fresh virtual environment instead.
