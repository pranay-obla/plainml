# Hosting

Where each part of plainml can live online:

| What | Where | Why |
|---|---|---|
| The website, in the browser | Vercel (free), or any static host | plainml runs in the visitor's browser, so plain files are enough |
| This documentation | Vercel, next to the website | Static pages, rebuilt on every push |
| The Python package | [PyPI](https://pypi.org/project/plainml/) | `pip install plainml`. Release steps are in [RELEASING.md](https://github.com/pranay-obla/plainml/blob/main/RELEASING.md) |
| The website, on a server | Render, Railway, Fly.io | For big files and long jobs: see below |
| A trained model's API | Any container host | `plainml deploy` builds the image |

## The website in the browser

`plainml web --export DIR` writes the website as static files: no server needed. When someone opens it,
a background worker in their browser starts Python (via [Pyodide](https://pyodide.org)), installs
plainml, and does all the work right there. Visitors' data never leaves their computer, and their runs are saved
in their own browser between visits. Every task works, including training with LightGBM and XGBoost. Vercel,
GitHub Pages, Netlify and Hugging Face Static Spaces can all host it for free, and there's no server to keep
running.

It has limits:

- The first visit downloads about 50 MB of Python libraries (cached afterwards).
- Uploads are limited to 200 MB.
- Training uses one CPU core, so it's slower than the command line on big data.
- Reloading the page stops a running job.

From a plainml source checkout, the export includes plainml built from that code (build the website
first: `cd frontend && npm ci && npm run build`). Otherwise the browser installs the same plainml version
from PyPI.

Serve the folder from the root of a domain: its pages load `/_next/...` and `/worker.js`. Vercel,
Netlify and Hugging Face Static Spaces do this; on GitHub Pages, use a user site or your own domain.

To try it locally:

```bash
plainml web --export site
```

```bash
python -m http.server --directory site
```

Then open http://localhost:8000.

## On Vercel (website and docs)

The repository's `vercel.json` builds both parts: the website at the root of the address and this
documentation under `/docs`. plainml's own site is deployed exactly this way, at
[plainml.vercel.app](https://plainml.vercel.app).

```json
{
  "framework": null,
  "installCommand": "npm ci --prefix frontend && python3 -m venv .venv && .venv/bin/python -m pip install --quiet \"mkdocs-material>=9.5\" \"mkdocs<2\"",
  "buildCommand": "npm run build --prefix frontend && .venv/bin/python -m plainml.web.static_site site && .venv/bin/python -m mkdocs build -d site/docs",
  "outputDirectory": "site",
  "trailingSlash": true
}
```

The build first builds the website (Next.js, in `frontend/`), then turns it into the in-browser version
with plainml built from the same commit, then builds these docs. The Python tools go into a throwaway
virtual environment (`.venv`) because Vercel's own Python refuses package installs (it's managed by uv,
per PEP 668).

1. Sign in at [vercel.com](https://vercel.com) with GitHub.
2. Choose **Add New → Project** and import `pranay-obla/plainml`. The settings come from `vercel.json`,
   so you don't need to change anything.
3. Click **Deploy**. The site appears at a `*.vercel.app` address, with the docs at `/docs`. To use your
   own domain, go to **Settings → Domains**.
4. Every push to `main` redeploys both, and pull requests get their own preview link.
5. Put the addresses in `mkdocs.yml` (`site_url: https://…/docs/`) and in the `[project.urls]` of
   `pyproject.toml` (`Homepage` and `Documentation`).

The documentation can also go to GitHub Pages with `.github/workflows/docs.yml`. That workflow only runs
when started by hand from the **Actions** tab. To use it, turn on **Settings → Pages → Source: GitHub
Actions**.

## On a Hugging Face Static Space

Static Spaces are free on Hugging Face.

1. Export the website:

   ```bash
   plainml web --export space
   ```

2. Copy [`hosting/huggingface/README.md`](https://github.com/pranay-obla/plainml/blob/main/hosting/huggingface/README.md)
   into the `space` folder. Its header tells Hugging Face to serve the folder as a static site.
3. On huggingface.co, choose **New Space**, give it a name, and choose **Static** with a **Blank** template.
4. Upload everything in `space/` to it (**Files → Add file → Upload files**, keeping the `wheels` folder),
   or `git push` it to the Space's repository.

Export again and re-upload whenever you want a newer plainml.

## On a server (Render, Railway, Fly.io)

The server version (`plainml web`) suits big files and long jobs, and keeps runs on the server.
[`hosting/docker/Dockerfile`](https://github.com/pranay-obla/plainml/tree/main/hosting/docker) runs it on
any host that runs containers:

- Tell the host the app listens on **port 7860**.
- Set `PLAINML_WEB_TOKEN` as a secret environment variable to require an access token.
- Attach a **persistent disk at `/data`** so runs survive restarts and redeploys. The container's user (uid 1000)
  has to be able to write to it; if it can't, runs go in the container and are lost when it restarts.
- Upgrade by changing `PLAINML_VERSION` in the Dockerfile and building again.
- The image includes the `web`, `boost` and `forecast` extras, takes uploads up to 200 MB, and runs as a normal
  user. Edit the last line of the Dockerfile to change the upload limit.

To try it on your own machine first:

```bash
docker build -t plainml-web hosting/docker
```

```bash
docker run -p 7860:7860 -e PLAINML_WEB_TOKEN=change-me plainml-web
```

Then open http://localhost:7860.

Everyone who has the token shares the same runs, and jobs run one at a time, so this suits a small team.

Render has a free plan that sleeps after 15 minutes without visitors and has no disk. That's fine for a
demo, since runs are lost on restart. An always-on instance with a disk costs a few dollars a month.

The server version can't run on Vercel itself: Vercel runs Python only as short request handlers, with
4.5 MB request bodies, at most 5 minutes per request on the free plan, and nothing kept between requests.
That's why Vercel hosts the in-browser version instead.

## A model's prediction API

`plainml deploy MODEL` writes a Docker build folder for one trained model's REST API (see
[Deploying](https://github.com/pranay-obla/plainml#deploying)). Build and push that image to any
container host: Google Cloud Run, AWS App Runner, Azure Container Apps, Fly.io, Render or Kubernetes. Set
`PLAINML_API_KEY` there to require an API key.

On hosts that stop idle containers and start them again on demand, such as Cloud Run, add `--go`: that
image is a small Go server instead of Python, so there is far less to download and load on each start. In one
measurement (a random forest of 300 trees, on an Apple silicon Mac) it was 7.6 MB instead of 535 MB, and answered
0.1 seconds after starting instead of 1.5. It covers classification and regression with one target, for most
models; the command says so when a model isn't supported.

Both images answer `GET /health` without a key, for the host's health check, and listen on port 8000 unless you
pass `--port`. The model is copied into the image, so build and deploy again after retraining.
