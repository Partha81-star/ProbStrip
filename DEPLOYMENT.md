# Deploying ProbStrip

The web app is one Docker image: FastAPI serves the API and the browser client
from the same port. Model weights (about 84 MB) are fetched into the image at
build time, and the networks load in the background when the container starts.

## Which host

| Host | Cost | Fits ProbStrip? |
| --- | --- | --- |
| **Hugging Face Spaces (Docker)** | Free: 2 vCPU, 16 GB RAM | **Yes, recommended.** Built for ML demos; HTTPS included. Sleeps after 48 hours without visitors and takes about a minute to wake. |
| Google Cloud Run | Free tier, then pay per use; needs a billing account | Yes. Scales to zero, custom domains, better for a production pilot. |
| Render free tier | Free: 512 MB RAM | No. With all three networks loaded the server uses about 1.1 GB. |
| Vercel, Netlify | Free | No. Serverless bundles are capped near 250 MB; PyTorch alone is larger. |
| Streamlit Community Cloud | Free | Runs only the legacy `app.py`, not this web app. |

## Hugging Face Spaces

One-time setup:

1. Create a free account at <https://huggingface.co>.
2. Create a write token at <https://huggingface.co/settings/tokens>.
3. In the GitHub repository, open **Settings → Secrets and variables → Actions**:
   - add a secret `HF_TOKEN` holding the token;
   - add a variable `HF_SPACE` set to `<your-hf-username>/probstrip`.
4. Open **Actions → Deploy to Hugging Face Spaces → Run workflow**.

The workflow creates the Space if it doesn't exist, uploads the code, and the
Space builds the Dockerfile (10–15 minutes the first time). The app is then at
`https://<your-hf-username>-probstrip.hf.space`.

After that, every push to `main` redeploys. Until `HF_TOKEN` and `HF_SPACE` are
set, the workflow does nothing.

Optional: to turn on language-model explanations, add `GOOGLE_API_KEY` under the
Space's **Settings → Variables and secrets**.

## Google Cloud Run

With the [gcloud CLI](https://cloud.google.com/sdk/docs/install) signed in to a
project with billing enabled:

```bash
gcloud run deploy probstrip \
  --source . \
  --region asia-south1 \
  --memory 4Gi --cpu 2 \
  --timeout 300 --concurrency 4 \
  --allow-unauthenticated
```

Cloud Build builds the Dockerfile and prints the service URL. Add
`--min-instances 1` to avoid cold starts; that keeps one instance running and is
billed continuously.

## Run the image yourself

```bash
docker build -t probstrip .
docker run --rm -p 7860:7860 probstrip
```

Open <http://localhost:7860>. `GET /api/health` reports whether each model's
weights are present.

## Moving off Streamlit

The Streamlit deployment keeps running from `main` until you delete it at
<https://share.streamlit.io>. Once the new app is live, update the live-app link
at the top of `README.md`.

## Before a public demo

- The app is a research and education tool. Keep the on-screen disclaimers.
- Don't upload identifiable medical images. Images are processed in memory and
  not stored, but a public Space is open to anyone with the link.
- A Space can be made private under **Settings** if the demo is internal.
