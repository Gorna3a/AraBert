"""Vercel serverless entrypoint for the AraBERT Arabic sentiment demo.

Vercel detects this project as a Python (FastAPI) app because:
  - `fastapi` is listed in requirements.txt, and
  - this file defines a top-level ASGI application named `app`.

The Gradio interface is mounted at `/`, so the deployed function serves the
interactive UI at the root path.

Deploy with the Vercel CLI:

    npm i -g vercel
    vercel        # preview
    vercel --prod

or via the Vercel GitHub integration (import the repo `Gorna3a/AraBert`).

Note: the first cold start downloads the AraBERT checkpoint (~550 MB); consider
Vercel's Fluid compute for larger Python bundles if the default limit is hit.
"""

from fastapi import FastAPI

import gradio as gr

from app_arabert import demo

app = FastAPI(title="AraBERT Arabic Sentiment")

app = gr.mount_gradio_app(app, demo, path="/")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}
