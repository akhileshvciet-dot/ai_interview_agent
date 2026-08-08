"""Netlify Function entrypoint — FastAPI via Mangum.

Redirect rules in netlify.toml:
  /api/candidates  ->  /.netlify/functions/api/candidates  (splat = candidates)
  /api/interview   ->  /.netlify/functions/api/interview   (splat = interview)
  /health          ->  /.netlify/functions/api/health

Netlify sets event["path"] to the matched :splat portion only, so the function
receives /candidates, /interview, /health. We restore the /api prefix so
FastAPI routes (/api/candidates etc.) match correctly.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LLM_PROVIDER", "off")

from mangum import Mangum  # noqa: E402
from app.main import app   # noqa: E402

_mangum = Mangum(app, lifespan="off")


def handler(event, context):
    path = event.get("path", "/")

    # Netlify strips the function prefix, leaving just the splat.
    # /candidates -> /api/candidates
    # /health stays as /health (registered directly on FastAPI)
    if not path.startswith("/api") and path != "/health":
        event = dict(event)
        event["path"] = "/api" + path
        if "rawPath" in event:
            event["rawPath"] = "/api" + path

    return _mangum(event, context)
