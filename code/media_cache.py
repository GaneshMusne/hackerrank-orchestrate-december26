"""Disk-cached multimodal creative inspector for images and videos in dataset/media/."""

from __future__ import annotations

import json
import mimetypes
import time
from pathlib import Path
from typing import Any


DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "media_cache.json"
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"

MEDIA_PROMPT = (
    "Inspect this ad creative carefully for a marketing budget & creative review. "
    "Return a concise, factual JSON object with keys: "
    '"media_type" ("image" or "video"), '
    '"summary" (1-2 sentences of what is shown), '
    '"opening_scene" (what appears in the first 00:00-00:03 if video, else null), '
    '"key_moments" (list of {"timestamp": "MM:SS-MM:SS", "detail": "..."} for video scenes/demos/text overlays, else []), '
    '"on_screen_text" (exact text/headlines/CTAs visible in the image or video), '
    '"visual_elements" (notable objects, people, settings, product shots, or mismatches).'
)


class MediaCache:
    """Thread-safe disk cache for creative asset inspections."""

    def __init__(self, cache_path: Path = DEFAULT_CACHE_PATH, dataset_dir: Path = DEFAULT_DATASET_DIR) -> None:
        self.cache_path = Path(cache_path)
        self.dataset_dir = Path(dataset_dir)
        self._data: dict[str, dict[str, Any]] = {}
        if self.cache_path.exists():
            try:
                self._data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    def get(self, media_path: str) -> dict[str, Any] | None:
        if not media_path:
            return None
        return self._data.get(media_path)

    def save(self) -> None:
        self.cache_path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def inspect_and_cache(
        self,
        media_path: str,
        genai_client: Any,
        model: str = "gemini-3.5-flash-lite",
    ) -> dict[str, Any] | None:
        """Return cached media analysis, or call Gemini vision/video API and cache it."""
        if not media_path:
            return None
        if media_path in self._data:
            return self._data[media_path]

        full_path = self.dataset_dir / media_path
        if not full_path.exists():
            # Also try relative to media/ if media_path doesn't start with media/
            alt_path = self.dataset_dir / "media" / media_path
            if alt_path.exists():
                full_path = alt_path
            else:
                return {"error": f"Media file not found: {media_path}"}

        mime_type, _ = mimetypes.guess_type(str(full_path))
        mime_type = mime_type or ("video/mp4" if full_path.suffix == ".mp4" else "image/jpeg")

        from google.genai import types

        if mime_type.startswith("image/"):
            content_part = types.Part.from_bytes(
                data=full_path.read_bytes(),
                mime_type=mime_type,
            )
            contents = [content_part, MEDIA_PROMPT]
        else:
            uploaded = genai_client.files.upload(file=str(full_path))
            while getattr(uploaded, "state", None) and str(uploaded.state).endswith("PROCESSING"):
                time.sleep(2)
                uploaded = genai_client.files.get(name=uploaded.name)
            contents = [uploaded, MEDIA_PROMPT]

        resp = None
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                time.sleep(4.5)  # stay comfortably under 15 RPM free-tier limit
                resp = genai_client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                msg = str(exc).lower()
                if "429" in msg or "resource_exhausted" in msg or "quota" in msg:
                    if ("daily" in msg or "per day" in msg) and model == "gemini-3.5-flash-lite":
                        model = "gemini-3.1-flash-lite"
                    time.sleep(15 * (attempt + 1))
                else:
                    time.sleep(3)
        if resp is None:
            raise RuntimeError(f"Media inspection failed for {media_path}: {last_err}")
        raw_text = (resp.text or "").strip()
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = {"summary": raw_text}

        if isinstance(parsed, list):
            if parsed and isinstance(parsed[0], dict):
                parsed = parsed[0]
            else:
                parsed = {"items": parsed}
        elif not isinstance(parsed, dict):
            parsed = {"summary": str(parsed)}

        usage = getattr(resp, "usage_metadata", None)
        parsed["_meta"] = {
            "model": model,
            "input_tokens": getattr(usage, "prompt_token_count", 0) or 0,
            "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
        }
        self._data[media_path] = parsed
        self.save()
        return parsed
