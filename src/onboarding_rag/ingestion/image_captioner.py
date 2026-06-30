"""Haiku 4.5 vision captions for Confluence images with SHA-256 on-disk cache.

Current state (P2/P3)
---------------------
The parser calls :meth:`ImageCaptioner.caption` without ``image_bytes``, so the
Haiku vision path (``_call_vision``) is intentionally **not exercised** by the
ingestion pipeline.  Every image is captioned using alt text or filename only.

To enable real vision captioning (deferred post-MVP):
1. In ``ConfluenceParser._preprocess_images``, fetch attachment bytes via the
   Confluence client and pass them as ``image_bytes=`` to ``caption()``.
2. Set ``ANTHROPIC_API_KEY`` in ``.env``.
3. Re-run the ingest — the SHA-256 cache means each image is only paid for once.

The ``caption()`` signature, cache, and ``_call_vision`` implementation are
already complete and tested; only the byte-fetching hookup is missing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

import anthropic as anthropic_sdk

from onboarding_rag.config import Settings

logger = logging.getLogger(__name__)


class ImageCaptioner:
    """Cache-backed image captioner backed by Haiku 4.5 vision.

    Construct from a :class:`~onboarding_rag.config.Settings` instance.  The
    Anthropic client is created lazily — missing ``ANTHROPIC_API_KEY`` simply
    causes every caption request to fall back to alt text or filename.
    """

    def __init__(self, settings: Settings) -> None:
        self._min_dim = settings.image_caption_min_dimension
        self._api_key = (
            settings.anthropic_api_key.get_secret_value()
            if settings.anthropic_api_key is not None
            else None
        )
        self._model = settings.anthropic_model
        self._cache_path = settings.image_caption_cache
        self._cache: dict[str, str] | None = None  # loaded lazily
        # Instantiate once per captioner rather than per image call.
        self._client: anthropic_sdk.Anthropic | None = (
            anthropic_sdk.Anthropic(api_key=self._api_key) if self._api_key else None
        )

    # ------------------------------------------------------------------ public

    def caption(
        self,
        *,
        filename: str,
        width: int = 0,
        height: int = 0,
        alt: str = "",
        image_bytes: bytes | None = None,
    ) -> str:
        """Return a text caption suitable for embedding.

        Falls back to ``alt`` then ``filename`` when:
        - The image is below the minimum dimension threshold (icon heuristic).
        - No Anthropic API key is available.
        - ``image_bytes`` are not provided (live fetching deferred to P3).
        """
        fallback = alt or filename or "image"

        if self._is_icon(width, height):
            return fallback

        if image_bytes is None or not self._api_key:
            return fallback

        cache_key = _sha256_hex(image_bytes)
        cached = self._load_cache().get(cache_key)
        if cached:
            return cached

        result = self._call_vision(image_bytes, filename)
        self._load_cache()[cache_key] = result
        self._persist_cache()
        return result

    # ------------------------------------------------------------------ private

    def _is_icon(self, width: int, height: int) -> bool:
        if width == 0 and height == 0:
            return False  # unknown size → treat as real image
        return min(w for w in (width, height) if w > 0) < self._min_dim

    def _load_cache(self) -> dict[str, str]:
        if self._cache is None:
            if self._cache_path.exists():
                try:
                    self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    logger.warning("Image caption cache unreadable; starting fresh.")
                    self._cache = {}
            else:
                self._cache = {}
        return self._cache

    def _persist_cache(self) -> None:
        assert self._cache is not None
        cache_path = self._cache_path  # already a Path from settings
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(self._cache, indent=2, ensure_ascii=False)
        fd, tmp = tempfile.mkstemp(dir=cache_path.parent, prefix=".caption_cache_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
            Path(tmp).replace(cache_path)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _call_vision(self, image_bytes: bytes, filename: str) -> str:
        assert self._client is not None  # guarded: only called when _api_key is set
        client = self._client
        ext = Path(filename).suffix.lstrip(".").lower() or "png"
        media_type = _ext_to_media_type(ext)
        b64 = base64.standard_b64encode(image_bytes).decode()
        prompt = (
            "Describe this image in 1-2 sentences for document retrieval. "
            "Be concrete; mention any visible text, UI elements, names, or diagram structure."
        )
        message = client.messages.create(
            model=self._model,
            max_tokens=256,
            messages=[
                {
                    "role": "user",
                    "content": [
                        anthropic_sdk.types.ImageBlockParam(
                            type="image",
                            source=anthropic_sdk.types.Base64ImageSourceParam(
                                type="base64",
                                media_type=media_type,  # type: ignore[typeddict-item]
                                data=b64,
                            ),
                        ),
                        anthropic_sdk.types.TextBlockParam(type="text", text=prompt),
                    ],
                }
            ],
        )
        content = message.content[0]
        if content.type == "text":
            return content.text.strip()
        return filename


# ------------------------------------------------------------------ helpers


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ext_to_media_type(ext: str) -> str:
    return {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "webp": "image/webp",
    }.get(ext, "image/png")
