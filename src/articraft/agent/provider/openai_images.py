"""One OpenAI Image API request per tool call. No automatic retries of paid jobs."""

from __future__ import annotations

import base64

import httpx

from articraft.agent.images import PreparedImage
from articraft.errors import ModelError
from articraft.settings import Settings


class OpenAIImages:
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise ValueError("--image-gen requires OPENAI_API_KEY")
        self.key = settings.openai_api_key
        self.model = settings.image_model
        self.timeout = settings.openai_request_timeout_seconds

    async def generate(
        self,
        *,
        prompt: str,
        size: str,
        quality: str,
        background: str,
        references: list[PreparedImage],
    ) -> tuple[bytes, float]:
        fields = {
            "model": self.model,
            "prompt": prompt,
            "size": size,
            "quality": quality,
            "background": background,
            "output_format": "png",
        }
        async with httpx.AsyncClient(
            base_url="https://api.openai.com/v1/images/",
            headers={"Authorization": f"Bearer {self.key}"},
            timeout=self.timeout,
        ) as client:
            if references:
                files = [
                    ("image[]", (f"ref{i}{image.suffix}", image.data, image.mime_type))
                    for i, image in enumerate(references)
                ]
                response = await client.post("edits", data=fields, files=files)
            else:
                response = await client.post("generations", json=fields)
        if response.is_error:
            try:
                message = str(response.json()["error"]["message"])
            except (ValueError, KeyError, TypeError):
                message = response.reason_phrase
            if response.status_code == 401:
                message = "Check OPENAI_API_KEY."
            raise ModelError(
                f"Image API ({response.status_code}): {message}".replace(self.key, "[redacted]")
            )
        result = response.json()
        details = result["usage"]["input_tokens_details"]
        # Standard text input, image input, image output per million tokens.
        # https://developers.openai.com/api/docs/pricing
        cost = (
            5 * details["text_tokens"]
            + 8 * details["image_tokens"]
            + 30 * result["usage"]["output_tokens"]
        ) / 1_000_000
        return base64.b64decode(result["data"][0]["b64_json"], validate=True), cost
