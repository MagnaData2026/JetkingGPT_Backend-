import boto3
import json
import os
import threading
from urllib import error, request
from pathlib import Path

import shared.config  # noqa: F401 — load backend/.env

_bedrock_lock = threading.Lock()


def verify_chat_model(region: str | None = None) -> dict:
    """Quick health check — returns {ok, model_id, error}."""
    region = region or os.getenv("BEDROCK_REGION", "ap-south-1")
    client = BedrockClient()
    try:
        boto3.client(
            "bedrock-runtime",
            region_name=region,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        ).converse(
            modelId=client.chat_model_id,
            messages=[{"role": "user", "content": [{"text": "Reply with exactly: OK"}]}],
            inferenceConfig={"maxTokens": 8, "temperature": 0},
        )
        return {"ok": True, "model_id": client.chat_model_id, "error": None}
    except Exception as exc:
        return {"ok": False, "model_id": client.chat_model_id, "error": str(exc)}


def _make_bedrock_client():
    return boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("BEDROCK_REGION", "us-east-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )


class BedrockClient:
    """
    Unified runtime client.
    - provider=nvidia : NVIDIA NIM/OpenAI-compatible API
    - provider=bedrock: AWS Bedrock Converse + Titan embeddings
    """

    def __init__(self):
        self._local = threading.local()
        self.provider = (os.getenv("LLM_PROVIDER") or "nvidia").strip().lower()
        self.nvidia_max_context_tokens = int(
            os.getenv("NVIDIA_MAX_CONTEXT_TOKENS", "16384")
        )
        self.nvidia_max_output_tokens = int(
            os.getenv("NVIDIA_MAX_OUTPUT_TOKENS", "2048")
        )
        self.nvidia_min_output_tokens = int(
            os.getenv("NVIDIA_MIN_OUTPUT_TOKENS", "256")
        )

        if self.provider == "bedrock":
            self.chat_model_id = self._resolve_bedrock_model_id(
                os.getenv(
                    "BEDROCK_CHAT_MODEL_ID",
                    os.getenv("BEDROCK_MODEL_ID", "apac.amazon.nova-pro-v1:0"),
                )
            )
            self.embed_model_id = os.getenv(
                "BEDROCK_EMBED_MODEL_ID",
                os.getenv("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"),
            )
        else:
            self.chat_model_id = os.getenv(
                "NVIDIA_CHAT_MODEL_ID",
                os.getenv(
                    "BEDROCK_CHAT_MODEL_ID",
                    os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-sonnet-4-6"),
                ),
            )
            self.embed_model_id = os.getenv(
                "NVIDIA_EMBED_MODEL_ID",
                os.getenv(
                    "BEDROCK_EMBED_MODEL_ID",
                    os.getenv("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"),
                ),
            )
        self.nvidia_base_url = (
            os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
            .rstrip("/")
        )
        self.nvidia_chat_api_key = os.getenv("NVIDIA_CHAT_API_KEY", "")
        self.nvidia_embed_api_key = os.getenv(
            "NVIDIA_EMBED_API_KEY",
            self.nvidia_chat_api_key,
        )

    @staticmethod
    def _resolve_bedrock_model_id(model_id: str) -> str:
        """Map bare model names to regional inference profiles when needed."""
        mid = (model_id or "").strip()
        if not mid:
            return "apac.amazon.nova-pro-v1:0"
        if mid.startswith(("apac.", "global.", "us.", "eu.")):
            return mid
        region = (os.getenv("BEDROCK_REGION") or "us-east-1").lower()
        apac_default = "apac.amazon.nova-pro-v1:0"
        if region.startswith("ap-"):
            apac_map = {
                "anthropic.claude-sonnet-4-6": "global.anthropic.claude-sonnet-4-6",
                "anthropic.claude-sonnet-4-20250514-v1:0": "apac.anthropic.claude-sonnet-4-20250514-v1:0",
                "anthropic.claude-3-5-sonnet-20240620-v1:0": "apac.anthropic.claude-3-5-sonnet-20240620-v1:0",
                "anthropic.claude-3-5-sonnet-20241022-v2:0": "apac.anthropic.claude-3-5-sonnet-20241022-v2:0",
                "anthropic.claude-3-7-sonnet-20250219-v1:0": "apac.anthropic.claude-3-7-sonnet-20250219-v1:0",
            }
            return apac_map.get(mid, apac_default)
        return mid

    @property
    def _bedrock(self):
        if not hasattr(self._local, "bedrock"):
            self._local.bedrock = _make_bedrock_client()
        return self._local.bedrock

    @staticmethod
    def _to_openai_messages(messages: list, system: str = None) -> list:
        openai_messages = []
        if system:
            openai_messages.append({"role": "system", "content": system})

        for msg in messages:
            role = msg.get("role", "user")
            content_blocks = msg.get("content", [])

            if isinstance(content_blocks, str):
                openai_messages.append({"role": role, "content": content_blocks})
                continue

            text_parts = []
            for block in content_blocks:
                if isinstance(block, dict) and "text" in block:
                    text_parts.append(block["text"])
                elif isinstance(block, str):
                    text_parts.append(block)

            openai_messages.append(
                {"role": role, "content": "\n".join(text_parts) or ""}
            )
        return openai_messages

    @staticmethod
    def _estimate_token_count(text: str) -> int:
        # Fast conservative approximation for safety checks.
        if not text:
            return 0
        return max(1, len(text) // 4)

    def _dynamic_nvidia_max_tokens(self, openai_messages: list) -> int:
        msg_chars = 0
        for msg in openai_messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                msg_chars += len(content)
            else:
                msg_chars += len(str(content))

        input_tokens = self._estimate_token_count(str(openai_messages)) + (
            msg_chars // 4
        )
        remaining = self.nvidia_max_context_tokens - input_tokens
        if remaining <= 64:
            return 0
        dynamic_max = min(self.nvidia_max_output_tokens, remaining - 64)
        return max(self.nvidia_min_output_tokens, dynamic_max)

    def _nvidia_post(self, path: str, payload: dict, api_key: str) -> dict:
        if not api_key:
            raise RuntimeError(
                "NVIDIA API key is missing. Set NVIDIA_CHAT_API_KEY and NVIDIA_EMBED_API_KEY."
            )

        url = f"{self.nvidia_base_url}{path}"
        req = request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"NVIDIA API error {e.code}: {detail}") from e

    def converse(
        self, messages: list, system: str = None, tools: list = None
    ) -> dict:
        if self.provider == "nvidia":
            openai_messages = self._to_openai_messages(messages, system)
            dynamic_max_tokens = self._dynamic_nvidia_max_tokens(openai_messages)
            if dynamic_max_tokens <= 0:
                raise RuntimeError(
                    "NVIDIA request is too large for model context. Please shorten conversation history."
                )
            payload = {
                "model": self.chat_model_id,
                "messages": openai_messages,
                "temperature": 0.0,
                "max_tokens": dynamic_max_tokens,
            }
            # NVIDIA endpoints may ignore tools for some models; the agent handles end_turn.
            _ = tools
            result = self._nvidia_post(
                path="/chat/completions",
                payload=payload,
                api_key=self.nvidia_chat_api_key,
            )
            text = (
                ((result.get("choices") or [{}])[0].get("message") or {}).get("content")
                or ""
            )
            return {
                "stopReason": "end_turn",
                "output": {"message": {"content": [{"text": text}]}},
            }

        kwargs = {
            "modelId": self.chat_model_id,
            "messages": messages,
            "inferenceConfig": {
                "maxTokens": 8192,
                "temperature": 0.0,
            },
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if tools:
            kwargs["toolConfig"] = {"tools": tools}

        # Reload .env so model changes apply without guessing stale process state.
        from dotenv import load_dotenv
        from shared.config import ENV_PATH

        load_dotenv(ENV_PATH, override=True)
        configured = self._resolve_bedrock_model_id(
            os.getenv("BEDROCK_CHAT_MODEL_ID")
            or os.getenv("BEDROCK_MODEL_ID")
            or self.chat_model_id
        )
        # Prefer models that do not require Anthropic Marketplace billing in ap-south-1.
        fallbacks = [
            configured,
            "apac.amazon.nova-pro-v1:0",
            "apac.anthropic.claude-3-haiku-20240307-v1:0",
            "apac.amazon.nova-lite-v1:0",
        ]
        seen_models: set[str] = set()
        last_err = None
        import logging

        log = logging.getLogger(__name__)
        with _bedrock_lock:
            for model_id in fallbacks:
                if not model_id or model_id in seen_models:
                    continue
                seen_models.add(model_id)
                try:
                    out = self._bedrock.converse(**{**kwargs, "modelId": model_id})
                    self.chat_model_id = model_id
                    log.info("[Bedrock] Using model %s", model_id)
                    return out
                except Exception as exc:
                    last_err = exc
                    err_msg = str(exc).lower()
                    log.warning("[Bedrock] Model %s failed: %s", model_id, exc)
                    err_name = exc.__class__.__name__
                    if err_name not in (
                        "AccessDeniedException",
                        "ValidationException",
                        "ResourceNotFoundException",
                    ):
                        raise
                    # Skip remaining Anthropic Sonnet/Opus if billing blocks Marketplace.
                    if "payment" in err_msg or "marketplace" in err_msg:
                        continue
        if last_err:
            raise last_err
        raise RuntimeError("No Bedrock chat model configured")

    def get_embedding(self, text: str, input_type: str = "passage") -> list:
        if self.provider == "nvidia":
            payload = {
                "model": self.embed_model_id,
                "input": text[:8000],
                "input_type": input_type,
            }
            result = self._nvidia_post(
                path="/embeddings",
                payload=payload,
                api_key=self.nvidia_embed_api_key,
            )
            data = result.get("data") or []
            if not data:
                raise RuntimeError("NVIDIA embeddings API returned empty data.")
            return data[0]["embedding"]

        body = json.dumps({
            "inputText": text[:8000],
            "dimensions": 1024,
            "normalize": True,
        })
        with _bedrock_lock:
            response = self._bedrock.invoke_model(
                modelId=self.embed_model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
        return json.loads(response["body"].read())["embedding"]
