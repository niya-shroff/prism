"""AI Governance, Privacy Egress Filtering, and Model/Prompt/Budget Registry for PRISM."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

DEFAULT_OPENROUTER_MODEL = "openrouter/free"

APPROVED_MODELS: dict[str, dict[str, Any]] = {
    "openrouter/free": {
        "tier": "free",
        "cost_per_1k_input_usd": 0.0,
        "cost_per_1k_output_usd": 0.0,
        "max_context": 32768,
    },
    "meta-llama/llama-3.3-70b-instruct:free": {
        "tier": "free",
        "cost_per_1k_input_usd": 0.0,
        "cost_per_1k_output_usd": 0.0,
        "max_context": 32768,
    },
    "google/gemma-3-27b-it:free": {
        "tier": "free",
        "cost_per_1k_input_usd": 0.0,
        "cost_per_1k_output_usd": 0.0,
        "max_context": 32768,
    },
    "qwen/qwen-2.5-72b-instruct:free": {
        "tier": "free",
        "cost_per_1k_input_usd": 0.0,
        "cost_per_1k_output_usd": 0.0,
        "max_context": 32768,
    },
    "openai/gpt-4o-mini": {
        "tier": "paid",
        "cost_per_1k_input_usd": 0.00015,
        "cost_per_1k_output_usd": 0.0006,
        "max_context": 128000,
    },
    "anthropic/claude-3.5-sonnet": {
        "tier": "paid",
        "cost_per_1k_input_usd": 0.003,
        "cost_per_1k_output_usd": 0.015,
        "max_context": 200000,
    },
}

PROMPT_REGISTRY: dict[str, dict[str, str]] = {
    "brief_expand_v1": {
        "version": "1.0.0",
        "purpose": "Expand a short creative brief into visual and acoustic descriptors for CLIP/CLAP retrieval.",
        "system": (
            "You are a concise creative director assistant. Expand the user's brief into 1-2 sentences of "
            "concrete visual lighting, subject, composition, and mood descriptors suitable for image search. "
            "Do not invent facts about specific files."
        ),
    },
    "art_director_v1": {
        "version": "1.0.0",
        "purpose": "Synthesize grounded artistic critique strictly from verified specialist and pixel metrics.",
        "system": (
            "You are PRISM VisualArtDirector. Write a concise 1-2 sentence artistic critique grounded ONLY "
            "in the provided ObjectiveAnalyzer metrics and SpecialistOpinion summaries. Never contradict "
            "the lighting, orientation, or subject values provided, and never invent unverified details."
        ),
    },
    "abstention_escalate_v1": {
        "version": "1.0.0",
        "purpose": "Resolve ambiguous low-margin specialist classifications using structured summaries.",
        "system": (
            "You are a careful photography classifier. Given objective pixel metrics and specialist "
            "probabilities for an ambiguous image, return JSON with keys 'choice', 'confidence' (0-1), "
            "and 'rationale' grounded strictly in the provided data."
        ),
    },
    "groundedness_judge_v1": {
        "version": "1.0.0",
        "purpose": "Evaluate whether a critique contradicts objective metrics or specialist opinions.",
        "system": (
            "You are a strict factuality auditor. Given objective metrics, specialist opinions, and a "
            "generated critique, return JSON with keys 'grounded' (bool), 'score' (0-1), and 'violations' (list of strings)."
        ),
    },
}

SENSITIVE_EXIF_KEYS = {
    "GPSInfo",
    "GPSLatitude",
    "GPSLongitude",
    "GPSAltitude",
    "Make",
    "Model",
    "LensModel",
    "SerialNumber",
    "BodySerialNumber",
    "LensSerialNumber",
    "DateTimeOriginal",
    "CreateDate",
    "HostComputer",
    "Artist",
    "Copyright",
    "OwnerName",
    "CameraOwnerName",
}

_PATH_RE = re.compile(r"/(?:Users|home|var|tmp|private)/[^\s,;\"']+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_KEY_RE = re.compile(r"(?:sk-or-v1-|sk-|hf_)[A-Za-z0-9_-]{8,}")


class EgressPolicy(BaseModel):
    """Pre-egress privacy and budget policy configuration."""

    allow_raw_media: bool = False
    strip_exif_pii: bool = True
    redact_local_paths: bool = True
    max_body_bytes: int = 32_768
    max_tokens_per_call: int = 512
    max_daily_tokens: int = 200_000
    max_daily_usd: float = 1.00
    max_requests_per_minute: int = 20
    allowed_models: list[str] = Field(default_factory=lambda: list(APPROVED_MODELS.keys()))


class EgressCheckResult(BaseModel):
    allowed: bool
    reason: str = "ok"
    sanitized_text: str = ""
    payload_hash: str = ""
    stripped_fields: list[str] = Field(default_factory=list)


def strip_sensitive_exif(exif: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Remove GPS, device, serial, and timestamp EXIF fields before external egress."""
    clean: dict[str, Any] = {}
    stripped: list[str] = []
    for k, v in (exif or {}).items():
        if k in SENSITIVE_EXIF_KEYS or "gps" in k.lower() or "serial" in k.lower():
            stripped.append(k)
        else:
            clean[k] = v
    return clean, stripped


def redact_text_pii(text: str) -> str:
    """Redact local filesystem paths, emails, and API key prefixes from text."""
    out = _KEY_RE.sub("[REDACTED_KEY]", text)
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = _PATH_RE.sub("[REDACTED_PATH]", out)
    return out


def sanitize_for_egress(
    text: str,
    *,
    has_raw_media: bool = False,
    policy: Optional[EgressPolicy] = None,
) -> EgressCheckResult:
    """Validate and sanitize a payload before any external OpenRouter API call."""
    pol = policy or EgressPolicy()
    if has_raw_media and not pol.allow_raw_media:
        return EgressCheckResult(
            allowed=False,
            reason="Blocked by local-first privacy policy: raw media egress is disabled",
        )

    sanitized = redact_text_pii(text) if pol.redact_local_paths else text
    encoded = sanitized.encode("utf-8")
    if len(encoded) > pol.max_body_bytes:
        return EgressCheckResult(
            allowed=False,
            reason=f"Payload size {len(encoded)} bytes exceeds max_body_bytes={pol.max_body_bytes}",
        )

    payload_hash = hashlib.sha256(encoded).hexdigest()[:16]
    return EgressCheckResult(
        allowed=True,
        reason="ok",
        sanitized_text=sanitized,
        payload_hash=payload_hash,
    )


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    info = APPROVED_MODELS.get(model)
    if not info:
        return 0.0
    cost = (prompt_tokens / 1000.0) * info["cost_per_1k_input_usd"] + (
        completion_tokens / 1000.0
    ) * info["cost_per_1k_output_usd"]
    return round(cost, 6)


def get_prompt_spec(prompt_id: str) -> dict[str, str]:
    return PROMPT_REGISTRY.get(
        prompt_id,
        {
            "version": "1.0.0",
            "purpose": "General PRISM reasoning",
            "system": "You are a helpful, grounded assistant.",
        },
    )
