"""Policy-guarded OpenRouter client (System 2 reasoning layer) with local fallback."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel

from prism.decision.governance import (
    DEFAULT_OPENROUTER_MODEL,
    EgressPolicy,
    estimate_cost_usd,
    get_prompt_spec,
    sanitize_for_egress,
)

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


def _load_dotenv_key(key: str, env_path: Optional[Path] = None) -> Optional[str]:
    val = os.environ.get(key)
    if val:
        return val.strip()
    candidate = env_path or (Path(__file__).resolve().parent.parent.parent / ".env")
    if not candidate.exists():
        return None
    for line in candidate.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return None


class OpenRouterResponse(BaseModel):
    """Structured response from OpenRouter or its local fallback."""

    text: str
    model: str
    prompt_id: str = "default"
    prompt_version: str = "1.0.0"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    payload_hash: str = ""


class OpenRouterClient:
    """Policy-enforced OpenRouter chat completions client with graceful local fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        policy: Optional[EgressPolicy] = None,
        timeout_s: float = 15.0,
        audit_callback: Optional[Callable[[OpenRouterResponse, str], None]] = None,
    ):
        self.api_key = api_key if api_key is not None else _load_dotenv_key("OPENROUTER_API_KEY")
        self.policy = policy or EgressPolicy()
        chosen_model = model or _load_dotenv_key("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL
        self.model = chosen_model if chosen_model in self.policy.allowed_models else DEFAULT_OPENROUTER_MODEL
        self.timeout_s = timeout_s
        self.audit_callback = audit_callback

        self._lock = threading.Lock()
        self._recent_timestamps: deque[float] = deque()
        self._daily_tokens: int = 0
        self._daily_usd: float = 0.0
        self._budget_day: str = time.strftime("%Y-%m-%d")

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _reset_day_if_needed(self) -> None:
        today = time.strftime("%Y-%m-%d")
        if today != self._budget_day:
            self._budget_day = today
            self._daily_tokens = 0
            self._daily_usd = 0.0

    def _check_rate_and_budget(self) -> Optional[str]:
        now = time.time()
        with self._lock:
            self._reset_day_if_needed()
            while self._recent_timestamps and (now - self._recent_timestamps[0]) > 60.0:
                self._recent_timestamps.popleft()
            if len(self._recent_timestamps) >= self.policy.max_requests_per_minute:
                return f"Rate limit exceeded ({self.policy.max_requests_per_minute} req/min)"
            if self._daily_tokens >= self.policy.max_daily_tokens:
                return f"Daily token cap reached ({self.policy.max_daily_tokens})"
            if self._daily_usd >= self.policy.max_daily_usd:
                return f"Daily spend cap reached (${self.policy.max_daily_usd:.2f})"
            self._recent_timestamps.append(now)
        return None

    def _record_usage(self, tokens: int, cost: float) -> None:
        with self._lock:
            self._reset_day_if_needed()
            self._daily_tokens += tokens
            self._daily_usd = round(self._daily_usd + cost, 6)

    def budget_status(self) -> dict[str, Any]:
        with self._lock:
            self._reset_day_if_needed()
            return {
                "day": self._budget_day,
                "daily_tokens": self._daily_tokens,
                "max_daily_tokens": self.policy.max_daily_tokens,
                "daily_usd": self._daily_usd,
                "max_daily_usd": self.policy.max_daily_usd,
                "configured": self.configured,
                "default_model": self.model,
            }

    def chat(
        self,
        user_prompt: str,
        *,
        prompt_id: str = "default",
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        has_raw_media: bool = False,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        local_fallback_fn: Optional[Callable[[], str]] = None,
    ) -> OpenRouterResponse:
        t0 = time.perf_counter()
        prompt_spec = get_prompt_spec(prompt_id)
        sys_msg = system_prompt or prompt_spec["system"]
        target_model = model or self.model

        def _fallback(reason: str, payload_hash: str = "") -> OpenRouterResponse:
            fb_text = local_fallback_fn() if local_fallback_fn else ""
            resp = OpenRouterResponse(
                text=fb_text,
                model="local-fallback",
                prompt_id=prompt_id,
                prompt_version=prompt_spec["version"],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                fallback_used=True,
                fallback_reason=reason,
                payload_hash=payload_hash,
            )
            if self.audit_callback:
                self.audit_callback(resp, "fallback")
            return resp

        if target_model not in self.policy.allowed_models:
            return _fallback(f"Model '{target_model}' not in approved allowlist")

        egress = sanitize_for_egress(
            f"{sys_msg}\n{user_prompt}",
            has_raw_media=has_raw_media,
            policy=self.policy,
        )
        if not egress.allowed:
            return _fallback(egress.reason)

        if not self.api_key:
            return _fallback("OPENROUTER_API_KEY not configured (local-first mode)", egress.payload_hash)

        limit_err = self._check_rate_and_budget()
        if limit_err:
            return _fallback(limit_err, egress.payload_hash)

        # Sanitize user prompt specifically for transmission
        user_egress = sanitize_for_egress(user_prompt, has_raw_media=has_raw_media, policy=self.policy)
        req_tokens = min(max_tokens or self.policy.max_tokens_per_call, self.policy.max_tokens_per_call)

        payload = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_egress.sanitized_text},
            ],
            "temperature": temperature,
            "max_tokens": req_tokens,
        }

        req = urllib.request.Request(
            OPENROUTER_CHAT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://prism.local",
                "X-Title": "PRISM Studio",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp_obj:
                raw_bytes = resp_obj.read(256_000)
                data = json.loads(raw_bytes.decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            return _fallback(f"Upstream OpenRouter error: {exc}", egress.payload_hash)

        choices = data.get("choices") or []
        if not choices:
            return _fallback("Empty choices returned by OpenRouter", egress.payload_hash)

        msg = choices[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        if not content:
            return _fallback("Empty message content returned by OpenRouter", egress.payload_hash)

        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        t_tok = int(usage.get("total_tokens", p_tok + c_tok))
        used_model = str(data.get("model") or target_model)
        cost = estimate_cost_usd(used_model, p_tok, c_tok)
        self._record_usage(t_tok, cost)

        out = OpenRouterResponse(
            text=content,
            model=used_model,
            prompt_id=prompt_id,
            prompt_version=prompt_spec["version"],
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            estimated_cost_usd=cost,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            fallback_used=False,
            payload_hash=egress.payload_hash,
        )
        if self.audit_callback:
            self.audit_callback(out, "ok")
        return out

    def expand_brief(self, brief: str) -> tuple[str, OpenRouterResponse]:
        """Optionally expand a terse creative brief into richer visual descriptors."""
        resp = self.chat(
            f"Creative brief: {brief}",
            prompt_id="brief_expand_v1",
            max_tokens=300,
            local_fallback_fn=lambda: brief,
        )
        expanded = resp.text.strip() if (not resp.fallback_used and resp.text.strip()) else brief
        return expanded, resp

    def synthesize_critique(
        self,
        opinions_summary: str,
        metrics_summary: str,
        local_fallback_fn: Callable[[], str],
    ) -> OpenRouterResponse:
        """Synthesize a grounded VisualArtDirector critique from verified metrics & opinions."""
        prompt = f"ObjectiveAnalyzer: {metrics_summary}\nSpecialists: {opinions_summary}"
        return self.chat(
            prompt,
            prompt_id="art_director_v1",
            max_tokens=300,
            local_fallback_fn=local_fallback_fn,
        )

    def escalate_ambiguous(
        self,
        question_id: str,
        candidates: list[str],
        context_summary: str,
        local_fallback_fn: Callable[[], str],
    ) -> OpenRouterResponse:
        """Escalate a low-margin abstained asset to OpenRouter System 2 reasoning."""
        prompt = (
            f"Question: {question_id}\n"
            f"Allowed choices: {', '.join(candidates)}\n"
            f"Evidence: {context_summary}"
        )
        return self.chat(
            prompt,
            prompt_id="abstention_escalate_v1",
            max_tokens=300,
            local_fallback_fn=local_fallback_fn,
        )
