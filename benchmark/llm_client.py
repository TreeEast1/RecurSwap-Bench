"""
Unified OpenAI-compatible + Ollama LLM client for RecurSwap-Bench.

Enforces:
  1. Hard provider blocklist for mataai/*, auto/*, and szu/*.
  2. Exact cumulative token accounting including hidden reasoning_tokens.
  3. Thread-safe hard inner-loop token budget tracking (BudgetLedger).
  4. Zero secret printing or serialization.
"""

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

FORBIDDEN_PREFIXES = ("mataai/", "auto/", "szu/")

ALLOWED_PREFIXES = (
    "tencent-bst/",
    "tencent-hy/",
    "deepseek/",
    "tencent-my/",
    "ollama/",
)


def validate_model_id(model: str, allow_custom: bool = False) -> None:
    low = model.lower().strip()
    if not low:
        raise ValueError("Model identifier must be non-empty.")
    for bad in FORBIDDEN_PREFIXES:
        if low.startswith(bad):
            raise ValueError(f"Blocked forbidden model provider route: {model}")
    if allow_custom:
        return
    if not any(low.startswith(ok) for ok in ALLOWED_PREFIXES):
        raise ValueError(
            f"Model '{model}' is not on the explicit allowlist {ALLOWED_PREFIXES}. "
            "Pin an explicit allowed provider prefix or enable allow_custom_models."
        )


def load_magpie_token() -> str:
    env_tok = os.environ.get("MAGPIE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if env_tok:
        return env_tok.strip()
    cfg_path = os.path.expanduser("~/.codex/config.toml")
    with open(cfg_path, "r", encoding="utf-8") as handle:
        cfg = handle.read()
    match = re.search(
        r"\[model_providers\.magpie\][\s\S]*?(?:experimental_bearer_token|bearer_token)\s*=\s*\"([^\"]+)\"",
        cfg,
    )
    if not match:
        raise RuntimeError("Could not locate Magpie bearer token in ~/.codex/config.toml")
    return match.group(1)


class BudgetLedger:
    """Thread-safe cumulative token & call tracker with optional hard token cap."""

    def __init__(self, max_total_tokens=None):
        self.max_total_tokens = max_total_tokens
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0
        self.calls = 0
        self.errors = 0
        self.latency_s = 0.0

    def remaining(self):
        if self.max_total_tokens is None:
            return None
        with self._lock:
            return max(0, self.max_total_tokens - self.total_tokens)

    def exhausted(self) -> bool:
        if self.max_total_tokens is None:
            return False
        with self._lock:
            return self.total_tokens >= self.max_total_tokens

    def record(self, usage: dict) -> None:
        with self._lock:
            self.prompt_tokens += int(usage.get("prompt_tokens", 0))
            self.completion_tokens += int(usage.get("completion_tokens", 0))
            self.reasoning_tokens += int(usage.get("reasoning_tokens", 0))
            self.total_tokens += int(usage.get("total_tokens", 0))
            self.calls += 1
            if usage.get("error"):
                self.errors += 1
            self.latency_s = round(self.latency_s + float(usage.get("latency_s", 0.0)), 3)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.total_tokens,
                "calls": self.calls,
                "errors": self.errors,
                "latency_s": self.latency_s,
                "max_total_tokens": self.max_total_tokens,
            }


class LLMClient:
    """Thread-safe client supporting local Magpie OpenAI gateway and Ollama HTTP API."""

    def __init__(
        self,
        base_url=None,
        ollama_url=None,
        allow_custom_models=None,
    ):
        resolved_base = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("MAGPIE_BASE_URL")
            or "http://127.0.0.1:3425/v1"
        )
        self.base_url = resolved_base.rstrip("/")
        self.ollama_url = (ollama_url or os.environ.get("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
        if allow_custom_models is None:
            env_flag = os.environ.get("RECURSWAP_ALLOW_CUSTOM_MODELS", "").strip().lower()
            self.allow_custom_models = env_flag in ("1", "true", "yes")
        else:
            self.allow_custom_models = bool(allow_custom_models)
        self._token = None

    def _headers(self) -> dict:
        if self._token is None:
            self._token = load_magpie_token()
        return {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def default_reasoning_param(model: str):
        """Return model-safe reasoning_effort setting verified during resource profiling."""
        low = model.lower()
        if low.startswith("tencent-hy/"):
            return "none"
        if low.startswith("tencent-bst/deepseek") or low.startswith("deepseek/"):
            return "none"
        if low.startswith("tencent-my/deepseek"):
            return "none"
        if low.startswith("tencent-bst/glm"):
            return "low"
        # tencent-bst/hy4 times out if reasoning_effort="none" is sent; omit it.
        return None

    def _chat_ollama(self, model_name, messages, temperature, max_tokens, timeout_s):
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        t0 = time.time()
        req = urllib.request.Request(
            f"{self.ollama_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt = round(time.time() - t0, 3)
        content = ((body.get("message") or {}).get("content") or "").strip()
        p_tok = int(body.get("prompt_eval_count", 0))
        c_tok = int(body.get("eval_count", 0))
        return content, {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": 0,
            "total_tokens": p_tok + c_tok,
            "latency_s": dt,
            "model": f"ollama/{model_name}",
        }

    def chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        reasoning_effort="auto",
        retries: int = 4,
        timeout_s: int = 90,
        ledger: BudgetLedger = None,
    ):
        validate_model_id(model, allow_custom=self.allow_custom_models)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if model.startswith("ollama/"):
            mname = model.split("/", 1)[1]
            last_err = None
            for attempt in range(retries):
                try:
                    content, toks = self._chat_ollama(
                        mname, messages, temperature, max_tokens, timeout_s
                    )
                    if content:
                        if ledger is not None:
                            ledger.record(toks)
                        return content, toks
                    last_err = "empty_content"
                except Exception as exc:
                    last_err = str(exc)
                time.sleep(1.0 * (attempt + 1))
            err_toks = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "latency_s": 0.0,
                "model": model,
                "error": last_err,
            }
            if ledger is not None:
                ledger.record(err_toks)
            return "", err_toks

        eff = self.default_reasoning_param(model) if reasoning_effort == "auto" else reasoning_effort
        # Thinking models without reasoning_effort='none' need higher max_tokens floor so reasoning doesn't starve content
        low_m = model.lower()
        if eff != "none" and any(k in low_m for k in ("kimi", "glm", "tencent-bst/hy4")):
            max_tokens = max(max_tokens, 1536)
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if eff is not None:
            payload["reasoning_effort"] = eff
        data = json.dumps(payload).encode("utf-8")
        headers = self._headers()
        last_err = None
        for attempt in range(retries):
            t0 = time.time()
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=data,
                headers=headers,
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                dt = round(time.time() - t0, 3)
                choices = body.get("choices") or []
                if not choices:
                    last_err = f"no_choices:{str(body)[:160]}"
                    time.sleep(min(6.0, 0.8 * (attempt + 1)))
                    continue
                choice = choices[0]
                msg = choice.get("message") or {}
                content = (msg.get("content") or "").strip()
                usage = body.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                r_tok = int(details.get("reasoning_tokens", 0) or usage.get("reasoning_tokens", 0))
                tot = int(usage.get("total_tokens", p_tok + c_tok))
                if tot < p_tok + c_tok:
                    tot = p_tok + c_tok
                toks = {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "reasoning_tokens": r_tok,
                    "total_tokens": tot,
                    "latency_s": dt,
                    "model": model,
                }
                if content:
                    if ledger is not None:
                        ledger.record(toks)
                    return content, toks
                last_err = "empty_content"
                # If reasoning tokens exhausted max_tokens, bump max_tokens on retry
                if r_tok >= max_tokens - 16 and max_tokens < 4096:
                    max_tokens = min(4096, max_tokens * 2)
                    payload["max_tokens"] = max_tokens
                    data = json.dumps(payload).encode("utf-8")
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                last_err = f"HTTP {exc.code}: {err_body or exc.reason}"
                if exc.code == 400 and "temperature" in err_body.lower() and "temperature" in payload:
                    payload.pop("temperature", None)
                    data = json.dumps(payload).encode("utf-8")
                    continue
            except Exception as exc:
                last_err = str(exc)
            time.sleep(min(6.0, 0.8 * (attempt + 1)))
        err_toks = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "latency_s": 0.0,
            "model": model,
            "error": last_err,
        }
        if ledger is not None:
            ledger.record(err_toks)
        return "", err_toks
