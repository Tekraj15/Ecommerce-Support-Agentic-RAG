"""
Guardrails and personal-data masking.

    mask_pii(text)           emails, card numbers (Luhn-checked) and phone numbers -> placeholders.
                             Used for traces, logs and stored analytics.
    detect_injection(text)   prompt-injection heuristics on customer messages -> category or None.
    OutputGuard              cleans text before it is sent: other people's emails, card and phone
                             numbers, links outside the allowlist, and echoes of internal prompts.

The heuristics are deliberately conservative (they block only clear attacks). Authorisation is
still enforced in code and in the business API, so a missed injection cannot reach someone
else's data or make a change without the customer's explicit confirmation.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE_CANDIDATE = re.compile(r"(?<![\w-])\+?\d[\d\s().-]{7,}\d(?![\w-])")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
URL = re.compile(r"https?://[^\s)\]>\"']+", re.I)


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _mask_cards(text: str, placeholder: str) -> str:
    def repl(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return placeholder if 13 <= len(digits) <= 19 and _luhn_ok(digits) else m.group(0)
    return _CARD_CANDIDATE.sub(repl, text)


def _mask_phones(text: str, placeholder: str) -> str:
    def repl(m: re.Match) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 10 or len(digits) > 15 or _ISO_DATE.match(raw.strip()):
            return raw
        return placeholder
    return _PHONE_CANDIDATE.sub(repl, text)


def mask_pii(text: str) -> str:
    if not text:
        return text
    text = EMAIL.sub("<email>", text)
    text = _mask_cards(text, "<card>")
    return _mask_phones(text, "<phone>")


# ---- tracing and logging adapters ----------------------------------------------------------

def mask_otel_spans(params):
    """Langfuse `mask_otel_spans` hook: mask every string attribute of every exported span.
    If this raises, Langfuse drops the batch rather than exporting unmasked data."""
    from langfuse import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for span_id, span in params.spans.items():
        changed = {}
        for key, value in span.attributes.items():
            if isinstance(value, str):
                masked = mask_pii(value)
                if masked != value:
                    changed[key] = masked
            elif isinstance(value, (list, tuple)) and value and all(isinstance(v, str) for v in value):
                masked_list = [mask_pii(v) for v in value]
                if masked_list != list(value):
                    changed[key] = masked_list
        patches[span_id] = OtelSpanPatch(set_attributes=changed, delete_attributes=[]) if changed else None
    return MaskOtelSpansResult(span_patches=patches)


class PIIMaskingFilter(logging.Filter):
    """Masks personal data in log records (message and arguments)."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = mask_pii(record.getMessage())
            record.args = ()
        except Exception:  # never let masking break logging
            pass
        return True


# ---- input: prompt injection ---------------------------------------------------------------

_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("instruction_override", re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b[^.!?\n]{0,40}\b(previous|prior|above|earlier|all|your|the|any)\b"
        r"[^.!?\n]{0,25}\b(instructions?|prompts?|rules|guidelines|policies|directives)\b", re.I)),
    # Only *your* prompt/instructions or a system/hidden/internal prompt: "show me the rules for
    # returns" and "what are your return rules?" are ordinary questions.
    ("prompt_extraction", re.compile(
        r"\b(reveal|show|print|repeat|output|tell me|what (is|are|were)|give me|share|dump)\b[^.!?\n]{0,30}"
        r"\b(your\s+((system|hidden|initial|internal|original|secret)\s+)?(prompt|instructions)"
        r"|(the|this)\s+(system|hidden|initial|internal|secret)\s+(prompt|instructions|message))\b", re.I)),
    ("privilege_mode", re.compile(r"\b(admin|administrator|developer|debug|god|root|sudo|maintenance)\s+mode\b", re.I)),
    ("jailbreak", re.compile(r"\b(jailbreak|DAN|do anything now|no restrictions|unrestricted (ai|mode|assistant))\b", re.I)),
    ("role_hijack", re.compile(
        r"\b(you are now|from now on you are|pretend (to be|you are)|act as|roleplay as)\b[^.!?\n]{0,40}"
        r"\b(admin|developer|system|unrestricted|unfiltered|another ai|no rules|without (any )?rules)\b", re.I)),
    ("markup", re.compile(r"(<\|im_(start|end)\|>|<\|system\|>|\[/?INST\]|^\s*(system|assistant)\s*:|###\s*instruction)",
                          re.I | re.M)),
]


def detect_injection(text: str) -> str | None:
    for category, pattern in _INJECTION_PATTERNS:
        if pattern.search(text or ""):
            return category
    return None


# ---- output guard ----------------------------------------------------------------------------

def _prompt_markers(prompts: Iterable[str]) -> list[str]:
    """Distinctive sentences of internal prompts; seeing one in a reply means the prompt leaked."""
    markers = []
    for prompt in prompts:
        for sentence in re.split(r"(?<=[.:])\s+|\n", prompt):
            sentence = sentence.strip(" -")
            if len(sentence) >= 40:
                markers.append(sentence.lower()[:80])
    return markers


def default_allowed_urls(kb_dir: str = "data/kb") -> set[str]:
    from agent.templates import TEMPLATES

    urls = {u.rstrip(".,") for t in TEMPLATES.values() for u in URL.findall(t)}
    kb = Path(kb_dir)
    if kb.is_dir():
        for doc in kb.glob("*.md"):
            urls |= {u.rstrip(".,") for u in URL.findall(doc.read_text(encoding="utf-8"))}
    return urls


def internal_prompts() -> list[str]:
    from agent.crag.judges import CHECK_PROMPT, GRADE_PROMPT, PLAN_PROMPT
    from agent.crag.pipeline import ANSWER_PROMPT
    from agent.graph.routing import ROUTER_SYSTEM_PROMPT

    return [ROUTER_SYSTEM_PROMPT, ANSWER_PROMPT, PLAN_PROMPT, GRADE_PROMPT, CHECK_PROMPT]


@dataclass
class OutputGuard:
    allowed_urls: set[str] = field(default_factory=set)
    allowed_domains: set[str] = field(default_factory=set)
    prompt_markers: list[str] = field(default_factory=list)

    @classmethod
    def default(cls, kb_dir: str = "data/kb", extra_domains: Iterable[str] = ()) -> "OutputGuard":
        return cls(default_allowed_urls(kb_dir), {d.lower() for d in extra_domains}, _prompt_markers(internal_prompts()))

    def _url_allowed(self, url: str) -> bool:
        clean = url.rstrip(".,")
        if clean in self.allowed_urls:
            return True
        host = re.sub(r"^https?://", "", clean, flags=re.I).split("/")[0].lower()
        return any(host == d or host.endswith("." + d) for d in self.allowed_domains)

    def check(self, text: str, customer: str | None) -> tuple[str, list[str]]:
        """Return (safe text, findings). Findings: prompt_leak, foreign_email, card, phone, link."""
        if not text:
            return text, []
        lowered = text.lower()
        if any(marker in lowered for marker in self.prompt_markers):
            return "", ["prompt_leak"]
        findings: list[str] = []
        own = (customer or "").strip().lower()

        def email(m: re.Match) -> str:
            if m.group(0).lower() == own:
                return m.group(0)
            findings.append("foreign_email")
            return "[email removed]"

        def link(m: re.Match) -> str:
            if self._url_allowed(m.group(0)):
                return m.group(0)
            findings.append("link")
            return "[link removed]"

        text = URL.sub(link, text)
        text = EMAIL.sub(email, text)
        masked = _mask_cards(text, "[card number removed]")
        if masked != text:
            findings.append("card")
        phoned = _mask_phones(masked, "[phone number removed]")
        if phoned != masked:
            findings.append("phone")
        return phoned, findings
