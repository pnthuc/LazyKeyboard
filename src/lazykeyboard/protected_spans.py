"""Protected conversational span detection (abbreviations, teencode, code-switching, entities).

Identifies tokens in conversational Vietnamese that reflect intentional user style
(S_style) and must NOT be normalized/Vietnamese-ified by a keyboard spell corrector.
"""

from __future__ import annotations

import re
import unicodedata
from typing import FrozenSet, List, Set

from lazykeyboard.telex_fsm import has_vietnamese_diacritics, is_canonical_vietnamese_syllable

# High-frequency intentional Vietnamese chat abbreviations & teencode
INTENTIONAL_ABBREVIATIONS: FrozenSet[str] = frozenset({
    # Pronouns & address terms
    "t", "m", "mik", "mk", "mh", "tui", "b", "bn", "mn", "ae", "ny", "nyc", "vk", "ck",
    "ad", "admin", "mod", "bro", "sis", "idol", "fan", "shop", "shiper", "shipper",
    # Negations & modals & common particles
    "k", "ko", "kh", "hok", "hem", "hong", "hông", "dc", "đc", "dk", "đk",
    "uk", "ukm", "uh", "uhm", "ừm", "oki", "ok", "oke", "okay", "okela", "okie",
    "lun", "iu", "z", "v", "j", "gj", "dz", "vl", "vcl", "vch", "wtf", "lol", "lmao",
    "ah", "ak", "ạk", "nha", "nhé", "nhá", "ha", "hen", "hả", "hở", "nè", "nhỉ",
    # Common chat shorthand
    "bt", "bth", "bthg", "ntn", "nv", "sp", "ib", "rep", "cmt", "stt", "avt", "fb",
    "ig", "ytb", "tiktok", "zl", "zalo", "mess", "dm", "pm", "tks", "tk", "thx", "thanks",
    "pls", "plz", "sr", "sry", "sorry", "btw", "fyi", "asap", "info", "in4", "acc",
    "pass", "sz", "fs", "freeship", "cod", "pr", "qc", "rv", "lag", "full", "auto",
})

# Common English code-switching vocabulary in Vietnamese daily/workplace/tech chat
COMMON_ENGLISH_CODESWITCH: FrozenSet[str] = frozenset({
    "meeting", "deadline", "review", "deploy", "slide", "slides", "project", "task",
    "tasks", "team", "leader", "lead", "manager", "boss", "client", "customer", "partner",
    "report", "update", "demo", "setup", "test", "testing", "build", "push", "pull",
    "merge", "commit", "branch", "release", "hotfix", "bug", "bugs", "fix", "code",
    "coding", "feature", "api", "sdk", "server", "cloud", "database", "query", "cache",
    "frontend", "backend", "fullstack", "devops", "app", "web", "website", "link",
    "file", "files", "folder", "doc", "docs", "sheet", "mail", "email", "call", "video",
    "zoom", "meet", "chat", "group", "channel", "thread", "post", "story", "reel",
    "live", "livestream", "podcast", "content", "design", "layout", "concept", "brief",
    "feedback", "confirm", "cancel", "booking", "book", "order", "bill", "invoice",
    "voucher", "sale", "flashsale", "deal", "combo", "set", "size", "form", "style",
    "trend", "trending", "chill", "healing", "vibe", "mood", "toxic", "redflag", "crush",
    "date", "dating", "gym", "yoga", "workout", "diet", "healthy", "coffee", "cafe",
    "menu", "checkin", "checkout", "resort", "homestay", "tour", "ticket", "visa",
    "laptop", "pc", "mobile", "iphone", "ipad", "macbook", "android", "windows", "linux",
    "google", "youtube", "facebook", "github", "docker",
    "gpu", "cpu", "ram", "ssd", "wifi", "bluetooth", "model", "models", "token", "tokens",
    "prompt", "dataset", "benchmark", "baseline", "finetune", "training", "inference",
    "latency", "online", "offline", "onsite", "remote", "hybrid", "parttime", "fulltime",
    "intern", "junior", "senior", "offer", "cv", "interview", "kpi", "okr", "roadmap",
    "workshop", "seminar", "deadline", "schedule", "timeline", "budget", "target",
    "marketing", "branding", "viral", "ship", "shipping", "unbox", "unboxing", "check",
    "login", "logout", "signup", "account", "profile", "setting", "settings", "version",
})

_URL_OR_HANDLE_RE = re.compile(r"^(https?://|www\.|@|#|\w+@\w+\.\w+)", re.IGNORECASE)
_PUNCT_STRIP = ".,!?;:\"'()[]{}<>…–—/-+*=&%^$#~`|"


def strip_punct(token: str) -> str:
    return token.strip(_PUNCT_STRIP)


def classify_protected_token(token: str, token_index: int = 0) -> str | None:
    """Classifies whether a whitespace token is a protected style/entity span.

    Returns category string ('abbrev', 'english', 'entity', 'symbol') if protected,
    or None if it is a regular Vietnamese word candidate.
    """
    if _URL_OR_HANDLE_RE.match(token):
        return "symbol"

    clean = unicodedata.normalize("NFC", strip_punct(token))
    if not clean:
        return "symbol"

    # Numbers, dates, alphanumeric product codes (e.g., 100k, 24/7, iPhone15, 50%)
    if any(ch.isdigit() for ch in clean):
        return "symbol"

    low = clean.lower()

    # Known intentional abbreviations / teencode
    if low in INTENTIONAL_ABBREVIATIONS:
        return "abbrev"

    # Known English code-switching word
    if low in COMMON_ENGLISH_CODESWITCH:
        return "english"

    # All-caps acronym of length >= 2 (e.g., TH, VNU, FPT, API, HCM)
    if len(clean) >= 2 and clean.isupper() and clean.isalpha():
        return "entity"

    # CamelCase or mixed-case brand/proper noun (e.g., YouTube, Vietcombank, TikTok)
    if len(clean) >= 2 and any(c.isupper() for c in clean[1:]) and clean.isalpha():
        return "entity"

    # Mid-sentence capitalized proper noun (e.g., "gặp Minh ở Hà Nội")
    if token_index > 0 and clean[0].isupper() and clean.isalpha() and len(clean) >= 2:
        return "entity"

    # ASCII-only word >= 4 chars that violates Vietnamese syllable phonology -> likely English loanword
    if (
        clean.isascii()
        and clean.isalpha()
        and len(clean) >= 4
        and not has_vietnamese_diacritics(clean)
        and not is_canonical_vietnamese_syllable(clean)
    ):
        return "english"

    return None


def get_protected_mask(tokens: List[str], extra_protected_vocab: Set[str] | None = None) -> List[str | None]:
    """Returns per-token protection category (or None for normal Vietnamese words)."""
    out: List[str | None] = []
    for idx, tok in enumerate(tokens):
        cat = classify_protected_token(tok, token_index=idx)
        if cat is None and extra_protected_vocab:
            clean_low = unicodedata.normalize("NFC", strip_punct(tok)).lower()
            if clean_low in extra_protected_vocab:
                cat = "abbrev"
        out.append(cat)
    return out
