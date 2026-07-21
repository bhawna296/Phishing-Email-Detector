"""
features.py
=============
Feature engineering for phishing email detection.

Two families of features are extracted:
  1. Hand-engineered numeric features from the URL(s), sender domain,
     and keyword/urgency patterns in the text (the "signals" a human
     analyst would look for).
  2. TF-IDF features from the raw text (subject + body), which let the
     model learn from the actual wording used, not just our hand-picked
     signals.

Both are combined in train_model.py using a scikit-learn ColumnTransformer.
"""

import re
import numpy as np
import pandas as pd

URL_REGEX = re.compile(r"https?://[^\s]+")

URGENT_KEYWORDS = [
    "urgent", "immediately", "verify", "suspend", "suspended", "confirm",
    "password", "click here", "act now", "limited time", "security alert",
    "unauthorized", "update your", "restricted", "expire", "final notice",
    "click the link", "login", "log in", "credentials", "social security",
    "winner", "claim now", "congratulations",
]

SHORTENER_DOMAINS = {"bit.ly", "tinyurl.com", "t.co", "cutt.ly", "goo.gl",
                      "ow.ly", "is.gd", "buff.ly"}


def _extract_urls(text):
    return URL_REGEX.findall(text)


def _get_domain(url):
    match = re.match(r"https?://([^/]+)", url)
    if not match:
        return ""
    return match.group(1).lower()


def _is_ip_address(domain):
    return bool(re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", domain))


def _has_https(url):
    return url.lower().startswith("https://")


def _count_subdomains(domain):
    # crude heuristic: more dots often correlates with lookalike/subdomain abuse
    return domain.count(".")


def extract_row_features(subject, body, sender):
    text = f"{subject} {body}"
    text_lower = text.lower()
    urls = _extract_urls(body)

    num_urls = len(urls)
    has_ip_url = any(_is_ip_address(_get_domain(u)) for u in urls)
    has_shortener = any(_get_domain(u) in SHORTENER_DOMAINS for u in urls)
    has_https_url = any(_has_https(u) for u in urls) if urls else False
    avg_subdomains = (np.mean([_count_subdomains(_get_domain(u)) for u in urls])
                       if urls else 0)

    urgent_keyword_count = sum(1 for kw in URGENT_KEYWORDS if kw in text_lower)
    exclamation_count = text.count("!")
    has_dollar_sign = "$" in text
    text_length = len(text)
    uppercase_ratio = (sum(1 for c in text if c.isupper()) / max(len(text), 1))

    sender_domain = sender.split("@")[-1].lower() if "@" in sender else ""
    # Very rough heuristic: legit companies' sending domains are short and
    # don't contain extra hyphens/keywords like "verify", "secure", "login"
    sender_domain_suspicious = any(
        kw in sender_domain for kw in ["secure", "verify", "login", "alert", "support"]
    ) or sender_domain.endswith((".xyz", ".tk", ".ru", ".info", ".co"))

    return {
        "num_urls": num_urls,
        "has_ip_url": int(has_ip_url),
        "has_shortener": int(has_shortener),
        "has_https_url": int(has_https_url),
        "avg_subdomains": avg_subdomains,
        "urgent_keyword_count": urgent_keyword_count,
        "exclamation_count": exclamation_count,
        "has_dollar_sign": int(has_dollar_sign),
        "text_length": text_length,
        "uppercase_ratio": uppercase_ratio,
        "sender_domain_suspicious": int(sender_domain_suspicious),
    }


def build_feature_frame(df):
    """df must have columns: subject, body, sender. Returns a DataFrame of
    engineered numeric features (same row order as df)."""
    records = [
        extract_row_features(row.subject, row.body, row.sender)
        for row in df.itertuples(index=False)
    ]
    return pd.DataFrame.from_records(records)


NUMERIC_FEATURE_NAMES = [
    "num_urls", "has_ip_url", "has_shortener", "has_https_url",
    "avg_subdomains", "urgent_keyword_count", "exclamation_count",
    "has_dollar_sign", "text_length", "uppercase_ratio",
    "sender_domain_suspicious",
]
