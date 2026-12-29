"""Playwright request and response predicates for Project list and page reads.

A neutral ``tests/_*.py`` module (docs/development/02-naming-and-boundaries.md): browser tests share these without
importing another collected test module.
"""
from __future__ import annotations

from urllib.parse import parse_qs, urlparse


def is_page(request) -> bool:
    """Match a ``POST /api/projects/page`` Playwright Request or Response by URL path."""
    return urlparse(request.url).path == "/api/projects/page"


def is_full(request) -> bool:
    """Match an uncapped ``GET /api/projects?all=1`` Playwright Request or Response."""
    url = urlparse(request.url)
    return url.path == "/api/projects" and "1" in parse_qs(url.query).get("all", ())
