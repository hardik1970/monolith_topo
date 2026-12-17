"""NFKC pre-tokenization with stdlib chunk isolation."""

from __future__ import annotations

import re
import unicodedata
from typing import List

# Stdlib fallback from Slight Change in Implementation.txt (no regex/\p{L}).
_CHUNK_PATTERN = re.compile(r"\w+|\d+|[^\w\s]|\s+", re.UNICODE)


class PreTokenizer:
    """Normalize with NFKC and split into non-merging character blocks."""

    def normalize(self, text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    def split(self, text: str) -> List[str]:
        text = self.normalize(text)
        return _CHUNK_PATTERN.findall(text)
