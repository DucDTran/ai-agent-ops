from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

VERSION_RE = re.compile(r"<!--\s*VERSION:\s*([0-9.]+)\s*-->")


def load_prompt(path: str) -> Tuple[str, str]:
    content = Path(path).read_text(encoding="utf-8")
    match = VERSION_RE.search(content)
    version = match.group(1) if match else "unknown"
    return content, version
