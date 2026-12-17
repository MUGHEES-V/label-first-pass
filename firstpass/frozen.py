"""The dish settings the command line uses, read from frozen.json. They were chosen on the tuning pictures: see PROTOCOL.md."""
from __future__ import annotations

import json
from pathlib import Path

from .dish import Settings

_FILE = Path(__file__).with_name("frozen.json")
_STORED = json.loads(_FILE.read_text(encoding="utf-8")) if _FILE.exists() else {}
SETTINGS = Settings(**_STORED.get("settings", {}))
CUP = _STORED.get("cup", "hough")           # "hough": find the dish first; "none": search the whole photo
HUE_CUT = _STORED.get("hue_cut")            # below this median hue an outline is the first kind, otherwise the second
