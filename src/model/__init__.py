from __future__ import annotations

import pickle
import re
from typing import Any

def serialize_model(model_obj: Any) -> bytes:
    return pickle.dumps(model_obj)

def model_filename(prefix: str, algo_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", algo_name.lower()).strip("_")
    return f"{prefix}_{slug}.pkl"
