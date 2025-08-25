import json
import re
import math
from typing import List, Optional
from collections import Counter


def simple_tokenize(text: str) -> List[str]:
    # A minimal whitespace/punct tokenizer for similarity; not the HF tokenizer.
    return re.findall(r"[A-Za-z0-9_]+", text.lower())

def bow(text: str) -> Counter:
    return Counter(simple_tokenize(text))

def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    # dot / (||a||*||b||)
    dot = sum(a[t] * b.get(t, 0) for t in a)
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))

    print(dot)
    return (dot / (na * nb)) if na and nb else 0.0

def chunk_tokens(tokenizer, ids: List[int], chunk_size: int) -> List[List[int]]:
    return [ids[i:i+chunk_size] for i in range(0, len(ids), chunk_size)]

def det_json_extract(text: str) -> Optional[dict]:
    # Extract the first {...} JSON object from text robustly.
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None
