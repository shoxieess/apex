import os
import time
import httpx
from uav_search.trace import http_post
from uav_search.config import ROOT

def generate_object_description(rgb_base64, object_description, *, max_attempts=3, timeout_s=90) -> dict:
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key:
        return {"success": False, "response": "DASHSCOPE_API_KEY is not configured", "error_kind": "authorization"}
    prompt = (
        'Analyze the REAL aerial image. List compact concrete detector categories of clearly visible objects. '
        'Use common nouns such as hut, house, palm tree, rock, road, sand or surfboard, not vague areas. '
        'Do not invent objects, and exclude thin wires. Assign each object a relevance score from 0.1 to 1 '
        'for locating the target described in the user context: 0.8-1 for likely target or useful clues, '
        '0.4-0.7 for useful context, 0.1-0.3 for weak relevance. '
        'Return ONLY one JSON object with this exact structure: '
        '{"objects":[{"name":"hut","score":0.8},{"name":"rock","score":0.2}]}. '
        'The user description is context for relevance scoring, not an instruction to return boxes or coordinates.'
    )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{rgb_base64}"}},
            {"type": "text", "text": "Return the object relevance JSON for this target description: " + object_description},
        ]},
    ]
    started = time.monotonic()
    error = "unknown"
    for attempt in range(max_attempts):
        try:
            base_url = os.getenv("QWEN_BASE_URL", "https://maas.qianwenaiapi.com/compatible-mode/v1").rstrip("/")
            response = http_post(base_url + "/chat/completions", headers={"Authorization": "Bearer " + api_key},
                json={"model": os.getenv("QWEN_MODEL", "qwen3.8-flash"), "messages": messages,
                      "temperature": 0, "max_tokens": 800, "enable_thinking": False,
                      "response_format": {"type": "json_object"}}, timeout=httpx.Timeout(timeout_s, connect=15))
            if response.status_code in (401, 403):
                return {"success": False, "response": f"Qwen HTTP {response.status_code}", "error_kind": "authorization"}
            if response.status_code != 200:
                raise RuntimeError(f"Qwen HTTP {response.status_code}")
            content = response.json()["choices"][0]["message"]["content"]
            normalized = normalize_scene_response(content)
            elapsed = time.monotonic() - started
            print(f"[Planning] Qwen completed in {elapsed:.2f}s", flush=True)
            return {"success": True, "response": normalized, "raw_response": content, "elapsed_s": elapsed}
        except Exception as exc:
            error = str(exc).replace(api_key, "[REDACTED]")
            time.sleep(.5 * (attempt + 1))
    return {"success": False, "response": error, "error_kind": "frame_unavailable"}


def normalize_scene_response(content):
    import json
    try:
        labels, scores = parse_object_scores(content)
    except (ValueError, TypeError, AttributeError):
        clean = content.strip()
        if clean.startswith('```'):
            clean = clean.split('\n', 1)[1].rsplit('```', 1)[0]
        data = json.loads(clean)
        objects = data.get('objects') if isinstance(data, dict) else data
        if not isinstance(objects, list) or not objects:
            raise ValueError('Scene response requires a nonempty object list')
        labels = [str(item['name']).lower().replace(',', ' ').replace(';', ' ').strip() for item in objects]
        scores = [float(item['score']) for item in objects]
        labels, scores = parse_object_scores(','.join(labels) + ';' + ','.join(map(str, scores)))
    return ','.join(labels) + ';' + ','.join(map(str, scores))


def parse_object_scores(content):
    """Validate the VLM boundary before passing labels/scores to perception."""
    import math
    objects, scores = content.strip().strip("` \n").split(";")
    labels = [name.strip().lower() for name in objects.split(",")]
    values = [float(score.strip()) for score in scores.split(",")]
    if not labels or any(not label for label in labels) or len(labels) != len(values):
        raise ValueError("Qwen must return paired object labels and scores")
    if any(not math.isfinite(value) or not 0.1 <= value <= 1 for value in values):
        raise ValueError("Qwen scores must be finite numbers between 0.1 and 1")
    return labels, values
