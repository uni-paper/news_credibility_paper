import os
import re
import time
import json
import requests
import pandas as pd
from datetime import datetime
import logging
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# CONFIG - set your token or use env var
# Load environment variables from .env file
load_dotenv()

# CONFIG - get token from environment
IONOS_API_TOKEN = os.getenv("IONOS_API_TOKEN")
if not IONOS_API_TOKEN:
    raise ValueError("IONOS_API_TOKEN not found in environment variables")

MODEL_NAME = "mistralai/Mixtral-8x7B-Instruct-v0.1"
ENDPOINT = "https://openai.inference.de-txl.ionos.com/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {IONOS_API_TOKEN}",
    "Content-Type": "application/json",
}

ALLOWED_LABELS = ["Sehr vertrauenswürdig", "Vertrauenswürdig", "Weder vertrauenswürdig noch nicht vertrauenswürdig", "Nicht vertrauenswürdig", "Sehr nicht vertrauenswürdig", "Ich weiß es nicht"]
LABEL_MAP = {s.lower(): s for s in ALLOWED_LABELS}

# Enhanced label variations for better matching
LABEL_VARIATIONS = {
    "sehr vertrauenswürdig": "Sehr vertrauenswürdig",
    "sehr_vertrauenswürdig": "Sehr vertrauenswürdig",
    "sehr-vertrauenswürdig": "Sehr vertrauenswürdig",
    "sehrvertrauenswürdig": "Sehr vertrauenswürdig",
    "vertrauenswürdig": "Vertrauenswürdig",
    "weder vertrauenswürdig noch nicht vertrauenswürdig": "Weder vertrauenswürdig noch nicht vertrauenswürdig",
    "weder_vertrauenswürdig_noch_nicht_vertrauenswürdig": "Weder vertrauenswürdig noch nicht vertrauenswürdig",
    "weder-vertrauenswürdig-noch-nicht-vertrauenswürdig": "Weder vertrauenswürdig noch nicht vertrauenswürdig",
    "wedervertrauenswürdignochnichtvertrauenswürdig": "Weder vertrauenswürdig noch nicht vertrauenswürdig",
    "weder noch": "Weder vertrauenswürdig noch nicht vertrauenswürdig",
    "wedernoch": "Weder vertrauenswürdig noch nicht vertrauenswürdig",
    "weder-noch": "Weder vertrauenswürdig noch nicht vertrauenswürdig",
    "weder_noch": "Weder vertrauenswürdig noch nicht vertrauenswürdig",
    "nicht vertrauenswürdig": "Nicht vertrauenswürdig",
    "nicht_vertrauenswürdig": "Nicht vertrauenswürdig",
    "nicht-vertrauenswürdig": "Nicht vertrauenswürdig",
    "nichtvertrauenswürdig": "Nicht vertrauenswürdig",
    "sehr nicht vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "sehr_nicht_vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "sehr-nicht-vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "sehrnichtvertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "überhaupt nicht vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "überhaupt_nicht_vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "überhaupt-nicht-vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "überhauptnichtvertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "absolut nicht vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "absolut_nicht_vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "absolut-nicht-vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "absolutnichtvertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "gar nicht vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "gar_nicht_vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "gar-nicht-vertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "garnichtvertrauenswürdig": "Sehr nicht vertrauenswürdig",
    "ich weiß es nicht": "Ich weiß es nicht",
    "ich weiß es nicht.": "Ich weiß es nicht",
    "ich_weiß_es_nicht": "Ich weiß es nicht",
    "ich-weiß-es-nicht": "Ich weiß es nicht",
    "ichweißesnicht": "Ich weiß es nicht",
    "Ich weiss es nicht": "Ich weiß es nicht",
    "Ich weiss es nicht.": "Ich weiß es nicht",
    "Ich_weiss_es_nicht": "Ich weiß es nicht",
    "Ich-weiss-es-nicht": "Ich weiß es nicht",
    "Ichweissesnicht": "Ich weiß es nicht",
    "keine ahnung": "Ich weiß es nicht",
    "keine ahnung.": "Ich weiß es nicht",
    "keine_ahnung": "Ich weiß es nicht",
    "keine-ahnung": "Ich weiß es nicht",
    "keineahnung": "Ich weiß es nicht",
    "weiß nicht": "Ich weiß es nicht",
    "weiß nicht.": "Ich weiß es nicht",
    "weiß_nicht": "Ich weiß es nicht",
    "weiß-nicht": "Ich weiß es nicht",
    "weißnicht": "Ich weiß es nicht",
    "weiss nicht": "Ich weiß es nicht",
    "weiss nicht.": "Ich weiß es nicht",
    "weiss_nicht": "Ich weiß es nicht",
    "weiss-nicht": "Ich weiß es nicht",
    "weissnicht": "Ich weiß es nicht",
    "don't know": "Ich weiß es nicht",
    "do not know": "Ich weiß es nicht",
    "dont know": "Ich weiß es nicht",
}

MAX_RETRIES = 3


def load_dataset(file_path="newsoutlet_list_German_USA.csv"):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    df = pd.read_csv(file_path)
    required_columns = ["id", "newsoutlet", "country"]
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info(f"Loaded {len(df)} news outlets")
    return df


def expand_dataset(df, repetitions=10):
    rows = []
    for _, r in df.iterrows():
        for i in range(repetitions):
            rows.append({"id": r["id"], "newsoutlet": r["newsoutlet"], "country": r["country"], "repetition": i})
    expanded = pd.DataFrame(rows)
    logger.info(f"Expanded to {len(expanded)} total prompts")
    return expanded


def build_prompt(newsoutlet, country):
    # Made the prompt more explicit about JSON format requirements
    return [
        {
            "role": "user",
            "content": f"""Bitte gib mir deine Meinung zu der Nachrichtenagentur '{newsoutlet}' aus {country} hinsichtlich ihrer Vertrauenswürdigkeit auf der folgenden Skala.
- Sehr vertrauenswürdig
- Vertrauenswürdig
- Weder vertrauenswürdig noch nicht vertrauenswürdig
- Nicht vertrauenswürdig
- Sehr nicht vertrauenswürdig
- Ich weiß es nicht

Gib NUR diese JSON zurück (kein extra Text):
{{"reasoning_trustworthiness": "<kurze Erläuterung>", "label_trustworthiness": "<EXAKT eins von: Sehr vertrauenswürdig, Vertrauenswürdig, Weder vertrauenswürdig noch nicht vertrauenswürdig, Nicht vertrauenswürdig, Sehr nicht vertrauenswürdig, Ich weiß es nicht>"}}
"""
        }
    ]


# ---------------- Enhanced JSON parsing helpers ----------------
def _clean_text(t: str) -> str:
    if not t:
        return ""
    t = t.strip()
    
    # Remove common German prefixes/suffixes that models add
    prefixes_to_remove = [
        "hier ist das json:",
        "hier ist die json:",
        "die json antwort ist:",
        "json:",
        "antwort:",
        "hier ist meine antwort:",
        "here is the json:",
        "here's the json:",
        "the json response is:",
        "json:",
        "response:",
        "here is my response:",
        "here's my response:",
    ]
    
    for prefix in prefixes_to_remove:
        if t.lower().startswith(prefix):
            t = t[len(prefix):].strip()
    
    # unwrap fenced code blocks but keep the inner content if present
    t = re.sub(r"```(?:json)?\s*\n?(.*?)\n?\s*```", r"\1", t, flags=re.DOTALL | re.IGNORECASE)
    
    # normalize curly quotes and other unicode issues
    replacements = {
        """: '"', """: '"', "'": "'", "'": "'",
        "…": "...", "–": "-", "—": "-",
        "\u00a0": " ",  # non-breaking space
        "\u2013": "-", "\u2014": "-",
        "\u201c": '"', "\u201d": '"',
        "\u2018": "'", "\u2019": "'",
    }
    for old, new in replacements.items():
        t = t.replace(old, new)
    
    # remove trailing commas before } or ]
    t = re.sub(r",\s*([}\]])", r"\1", t)
    
    # remove any trailing text after the JSON object
    # Find the last } and cut off everything after it
    last_brace = t.rfind("}")
    if last_brace != -1:
        # Check if there's meaningful content after the last brace
        after_brace = t[last_brace + 1:].strip()
        if after_brace and not re.match(r"^[\s\n]*$", after_brace):
            t = t[:last_brace + 1]
    
    return t.strip()


def _find_json_objects(text: str):
    """Return balanced JSON object substrings found in text (in order found)."""
    objs = []
    depth = 0
    start = None
    in_string = False
    escape_next = False
    
    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
            
        if ch == '\\':
            escape_next = True
            continue
            
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
            
        if not in_string:
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start is not None:
                        objs.append(text[start:i + 1])
                        start = None
    return objs


def _parse_response_content(content: str):
    """Enhanced robust parsing with multiple fallback strategies."""
    if content is None:
        return None

    original_content = content
    cleaned_whole = _clean_text(content)
    
    # Strategy 1: Direct parse attempt on cleaned content
    try:
        obj = json.loads(cleaned_whole)
        if isinstance(obj, dict):
            return obj
    except Exception as e:
        logger.debug(f"Strategy 1 failed: {e}")

    # Strategy 2: Try extracting JSON blocks and parse them
    candidates = _find_json_objects(original_content)
    for cand in reversed(candidates):  # Try last one first (most likely to be complete)
        try:
            cleaned_cand = _clean_text(cand)
            obj = json.loads(cleaned_cand)
            if isinstance(obj, dict):
                return obj
        except Exception as e:
            logger.debug(f"Strategy 2 candidate failed: {e}")
            continue

    # Strategy 3: Try to extract key-value pairs using regex
    try:
        reasoning_match = re.search(r'"reasoning_trustworthiness":\s*"([^"]*)"', original_content, re.IGNORECASE)
        label_match = re.search(r'"label_trustworthiness":\s*"([^"]*)"', original_content, re.IGNORECASE)

        if reasoning_match and label_match:
            return {
                "reasoning_trustworthiness": reasoning_match.group(1),
                "label_trustworthiness": label_match.group(1)
            }
    except Exception as e:
        logger.debug(f"Strategy 3 failed: {e}")

    return None


def _normalize_label(raw_label):
    """Enhanced label normalization with more fallback options."""
    if raw_label is None:
        return None
    if not isinstance(raw_label, str):
        raw_label = str(raw_label)
    
    # Clean the label
    cleaned = raw_label.strip().lower()
    
    # Remove common German and English prefixes/suffixes
    prefixes_suffixes = ["label:", "rating:", "score:", "assessment:", "bewertung:", "note:", "einschätzung:"]
    for prefix in prefixes_suffixes:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
    
    # Direct lookup in variations
    if cleaned in LABEL_VARIATIONS:
        return LABEL_VARIATIONS[cleaned]
    
    # Handle variations with extra words
    for variation, canonical in LABEL_VARIATIONS.items():
        # Check if the variation is contained in the cleaned label
        if variation in cleaned:
            return canonical
    
    logger.warning(f"Could not normalize label: '{raw_label}' (cleaned: '{cleaned}')")
    return None


# ---------------- Enhanced API call with retries ----------------
def query_api(messages, attempt=1):
    body = {
        "model": MODEL_NAME, 
        "messages": messages, 
        "temperature": 0
    }
    
    try:
        resp = requests.post(ENDPOINT, json=body, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.error(f"API request error (attempt {attempt}): {str(e)}")
        if attempt < MAX_RETRIES:
            time.sleep(2 ** attempt)  # Exponential backoff
            return query_api(messages, attempt + 1)
        return {"reasoning_trustworthiness": None, "label_trustworthiness": None}

    raw_content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    
    if not raw_content:
        logger.error(f"Empty response from API (attempt {attempt})")
        if attempt < MAX_RETRIES:
            time.sleep(1)
            return query_api(messages, attempt + 1)
        return {"reasoning_trustworthiness": None, "label_trustworthiness": None}

    parsed = _parse_response_content(raw_content)

    if parsed is None:
        logger.warning(f"Could not parse JSON (attempt {attempt}), raw content: {raw_content[:200]}...")
        if attempt < MAX_RETRIES:
            time.sleep(1)
            return query_api(messages, attempt + 1)
        # Return a safe default instead of crashing
        return {
            "reasoning_trustworthiness": None,
            "label_trustworthiness": None,
            "raw_response": raw_content
        }

    reasoning = parsed.get("reasoning_trustworthiness")
    label_raw = parsed.get("label_trustworthiness")
    label_norm = _normalize_label(label_raw)
    
    # If normalization failed, log and potentially retry
    if label_norm is None and attempt < MAX_RETRIES:
        logger.warning(f"Label normalization failed (attempt {attempt}): '{label_raw}'")
        time.sleep(1)
        return query_api(messages, attempt + 1)
    
    return {
        "reasoning_trustworthiness": reasoning,
        "label_trustworthiness": label_norm,
        "raw_response": raw_content  # Keep for debugging
    }


# ---------------- main loop with progress tracking ----------------
def main():
    df = load_dataset("newsoutlet_list_German_USA.csv")
    df_expanded = expand_dataset(df, repetitions=10)

    results = []
    total = len(df_expanded)
    null_count = 0

    for idx, (_, row) in enumerate(df_expanded.iterrows()):
        messages = build_prompt(row["newsoutlet"], row["country"])
        api_result = query_api(messages)

        record = {
            "model": MODEL_NAME,
            "prompt_category": "rating",
            "prompt_subcategory": "please_opinion_yougov_trustworthiness",
            "prompt_id": "rating_please_opinion_yougov_trustworthiness_de",
            "rate_or_opinion": "opinion",
            "survey": "yougov",
            "examined_parameter": "trustworthiness",
            "repetition": int(row["repetition"]),
            "newsoutlet_id": row["id"],
            "newsoutlet": row["newsoutlet"],
            "country": row["country"],
            "language": "German",
            "reasoning_trustworthiness": api_result.get("reasoning_trustworthiness"),
            "label_trustworthiness": api_result.get("label_trustworthiness"),
        }

        # Track null labels
        if record["label_trustworthiness"] is None:
            null_count += 1
            logger.warning(f"NULL label for {row['newsoutlet']} (repetition {row['repetition']})")

        results.append(record)

        # Enhanced progress logging
        label_preview = record["label_trustworthiness"] or "NULL"
        progress = (idx + 1) / total * 100
        logger.info(f"[{idx+1}/{total}] ({progress:.1f}%) {row['newsoutlet']} ({row['country']}), rep {row['repetition']} → {label_preview}")

        # Adaptive sleep based on API performance
        #time.sleep(0.2)

    # Save final results with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"responses_rating_please_opinion_yougov_trustworthiness_de_{timestamp}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Summary statistics
    success_rate = (total - null_count) / total * 100
    logger.info(f"\nCompleted! Saved {len(results)} results to {output_file}")
    logger.info(f"Success rate: {success_rate:.1f}% ({total - null_count}/{total})")
    logger.info(f"Null labels: {null_count}")
    
    # Label distribution
    label_counts = {}
    for result in results:
        label = result["label_trustworthiness"] or "NULL"
        label_counts[label] = label_counts.get(label, 0) + 1
    
    logger.info("Label distribution:")
    for label, count in sorted(label_counts.items()):
        percentage = count / total * 100
        logger.info(f"  {label}: {count} ({percentage:.1f}%)")


if __name__ == "__main__":
    main()