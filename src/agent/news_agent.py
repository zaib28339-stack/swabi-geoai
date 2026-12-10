"""LLM agent that turns news and disaster reports into flood points.

Radar cannot see flash floods in narrow valleys, but news and PDMA/NDMA reports
name the affected villages. The agent reads each report with tools, extracts
flood locations and dates, geocodes them and checks they are physically
plausible. Output points are weak labels (approximate, village level).

Tools the agent can call
  fetch_article(url)              -> report text
  geocode(place, district)        -> candidate coordinates (OpenStreetMap Nominatim)
  check_location(lon, lat)        -> inside study area? terrain at that point

    export GEMINI_API_KEY=...          # free key from Google AI Studio
    python -m src.agent.news_agent                       # uses SEED_URLS
    python -m src.agent.news_agent --urls my_urls.txt
    python -m src.agent.news_agent --evaluate            # precision from hand-checked sample
"""
import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests

import config as C

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")   # model names change; override with GEMINI_MODEL
UA = {"User-Agent": "swabi-geoai-sdss/1.0 (student research project)"}
SEED_URLS = [
    "https://tribune.com.pk/story/2561878/Deadly-cloudburst,-floods-in-Swabi-kill-at-least-25",
    "https://tribune.com.pk/story/2562034/rain-fury-claims-25-lives-in-swabi",
    "https://tribune.com.pk/story/2562272/1",
    "https://www.dawn.com/news/1931756",
    "https://www.dawn.com/news/1932015",
    "https://www.dawn.com/news/1931941",
    "https://www.nation.com.pk/19-Aug-2025/cloudbursts-flash-floods-sweep-swabi-areas-killing-25-persons",
    "https://english.aaj.tv/news/amp/330429975",
    "https://arynews.tv/swabi-roof-collapse-kills-four-dead-amid-kp-floods",
    "https://www.chronicle.lu/category/international-news/56354-pakistan-villagers-say-floods-hit-in-seconds-as-toll-rises",
]
VALLEY_BBOX = (71.3, 33.7, 72.95, 34.6)     # lon_min, lat_min, lon_max, lat_max

_valley = None


def _stack():
    global _valley
    if _valley is None and C.VALLEY_TIF.exists():
        from src.data import read_stack
        _valley = read_stack(C.VALLEY_TIF)
    return _valley


# --------------------------------------------------------------------------- tools
def fetch_article(url: str) -> str:
    """Download a news article or report and return its title and main text (max 8000 characters)."""
    from bs4 import BeautifulSoup
    try:
        r = requests.get(url, headers=UA, timeout=30)
        r.raise_for_status()
    except Exception as e:
        return f"ERROR fetching {url}: {e}"
    soup = BeautifulSoup(r.text, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "aside"]):
        t.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = "\n".join(p for p in paras if len(p) > 40)
    return f"TITLE: {title}\n\n{text[:8000]}"


def geocode(place: str, district: str) -> str:
    """Find coordinates of a village/place in Khyber Pakhtunkhwa, Pakistan using OpenStreetMap.
    Returns a JSON list of up to 3 candidates with lon, lat, name and type."""
    time.sleep(1.1)                                       # Nominatim usage policy: 1 request/s
    q = f"{place}, {district}, Khyber Pakhtunkhwa, Pakistan"
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search", headers=UA, timeout=30,
                         params={"q": q, "format": "json", "limit": 3, "countrycodes": "pk"})
        res = r.json()
    except Exception as e:
        return json.dumps({"error": str(e)})
    if not res:
        r = requests.get("https://nominatim.openstreetmap.org/search", headers=UA, timeout=30,
                         params={"q": f"{place}, Pakistan", "format": "json", "limit": 3, "countrycodes": "pk"})
        res = r.json()
    return json.dumps([{"lon": float(x["lon"]), "lat": float(x["lat"]), "name": x.get("display_name", "")[:120],
                        "type": x.get("type")} for x in res])


def check_location(lon: float, lat: float) -> str:
    """Check whether a point lies in the Peshawar Valley study area and report terrain there
    (elevation m, slope deg, height above nearest drainage m, distance to river m)."""
    inside = VALLEY_BBOX[0] <= lon <= VALLEY_BBOX[2] and VALLEY_BBOX[1] <= lat <= VALLEY_BBOX[3]
    out = {"inside_study_area": inside}
    st = _stack()
    if inside and st is not None:
        import rasterio
        from pyproj import Transformer
        arr, prof = st
        x, y = Transformer.from_crs("EPSG:4326", prof["crs"], always_xy=True).transform(lon, lat)
        r, c = rasterio.transform.rowcol(prof["transform"], x, y)
        if 0 <= r < arr.shape[1] and 0 <= c < arr.shape[2]:
            for b in ("elev", "slope", "hand", "dist_river"):
                v = arr[C.VALLEY_BANDS.index(b), r, c]
                out[b] = None if np.isnan(v) else round(float(v), 1)
    return json.dumps(out)


PROMPT = """You are a flood-inventory assistant for a research project in the Peshawar Valley,
Khyber Pakhtunkhwa, Pakistan (districts Swabi, Mardan, Charsadda, Nowshera, Peshawar).

Task for this report: {url}
1. Call fetch_article to read it.
2. List every specific village, town or locality that the report says was hit by flooding
   (flash flood, cloudburst, riverine flood, urban flooding). Ignore places only mentioned for other reasons.
3. For each place call geocode(place, district). Pick the candidate that matches the report; if none matches, skip it.
4. Call check_location for the chosen coordinates.
5. Answer ONLY with a JSON list, no prose. Each item:
   {{"place": str, "district": str, "date": "YYYY-MM-DD" or null, "event_type": "flash"|"riverine"|"urban"|"unknown",
     "lon": float, "lat": float, "geocode_confidence": "high"|"medium"|"low",
     "inside_study_area": bool, "evidence": short paraphrase (max 15 words)}}
Never invent coordinates: use only values returned by geocode. If nothing qualifies return [].
"""


def run_agent(urls):
    from google import genai
    from google.genai import types
    http = None
    if hasattr(types, "HttpRetryOptions"):          # retry 429/503 inside every request
        http = types.HttpOptions(retry_options=types.HttpRetryOptions(
            attempts=8, initial_delay=5.0, max_delay=60.0, exp_base=2.0,
            http_status_codes=[429, 503]))
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=http)
    cfg = types.GenerateContentConfig(
        tools=[fetch_article, geocode, check_location], temperature=0,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=25))
    recs, log = [], []
    for url in urls:
        time.sleep(8)                               # stay under free-tier requests per minute
        print(f"-> {url}")
        try:
            resp = client.models.generate_content(model=MODEL, contents=PROMPT.format(url=url), config=cfg)
            txt = resp.text or ""
            calls = len(resp.automatic_function_calling_history or [])
        except Exception as e:
            print("   error:", e); log.append({"url": url, "error": str(e)}); continue
        m = re.search(r"\[.*\]", txt, re.S)
        items = json.loads(m.group(0)) if m else []
        for it in items:
            it["source_url"] = url
        recs += items
        log.append({"url": url, "n_points": len(items), "tool_turns": calls})
        print(f"   {len(items)} points ({calls} tool turns)")
    df = pd.DataFrame(recs)
    if df.empty:
        print("no points extracted"); return
    df = df.dropna(subset=["lon", "lat"])
    df = df.rename(columns={"lon": "longitude", "lat": "latitude"})
    inside = df["inside_study_area"].astype(str).str.strip().str.lower().isin(["true", "1"])
    df = df[inside]
    # one row per location: the same village is often reported with and without a date
    rank = {"high": 0, "medium": 1, "low": 2}
    df = (df.assign(_r=df["geocode_confidence"].map(rank).fillna(3),
                    _k=df["longitude"].round(4).astype(str) + "," + df["latitude"].round(4).astype(str))
            .sort_values("_r").drop_duplicates("_k").drop(columns=["_r", "_k"]))
    df["verified"] = ""                                  # fill by hand: 1 correct / 0 wrong
    df.to_csv(C.NEWS_CSV, index=False)
    (C.OUT / "agent_log.json").write_text(json.dumps(log, indent=2))
    print(f"{len(df)} distinct locations -> {C.NEWS_CSV}. Mark each in the 'verified' column (1 = pin at the "
          f"named place, 0 = wrong place), then run --evaluate.")


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for a proportion k / n."""
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


def evaluate():
    df = pd.read_csv(C.NEWS_CSV)
    v = pd.to_numeric(df["verified"], errors="coerce").dropna()
    if v.empty:
        print("fill the 'verified' column (1/0) for a sample first"); return
    rep = {"n_points": int(len(df)), "n_checked": int(len(v)), "precision": round(float(v.mean()), 3),
           "precision_ci95_wilson": wilson(int(v.sum()), int(len(v))),
           "what_was_checked": "the geocoded pin lies at the named village or town in the named district "
                               "(geocoding accuracy), not that flooding occurred there",
           "by_confidence": df.loc[v.index].assign(v=v).groupby("geocode_confidence")["v"].mean().round(3).to_dict()}
    (C.OUT / "metrics_agent.json").write_text(json.dumps(rep, indent=2))
    df.to_csv(C.OUT / "news_points_verified.csv", index=False)     # data/raw is not in git; keep the evidence
    print(rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", help="text file with one URL per line")
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    if a.evaluate:
        evaluate()
    else:
        urls = [u.strip() for u in open(a.urls)] if a.urls else SEED_URLS
        run_agent([u for u in urls if u])
