"""Fetch new public reviews/comments and append them to data/reviews.csv.

Incremental: each run only adds items it has not seen before, so it can run on a schedule.

Sources (all public; no logged-in Urban Company pages, no scraping of Urban Company itself):
  - Google Play reviews      (google-play-scraper library)
  - Apple App Store reviews  (Apple's public RSS feed)
  - YouTube comments         (official YouTube Data API; needs YOUTUBE_API_KEY)
  - data/manual_sources.csv  (hand-collected Trustpilot / forum / Reddit excerpts)

Usage: python collect.py
"""
import hashlib
import re
from datetime import datetime, timezone

import pandas as pd
import requests
from google_play_scraper import Sort, reviews

from engine import REVIEWS_PATH, get_setting

PLAY_APP_ID = "com.urbanclap.urbanclap"
APPSTORE_APP_ID = "1032480595"
YOUTUBE_QUERIES = ["urban company review", "urban company AC service experience",
                   "urban company home cleaning review", "urban company salon at home review",
                   "home deep cleaning service india experience", "AC service at home india technician"]
MIN_CHARS = 40  # drop "good", "nice service" etc. — no discovery signal
COLUMNS = ["id", "source", "url", "date", "rating", "text", "fetched_at"]


def make_id(source, text):
    return source[:2] + "_" + hashlib.sha1(text.encode()).hexdigest()[:10]


def fetch_play_store(known_ids, max_reviews=5000):
    """Newest first; stops once a whole page is already known."""
    rows, token = [], None
    while len(rows) < max_reviews:
        batch, token = reviews(PLAY_APP_ID, lang="en", country="in", sort=Sort.NEWEST,
                               count=200, continuation_token=token)
        page = [{"source": "play_store",
                 "url": f"https://play.google.com/store/apps/details?id={PLAY_APP_ID}&reviewId={r['reviewId']}",
                 "date": r["at"].date().isoformat(), "rating": r["score"], "text": r["content"] or ""}
                for r in batch]
        rows += page
        # Short reviews are never stored, so judge "already seen" on the long ones only.
        long_ids = [make_id("play_store", clean(r["text"])) for r in page if len(clean(r["text"])) >= MIN_CHARS]
        if not batch or token is None or (known_ids and all(i in known_ids for i in long_ids)):
            break
    return rows


def fetch_app_store():
    rows = []
    for page in range(1, 11):  # Apple serves at most 10 pages of 50
        url = f"https://itunes.apple.com/in/rss/customerreviews/page={page}/id={APPSTORE_APP_ID}/sortby=mostrecent/json"
        entries = requests.get(url, timeout=20).json().get("feed", {}).get("entry", [])
        if not entries:
            break
        rows += [{"source": "app_store", "url": f"https://apps.apple.com/in/app/id{APPSTORE_APP_ID}",
                  "date": e["updated"]["label"][:10], "rating": int(e["im:rating"]["label"]),
                  "text": e["title"]["label"] + ". " + e["content"]["label"]}
                 for e in entries if "im:rating" in e]
    return rows


def fetch_youtube(key, videos_per_query=5, comments_per_video=100):
    """Top-level comments on videos found for each query, via the official Data API."""
    api = "https://www.googleapis.com/youtube/v3/"
    rows = []
    for query in YOUTUBE_QUERIES:
        search = requests.get(api + "search", timeout=20, params={
            "part": "snippet", "type": "video", "q": query, "maxResults": videos_per_query,
            "regionCode": "IN", "relevanceLanguage": "en", "key": key}).json()
        for video in search.get("items", []):
            vid = video["id"]["videoId"]
            data = requests.get(api + "commentThreads", timeout=20, params={
                "part": "snippet", "videoId": vid, "maxResults": comments_per_video,
                "order": "relevance", "textFormat": "plainText", "key": key}).json()
            for item in data.get("items", []):  # comments may be disabled -> no items
                c = item["snippet"]["topLevelComment"]
                rows.append({"source": "youtube", "url": f"https://www.youtube.com/watch?v={vid}&lc={c['id']}",
                             "date": c["snippet"]["publishedAt"][:10], "rating": None,
                             "text": c["snippet"]["textDisplay"]})
    return rows


def load_manual(path="data/manual_sources.csv"):
    try:
        return pd.read_csv(path)[["source", "url", "date", "rating", "text"]].to_dict("records")
    except FileNotFoundError:
        return []


PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def clean(text):
    """Collapse whitespace and redact phone numbers and emails before storing anything."""
    text = " ".join(str(text).split())
    return EMAIL.sub("[email]", PHONE.sub("[phone]", text))


def load_store():
    if REVIEWS_PATH.exists():
        return pd.read_csv(REVIEWS_PATH, dtype={"id": str})
    return pd.DataFrame(columns=COLUMNS)


def add_manual(source, url, texts, date="", rating=None):
    """Save hand-collected excerpts (Reddit, Trustpilot, forums). Returns ids of new items."""
    manual_path = REVIEWS_PATH.parent / "manual_sources.csv"
    rows = pd.DataFrame([{"source": source, "url": url, "date": date, "rating": rating, "text": clean(t)}
                         for t in texts if len(clean(t)) >= MIN_CHARS])
    if rows.empty:
        return []
    manual = pd.read_csv(manual_path) if manual_path.exists() else pd.DataFrame(columns=rows.columns)
    pd.concat([manual, rows], ignore_index=True).drop_duplicates(["source", "text"]).to_csv(manual_path, index=False)
    store = load_store()
    rows["id"] = [make_id(source, t) for t in rows.text]
    rows["fetched_at"] = datetime.now(timezone.utc).date().isoformat()
    new = rows[~rows.id.isin(store.id)].drop_duplicates("id")
    if not new.empty:
        (pd.concat([store, new[COLUMNS]], ignore_index=True) if len(store) else new[COLUMNS]).to_csv(REVIEWS_PATH, index=False)
    return new.id.tolist()


def update(log=print):
    """Fetch every source, append unseen items. Returns number of new items."""
    store = load_store()
    known = set(store.id)
    fetched, now = [], datetime.now(timezone.utc).date().isoformat()
    sources = {"play_store": lambda: fetch_play_store(known), "app_store": fetch_app_store,
               "manual": load_manual}
    yt_key = get_setting("YOUTUBE_API_KEY")
    if yt_key:
        sources["youtube"] = lambda: fetch_youtube(yt_key)
    else:
        log("youtube: skipped (no YOUTUBE_API_KEY)")
    for name, fetch in sources.items():
        try:
            rows = fetch()
            fetched += rows
            log(f"{name}: fetched {len(rows)}")
        except Exception as e:  # one broken source must not stop the others
            log(f"{name}: failed ({type(e).__name__})")

    new = pd.DataFrame(fetched, columns=COLUMNS[1:-1])
    if new.empty:
        return 0
    new["text"] = new.text.map(clean)
    new["id"] = [make_id(s, t) for s, t in zip(new.source, new.text)]
    new["fetched_at"] = now
    new = new[(new.text.str.len() >= MIN_CHARS) & ~new.id.isin(known)].drop_duplicates("id")
    if not new.empty:
        (pd.concat([store, new[COLUMNS]], ignore_index=True) if len(store) else new[COLUMNS]).to_csv(REVIEWS_PATH, index=False)
    log(f"added {len(new)} new items (total {len(store) + len(new)})")
    return len(new)


if __name__ == "__main__":
    update()
