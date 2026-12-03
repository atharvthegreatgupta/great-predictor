import os
import time
import random
import requests
import pandas as pd
from tqdm import tqdm

random.seed(42)
os.makedirs("ml/data", exist_ok=True)
session = requests.Session()

def cf_get(url):
    for _ in range(3):
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200:
                data = r.json()
                if data.get("status") == "OK":
                    return data["result"]
        except Exception:
            pass
        time.sleep(2)
    return None

print("1/3 Fetching active rated users from Codeforces...")
users = cf_get("https://codeforces.com/api/user.ratedList?activeOnly=true")
if not users:
    raise SystemExit("Codeforces API didn't respond. Try running again in a minute.")

# Stratified sampling across 6 skill buckets so our model sees all levels
buckets = {
    "newbie": (800, 1199),
    "pupil": (1200, 1399),
    "specialist": (1400, 1599),
    "expert": (1600, 1899),
    "cm": (1900, 2099),
    "master_plus": (2100, 3500),
}

USERS_PER_BUCKET = 20  # 120 users total (~2 mins runtime)
selected_handles = []

for name, (lo, hi) in buckets.items():
    pool = [u["handle"] for u in users if lo <= u.get("rating", 0) <= hi]
    sample = random.sample(pool, min(USERS_PER_BUCKET, len(pool)))
    selected_handles.extend(sample)

print(f"2/3 Sampled {len(selected_handles)} balanced users. Downloading history...")

submissions_rows = []
ratings_rows = []

for handle in tqdm(selected_handles):
    # Fetch contest rating history
    rating_hist = cf_get(f"https://codeforces.com/api/user.rating?handle={handle}")
    time.sleep(0.35)
    if rating_hist:
        for c in rating_hist:
            ratings_rows.append({
                "handle": handle,
                "timestamp": c["ratingUpdateTimeSeconds"],
                "new_rating": c["newRating"],
            })

    # Fetch last 300 submissions
    subs = cf_get(f"https://codeforces.com/api/user.status?handle={handle}&from=1&count=300")
    time.sleep(0.35)
    if subs:
        for s in subs:
            prob = s.get("problem", {})
            if "rating" not in prob or "verdict" not in s:
                continue  # skip unrated/gym problems
            submissions_rows.append({
                "handle": handle,
                "timestamp": s["creationTimeSeconds"],
                "problem_id": f"{prob.get('contestId', '')}_{prob.get('index', '')}",
                "problem_rating": prob["rating"],
                "tags": "|".join(prob.get("tags", [])),
                "verdict": s["verdict"],
            })

print("3/3 Saving CSV files...")
sub_df = pd.DataFrame(submissions_rows)
rat_df = pd.DataFrame(ratings_rows)

sub_df.to_csv("ml/data/raw_submissions.csv", index=False)
rat_df.to_csv("ml/data/raw_ratings.csv", index=False)

print(f"DONE! Saved {len(sub_df):,} submissions and {len(rat_df):,} rating records.")