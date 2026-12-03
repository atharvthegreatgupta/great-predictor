from bisect import bisect_right
from collections import defaultdict, deque
import pandas as pd

print("Loading raw CSVs...")
subs = pd.read_csv("ml/data/raw_submissions.csv")
rats = pd.read_csv("ml/data/raw_ratings.csv")
subs["tags"] = subs["tags"].fillna("")

# 1. Collapse multiple submissions on the same problem into 1 attempt per (handle, problem_id)
subs["is_ok"] = (subs["verdict"] == "OK").astype(int)
attempts = (
    subs.groupby(["handle", "problem_id"], as_index=False)
    .agg(
        timestamp=("timestamp", "min"),
        problem_rating=("problem_rating", "first"),
        tags=("tags", "first"),
        solved=("is_ok", "max"),
    )
    .sort_values(["handle", "timestamp"])
)

# 2. Index each user's contest rating history for fast time-travel lookup
ratings_map = {}
for handle, grp in rats.sort_values("timestamp").groupby("handle"):
    ratings_map[handle] = (grp["timestamp"].tolist(), grp["new_rating"].tolist())

# 3. Walk chronologically per user to build leakage-free snapshot features
rows = []
THIRTY_DAYS = 30 * 86400

for handle, grp in attempts.groupby("handle"):
    r_times, r_vals = ratings_map.get(handle, ([], []))

    total_att = 0
    total_sol = 0
    max_sol_rating = 800
    tag_att = defaultdict(int)
    tag_sol = defaultdict(int)
    tag_max_rating = defaultdict(lambda: 800)
    recent_sol_times = deque()

    for row in grp.itertuples(index=False):
        ts = row.timestamp
        p_rating = int(row.problem_rating)
        tags = [t for t in row.tags.split("|") if t]

        # Evict solves older than 30 days
        while recent_sol_times and recent_sol_times[0] < ts - THIRTY_DAYS:
            recent_sol_times.popleft()

        # Look up user's exact rating BEFORE this attempt
        idx = bisect_right(r_times, ts) - 1
        user_rating = r_vals[idx] if idx >= 0 else 1000

        # Record features ONLY if user already has at least 5 prior attempts
        if total_att >= 5:
            if tags:
                avg_tag_sol = sum(tag_sol[t] for t in tags) / len(tags)
                avg_tag_rate = sum(tag_sol[t] / (tag_att[t] + 1) for t in tags) / len(tags)
                best_tag_rating = max(tag_max_rating[t] for t in tags)
            else:
                avg_tag_sol, avg_tag_rate, best_tag_rating = 0.0, 0.0, 800

            rows.append({
                "handle": handle,
                "timestamp": ts,
                "user_rating": user_rating,
                "problem_rating": p_rating,
                "rating_diff": p_rating - user_rating,
                "total_attempted": total_att,
                "total_solved": total_sol,
                "overall_solve_rate": total_sol / (total_att + 1),
                "max_rating_solved": max_sol_rating,
                "gap_to_max_solved": p_rating - max_sol_rating,
                "avg_tag_solved": avg_tag_sol,
                "avg_tag_solve_rate": avg_tag_rate,
                "tag_max_rating": best_tag_rating,
                "gap_to_tag_max": p_rating - best_tag_rating,
                "recent_30d_solved": len(recent_sol_times),
                "num_tags": len(tags),
                "solved": int(row.solved),
            })

        # Update user's history AFTER recording the snapshot
        total_att += 1
        for t in tags:
            tag_att[t] += 1

        if row.solved == 1:
            total_sol += 1
            if p_rating > max_sol_rating:
                max_sol_rating = p_rating
            recent_sol_times.append(ts)
            for t in tags:
                tag_sol[t] += 1
                if p_rating > tag_max_rating[t]:
                    tag_max_rating[t] = p_rating

feat_df = pd.DataFrame(rows)
feat_df.to_csv("ml/data/features.csv", index=False)
print(f"DONE! Built {len(feat_df):,} training rows | Solve rate: {feat_df['solved'].mean():.1%}")
