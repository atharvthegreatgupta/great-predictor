import time
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
import requests
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.ai_copilot import generate_dossier
from backend.codebert_analyzer import analyze_code_stylometry

app = FastAPI(title="OA Integrity & Skill Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

artifact = joblib.load("ml/artifacts/lgbm_model.joblib")
model = artifact["model"]
FEATURE_COLS = artifact["features"]
explainer = shap.TreeExplainer(model)


class AnalyzeRequest(BaseModel):
    handle: str
    problem_rating: int
    tags: list[str]
    submitted_code: str = ""


def fetch_cf_profile(handle: str):
    info_res = requests.get(
        f"https://codeforces.com/api/user.info?handles={handle}", timeout=10
    ).json()
    if info_res.get("status") != "OK":
        raise HTTPException(status_code=404, detail=f"Codeforces handle '{handle}' not found.")
    user_info = info_res["result"][0]

    subs_res = requests.get(
        f"https://codeforces.com/api/user.status?handle={handle}&from=1&count=500", timeout=15
    ).json()
    if subs_res.get("status") != "OK":
        raise HTTPException(status_code=502, detail="Could not fetch submissions from Codeforces.")

    return user_info, subs_res["result"]


@app.get("/")
def health():
    return {"status": "ok", "model": "LightGBM + CodeBERT + SHAP + Gemini Copilot"}


@app.post("/analyze")
def analyze_candidate(req: AnalyzeRequest):
    user_info, subs = fetch_cf_profile(req.handle.strip())
    user_rating = int(user_info.get("rating", 1000))
    now = time.time()
    thirty_days_ago = now - 30 * 86400

    problems = {}
    for s in subs:
        prob = s.get("problem", {})
        if "rating" not in prob:
            continue
        pid = f"{prob.get('contestId', '')}_{prob.get('index', '')}"
        is_ok = s.get("verdict") == "OK"
        ts = s.get("creationTimeSeconds", 0)
        if pid not in problems:
            problems[pid] = {
                "rating": int(prob["rating"]),
                "tags": prob.get("tags", []),
                "solved": is_ok,
                "latest_ok_ts": ts if is_ok else 0,
            }
        else:
            if is_ok:
                problems[pid]["solved"] = True
                problems[pid]["latest_ok_ts"] = max(problems[pid]["latest_ok_ts"], ts)

    total_att = len(problems)
    total_sol = sum(1 for p in problems.values() if p["solved"])
    max_sol_rating = max((p["rating"] for p in problems.values() if p["solved"]), default=800)
    recent_30d = sum(1 for p in problems.values() if p["solved"] and p["latest_ok_ts"] >= thirty_days_ago)

    tag_att = defaultdict(int)
    tag_sol = defaultdict(int)
    tag_max = defaultdict(lambda: 800)
    for p in problems.values():
        for t in p["tags"]:
            tag_att[t] += 1
            if p["solved"]:
                tag_sol[t] += 1
                if p["rating"] > tag_max[t]:
                    tag_max[t] = p["rating"]

    tags = [t.strip().lower() for t in req.tags if t.strip()]
    if tags:
        avg_tag_sol = sum(tag_sol[t] for t in tags) / len(tags)
        avg_tag_rate = sum(tag_sol[t] / (tag_att[t] + 1) for t in tags) / len(tags)
        best_tag_rating = max(tag_max[t] for t in tags)
    else:
        avg_tag_sol, avg_tag_rate, best_tag_rating = 0.0, 0.0, 800

    features = {
        "user_rating": user_rating,
        "problem_rating": req.problem_rating,
        "rating_diff": req.problem_rating - user_rating,
        "total_attempted": total_att,
        "total_solved": total_sol,
        "overall_solve_rate": total_sol / (total_att + 1),
        "max_rating_solved": max_sol_rating,
        "gap_to_max_solved": req.problem_rating - max_sol_rating,
        "avg_tag_solved": avg_tag_sol,
        "avg_tag_solve_rate": avg_tag_rate,
        "tag_max_rating": best_tag_rating,
        "gap_to_tag_max": req.problem_rating - best_tag_rating,
        "recent_30d_solved": recent_30d,
        "num_tags": len(tags),
    }

    X_df = pd.DataFrame([features])[FEATURE_COLS]
    solve_prob = float(model.predict_proba(X_df)[0, 1])

    activity_conf = min(1.0, total_sol / 40.0)
    recency_conf = 1.0 if recent_30d >= 5 else (0.7 if recent_30d >= 1 else 0.4)
    profile_confidence = round(activity_conf * recency_conf, 2)

    raw_improbability = (1.0 - solve_prob) * 100.0
    risk_score = round(raw_improbability * profile_confidence, 1)

    if profile_confidence < 0.35:
        verdict = "INSUFFICIENT_DATA"
    elif risk_score >= 45:
        verdict = "HIGH_ANOMALY"
    elif risk_score >= 20:
        verdict = "MODERATE_ANOMALY"
    else:
        verdict = "NORMAL"

    sv = explainer.shap_values(X_df)
    if isinstance(sv, list):
        sv = sv[1]
    sv_row = np.asarray(sv).reshape(-1)
    shap_drivers = sorted(
        [{"feature": f, "value": round(float(features[f]), 2), "impact": round(float(v), 3)}
         for f, v in zip(FEATURE_COLS, sv_row)],
        key=lambda x: abs(x["impact"]),
        reverse=True,
    )[:6]

    tag_breakdown = [
        {"tag": t, "solved": tag_sol[t], "max_rating": tag_max[t], "oa_rating": req.problem_rating}
        for t in tags
    ]

    ml_result = {
        "handle": req.handle,
        "user_rating": user_rating,
        "rank": user_info.get("rank", "unrated"),
        "solve_probability": round(solve_prob * 100, 1),
        "profile_confidence": round(profile_confidence * 100, 1),
        "anomaly_risk_score": risk_score,
        "verdict": verdict,
        "shap_drivers": shap_drivers,
        "tag_breakdown": tag_breakdown,
        "codebert_analysis": analyze_code_stylometry(req.submitted_code),
    }

    ml_result["ai_dossier"] = generate_dossier(ml_result, req.submitted_code)
    return ml_result
