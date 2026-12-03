import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def generate_dossier(ml_result: dict, submitted_code: str) -> dict:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "PASTE_YOUR_KEY_HERE":
        return {
            "status": "skipped",
            "executive_summary": "Add your GEMINI_API_KEY in .env to enable AI Dossier & interview questions.",
            "code_observations": [],
            "interview_questions": [],
        }

    client = genai.Client(api_key=api_key)
    code_block = submitted_code.strip() if submitted_code.strip() else "No code submitted."

    prompt = (
        "You are a Senior Staff Engineer reviewing an Online Assessment (OA) integrity report. "
        "Be objective, fair, and never accuse the candidate outright—frame findings as verification signals.\n\n"
        f"ML & Codeforces Telemetry:\n{json.dumps(ml_result, indent=2)}\n\n"
        f"Candidate Submitted OA Code:\n--- CODE START ---\n{code_block}\n--- CODE END ---\n\n"
        "Return ONLY raw JSON (no markdown, no explanation) matching this exact schema:\n"
        '{"executive_summary": "2-3 crisp sentences synthesizing the ML risk score, tag gaps, and code complexity.", '
        '"code_observations": ["Short bullet noting any stylistic or algorithmic pattern vs. candidate history."], '
        '"interview_questions": [{"question": "Specific verification question referencing the code or missing tag.", '
        '"target_concept": "Exact concept being tested", '
        '"what_to_listen_for": "What a genuine author knows vs. someone who copied it."}]}\n'
        "Generate exactly 3 interview_questions."
    )

    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.3),
        )
        raw = resp.text.strip()
        start, end = raw.find("{"), raw.rfind("}")
        data = json.loads(raw[start : end + 1])
        data["status"] = "ok"
        return data
    except Exception as e:
        return {
            "status": "error",
            "executive_summary": f"Gemini call failed: {str(e)}",
            "code_observations": [],
            "interview_questions": [],
        }
