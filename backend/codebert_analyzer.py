import os
import numpy as np

HUMAN_CP_ANCHORS = [
    "#include <bits/stdc++.h>\nusing namespace std;\nusing ll = long long;\nint main(){ios::sync_with_stdio(0);cin.tie(0);int n;cin>>n;vector<ll> a(n);for(int i=0;i<n;i++)cin>>a[i];sort(a.begin(),a.end());cout<<a[n-1]-a[0]<<'\\n';}",
    "#include <bits/stdc++.h>\nusing namespace std;\nint dp[2005][2005];\nint main(){int n,m;cin>>n>>m;vector<int> w(n),v(n);for(int i=0;i<n;i++)cin>>w[i]>>v[i];for(int i=1;i<=n;i++)for(int j=0;j<=m;j++){dp[i][j]=dp[i-1][j];if(j>=w[i-1])dp[i][j]=max(dp[i][j],dp[i-1][j-w[i-1]]+v[i-1]);}cout<<dp[n][m]<<'\\n';}",
    "import sys\ninput=sys.stdin.readline\nn,m=map(int,input().split())\ng=[[] for _ in range(n+1)]\nfor _ in range(m):\n    u,v=map(int,input().split())\n    g[u].append(v);g[v].append(u)\nvis=[0]*(n+1)\nq=[1];vis[1]=1\nfor u in q:\n    for v in g[u]:\n        if not vis[v]:vis[v]=1;q.append(v)\nprint(len(q))",
]

LLM_STYLE_ANCHORS = [
    "#include <iostream>\n#include <vector>\n#include <queue>\n#include <limits>\n\n// Function to compute the shortest paths from a source node using Dijkstra's algorithm\nstd::vector<long long> computeShortestPaths(int numNodes, const std::vector<std::vector<std::pair<int, int>>>& adjacencyList, int startNode) {\n    const long long INFINITY_DIST = std::numeric_limits<long long>::max();\n    std::vector<long long> distances(numNodes, INFINITY_DIST);\n    distances[startNode] = 0;\n    // Min-heap priority queue storing {distance, node}\n    std::priority_queue<std::pair<long long, int>, std::vector<std::pair<long long, int>>, std::greater<>> minHeap;\n    minHeap.push({0, startNode});\n    while (!minHeap.empty()) {\n        auto [currentDist, currentNode] = minHeap.top();\n        minHeap.pop();\n        if (currentDist > distances[currentNode]) continue;\n        for (const auto& [neighbor, weight] : adjacencyList[currentNode]) {\n            if (distances[currentNode] + weight < distances[neighbor]) {\n                distances[neighbor] = distances[currentNode] + weight;\n                minHeap.push({distances[neighbor], neighbor});\n            }\n        }\n    }\n    return distances;\n}",
    "from typing import List\n\ndef solve_knapsack_problem(weights: List[int], values: List[int], capacity: int) -> int:\n    \"\"\"\n    Computes the maximum achievable value within the given weight capacity\n    using bottom-up dynamic programming.\n    \"\"\"\n    num_items = len(weights)\n    # Initialize DP table with zeros\n    dp_table = [0] * (capacity + 1)\n    for item_idx in range(num_items):\n        current_weight = weights[item_idx]\n        current_value = values[item_idx]\n        # Traverse backwards to ensure each item is used at most once\n        for remaining_cap in range(capacity, current_weight - 1, -1):\n            dp_table[remaining_cap] = max(\n                dp_table[remaining_cap],\n                dp_table[remaining_cap - current_weight] + current_value,\n            )\n    return dp_table[capacity]",
    "// Step 1: Read input dimensions and initialize the graph representation\n#include <iostream>\n#include <vector>\n\nclass GraphSolver {\npublic:\n    // Depth-First Search helper to traverse connected components\n    void performDFS(int currentVertex, const std::vector<std::vector<int>>& graph, std::vector<bool>& visited) {\n        visited[currentVertex] = true;\n        for (int adjacentVertex : graph[currentVertex]) {\n            if (!visited[adjacentVertex]) {\n                performDFS(adjacentVertex, graph, visited);\n            }\n        }\n    }\n};",
]

try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

USE_LOCAL_CODEBERT = HAS_TORCH and os.getenv("USE_CLOUD_EMBEDDINGS", "false").lower() != "true"
MODEL_NAME = "microsoft/codebert-base" if USE_LOCAL_CODEBERT else "gemini-embedding-001"

_state = {
    "ready": False,
    "tokenizer": None,
    "model": None,
    "client": None,
    "human_proto": None,
    "llm_proto": None,
}


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-9)


def _embed(code_list: list[str]) -> np.ndarray:
    if USE_LOCAL_CODEBERT:
        inputs = _state["tokenizer"](
            code_list, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        with torch.no_grad():
            outputs = _state["model"](**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return F.normalize(pooled, p=2, dim=-1).cpu().numpy()
    else:
        from google.genai import types
        res = _state["client"].models.embed_content(
            model="gemini-embedding-001",
            contents=code_list,
            config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
        )
        mat = np.asarray([e.values for e in res.embeddings], dtype=np.float32)
        return _l2_normalize(mat)


def _ensure_loaded():
    if _state["ready"]:
        return
    if USE_LOCAL_CODEBERT:
        _state["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_NAME)
        _state["model"] = AutoModel.from_pretrained(MODEL_NAME)
        _state["model"].eval()
    else:
        from google import genai
        _state["client"] = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    _state["human_proto"] = _l2_normalize(_embed(HUMAN_CP_ANCHORS).mean(axis=0, keepdims=True))
    _state["llm_proto"] = _l2_normalize(_embed(LLM_STYLE_ANCHORS).mean(axis=0, keepdims=True))
    _state["ready"] = True


def analyze_code_stylometry(submitted_code: str) -> dict:
    code = (submitted_code or "").strip()
    if len(code) < 20:
        return {
            "status": "no_code",
            "model": MODEL_NAME,
            "ai_style_probability": None,
            "human_cp_similarity": None,
            "llm_style_similarity": None,
            "signal": "NO_CODE_SUBMITTED",
        }

    _ensure_loaded()
    emb = _embed([code])
    sim_human = float((emb @ _state["human_proto"].T).item())
    sim_llm = float((emb @ _state["llm_proto"].T).item())

    temp = 0.015 if USE_LOCAL_CODEBERT else 0.025
    logits = np.array([sim_llm / temp, sim_human / temp], dtype=np.float64)
    logits -= logits.max()
    probs = np.exp(logits) / np.exp(logits).sum()
    ai_prob = round(float(probs[0]) * 100.0, 1)

    if ai_prob >= 65.0:
        signal = "LLM_LIKE_STYLE"
    elif ai_prob >= 40.0:
        signal = "MIXED_STYLE"
    else:
        signal = "HUMAN_CP_STYLE"

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "ai_style_probability": ai_prob,
        "human_cp_similarity": round(sim_human, 4),
        "llm_style_similarity": round(sim_llm, 4),
        "signal": signal,
    }
