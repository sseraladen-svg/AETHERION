"""Write the trained weights and measured results for the web console. Run from the repo root."""
import base64
import json
from pathlib import Path

import torch

models = {}
for name in ("brain", "memory", "no_memory"):
    state = torch.load(f"models/{name}.pt", weights_only=True)
    models[name] = {k: {"shape": list(v.shape), "data": base64.b64encode(v.numpy().astype("float32").tobytes()).decode()}
                    for k, v in state.items()}
Path("interface/weights.json").write_text(json.dumps(models))
results = [{k: r.get(k) for k in ("name", "method", "baseline", "diff", "fresh_diff", "verdict")}
           for r in json.loads(Path("docs/results.json").read_text())]
Path("interface/results.json").write_text(json.dumps(results))
