"""Create a versioned, self-contained production bundle from the trained model."""

from datetime import datetime, timezone
from pathlib import Path
import json
import shutil

import joblib
import sklearn


ROOT = Path(__file__).parent
PROJECT = ROOT.parent
SOURCE = PROJECT / "banking_intent_model.joblib"
OUTPUT = PROJECT / "production" / "banking_intent_model_v1"

if not SOURCE.exists():
    raise FileNotFoundError("Train the model before exporting it.")

artifact = joblib.load(SOURCE)
if set(artifact) != {"model", "intent_to_agent"}:
    raise ValueError("Unexpected artifact format")

OUTPUT.mkdir(parents=True, exist_ok=True)
shutil.copy2(SOURCE, OUTPUT / "model.joblib")

mapping = artifact["intent_to_agent"]
(OUTPUT / "intent_to_agent.json").write_text(
    json.dumps(mapping, indent=2, sort_keys=True), encoding="utf-8"
)

manifest = {
    "name": "banking-intent-classifier",
    "version": "1.0.0",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "artifact": "model.joblib",
    "input": {"field": "text", "type": "string"},
    "output": {"fields": ["intent", "agent"]},
    "intent_count": len(mapping),
    "python_dependencies": {"scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
}
(OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

(OUTPUT / "requirements.txt").write_text(
    f"scikit-learn=={sklearn.__version__}\njoblib=={joblib.__version__}\n", encoding="utf-8"
)
(OUTPUT / "predict.py").write_text(
    '''import json\nimport sys\nfrom pathlib import Path\nimport joblib\n\nROOT = Path(__file__).parent\nartifact = joblib.load(ROOT / "model.joblib")\n\ndef predict(text: str) -> dict:\n    intent = artifact["model"].predict([text])[0]\n    return {"intent": intent, "agent": artifact["intent_to_agent"][intent]}\n\nif __name__ == "__main__":\n    text = " ".join(sys.argv[1:]).strip()\n    if not text:\n        raise SystemExit("Usage: python predict.py <customer message>")\n    print(json.dumps(predict(text)))\n''',
    encoding="utf-8",
)
(OUTPUT / "README.md").write_text(
    "# Banking intent model\n\n"
    "Run `pip install -r requirements.txt`, then:\n\n"
    "```powershell\npython predict.py \"My top up was reversed after it succeeded\"\n```\n\n"
    "The command emits JSON with `intent` and `agent`.\n",
    encoding="utf-8",
)
print(OUTPUT)
