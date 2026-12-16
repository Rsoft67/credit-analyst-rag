"""Copy eval/results.md into README.md between the RESULTS markers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

readme = (ROOT / "README.md").read_text(encoding="utf-8")
results = (ROOT / "eval" / "results.md").read_text(encoding="utf-8").strip()
before, rest = readme.split(START, 1)
_, after = rest.split(END, 1)
(ROOT / "README.md").write_text(f"{before}{START}\n{results}\n{END}{after}", encoding="utf-8")
print("README updated")
