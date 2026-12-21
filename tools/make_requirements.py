"""Write requirements-ingest.txt, requirements-agents.txt and requirements-train.txt from the
versions installed in THIS virtual environment (the versions that already work for you).

   python tools/make_requirements.py

torch is not pinned: the training workflow installs the CPU build of PyTorch separately."""
from importlib.metadata import PackageNotFoundError, version

INGEST = ["requests", "pandas", "numpy", "python-dotenv", "deltalake", "hopsworks[python]"]
AGENTS = INGEST + ["scikit-learn", "joblib", "scipy", "langgraph"]
TRAIN = AGENTS + ["statsmodels"]


def pin(spec):
    name = spec.split("[")[0]
    try:
        return f"{spec}=={version(name)}"
    except PackageNotFoundError:
        print(f"  WARNING: {name} is not installed in this environment; skipped")
        return None


for fname, pkgs in [("requirements-ingest.txt", INGEST), ("requirements-agents.txt", AGENTS),
                    ("requirements-train.txt", TRAIN)]:
    lines = [p for p in map(pin, pkgs) if p]
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {fname}: {len(lines)} packages")
    for line in lines:
        print("   ", line)
