"""Run the capstone in dependency order and write the measured README."""
from importlib.metadata import version
from pathlib import Path
import platform

import part_a
import part_b
import part_c
import part_d

OVERVIEW = """This capstone uses fictional Tata Play subscriber data to demonstrate data quality, churn
classification, segmentation, spend estimation and a support copilot. All LLM experiments
use the supplied mock by default. The original generator and mock are supplied assignment fixtures.
Study_material_AI_ML.pdf informs the analysis. Section 13 covers joins and window functions.
Sections 16 and 23 explain training-only preprocessing and cross-validation. Sections 18 and 24
explain regularization and clustering. The guide's final section on LLM workflows covers
prompt templates, output validation and retrieval grounding."""

REPRODUCE = r"""Run the following from the repository root in PowerShell with Python 3.12.
On macOS or Linux, use `python3.12` and activate with `source .venv/bin/activate`.
The all-MiniLM-L6-v2 embedding model downloads once if absent from the cache.

1. `py -3.12 -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `python -m pip install -r requirements.txt`
4. `python generate_data.py`
5. `python run_project.py`

For individual development, use `python part_a.py`, `python part_b.py`,
`python part_c.py` or `python part_d.py` after generating the upstream inputs.
Part B experiments are editable in the separate `part_b_*.py` files.
Part D components and shared features are in `src/`.
The full run regenerates the files in `data/clean/`, the SQLite database, `outputs/` and this README."""

LIMITATIONS = """- Synthetic behavior and policies cannot establish production accuracy or retention impact.
- A single observation window leaves seasonal and temporal drift untested.
- The mock exercises the client and validation flow. It cannot estimate real-model accuracy or failure rates.
- The revenue priority list uses a historical holdout with known outcomes. A forward evaluation requires a later cohort.
- The embedding threshold is calibrated on 16 questions and has a narrow margin, so more paraphrases and near misses could change it.
- The spend regression learns from stayers. Its estimates for churned subscribers represent hypothetical next-cycle spend."""


def main():
    measured = {}
    for label, run in (("Part A", part_a.run), ("Part B", part_b.run),
                       ("Part C", part_c.run), ("Part D", part_d.run)):
        print(f"Running {label}", flush=True)
        measured[label] = run()

    libraries = ("pandas", "numpy", "scikit-learn", "joblib", "pydantic", "langchain-core",
                 "chromadb", "sentence-transformers", "torch")
    versions = ", ".join(f"{name} {version(name)}" for name in libraries)
    content = {
        "Overview": OVERVIEW,
        "Reproduce": REPRODUCE + f"\n\nVerified with Python {platform.python_version()} and {versions}.",
        **measured,
        "Limitations and Next Steps": LIMITATIONS,
    }
    readme = Path("README.md")
    readme.write_text("\n\n".join(f"# {heading}\n\n{body}" for heading, body in content.items()) + "\n",
                      encoding="utf-8")
    print("Generated README.md and all required outputs.")


if __name__ == "__main__":
    main()

