"""Phase 1 environment check.

Run from the project root with the virtual environment active:
    python scripts\\check_environment.py
"""
from __future__ import annotations

import importlib
import sys

MIN_PYTHON = (3, 10)

# (import name, label shown in the report)
REQUIRED_PACKAGES = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("sklearn", "scikit-learn"),
    ("jupyter_core", "jupyter-core"),
    ("ipykernel", "ipykernel"),
]


def in_virtualenv() -> bool:
    """True when Python is running inside a virtual environment."""
    return sys.prefix != sys.base_prefix


def check_python() -> bool:
    ok = sys.version_info >= MIN_PYTHON
    print(f"Python version : {sys.version.split()[0]} ({'OK' if ok else 'TOO OLD'})")
    print(f"Interpreter    : {sys.executable}")
    venv_ok = in_virtualenv()
    print(f"In virtual env : {'YES' if venv_ok else 'NO - activate .venv first'}")
    return ok and venv_ok


def check_packages() -> bool:
    all_ok = True
    for import_name, label in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "unknown")
            print(f"  [OK]      {label:<14} {version}")
        except ImportError as exc:
            all_ok = False
            print(f"  [MISSING] {label:<14} ({exc})")
    return all_ok


def smoke_test() -> bool:
    """Tiny end-to-end test: pandas DataFrame -> scikit-learn model."""
    try:
        import pandas as pd
        from sklearn.linear_model import LogisticRegression

        df = pd.DataFrame(
            {"temperature": [290, 295, 300, 310, 320, 330], "failure": [0, 0, 0, 1, 1, 1]}
        )
        model = LogisticRegression().fit(df[["temperature"]], df["failure"])
        prediction = int(model.predict(pd.DataFrame({"temperature": [325]}))[0])
        print(f"  Smoke test prediction for temperature=325: {prediction} (expected 1)")
        return prediction == 1
    except Exception as exc:  # report any failure clearly
        print(f"  Smoke test FAILED: {exc}")
        return False


def main() -> int:
    print("=== Python ===")
    python_ok = check_python()
    print("\n=== Packages ===")
    packages_ok = check_packages()
    print("\n=== Smoke test ===")
    smoke_ok = smoke_test() if packages_ok else False

    print("\n=== Result ===")
    if python_ok and packages_ok and smoke_ok:
        print("ALL CHECKS PASSED")
        return 0
    print("SOME CHECKS FAILED - see messages above")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())