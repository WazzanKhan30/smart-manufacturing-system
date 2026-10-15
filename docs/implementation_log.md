# Implementation Log

## Phase 0 - Requirements (done)
- OS: Windows 11 Home (build 26100), PowerShell
- CPU: Intel i5-8250U, RAM: ~8 GB, GPU: Intel UHD 620 (integrated, no CUDA)
- Storage: project on D: (224 GB free); C: has ~51 GB free
- Budget: free/local only
- Decisions: no local LLM as foundation; deterministic core + retrieval-grounded
  recommendations; optional free-tier LLM layer decided in Phase 9.

## Phase 1 - Environment (in progress)
- Python version: 3.12.1
- VS Code version: 1.141.0
- Git version: 2.55.0.windows.5
## Phase 2 - Scaffolding and AI4I download (done)
- Dataset: data/raw/ai4i2020.csv, 10000 rows, 14 columns, 509.8 KB
- Columns: UDI, Product ID, Type, Air temperature [K], Process temperature [K],
  Rotational speed [rpm], Torque [Nm], Tool wear [min], Machine failure,
  TWF, HDF, PWF, OSF, RNF
  ## Phase 5 - SHAP explainability (done)
- shap 0.53.0, TreeExplainer on the saved LightGBM model (log-odds units)
- Verified: base + sum(SHAP) matches raw margin (max diff 6e-14); sigmoid matches risk score
- Global mean |SHAP|: Tool wear 0.92, Torque 0.86, Air temp 0.72, Rpm 0.70, Process temp 0.61, Type 0.18
- Single-row explanation latency: median 39 ms, p95 47 ms (single laptop)
- Caveat: SHAP shows model reliance, not physical causation; data is synthetic