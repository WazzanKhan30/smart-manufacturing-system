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
## Phase 6 - C-MAPSS FD001 RUL (6a, 6b done)
- Data: simulated turbofan, 100 train / 100 test engines; 6 constant sensors + s_6 dropped
- Features: past-only rolling mean/std (5, 15), 10-cycle diff, cycle (85 features); leakage guard passed
- Validation: GroupKFold by engine, cuts with true RUL 7..145 (first protocol allowed up to ~330 and was corrected)
- Cap comparison CV RMSE: none 28.8, 125 20.6, 150 22.7; chosen 125
- Test (100 engines, scored once with chosen cap): RMSE 18.23, MAE 13.30, NASA 582; CI 15.5-21.0
- Caveats: FD001 only; protocol changed after first test look; simulation, not factory datav
## Phase 6c - RUL model saved (done)
- Saved models/rul_lightgbm_fd001.joblib (582 KB, cap 125, trained on 100 FD001 engines)
- Loader src/prediction/rul_model.py takes one engine's history, flags histories < 30 cycles
- Reload test on 100 test engines: RMSE 18.23, MAE 13.30, NASA 582 (matches 6b)
- Input validation: missing column, multiple engines, unordered cycles all rejected
- Caveat: predictions cannot exceed 125; FD001 only; simulated turbofan data
## Phase 7a - IMS test 2 baseline (done)
- Data: IMS test 2 (real lab run-to-failure), 984 snapshots, 10 min apart, 20,480 samples x 4 channels, bearing 1 outer-race failure at end (readme)
- Features: 17 per bearing (time-domain + 8 band-power fractions of Nyquist + centroid), 68 total; 0 files rejected
- Baseline: per-bearing Isolation Forest, trained on first 200 snapshots, threshold = 99th percentile, alarm after 5 consecutive exceedances
- Result: bearing 1 alarmed 55.3 h before end, but healthy bearings 2-4 also alarmed (26.7 h, 17.8 h, 43.7 h before end)
- Caveats: one run, one rig, no per-snapshot labels; healthy window, quantile and run length untuned
## Phase 7b - IMS sensitivity (done)
- Swept training window (100/200/400) x quantile (0.95/0.99/0.999)
- Bearing 1 first alarm 46-75 h before end in all settings; healthy bearings 2-4 also alarmed in all 9 settings (as late as 1.5 h at q=0.999)
- Common-mode: all four scores rose; bearing 1 excess over the others only +0.04
- Spectrum (20 kHz): bearing 1 centroid 3053->3594 Hz; bearings 2-4 fell; descriptive, one run
- Conclusion: baseline fragile, not validated as a detector

## Phase 7b - IMS sensitivity (done)
- Swept training window (100/200/400) x quantile (0.95/0.99/0.999)
- Bearing 1 first alarm 46-75 h before end in all settings; healthy bearings 2-4 also alarmed in all 9 settings
- Common mode: all four scores rose; bearing 1 excess over the others only +0.04
- Spectrum (20 kHz): bearing 1 centroid 3053->3594 Hz; bearings 2-4 fell; descriptive, one run
- Conclusion: Isolation Forest baseline is fragile, not validated as a detector

## Phase 7 - IMS bearing analysis (done)
- Data: IMS test 2 (real lab run-to-failure), 984 snapshots, bearing 1 outer-race failure at end
- 7a/7b: Isolation Forest baseline on time and band features; healthy bearings also alarmed in all 9 settings, so not reliable
- 7c: envelope spectrum at the outer-race frequency (observed peak 231.4 Hz; papers say 236 Hz)
- Combined rule (2000-5000 and 5000-9000 Hz both above ratio 10, 5 consecutive snapshots): bearing 1 alarms 58.2 h before end, bearings 2-4 no alarm
- Saved: src/prediction/bearing_health.py (scorer, 47 ms median per snapshot), src/features/envelope.py
- Caveats: one run, one rig; window, threshold and bands chosen after seeing that run; not validated elsewhere

## Phase 8 - RAG knowledge base (done, evidence-only)
- Sources: 3 open-access papers (CC BY 3.0 / 4.0), recorded with licences in data_sources.md; PDFs kept out of Git
- Pipeline: pypdf extraction (PDF page numbers), header and reference-list removal, 110-word chunks (max 230 tokens, limit 256), all-MiniLM-L6-v2 embeddings, FAISS exact index, 225 chunks
- Hand-checked test set: 19 questions (12 answerable, 7 not). Expected page in top 1/3/5: 10/12, 12/12, 12/12 (MRR 0.917, one run). Small set; expected pages for q01-q04 were drafted from retriever output
- Unanswerable questions: similarity scores overlap with answerable ones (near-miss q17 scored 0.670), so no score cutoff works; the unknown-terms check caught 6 of 7 but flagged 3 of 12 answerable ones; only the off-topic cake question is rejected outright
- Design: evidence-only (verbatim passages, source, PDF page, licence), no generated text; closest passages always carry a warning to read before relying
- Known limits: sentence ranking can miss the best passage (q05); PDF text has residual spacing noise; no check of whether a passage answers the question