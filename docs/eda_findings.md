# EDA Findings: AI4I 2020

- Rows: 10,000. Columns: 14. No missing values. No duplicate rows, UDI or Product ID.
- Target `Machine failure`: 9,661 normal, 339 failures (3.39%). Strongly imbalanced.
- Failure modes: TWF 46, HDF 115, PWF 95, OSF 98, RNF 19.
- Leakage check: 330 rows have failure=1 with a mode flag. 18 rows have failure=0 with a
  mode flag. 9 rows have failure=1 with no mode flag. Total inconsistencies: 27 (0.27%).
  Cause not yet established. Rows are retained.
- Decision: TWF, HDF, PWF, OSF, RNF, UDI and Product ID are excluded from model inputs.
- Failure rate by Type: L 3.92% (6,000 rows), M 2.77% (2,997), H 2.09% (1,003).
  H has about 21 failures, so its rate is statistically noisy.
- Data is SYNTHETIC (UCI description). Findings are not evidence about real factories.
- Implications: use stratified splits, PR-AUC/recall/F1 (not accuracy), report uncertainty.