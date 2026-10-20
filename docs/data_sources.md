# Data Sources

## AI4I 2020 Predictive Maintenance Dataset
- Source: UCI Machine Learning Repository
- URL: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- DOI: 10.24432/C5HS5C
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Nature: SYNTHETIC data (stated on the UCI page), not measurements from a real factory
- Instances: 10,000 (verified locally with scripts/verify_data.py)
- Columns: 14 (verified locally; see docs/implementation_log.md)
- Stored locally at: data/raw/ai4i2020.csv (not committed to Git)
- Citation (copied from the UCI CITE button on 
10-10-2026):
 AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C.
 
## NASA C-MAPSS Turbofan Engine Degradation Simulation
- Source: NASA Prognostics Center of Excellence (PCoE) Data Set Repository
- URL: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- Nature: SIMULATED turbofan engine data (not factory machinery, not real engines)
- Download: 6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip (11.9 MB per browser)
- Stored locally at: data/raw/cmapss_extracted/ (not committed to Git)
- Citation: A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set",
  NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
- Licence: not stated on the page I was shown. Check the repository's terms before redistributing.