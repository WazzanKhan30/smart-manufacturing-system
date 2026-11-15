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


## IMS Bearing Dataset (NASA Open Data Portal)
- Source: NASA Open Data Portal, "IMS Bearings"
- URL: https://data.nasa.gov/dataset/ims-bearings
- Provider: Center for Intelligent Maintenance Systems (IMS), University of Cincinnati
- Nature: REAL run-to-failure vibration data from a laboratory test rig (not an industrial plant)
- Download: IMS.zip, 1,061,902,801 bytes, containing 1st_test.rar, 2nd_test.rar, 3rd_test.rar
- Stored locally at: data/raw/ims/ (not committed to Git)
- Test 2 extracted: 984 files, 544,618,480 bytes (verified with 7-Zip)
- Licence/terms: NASA page lists license field as https://www.usa.gov/government-works (not read by me; verify before redistribution)
- Rig facts (readme): 2000 RPM constant, 6000 lbs radial load, Rexnord ZA-2115 bearings; sets 2 and 3 use one accelerometer per bearing
- Citation: take it from the page or the readme PDF; do not invent one.

### IMS bearing geometry and fault frequencies (Rexnord ZA-2115)
- Rollers per row: 16; pitch diameter 2.815 in (71.5 mm); roller diameter 0.331 in (8.4 mm); contact angle 15.17 deg
  Source: EUSIPCO 2018 paper, https://new.eurasip.org/Proceedings/Eusipco/Eusipco2018/papers/1570439411.pdf
- Shaft speed 2000 RPM = 33.3 Hz (IMS readme)
- Fault frequencies reported: BPFO 236 Hz, BPFI 297 Hz, BSF x2 278 Hz
  Source: arXiv 1910.13764, https://arxiv.org/pdf/1910.13764
- My own check with the standard formulas: BPFO about 236.4 Hz, BPFI about 296.9 Hz (match);
  BSF x2 about 280 Hz (differs slightly from 278 Hz, cause not established)
- Note: these come from papers that analysed the dataset, not from the manufacturer datasheet


## Knowledge-base documents (RAG)
Stored locally at data/raw/manuals/ (not committed to Git).

1. Gwiazda A., Topolska S., Rakowska W. "Analysis of defects arising during exploitating of elements of rolling bearings."
   IOP Conf. Series: Materials Science and Engineering 1182 (2021) 012028. DOI 10.1088/1757-899X/1182/1/012028
   Licence: Creative Commons Attribution 3.0. Further distribution must maintain attribution to the author(s),
   title, journal citation and DOI.
2. Matania O., Bachar L., Bechhoefer E., Bortman J. "Signal Processing for the Condition-Based Maintenance of
   Rotating Machines via Vibration Analysis: A Tutorial." Sensors 24(2), 454 (2024). DOI 10.3390/s24020454
   Licence: Creative Commons Attribution (CC BY 4.0), open access, MDPI.
3. Hou X., Liu Y., Li T., Liu C., Zhang Z., Tao C. "Root Cause Failure Analysis of Deep-Groove Ball Bearing Used in a
   Governor." Applied Sciences 2022, 12, 9658.
   Licence: Creative Commons Attribution (CC BY 4.0), open access, MDPI.
- Scope: general literature on bearing defects, lubrication and vibration analysis. Paper 3 concerns one specific
  aeroengine governor bearing. None of these is a manual for a specific machine model.