# IMS test 2 findings (real lab run-to-failure, one rig)

## Setup
- 984 snapshots, 10 min apart, 20,480 samples at 20 kHz, 4 channels (bearing k = channel k)
- Readme: outer race failure in bearing 1 at the end of the test; shaft 2000 RPM (33.3 Hz)
- Papers report BPFO 236 Hz for the ZA-2115 geometry (see data_sources.md)

## Phase 7a/7b: Isolation Forest on time and band-power features
- Bearing 1 alarmed 46-75 h before the end in all 9 settings, but healthy bearings 2-4 also alarmed in all 9.
- Alarm timing depended strongly on untuned choices (training window, quantile).
- Conclusion: not a reliable detector.

## Phase 7c: envelope spectrum at the outer-race frequency
- Raw spectrum, bearing 1: peak near 231 Hz about 12x stronger late than early (amplitude 0.00062 -> 0.00718).
- Envelope spectrum, late snapshot: sharp peak at 231.4 Hz in all three bands (ratio 19.5-24.5), with peaks near 2x and 3x.
- Observed peak is at 231.4 Hz, not 236 Hz. Cause not established (possible speed difference, untested).
- Over all snapshots (window 225-240 Hz, threshold 10, 5 consecutive):
  - 2000-5000 Hz: bearing 1 alarms 71.8 h before end; bearings 2 and 4 alarm at 12.2 h and 9.7 h; bearing 3 none.
  - 5000-9000 Hz: bearing 1 alarms 58.2 h before end; bearings 2-4 do not alarm.
  - 500-2000 Hz: all four bearings rise late and alarm; band is not specific to bearing 1.
- In the last ~10 hours all bearings rise in all bands.

## Limits
- One run, one rig, one failed bearing; nothing here generalises to other machines.
- Window and threshold were chosen after seeing bearing 1's data, so results favour bearing 1 by construction.
- Healthy bearings act only as a control; no labelled healthy-vs-faulty snapshots exist.
- Open question: whether the healthy bearings' late peaks come from bearing 1's fault travelling through the rig.