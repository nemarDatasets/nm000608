# Conversion scripts

- `code/convert104.py` (`figshare_5819985` handler): loads MATLAB struct `DATA` from `S1 Data.mat` (`DATA.data` 19 x 270,800 ECoG and `DATA.sEMG` 1 x 270,800 surface EMG at 1000 Hz) and writes BrainVision IEEE `float32` (`sub-01/ieeg/sub-01_task-grasp_ieeg.vhdr/.vmrk/.eeg`) plus BIDS sidecars.
- `code/o5c_B_common.py` and `code/b3w3_common.py`: BrainVision header/marker and TSV/JSON helper modules.
- `code/conversion_report.json` and `code/summary.json`: conversion verification summary (`20` channels, `270,800` samples, `270.8 s`).
