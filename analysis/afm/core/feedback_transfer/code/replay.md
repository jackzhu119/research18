# How to replay the external test

Python 3.11 or later, NumPy 2.3.5, SciPy 1.17.0, igor2 0.5.12, httpx 0.28.1, lxml 6.1.1. Run fetch_public.py with one destination directory. Each public file is stored by its deposition ID and its original SHA-256 is checked. Use the deposited license and DOI for each scan. The archives here contain computed metrics and code, no copied public rasters.

The experiment used the original chronological run tree and run_control.atomic_write. For a standalone external check, in the code folder with run_control on PYTHONPATH, use the sequence below. Replace the mirror and output directory arguments. An atomic_write implementation is only used for writing the original research receipts.

```python
from pathlib import Path
from feedback_transfer import public_records, evaluate, summarise, summaries
rows=[]
for meta,e,channels in public_records(Path('mirror'),'external_development'):
    for label,h in channels.items():
        rows.extend(evaluate(meta,e,h,label))
units=summaries(summarise(rows))
print(units)
```

For a history check, restore the code under its module name, put run files under runs/round-130 and failed attempts under runs/attempts/round-130. The input receipts pin the original manifest, R33 table and archive bytes. The independent checker uses the recorded arguments and verifies all historical receipts in that tree. The failed parser assumed every IBW file had six channels. The corrected parser also accepts the recorded seventh ZSensorRetrace channel and preserves the same four main channels. The label for file 32150 was corrected by content rather than its suffix. No endpoints were scored or reported from the interrupted attempt.
