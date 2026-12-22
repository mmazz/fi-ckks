#!/usr/bin/env python3
"""
Coefficient 0 of c0 in coefficient form: detections with the flipped bit inside and outside
the modulus of its limb. Reads the output of detector_dump.py. Put it in analysis/.

detector_threshold.py keeps bits [0, logQ) for every limb, but with RNS only limb 0 has
logQ bits. The other limbs have logDelta bits.

Usage:
  python3 detector_coeff0_split.py ../detector_cells.csv.gz
"""
import sys

import numpy as np
import pandas as pd

from detector_threshold import VISIBLE, on_c0

d = pd.read_csv(sys.argv[1], low_memory=False)
d["pipeline"] = d["pipeline"].fillna("").astype(str)
d["nlimbs"] = d.groupby(["results", "campaign_id"])["limb"].transform("max") + 1
z = d[(d["cls"] == "zero") & on_c0(d) & (d["withNTT"] == 0) & (d["l2_median"] > VISIBLE)].copy()
width = np.where(z["limb"] == 0, z["logQ"], z["logDelta"])
z["inside"] = z["bit"] < width
g = z.groupby(["results", "nlimbs", "stage", "pipeline", "inside"])
print(g.agg(n=("n", "sum"), n_det=("n_det", "sum"), max_undet=("l2_undet_max", "max")).to_string())
