"""Add final-test descriptive statistics after selecting the trained checkpoint."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
path = ROOT/"training"/"data-analysis.json"
analysis = json.loads(path.read_text())
browser = json.loads((ROOT/"training"/"final-browser-test.json").read_text())
for name, scene in browser["metrics"].items():
    folder = ROOT/"public"/"scenes"/name
    calibration = dict(line.split("=",1) for line in (folder/"calib.txt").read_text().splitlines() if "=" in line)
    truth = np.fromfile(folder/"ground-truth.f32",dtype="<f4").reshape(scene["height"],scene["width"])
    values = truth[np.isfinite(truth) & (truth >= 0)]
    histogram, edges = np.histogram(values,bins=12)
    raw = scene["methods"]["sgbm"]
    metrics = {**raw["all"],"sgbm_valid":raw["sgbm_valid"],"sgbm_empty":raw["sgbm_empty"]}
    analysis[name.capitalize()] = {
        "split":"test", "dimensions":{"original_width":int(calibration["width"]),"original_height":int(calibration["height"]),
                                      "width":scene["width"],"height":scene["height"]},
        "reference_invalid_fraction":1-float(values.size/truth.size),
        "disparity_px":{"min":float(values.min()),"max":float(values.max()),"mean":float(values.mean()),
                        "std":float(values.std()),"median":float(np.median(values)),
                        "histogram":histogram.tolist(),"bin_edges":edges.tolist()},
        "sgbm":metrics,
    }
path.write_text(json.dumps(analysis,indent=2)+"\n")
