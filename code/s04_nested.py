"""Primary evaluation: two models, two endpoints, and three targets (T1, T2, T3)."""

import json
import os
import time

import pandas as pd

import hls_core as hc
import hls_eval as he


def main():
    """Writes oof_predictions.csv, main_metrics.csv, and fold_models.json."""
    d = he.load()
    t0 = time.time()
    rows, info, oo = [], {}, []
    for t in ("T1", "T2", "T3"):
        for ep in ("cardiac", "pulmonary"):
            for k in ("LR", "SVM"):
                o, i = he.nested(d, d.hand, d.Y[ep], k, t)
                m = he.metrics(o)
                rows.append(dict(target=t, endpoint=ep, model=k, **m))
                info[f"{t}|{ep}|{k}"] = i
                o = o.assign(target=t, endpoint=ep, model=k, component=d.comp)
                oo.append(o)
                print(
                    t,
                    ep,
                    k,
                    "AUROC %.3f fold-wise %.3f" % (m["auroc"], m["auroc_fold"]),
                    round(time.time() - t0),
                    "s",
                    flush=True,
                )
    c = ["target", "endpoint", "model", "id", "component", "fold", "raw", "cal", "lab", "thr", "y"]
    pd.concat(oo)[c].to_csv(os.path.join(hc.OUT, "oof_predictions.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(hc.OUT, "main_metrics.csv"), index=False)
    json.dump(info, open(os.path.join(hc.OUT, "fold_models.json"), "w"), indent=0, default=str)


if __name__ == "__main__":
    main()
