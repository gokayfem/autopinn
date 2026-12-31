"""Render the experiment log as a self-contained progress chart."""
from pathlib import Path

import pandas as pd
import vl_convert as vlc

TARGETS = {"Convection": (1.0, 1e-4), "Allen-Cahn": (0.5, 3.26e-6)}


def chart(df):
    panels = []
    legend = {"domain": ["Kept", "Discarded", "Crash", "Best so far", "Target"],
              "range": ["#168264", "#989eac", "#d95048", "#3958bc", "#b65a34"]}
    for problem, (baseline, target) in TARGETS.items():
        sub = df[df.problem == problem]
        points, frontier = [], []
        best = baseline
        crash_y = 1.1 * max(baseline, sub.L2_error.max())
        for i, row in enumerate(sub.itertuples()):
            status = {"keep": "Kept", "discard": "Discarded", "crash": "Crash"}[row.status]
            error = crash_y if status == "Crash" else float(row.L2_error)
            if error > 0:
                points.append(dict(x=i, y=error, series=status))
                if status == "Kept":
                    best = min(best, error)
            frontier.append(dict(x=i, y=best, series="Best so far"))
        goal = [dict(x=x, y=target, series="Target") for x in (0, max(1, len(sub)-1))]
        panels.append({
            "title": problem, "width": 480, "height": 320,
            "encoding": {
                "x": {"field": "x", "type": "quantitative", "title": "Experiment"},
                "y": {"field": "y", "type": "quantitative", "title": "Relative L2 error",
                      "scale": {"type": "log"}, "axis": {"format": ".0e"}},
                "color": {"field": "series", "type": "nominal", "title": None, "scale": legend},
            },
            "layer": [
                {"data": {"values": goal}, "mark": {"type": "line", "strokeDash": [6, 4]}},
                {"data": {"values": frontier}, "mark": {"type": "line", "interpolate": "step-after"}},
                {"data": {"values": points}, "mark": {"type": "point", "filled": True, "size": 60}},
            ],
        })
    return vlc.vegalite_to_png({
        "title": f"AutoPINN · {len(df)} experiments · {(df.status == 'keep').sum()} kept",
        "hconcat": panels, "config": {"legend": {"orient": "bottom"}},
    }, scale=2)


if __name__ == "__main__":
    Path("progress.png").write_bytes(chart(pd.read_csv("results.tsv", sep="\t")))
