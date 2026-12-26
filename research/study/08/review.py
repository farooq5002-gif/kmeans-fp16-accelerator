"""Validate article aggregates against saved observations without rerunning the experiment."""
import csv
import gzip
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O")

base = Path(__file__).resolve().parents[1] / "05"
with gzip.open(base / "raw.csv.gz", "rt") as f:
    records = list(csv.DictReader(f))
assert len(records) == 19680


def rows(mode, panel="five", cells=range(12)):
    return [r for r in records if r["mode"] == mode and r["panel"] == panel
            and int(r["cell"]) in cells]


def total(group, key):
    return sum(int(r[key]) for r in group)


for policy, expected in {
    "never": (2223, 370, 885, 0),
    "equal": (1546, 255, 534, 748),
    "one": (656, 107, 186, 2357),
    "two": (269, 40, 63, 3955),
    "tree2": (0, 0, 0, 4054),
    "always": (0, 0, 0, 1152000),
}.items():
    group = rows(policy)
    assert len(group) == 1200 and total(group, "N") == 230400
    assert total(group, "rows") == 1152000
    observed = (total(group, "matched"), sum(int(r["matched"]) > 0 for r in group),
                total(group, "miss"), total(group, "retries"))
    assert observed == expected, (policy, observed)

tree = rows("tree2")
assert [total(tree, k) for k in ("raw", "continuous", "encoded")] == [548, 402, 106]
counts = [total(rows("tree2", cells=[c]), "retries") for c in range(12)]
assert [sum(n < lim for n in counts) for lim in (96, 480, 960, 1920)] == [0, 10, 12, 12]
assert [total(rows("two", cells=[c]), "matched") for c in range(12)] == [0]*8 + [62, 0, 42, 165]
assert [counts[c] for c in (8, 10, 11)] == [693, 441, 875]
hard = rows("tree2", cells=[11])
assert len(hard) == 100 and all(int(r["rows"]) == 960 for r in hard)
assert sum(int(r["retries"]) > 9.6 for r in hard) == 40
assert max(int(r["retries"]) for r in hard) == 18
assert round(sum(float(r["ari64"]) for r in hard)/100, 4) == 0.9917
assert total(rows("two", cells=[11]), "retries") == 901
assert total(rows("two", "stop"), "matched") == 459
assert total(rows("tree2", "stop"), "matched") == 0
assert total(rows("tree2", "stop"), "continuous") == 647
assert all(r["status"] == "stable" for r in records if r["panel"] == "stop")
for policy in ("two", "tree2"):
    radar = rows(policy, cells=[12])
    assert len(radar) == 30 and total(radar, "matched") == 0
    assert total(radar, "rows") == 38400
    if policy == "tree2":
        assert total(radar, "retries") == 51

with (base / "paired.csv").open() as f:
    primary, = [r for r in csv.DictReader(f) if r["panel"] == "five" and r["cell"] == "11"]
for key, value in dict(gain=.859, lo=.443, hi=1.365, sensitivity=.684, sse_delta=.226,
                       ql=-.983, qh=1.559, W=26, T=74, L=0, omit=83, removed=35,
                       better_sse=16, worse_sse=10).items():
    assert round(float(primary[key]), 3) == value, key
print("PASS article tables, bounds on retry counts, reference comparisons and paired estimates")
