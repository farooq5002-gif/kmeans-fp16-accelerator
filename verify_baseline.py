"""Regenerate the published fixtures in isolation and audit the centroid update."""

from pathlib import Path
from shutil import copyfile
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SCALE = 1 << 24


def check_vectors():
    """Check both generators without overwriting the reference memories."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scripts = root / "python"
        scripts.mkdir()
        for name in ("gen_vectors.py", "gen_edge_cases.py", "golden_model.py"):
            copyfile(ROOT / "python" / name, scripts / name)
        for script in ("gen_vectors.py", "gen_edge_cases.py"):
            subprocess.run([sys.executable, str(scripts / script)], cwd=root,
                           check=True, stdout=subprocess.DEVNULL)
        generated = root / "data"
        # Other regression suites maintain their own memories in data/.
        names = {f.name for f in generated.glob("*.mem")}
        if len(names) != 13:
            raise SystemExit(f"FAIL: expected 13 baseline memories, generated {len(names)}")
        for name in sorted(names):
            if (DATA / name).read_text() != (generated / name).read_text():
                raise SystemExit(f"FAIL: {name} differs from regenerated data")
        print(f"PASS: {len(names)} memory files match the generators")


def rows(name):
    return [tuple(struct.unpack(">e", bytes.fromhex(word))[0] for word in line.split())
            for line in (DATA / name).read_text().splitlines()]


def mean_q24(values):
    """Model the RTL sum, rounded reciprocal, arithmetic shift and FP16 store."""
    count = len(values)
    reciprocal = (SCALE + count // 2) // count
    total = sum(int(x * SCALE) for x in values)
    mean = ((total * reciprocal) >> 24) / SCALE
    return struct.unpack(">e", struct.pack(">e", mean))[0]


def audit_means():
    # Hold the golden assignments fixed to isolate the effect of accumulation.
    points = rows("points.mem")
    labels = [int(word, 16) for word in (DATA / "expected_labels.mem").read_text().split()]
    reference = rows("expected_centroids.mem")
    if len(points) != len(labels) or any(not 0 <= k < len(reference) for k in labels):
        raise SystemExit("FAIL: inconsistent point and label memories")
    if not reference or any(len(row) != 2 for row in points + reference):
        raise SystemExit("FAIL: the paper baseline requires 2D points and centroids")
    print("Fixed golden labels, modeled Q39.24 update (no RTL simulation)")
    for k, center in enumerate(reference):
        group = [p for p, label in zip(points, labels) if label == k]
        if not group:
            raise SystemExit(f"FAIL: baseline cluster {k} is empty")
        for axis, (values, target) in enumerate(zip(zip(*group), center)):
            predicted = mean_q24(values)
            error = abs(predicted - target)
            difference = f"{100 * error / abs(target):.4f}%" if target else f"{error:g} absolute"
            print(f"k={k} n={len(group)} axis={axis} ref={target} q24={predicted} diff={difference}")
            if error > 0.01 * (abs(target) if target else 1.0):
                raise SystemExit("FAIL: modeled update exceeds the system tolerance")


if __name__ == "__main__":
    check_vectors()
    audit_means()
