"""Check simulator totals and replay the deterministic stall schedule by pass."""
import csv
import re
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")
sim, prepared = map(Path, sys.argv[1:3])
log = Path(__file__).with_name("wide.log").read_text()
observed = re.findall(r"PASS D=(13|64) mode=(\d) N=192 commits=960 requests=(\d+) clocks=(\d+)", log)
assert len(observed) == 6
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["D", "mode", "pass", "commits", "requests", "label_diff_vs_always",
                 "extra_clocks", "clocks_with_update_and_check", "cumulative"])
for dim in (13, 64):
    def read(mode):
        folder = sim / f"d{dim}_m{mode}"
        for a, b in [("x", "points"), ("c", "init_centroids")]:
            assert (folder / (a+".mem")).read_text() == (prepared / f"d{dim}" / (b+".mem")).read_text()
        rows = (folder / "gold.mem").read_text().splitlines()
        assert len(rows) == 960 and all(len(row)*4 == 300+120*dim for row in rows)
        return [int(row[-2:], 16) for row in rows]

    reference = read(2)
    for mode in (0, 1, 2):
        trace = read(mode)
        ticks = total = 0
        for p in range(5):
            start = ticks
            retry = diff = 0
            for i in range(192*p, 192*(p+1)):
                if trace[i] & 4:
                    # Request consumes a clock. Next accepted response follows
                    # a positive multiple of four elapsed testbench clocks.
                    ticks = (ticks//4 + 1)*4
                    retry += 1
                ticks += 1
                diff += (trace[i] & 3) != (reference[i] & 3)
            ticks += 2
            total += retry
            writer.writerow([dim, mode, p+1, 192, retry, diff, ticks-start-194, ticks-start, ticks])
        assert tuple(map(str, (dim, mode, total, ticks))) in observed
