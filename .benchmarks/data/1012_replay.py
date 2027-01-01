"""Replay the two fixed panels. stdout reports observations, exit 1 means G8 red."""
from itertools import combinations
from pathlib import Path
from statistics import median
import math
import re
import sys


def read_cells(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 51 * 16 * 4:
        raise ValueError("expected exactly 816 four-line cells")
    cells = {}
    for offset in range(0, len(lines), 4):
        header, first, second, result = lines[offset:offset + 4]
        label, rnd, copy, exit_code = header.split()
        key = int(rnd), int(copy)
        if label != "cell" or key in cells or not (1 <= key[0] <= 51 and 0 <= key[1] <= 15):
            raise ValueError(header)
        values = []
        for line, name, bar in [(first, "G2", 10), (second, "G8", 0.75)]:
            tag, gate, raw, limit = line.split()
            value = float(raw)
            if (tag, gate, float(limit)) != ("signature_probe", name, bar):
                raise ValueError(line)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(line)
            values.append(value)
        failures = int(values[0] >= 10) + int(values[1] >= 0.75)
        status = "FAILED" if failures else "ok"
        expected = f"test result: {status}. {2-failures} passed; {failures} failed;"
        if int(exit_code) != (101 if failures else 0) or not result.startswith(expected):
            raise ValueError((header, result))
        cells[key] = values
    return cells


def report(cells, column, bar):
    centers = []
    for copy in range(16):
        values = [cells[rnd, copy][column] for rnd in range(1, 52)]
        centers.append(median(values))
        print(copy, f"{centers[-1]:.6f}", sum(v >= bar for v in values))
    decisions = set()
    for start in (1, 8):
        panel = centers[start:start + 7]
        omitted = [median(group) for group in combinations(panel, 6)]
        print("panel", start, median(panel), "omit one", min(omitted), max(omitted))
        decisions.update(v < bar for v in [median(panel), *omitted])
    print("exploratory passing subsets", sum(median(group) < bar
          for group in combinations(centers[1:15], 7)), "of 3432")
    return "UNSTABLE" if len(decisions) != 1 else ("PASS" if True in decisions else "FAIL")


if __name__ == "__main__":
    data = read_cells(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("1012_cells.txt"))
    verdicts = []
    for index, (name, ceiling) in enumerate([("G2", 10), ("G8", 0.75)]):
        print(name, "copy median failures")
        verdicts.append(report(data, index, ceiling))
        print(name, verdicts[-1])
    sys.exit(0 if verdicts == ["PASS", "PASS"] else 1)
