# Task 02 · Diagnose the two-step rule

Thirty independent draws in each of 12 cells gave 76 differences from the matched FP32 path in 69,120 final labels. Of 20 local misses, 18 first changed the winner during serial addition and two during subtraction. See [every miss](tables/primary_misses.csv), [cell results](tables/cells.csv) and [independent implementation](tables/reduction_check.csv). Pairing adjacent terms and retaining the two-step retry yielded zero final differences here. This is development evidence. The raw tree still made 158 local errors.

From this directory, use Python 3.14.11, assertions enabled and the pinned requirements. The historical input preparation reads the Task 01 archive without writing to it.

```sh
python -B prepare.py
python -B run.py fresh
python -B validate.py fresh
python -B analysis.py fresh
python -B diagnostics.py fresh
python -B replay.py fresh
python -B reduction_check.py fresh
python -B report.py fresh
```

The last step renders a fixed study snapshot. The original seed test reconstructed normalized RMS by a different floating point operation order, causing a one-ULP divisor difference. The revised test preserves exact array equality and checks the squared-distance identity separately. See [parity log](validate_v2.log). All cases are development or historical. The extra scale and separation panels reuse primary draws.
