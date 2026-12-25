# Reproducing the FP16 K-means numerical study

**Task 01 · Baseline reproduction.** Two clean Windows runs matched the 17 archived CSVs byte for byte. Each run checked 13,571 rows and 105,950 numeric fields. The comparison found no changed fields, missing or extra IDs, duplicates or reordered rows. All 104 recorded design and claim checks passed. The 13,571 rows include summaries and repeated observations.

The study extends [the 32-point accelerator baseline](../README.md) at [74acaffa](https://github.com/farooq5002-gif/kmeans-fp16-accelerator/commit/74acaffa2e49a9fc5ecf957c49ccf3a37bdb6de9) with **software-only experiments**. The original RTL, testbenches and memory files retain their existing roles.

## Replay the experiments

For the strict environment comparison use Windows, Python 3.14.11 and NumPy 2.5.0. From the repository root, in a fresh virtual environment, run the following commands. Use an unused output directory outside the repository each time.

```sh
cd research
python -m pip install -r requirements.txt
python -B test_compare.py
python -B run.py ../../kmeans-replay-01
python -B details.py ../../kmeans-replay-01
python -B examples.py ../../kmeans-replay-01
```

Keep assertions enabled. The [runner](run.py) verifies the [evidence bundle](evidence.zip), checks the eight visible scripts against the pinned copies and refuses to overwrite an existing directory. It extracts the model and reviewer inputs separately, creates clean working copies without prior results, and runs the original scripts in order. The archived script copies preserve exact file bytes across Git line-ending conversions. Run the wrapper instead of launching individual scripts from this directory.

1. [experiment.py](experiment.py) and [validate.py](validate.py) check fixed inputs, the golden model, shuffles, width and cancellation.
2. [range_study.py](range_study.py) and [holdout.py](holdout.py) measure scaling on fixed data and historical generated problems.
3. [tie_test.py](tie_test.py) and [audit_extension.py](audit_extension.py) test the tied-row policy and boundary cases.
4. [reviewer.py](reviewer.py) and [real_review.py](real_review.py) compare five policies on historical mixtures and repeated starts on Iris and Wine.

[compare.py](compare.py) compares fields using exact finite decimal values, preserves leading zeros in label strings, checks the full ID grids and distinguishes serialization differences from numeric differences. It also checks the environment and the original five-test transcript, allowing elapsed time to vary. A different environment can fail the strict check even if the CSV comparison passes. No thresholds were relaxed. Review the generated `baseline_diff.csv`, `differences.csv`, `logs/` and `ledger.json` on failure. The 17 regenerated CSVs are under `work/full/FP16-KMeans/replication/results/` and `work/review/`.

## Which comparisons matter?

The policy selects every center distance for recomputation when the two smallest nonnegative FP16 squared-distance codes are equal or within the specified gap. Each pass uses the same initialized cluster IDs. Final label differences count sample IDs whose cluster index differs at assignment five, before the last update. The synthetic FP64 path uses continuous input. The matched control recomputes FP32 distances for every point with identical stored half coordinates, 37-bit Q24 sums and reciprocal updates. The generic `fp32` model changes the update and storage too.

| Historical seeds | Labels | None | Tie | One step | Two steps | All FP32 distances | Two steps vs matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2000–2199 | 38,400 | 67 | 40 | 12 | 11 | 11 | 0 |
| 3000–3999 | 192,000 | 577 | 235 | 148 | 146 | 146 | 0 |
| 4000–4199 | 38,400 | 1,479 | 1,161 | 659 | 322 | 85 | 245 |

The five policy columns compare with FP64. The last column uses the matched FP32 control. The 64-dimensional stress generator simultaneously reduces center standard deviation from 1 to 0.125. In this setting two steps missed 67 local rankings and differed on 245 final labels in 55 of 200 problems. The first affected seed was 4005. On seed 3586 a missed local ranking left no final difference. The reviewer audit evaluates both precision paths for every row. Selected counts cannot establish hardware latency or energy.

| Check | Observed result |
| --- | --- |
| 2,400 core trials | Sequential FP16 changed labels in 36/270 shuffles. FP32 accumulation and 49-bit Q sums each changed 0/270. |
| 420 scale trials and 810 extra shuffles | The shared shift removed observed cap hits. Six binary rescalings yield identical conditioned inputs by design. |
| 1,000 mixture rows | Scaling reduced 4,162 errors to 92 out of 38,400. In the middle band both paths had 29/19,968. Seed 1094 worsened by one label. |
| Two tie files | Each contains 200 problems plus five outlier rows excluded from aggregate totals. At peak 128, correction fixed three errors. At 8192, four inputs flushed to zero and three errors remained. |
| 7,000 synthetic review rows | On seeds 3000–3999 exact ties helped 64 problems and hurt 11. Seed 3257 contributed 88 of 342 net errors removed. Mean relative SSE rose from −0.00279% to +0.00124%. |
| 1,000 real-data rows | The first three policies made 4, 0, 0 errors on 15,000 Iris labels and 8, 1, 0 on 17,800 Wine labels against encoded FP64. These are 100 starts per dataset. |

**Fixture distinction.** The original sequential FP16 centroid file records 0x3e9c for cluster 0's second coordinate. Fixed-point accumulation gives 0x3e9b. The [counterexample runner](examples.py) checks both. With 256 samples bounded by eight, the largest positive Q24 coordinate sum is 2³⁵. Signed 36-bit storage falls short by one integer unit. The 37-bit bound covers this sum only. Hardware support for shared scaling and retries remains unverified.

## Evidence and next step

- [Per-table hashes](baseline_diff.csv), [two-run comparisons](crosscheck.csv), [claim checks](claims.csv) and [combined experimental log](execution.log) record the replay. The log joins the original output with commands, seed ranges and exit statuses.
- [Policies](policies.csv), [paired effects](paired.csv), [scale bands](bands.csv), [affected problems](matched_cases.csv) and [missed rankings](missed_local.csv) expose denominators and exceptions. The bootstrap used 10,000 whole-problem resamples with seed 94.
- [Data attribution](Data-attribution.txt) and [scikit-learn license](SCIKIT-LICENSE.txt) cover the packaged Iris and Wine inputs. The reference tables and source snapshots are included in the archive. Its SHA-256 is `a2ec422917ad41dc33c319e28127812180ae8f7e5a1fcf2c79f9b792077ce885`.

All cohorts here have already been examined. The historical script named `holdout.py` replays seeds 1000–1199. Those cases also informed tie analysis. A new study should vary dimension and center spread independently, then freeze any proposed method before examining a fresh confirmation set. No new confirmation data were used.
