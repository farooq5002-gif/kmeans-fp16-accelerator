# When a two-step retry preserves FP16 K-means assignments

[Read the four-page draft](paper.pdf) · [Edit the article](paper.tex) · [Check each claim](claims.csv) · [Bibliography](references.bib)

**Recommendation — revise before submission.** Retain the balanced two-step rule for the tested numerical setting. Ask the authors to review the arithmetic, attribution, and limits of generalization before considering a numerical methods venue. Defer any accelerator performance submission. No manuscript has been sent to a venue. The review and analysis share an implementation team and need external scrutiny.

## What the evidence supports

A small distance gap triggers FP32 recomputation from the coordinates already in storage. Adding adjacent pairs changed which decisions reached that trigger. The balanced version matched the FP32-distance control on all 230,400 five-pass labels in 1,200 new synthetic problems. Serial addition with the same trigger differed on 269. The [locked test](../04/protocol.md) passed for the prespecified comparison and all 12 mean retry budgets. The [paired plot](../05/paired.svg) shows the variation across cells. The [development chart](../03/cost.svg) shows the trade-off against other policies. Both are editable SVGs. The in-article bars use editable LaTeX rules.

The comparison holds storage and centroid updates fixed. Tree2 still differs from continuous FP64 on 402 labels. The paired objective interval spans zero. In the highest-overlap D64 group, 40 of 100 problems exceeded the 1% retry rate individually. The 1% rule covers group averages. Losing small squares can defeat both addition orders. When a coordinate disappears on encoding, even an all-row retry can fail.

The middle scale band showed equal aggregate error counts with and without shifting. The overall improvement came from extreme scales. Workloads concentrated in the middle therefore have no demonstrated average gain from scaling here. The one radar sample does not establish a result for other real datasets.

## Evidence and review

| Stage | Evidence |
| --- | --- |
| 01 | [Historical claim checks](../../claims.csv) and [scale breakdown](../../bands.csv) |
| 02 | [Failure localization and development replay](../02/) |
| 03 | [Bound, counterexample and candidate selection](../03/) |
| 04 | [Protocol committed before evaluation](https://github.com/farooq5002-gif/kmeans-fp16-accelerator/commit/ddcd732e151b9b79692de752bc265d8570f42141) |
| 05 | [Saved observations and decision](../05/) |
| 06 | [RTL system and arithmetic simulation](../06/) |
| 07 | [Physical measurement plan and missing evidence](../07/) |
| 08 | [Change log and reference checks](CHANGES.md) |

All numerical controls are software. The 25 December draft reports two-dimensional systems and separate FP32 arithmetic vectors through 64 features. On 26 December, [all six additional D13 and D64 system simulations passed](../07/README.md). This addendum leaves the archived article and the locked numerical results unchanged. No comparison design has been synthesized in this study. Matched routing reports, host transfer measurements and representative throughput tests remain open. No priority, deployment or universal correctness claim follows.

Run these read-only checks from this directory with Python 3 and assertions enabled. They use the recorded cohort. The second check tests the manuscript totals and printed estimates. It does not repeat the bootstrap.

```sh
python -B ../05/check.py
python -B review.py
```

Rebuild with pdfLaTeX and BibTeX using the [workflow](../../../.github/workflows/study-paper.yml). The [successful build](https://github.com/farooq5002-gif/kmeans-fp16-accelerator/actions/runs/51780534380) resolved references and passed the overfull-box check. The archived PDF has SHA-256 `5d0f8a7b0b6a568b6b70ed1a6b4f617800ea69e87280aba989fc6f8f6d59b980`. Future builds may embed different timestamps.
