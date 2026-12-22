# Eight-way projection and query-local calibration

8,841,823 documents and 3,490 queries. Global spherical IVF with 1,024 lists, 64 probes, rotation and eight 48D Euclidean workers. Every worker returns 150 uint32 IDs and FP32 scores. Each query costs 13,600 modeled bytes, including headers, routing and query coordinates. Coverage stays at 95.88%. The replay uses no extra round.

Top-ten MAE measures the mean absolute error of missing scores on exhaustive top-ten documents seen by at least one worker. All MAE includes every missing score in the candidate union. Positive bias means an overly optimistic score. Overlap and labeled recall are at ten. The last column gives approximate 95% paired intervals in percentage points for the overlap change relative to the unchanged distance estimator. Comparisons are exploratory.

| Method | Extra MB | Overlap | Recall | Top-ten MAE | Top-ten bias | All MAE | Overlap change (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| distance_censored | 0.0 | 87.857% | 53.637% | 0.004888 | -0.000605 | 0.024552 | +0.000 ± 0.000 |
| distance_bias | 0.0 | 85.464% | 53.345% | 0.006725 | +0.006198 | 0.032578 | -2.393 ± 0.228 |
| distance_exposure | 0.0 | 83.009% | 53.178% | 0.170870 | -0.170121 | 0.189919 | -4.848 ± 0.293 |
| distance_band | 0.0 | 87.834% | 53.608% | 0.004909 | -0.000662 | 0.024510 | -0.023 ± 0.040 |
| projection | 565.9 | 81.229% | 52.801% | 0.040454 | -0.040444 | 0.021292 | -6.628 ± 0.334 |
| projection_bias | 565.9 | 79.461% | 51.421% | 0.010958 | -0.004850 | 0.025695 | -8.395 ± 0.467 |
| projection_exposure | 565.9 | 80.533% | 52.553% | 0.103890 | -0.103889 | 0.073446 | -7.324 ± 0.344 |
| projection_band | 565.9 | 81.241% | 52.830% | 0.040498 | -0.040488 | 0.021321 | -6.616 ± 0.333 |
| projection_shift | 565.9 | 87.318% | 53.608% | 0.007242 | -0.005432 | 0.017318 | -0.539 ± 0.174 |
| projection_shift_bias | 565.9 | 86.335% | 53.527% | 0.006295 | +0.004713 | 0.026971 | -1.521 ± 0.210 |
| projection_shift_exposure | 565.9 | 82.547% | 53.197% | 0.083749 | -0.083415 | 0.075034 | -5.309 ± 0.301 |
| projection_shift_band | 565.9 | 87.281% | 53.637% | 0.007278 | -0.005484 | 0.017297 | -0.576 ± 0.175 |
| distance_clipped | 565.9 | 87.857% | 53.637% | 0.004888 | -0.000605 | 0.024550 | +0.000 ± 0.000 |

## Bound check

- All candidates had a geometric upper bound more than 1e-7 below cutoff on 45,021 / 19,995,792 missing parts (0.2252%).
- Covered top ten had a geometric upper bound more than 1e-7 below cutoff on 1 / 40,082 missing parts (0.0025%).

The axis is the corresponding slice of the document's rotated global centroid. Store the signed
projection and the orthogonal residual length as FP32 per slice. This assumes an existing document
to list mapping. A separate uint16 mapping would add 17.68 MB. With parallel coordinates a and x
and residual lengths b and y, the local score is A + Bz, with A = −((a−x)²+b²+y²)/2, B = by and
z the residual cosine. The interval is [A−B, min(A+B, cutoff)]. The clipped control applies only
this interval to the existing distance estimate. The projection model conditions an isotropic 47D
cosine on the cutoff. The shift variant uses a normal approximation with standard deviation B/√47
and estimates a shared shift from the candidate's observed scores and cutoff constraints.

## Calibration check

Replaying the first 100 entries exposed 304,354 scores at ranks 101–150 of documents already present in another worker's first 100. 1,094 of 27,920 worker-query pairs had no such examples and kept their unadjusted estimates. The final ranking restores all 150 entries per worker.

- **Bias** adds the mean revealed prediction error for this worker and query.
- **Exposure** assumes exponential gaps and estimates a scale using the revealed gaps and the minimum possible gaps for unrevealed scores.
- **Band** compares the revealed gaps with the predicted exponential mean conditional on the 101–150 score interval, then applies the residual correction.

True scores from the offline audit are excluded from prediction and calibration. Every returned
score and every held-out bound was checked within 1e-6 against recomputed local scores. No
additional document metadata is required by the distance calibration variants. The audit files
are experiment-only. The study measures neither live latency nor failure behavior.
