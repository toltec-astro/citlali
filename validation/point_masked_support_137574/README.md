# Masked POINT fit support on the 137574 pointing bracket

This candidate changes the horizontal configured POINT Gaussian fit at the saved-map, feedback, and final-map consumers. Its parent is the qualified horizontal trial at `5176c4f47006c892a7c3272a555ba77aede8be70`. Grant owns scientific execution and qualification. The first operational use under consideration is the second pointing bracket for Neptune 137573. Production adoption is pending.

## Fit rule

* The mapped region must contain the 40″ radius fitting disk. At least 80% of its pixel centers must have science support. Preserve the existing minima of 30 usable fit pixels and 10 usable seed pixels in the central 20″. A pixel marked supported must have finite signal.
* Fit the supported pixels with the original uniform-weight elliptical Gaussian plus constant. Use the same seed, search, width bounds, optimizer, and geometry criteria.
* Center a circle of radius one nominal band FWHM on that band's fitted centroid. Each Az/El quadrant must contain at least half its geometrical pixel centers as fitted samples, and at least one fitted pixel must lie within half a nominal FWHM. Quadrant ties go on the positive side. Radii and fraction boundaries are inclusive.
* Compute the conditional amplitude uncertainty using the same fitted pixels and the existing correlated-noise model. Every retained pixel needs a valid covariance scale. Require amplitude S/N strictly greater than 10. Insufficient sampling is an ordinary failed measurement. Invalid signal on retained pixels or an unavailable noise calculation is reported separately.
* Record the candidate method identity, pixel counts, and decision. The existing feedback connected-component and boundary checks remain separate from the final fit and the three-band table. Compact SCIENCE uses its established rule.

## Owner checks

The synthetic suite compares against the strict estimator on complete coverage, checks exact fraction boundaries and S/N against independently propagated correlated noise, and exercises missing cores, scan strips, blanks, the three-band FITS publication path, and SCIENCE isolation.

On saved 137574 maps, verify the native product hashes against the collected run. Compare both complete-disk bands to their prior positions and S/N. Replay a pair of central holes, two edge holes, a scan strip, one-sided coverage, and fixed blank-sky positions on the 2 mm control map. For the two small-hole cases the trial tolerance is 1″. Report inconclusive blank-sky checks separately. Report each band's S/N and the result from the configured table writer.

The original observation stopped at cycle zero. Its 1.1 mm source fit passed and its feedback region touched the boundary. In the matched Unity trial, preserve the same horizontal CAL, telescope file, acquisition inputs, native binary, per-network timing, window policy, and feedback budget. Verify the signed table against all three final-map fits and the existing 137554 bracket. Saved-map tests, representative execution, bracket registration and BEAM launch are distinct steps.

### First saved-map review and strip-control correction

Grant ran candidate `ae400b8e0009c13d86113906720f56b3ede81ec8` on the Mac. In `saved-xqCYRKCV`, 108 tests passed and all three bands produced an eligible saved-map table. At 1.4 mm the fit used 1,255 pixels, measured (+8.56″, −16.14″), and returned conditional amplitude S/N 97.10. Seven of eight saved-map controls passed the original scorer. The 2 mm strip control removed 140 of 1,257 disk pixels. The attempted fit was rejected outside the 20″ centroid limit and the scorer recorded `review`. That receipt did not retain the attempted radius.

The revised strip diagnostic measures the number of core pixels before and after injecting the gap at the intact reference position. It requires a previously sampled core, zero surviving core pixels, and a completed, finite fit attempt that returns no measurement. A fitted center outside 20″ must be rejected by the position guard. Inside the allowed disk, rejection must come from the local core or quadrant coverage check. The one-sided control and the synthetic scan-strip regression still exercise the coverage rejection specifically. The reference position is used only to check the mask. The revised scoring requires a fresh owner-run receipt.

### Unity qualification retry for 137574

Grant's saved replay `saved-36oRDwgU` at `84c93023015628baaa10e014771270e87aabe0c6` passed all eight controls and produced a three-band eligible table. The SHA-256 of `result/review.json` is `825ab4049c549f1f89ecbc2188a94187e7370cae73fdac39f08b22123d2cbcc0`.

Unity job 2523808 verified the parent qualification and native executable. It stopped during the Python suite with 123 passes and one import error. The candidate-publication test imported a profiling dependency through historical campaign runners before it could exercise the publication rule. POINT observation processing had yet to start. The retry loads monitoring packages when a profiling operation begins. It uses the existing saved replay under its original identity and runs the full focused suite on Unity before processing 137574. Runtime qualification and project bracket registration remain pending Grant's run and review.
