# Measurement and analysis

Input arrays to poolstudy.automated_selection.assess are physical coordinates (N by 2), field log-area interquartile ranges, field scores, dense reference values and corresponding scores. Supply ordered, aligned arrays with unique coordinates. The example uses position indices for ties. The same score threshold applies to both sets. Eligibility requires at least twice the budget in candidate fields and eight times the budget in valid reference fields.

The restricted random, farthest-point and serpentine systematic draws are each evaluated against both reference medians. Each design averages absolute errors across draws. The maximin gap subtracts random error. Capacity compares a size-matched random pool with the uniform pool, selection compares the restricted pool with that control, and the reference shift changes only the reference. Their sum equals the joint change. These are sequential contrasts.

Figure 2 uses S13B, Figure 3 uses S13C and S13E, and Figure 4 uses S13C and S13D. S13A lists eligibility and source estimates. S13E_draws contains unweighted stability results. S13F contains exploratory cross-group contrasts. S13G describes mean squared error components. The primary stream remains in summary_estimates.csv. Figure 1 includes restricted pathology images. The package does not regenerate individual slide maps or run segmentation.
