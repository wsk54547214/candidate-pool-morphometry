# Data Dictionary (`data/aggregate/summary_estimates.csv`)

| Column | Description |
|---|---|
| `key` | Unique canonical identifier for regression checks |
| `population` | Analysis cohort (`Discovery`, `Confirmation`, `Discovery_K64`, `Confirmation_K64`) |
| `n` | Effective number of patients (unit of inference) |
| `weighting` | `equal_weight` or `source_std` (30/113, 30/113, 53/113) |
| `reference` | Slide-matched reference (`R0` or `Rfull`) |
| `contrast` | Exact contrast direction (negative favors maximin in second pool) |
| `unit` | Native measurement unit (`IQR(ln area)`) |
| `estimate`, `ci_lo`, `ci_hi` | Point estimate and 95% percentile bootstrap CI |
| `p_raw`, `p_holm` | Two-sided bootstrap *P* and Holm step-down adjusted *P* |



Tables S13A–G are supplied in Supplementary_Tables.xlsx along with S1–S12D. The Primary sheet records selected original estimates. The following extensions use separate shared-index bootstrap streams.

S13A lists eligibility by group, source, budget and threshold. Medians refer to eligible patients. The final column reports the unrestricted B32 interaction for all patients in each stratum, displayed once at the 0.50 rows solely to avoid duplication. The all-strata values are unweighted.

S13B gives all historical and uniform pool contrasts. S13C gives the strategy differences within U+ against broad and restricted references. S13D gives the joint change A and the ordered decomposition. S13E uses patients eligible at all three budgets at the 0.50 threshold. S13E_draws compares 100 and 200 draws without source standardization. S13F reports seven exploratory group differences with identical source weights. S13G compares H minus U in 120 confirmation patients at 32 fields under maximin with fixed source weights. Let a denote the pool median minus R0 and b the sample median minus the pool median. With mean draw displacement m, mean squared error equals a² + (2am + m²) + Var(b). The cross term 2am is already included in the net systematic term in parentheses. D is mean absolute error. Only the cross term belongs to the four-test secondary family here.

In the workbook, old113 and new120 denote discovery and confirmation before eligibility restrictions. Raw denotes equal patient weighting and std uses source weights of 30/113, 30/113 and 53/113. Up and Rp denote U+ and R+. In g and J, max and sys denote maximin and systematic sampling relative to random unless a direct difference is specified. A subtracts the U versus R0 gap from the U+ versus R+ gap. The capacity, selection and reference terms sum to A for maximin. Strategy differences are in log-area interquartile range units. S13G also includes squared units as shown. ci_lo and ci_hi are percentile limits, p_centered is nominal, and mcse describes simulation precision of that P value. Missing entries indicate inapplicable quantities.

