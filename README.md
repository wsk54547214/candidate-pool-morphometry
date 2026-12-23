# Candidate-pool morphometry

Companion methods for “Tissue selection and reference definition shape the accuracy of spatial sampling for automated nuclear morphometry in gastric cancer”.

Version 1.0.0 is a local release candidate. Licensing, authorship and archival identifiers require author approval.

Install with python -m pip install -e ".[dev]" and run python -m pytest -q. Run python scripts/verify_release.py for source and wheel pattern checks.

## Examples

    python -m poolstudy.cli demo
    python -m poolstudy.cli restricted
    python -m poolstudy.cli report
    python -m poolstudy.cli tables S13D
    python -m poolstudy.cli verify

The first example uses synthetic historical and uniform pools. The second uses synthetic field values and frozen scores, paired scoring against two references and an ordered decomposition. It uses fewer draws for speed. The assess function defaults to 200 draws and 20 controls. The report command reads seven selected aggregate rows. The tables command reads published aggregate data bundled in the wheel. Verification checks values, resource integrity and synthetic identities. It cannot reconstruct patient-level inference from aggregate summaries.

## Scope

No slide files, patient identifiers, classifier weights or field-level records are supplied. Software input consists of measurements and scores. Synthetic draws demonstrate the method with a local random stream. Exact reproduction of individual historical stochastic trajectories requires original ordered inputs and archived random streams. Public TCGA data are available through GDC. See docs/access.md for restrictions.
