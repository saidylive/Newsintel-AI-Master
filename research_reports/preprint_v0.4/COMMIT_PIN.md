# Code revision pinned by the v0.4 Colab notebook

- Branch: `preprint-validation-leakage-remediation`
- Code commit (v0.4 code, reports, manifests): `56e13f0ab1b6ac1c22b4af93863968311a5e8f11`
- `notebooks/retrain_v4_joint_colab.ipynb` checks out exactly this commit (detached), asserts `git rev-parse HEAD` equals it and the working tree is clean, and refuses to run when generated without a pin.
- The notebook itself is committed on top of this commit, so it is not part of the pinned revision.
- To regenerate with a new pin: `python research_reports/preprint_v0.4/_build/build_colab_joint.py <commit-sha>`.
