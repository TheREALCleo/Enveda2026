# Analysis of the 2026-10-14/15 full run

Branch `feat/feature-group-replacement`, cut from `feat/feature-ledger-harness-report` at `b27b636` on 2026-10-17.

This file is being written in stages. The decision rule below was committed before Part 1(c) was run; the rest follows.

## Decision rule (pre-registered 2026-10-17, before Part 1(c))

**What I had seen before writing it.** The harness's own tables in `ablate/xgb/{add_one,leave_one_out,cumulative}.csv` (unadjusted 95% bootstrap intervals, 2,000 resamples, three seeds) and `eval/full-xgb/summary.csv`. The recomputation with Holm correction, the seed-aware sensitivity check and the detectable-effect calculation had not been run. The owner's rule is quoted first; the operational choices that follow are mine and are fixed here so that the results cannot choose them.

**Owner's rule (2026-10-17).** A group is useless if its remove-one effect on the 45 clean natural products and on all molecules has a 95% interval that includes 0, and its add-one effect over the 12 mass features is below 0.01. A group that helps alone but adds nothing next to the others is redundant, not useless. Redundant groups are listed and not replaced.

**Operational definitions.**

1. **Unit.** The six feature families the ablation ran on: F1 `f1_qa` (71), F2 `f2_qc` (68), F3 `f3_cs` (69), F3 `f3_cf` (35), F4 `f4_pm` (81), F5 `f5_pl` (102). The ten cross-cutting sets overlap the families; they are reported for context and get no label. The ledger's 44 groups inside the families were not ablated in this run, so they get no label either.
2. **Regime.** Labels are decided in `class2` (every molecule has it; it is how class-2 and class-3 test molecules look to a library). `class1_strict` is reported beside it. A family that is useless in `class2` but whose `class1_strict` remove-one effect is positive and survives Holm on either panel is labelled "useless in class2 only" and gets no subagent without asking the owner.
3. **Panels.** "NP-45": stratum `np`, the 45 clean natural products. "All": stratum `all`, the 10,464 clean cross-validated molecules (`np` + `e180_xref` + `e180`; the 400 development-sample molecules excluded). `np_dev` (200) is shown, flagged as an upper bound, and never decides a label.
4. **Effect.** Per molecule, reciprocal rank at 25 averaged over the ablation seeds (11, 23, 37), exactly as `experiments/evaluate.py` computes it. Remove-one: full model (426 features) minus full model without the family. Add-one: base (the 12 `pm_mass_` and `pm_iso_` features) plus the family, minus base. The effect is the mean of the per-molecule differences.
5. **Interval and test.** Paired percentile bootstrap over molecules, 10,000 resamples, fixed seed. Two-sided p = min(1, 2 · min(share of resampled means ≤ 0, share ≥ 0)), each share computed as (count + 1) / (resamples + 1). Holm correction across the 16 sets of one protocol within one (regime, panel). "The interval includes 0" means Holm-adjusted p ≥ 0.05. Unadjusted 95% intervals are reported as well; a family whose label would differ between the unadjusted and the Holm reading is marked **borderline** and both readings are given.
6. **Labels** (each family gets exactly one):
   - **useless**: remove-one includes 0 on NP-45 and on All, and the add-one point estimate is below 0.01 on NP-45 and on All.
   - **redundant**: remove-one includes 0 on both panels, and the add-one point estimate is at least 0.01 on at least one panel.
   - **contributes**: remove-one excludes 0 with a positive effect on at least one panel. If that effect is below the harness's 0.005 noise floor it is labelled "contributes (below the noise floor)".
   - **harmful**: remove-one excludes 0 with a negative effect on at least one panel and with a positive effect on none. Reported; no subagent without asking.
7. **Joint check.** If two or more families are labelled useless and the run holds a set that is exactly their union, its remove-one result is reported. If that union's removal excludes 0, the families are "individually useless, jointly needed", and every replacement must also be tested against removing the union. (`x:level_molecule` is exactly F1 + F2.)
8. **Subagents.** One per family labelled useless, and none for any other label.
9. **Smallest detectable effect.** For NP-45: (z(1 − α/2) + z(0.8)) · sd(per-molecule difference) / √45, at α = 0.05 and at the Holm first-step α = 0.05/16, using the observed spread of each family's remove-one differences; checked by simulation (shift the observed differences, count how often the bootstrap rejects).
10. **Seed-aware check (sensitivity only).** The rule's interval resamples molecules of seed-averaged scores and ignores retraining noise. A second bootstrap that also resamples the three seeds of each arm is reported beside it; it does not change a label, but a label that flips under it is flagged.
