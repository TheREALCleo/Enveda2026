"""Experiment harness for the 426 engineered features (features/LEDGER.md).

It answers one question honestly: does a ranker over these features put the true structure near the
top of a realistic candidate pool, and which sets of features earn their place. Stages, in order
(`python -m experiments <stage> --help` documents each; experiments/default.yaml documents every setting):

    doctor     environment record, data hashes, GPU check, worker counts
    keys       official metric key, canonical tautomer and scaffold of every training structure
    split      timsTOF pseudo-molecules, structure-disjoint folds, final holdout
    pools      PubChem + COCONUT + training candidate index; one label-free pool per molecule
    library    F5 Library and F3 PriorTables over all of train.parquet, saved for memory mapping
    features   build_all on resumable chunks, both leakage regimes, with labels and metadata
    train      cross-fitted ranker (XGBoost on the GPU; LightGBM and HistGradientBoosting cross-checks)
    evaluate   molecule-level MRR@25 by regime and query source, paired bootstrap, class blends
    ablate     feature sets: added to a small base, left out of the full model, cumulative by cost
    report     CSV tables and one HTML summary
    smoke      every stage end to end at toy scale

What keeps the numbers honest (each has a test under experiments/tests):

* identity is the official metric key everywhere (RDKit 2026.03.3), never the stored inchikey14;
* folds are disjoint by metric key (optionally by Murcko scaffold); fold 0 is a final holdout that no
  ablation scores and that holds no development-sample structure;
* the 400 development-sample structures, on which the feature families chose their settings, are
  scored out of fold but only ever reported as the strata np_dev and e180_dev, never pooled with the
  clean strata and never worded as a confirmed gain (split.dev_sample; train_only keeps them unscored);
* every (molecule, regime) row group carries an exclusion map: class2 hides every library row of the
  true structure, class1_strict hides its rows from the query's own source library, and the F3 prior
  tables hide the true structure for every candidate of a class2 molecule;
* pools are drawn without the label (mass window from the spectra, uniform sampling); the truth is
  then added once and every candidate is written in one canonical form;
* a model is early-stopped on the clean molecules of one fold and scored on another fold, so no score
  comes from data that tuned it;
* comparisons are paired over molecules with a bootstrap interval, and a verdict needs the interval
  to clear zero and the effect to clear the noise floor of discussion.md.

Outputs live under paths.work (git-ignored). They are derived competition data: never commit them.
"""
__version__ = "0.1.0"

REGIMES = ("class2", "class1_strict")
