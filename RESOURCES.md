# Public resources that Asu uses (30 Nov 2026)

All items are public to all teams.
Status "risk" means an open rule question. We close each risk before a final submission.

## Base notebooks

| Notebook | Public score | Use |
|---|---|---|
| [ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products) | 0.509 | Main base pipeline |
| [kozykappa/casmi26-lb-0-505](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-505) | 0.505 | Second base, for comparison |
| [popwenman/casmi26-scorer-train-v80](https://www.kaggle.com/code/popwenman/casmi26-scorer-train-v80) | none | Input notebook: it trains a scorer that both bases use |

## Datasets that the 2 base notebooks read

| Dataset | What it holds | Licence | Status | Reason |
|---|---|---|---|---|
| [metric/rdkit-2026-3-3-wheel](https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel) | RDKit 2026.03.3 wheels | RDKit is BSD-3 | ok | The official scorer uses the same release |
| [samartalwar/casmi-2026-spectral-library-massbankharmonized](https://www.kaggle.com/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized) | MassBank spectral library | CC BY-NC-SA 4.0 | ok | Public open library |
| [dmitriigluzdov/casmi26-fold-safe-fpnet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet) | 5 fingerprint models | other | ok | Training code and folds are public |
| [dmitriigluzdov/casmi26-natural-product-knowledge-table](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table) | LOTUS and NPAtlas natural-product table | other | ok | Open sources and a build script |
| [dmitriigluzdov/casmi26-natural-product-panel-benchmark](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-panel-benchmark) | Panel of 250 test-like molecules | other | ok | Evaluation data only |
| [ishankarnick/casmi-scorer-x1full](https://www.kaggle.com/datasets/ishankarnick/casmi-scorer-x1full) | Spectrum-structure scorer | CC BY-NC-SA 4.0 | ok | Training code and data are stated |
| [sanpier/casmi-spectrum-model-v1](https://www.kaggle.com/datasets/sanpier/casmi-spectrum-model-v1) | Spectrum model | Apache 2.0 | ok | Training code and licence are public |
| [dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets) | Bundle: fingerprint models, rankers, spectrum simulators, candidate pools | CC BY-NC-SA 4.0 | risk | Not yet confirmed that the simulator weights did not train on NIST data |
| [dmitriigluzdov/casmi26-pubchem-popularity-prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior) | PubChem popularity prior | other | risk | 1 bonus counts NIST as a depositor |
| [bgunshui/casmi26-scorer-v2-model](https://www.kaggle.com/datasets/bgunshui/casmi26-scorer-v2-model) | Spectrum-structure scorer (p509 only) | none | risk | No licence and no description |
| [ishankarnick/casmi26-vt0](https://www.kaggle.com/datasets/ishankarnick/casmi26-vt0) | 47.7 million virtual structures (p509 only) | CC BY-NC-SA 4.0 | risk | The build script is not public. The Class 3 rule question ([thread 761952](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761952)) has no answer. |
| [ishankarnick/casmi26-vtlp](https://www.kaggle.com/datasets/ishankarnick/casmi26-vtlp) | Learned prior for the virtual structures (p509 only) | CC BY-NC-SA 4.0 | risk | Training code is not public |
| [sanpier/catalogue-experiment-saner](https://www.kaggle.com/datasets/sanpier/catalogue-experiment-saner) | Combiner models | none | risk | No licence and no stated training data |
| [taeyangg4/casmi26-extlib-gnps-full](https://www.kaggle.com/datasets/taeyangg4/casmi26-extlib-gnps-full) | GNPS reference spectra | CC BY-NC-SA 4.0 | risk | 117 rows come from a NIST-matched GNPS library. p509 removes them. p505 does not. |
| [taeyangg4/casmi26-fr3to25-clean](https://www.kaggle.com/datasets/taeyangg4/casmi26-fr3to25-clean) | Re-ranker for ranks 3 to 25 | CC BY-NC-SA 4.0 | risk | 3 training inputs are not public |

## Outside data for practice tests only

| Data | What it holds | Licence | Use |
|---|---|---|---|
| [Enveda-180, Zenodo record 20436851](https://zenodo.org/records/20436851) | 1.16 million timsTOF spectra of 184,330 molecules | CC BY 4.0 | We take molecules that are not in `train.parquet` to build fair practice tests. It is not in a submission. |
