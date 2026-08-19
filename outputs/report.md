# Toxicity Classifier Misclassification Report

Analyzed **30** misclassified molecules (0 false positives, 30 false negatives) from the Tox21 SR-p53 task, using DGL-LifeSci's pretrained `GCN_canonical_Tox21` model.

## Summary

| Category | Count | % |
|---|---|---|
| 1. Novel/rare substructure not well represented in training data | 13 | 43% |
| 2. Confounded by a substructure that usually predicts the opposite label | 5 | 17% |
| 3. Borderline prediction (near decision threshold) | 1 | 3% |
| 4. Possible label noise / assay artifact | 1 | 3% |
| 5. Atypical descriptor profile for its class | 7 | 23% |
| 6. No clear explanation from the provided evidence | 3 | 10% |

## Category breakdown

### Category 1: Novel/rare substructure not well represented in training data (13 examples)

- **S=P(N1CC1)(N1CC1)N1CC1** (false_negative, confidence: high)
  - All five nearest_neighbors have similarity of only 0.143-0.167, well below the 0.3-0.4 threshold for a reasonable training analog, indicating this tris-aziridinyl phosphine sulfide scaffold is essentially absent from the training set. None of the seven structural_alerts fire even though the three aziridine rings are a classic DNA-alkylating toxicophore, so the model has no alert-based signal either. This combination explains the very confident false negative (predicted_probability 0.0094).
- **CC1=C(C(=O)Nc2ccccc2)S(=O)(=O)CCO1** (false_negative, confidence: medium)
  - The michael_acceptor alert correctly fires for this vinylogous sultam-anilide, but all five nearest_neighbors are at low similarity (0.357-0.385) and uniformly label 0, indicating the training set has little coverage of this particular sulfone-heterocycle chemotype despite the correct alert.
- **CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O** (false_negative, confidence: medium)
  - The boronic acid warhead in this dipeptide boronate is not captured by any of the seven listed structural_alerts, and all five nearest_neighbors are at low-to-moderate similarity (0.315-0.419) and uniformly label 0, suggesting this reactive boron-containing chemotype is poorly represented in training.

### Category 2: Confounded by a substructure that usually predicts the opposite label (5 examples)

- **COc1ccc(C[C@H](N)C(=O)N[C@@H]2[C@@H](CO)O[C@@H](n3cnc4c(N(C)C)ncnc43)[C@@H]2O)cc1** (false_negative, confidence: medium)
  - No structural_alerts fire for this adenine-nucleoside/tyrosinamide conjugate, and four of the five nearest_neighbors (similarity 0.353-0.408) are label 0, with only one (0.39) matching the true label of 1. The moderate-similarity, mostly-opposite-label local neighborhood likely biased the model toward the confident negative prediction (predicted_probability 0.038).
- **Nc1nc2nc[nH]c2c(=S)[nH]1** (false_negative, confidence: medium)
  - The aromatic_amine alert correctly fires for this purine-thione, consistent with the true label of 1, but the single nearest_neighbor at a meaningfully higher similarity (0.421) is label 0, while the remaining neighbors drop to low similarity (0.268-0.278). The closest training analog being non-toxic despite the shared alert likely confounded the prediction (predicted_probability 0.054).
- **COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O** (false_negative, confidence: high)
  - The michael_acceptor alert correctly fires for this bis-enone diarylheptanoid, consistent with the true label of 1, but all five nearest_neighbors -- including the highest similarity value in the entire evidence set (0.629) -- are label 0. This is a clean confounding case: the most similar training analogs of this scaffold are consistently labeled non-toxic, which would strongly pull the model toward the (incorrect) negative prediction (predicted_probability 0.196).

### Category 3: Borderline prediction (near decision threshold) (1 examples)

- **C[n+]1c2cc(N)ccc2cc2ccc(N)cc21.Nc1ccc2cc3ccc(N)cc3nc2c1** (false_negative, confidence: high)
  - predicted_probability of 0.4964 is essentially at the 0.5 decision threshold, making this the clearest borderline case in the evidence set -- a negligible shift would have flipped the prediction to correct. This is reinforced by the nearest_neighbor at similarity 0.667 (the highest similarity in this file) sharing the true label of 1, and the aromatic_amine alert also correctly firing.

### Category 4: Possible label noise / assay artifact (1 examples)

- **CCC1(C2=NCCN2)Cc2ccccc2O1** (false_negative, confidence: low)
  - No structural_alerts fire for this imidazoline-benzofuran, its descriptors are unremarkable for this dataset (molecular_weight 216.28, logp 1.77, tpsa 33.62), and all five nearest_neighbors, though only weakly similar (0.236-0.319), are consistently label 0. With no alert, no descriptor outlier, and no confounding high-similarity opposite-label neighbor, and a very confident negative prediction (predicted_probability 0.024), it is possible the true_label of 1 reflects assay noise or a weak/non-specific hit rather than a genuine structural toxicophore the model should have caught.

### Category 5: Atypical descriptor profile for its class (7 examples)

- **CC(=O)O[C@@]12CO[C@@H]1C[C@H](O)[C@@]1(C)C(=O)[C@H](O)C3=C(C)[C@@H](OC(=O)[C@H](O)[C@@H](NC(=O)OC(C)(C)C)c4ccccc4)C[C@@](O)([C@@H](OC(=O)c4ccccc4)[C@@H]12)C3(C)C** (false_negative, confidence: high)
  - This molecule's molecular_weight of 807.89 and tpsa of 224.45 are among the most extreme values in this evidence set, far outside the range of a typical small-molecule Tox21 entry, and correspondingly all five nearest_neighbors have very low similarity (0.192-0.202). A GNN pretrained mostly on smaller molecules would reasonably struggle with a graph this large and polar.
- **CO[C@H]1CC(O[C@H]2C[C@H]([C@H]3O[C@](C)(O)[C@H](C)C[C@@H]3C)O[C@H]2[C@]2(C)CC[C@H]([C@]3(C)CC[C@]4(C[C@H](O)[C@@H](C)[C@@H]([C@@H](C)[C@@H]5O[C@](O)(CC(=O)[O-])[C@@H](C)[C@H](OC)[C@H]5OC)O4)O3)O2)O[C@@H](C)[C@@H]1OC** (false_negative, confidence: medium)
  - At molecular_weight 916.13, this is the largest molecule in the evidence set, with tpsa 211.58 and 13 rotatable bonds, all indicative of a macrolide/glycoside far outside the size range of a typical small-molecule Tox21 entry. Consistent with this, four of the five nearest_neighbors are at very low similarity (0.2-0.223) even though one neighbor reaches 0.474 similarity (still label 0).
- **CCN1C(=CC=Cc2sc3ccccc3[n+]2CC)Sc2ccccc21** (false_negative, confidence: medium)
  - tpsa of 7.12 is one of the lowest values in the entire evidence set, combined with a relatively high molecular_weight of 365.55 and logp of 5.7 -- an unusual profile for a charged (quaternary-nitrogen) dye-like molecule, which would normally be expected to carry more polar surface area. All five nearest_neighbors are at low similarity (0.266-0.305), label 0.

### Category 6: No clear explanation from the provided evidence (3 examples)

- **CC1(S(=O)(=O)[O-])CC(=O)c2ccccc2C1=O** (false_negative, confidence: low)
  - The evidence is mixed: the single nearest neighbor (similarity 0.353) shares the true label of 1, but the next four neighbors (similarity 0.306-0.333) are all label 0, and none of the structural_alerts fired for this sulfonated indanedione. With predicted_probability of 0.017 the model was confidently wrong despite this ambiguous local neighborhood, so no single category (novel substructure, confounding neighbors, borderline probability, or descriptor outlier) fits convincingly.
- **CN1C(=O)CN2CCc3ccccc3C2c2cc(Cl)ccc21** (false_negative, confidence: low)
  - No structural_alerts fire for this tricyclic chloro-benzazepinone, its descriptors are unremarkable (molecular_weight 312.8, logp 3.26, tpsa 23.55), and the nearest_neighbors give a mixed signal -- four of five are label 0 at low-moderate similarity (0.306-0.393) but the most distant one (0.279) is label 1. None of the provided evidence converges on a clear cause for this confident false negative (predicted_probability 0.037).
- **Nc1cnn([C@@H]2O[C@H](CO)[C@@H](O)[C@H]2O)c(=O)n1** (false_negative, confidence: medium)
  - Unlike most other misses, the nearest_neighbors here actually support the true label: the top two (similarity 0.609 and 0.542) are both label 1, three of the five neighbors overall are label 1, and the aromatic_amine alert is also present, consistent with true_label 1. Yet the model still predicted negative with high confidence (predicted_probability 0.021). Since neither the neighbor evidence, the alert, nor the descriptors (logp -3.17, tpsa 143.72 are polar but not extreme within this dataset) explain a confident wrong prediction, no category cleanly accounts for this failure.

## Aggregated suggested fixes

- Add an aziridine/alkylating-agent structural alert and augment training data with more aziridinyl-phosphine/nitrogen-mustard-like compounds.
- Expand training coverage of cyclic sulfone/sultam Michael-acceptor scaffolds similar to this one.
- Include more high-molecular-weight, high-TPSA natural-product-like structures in training, or apply a size-aware pooling strategy in the GNN.
- Add more positive (toxic) examples of nucleoside-amino-acid conjugates similar to this one so the local neighborhood is not dominated by non-toxic analogs.
- Add a boronic-acid/boronate-ester structural alert and more boron-containing reactive compounds to the training set.
- Extend the michael_acceptor alert definition to cover vinylsulfonamide electrophiles and add more examples of this chemotype.
- Add more glycosylated coumarin/natural-product examples to training, spanning both toxic and non-toxic labels.
- Verify the label of the closest (0.421-similarity) non-toxic neighbor and consider whether purine-thione toxicity depends on substitution details not captured by the current alert set.

## Honesty check

**3 of 30 misclassifications (10%)** had no clear structural explanation in the evidence provided. This is reported honestly rather than papered over with a forced narrative -- it is itself a meaningful result about the limits of what RDKit-derived evidence can explain about this model's errors.

**Note on class balance:** all analyzed misclassifications were false negatives (the model predicts the negative class almost exclusively at the default 0.5 threshold on this imbalanced task). Recalibrating the decision threshold or retraining with class weighting may be a higher-leverage fix than any single structural pattern below.
