# Coordinate validation and provenance

The archived protocol was fixed within the project before the single test-dev evaluation. The 23 final checkpoints generated 46 exports at 960 and 640 pixels. The public implementation separates prediction export, scoring and figure rendering. The original weights, dataset and per-image files remain outside this repository.

## Verification after export

The first consistency check assumed identical scaling on both axes. Let rw and rh be the actual width and height resize ratios. The loader's integer dimensions can give rw ≠ rh. In the r1 verification check, the reference x coordinate is clipped to [0,W] after multiplication by rw/rh. The y coordinate is clipped to [0,H]. This compares reference boxes with serialized GT in the export coordinate system. The largest observed residual was 0.00159 px, below the 0.02 px tolerance.

The correction changed only the verification comparison. Scores use the original annotations and the original predictions, including the frozen inverse mapping. No new inference or threshold choice was made. In particular, the residual is not an estimate of the prediction displacement.

## Prediction displacement

The frozen `ops.scale_boxes` mapping uses one gain. The horizontal discrepancy under unequal resize ratios affected 0/548 validation images and 1,084/1,610 test-dev images, reaching 4.864 original-image pixels at 640 and 3.098 at 960. Even a small offset can change IoU for a tiny object. A common mapping does not imply identical effects across detectors. The analysis provides no corrected-coordinate counterfactual.

## Decision rules and public code

For each seed the 1× anchor is the number of false positives from A at 960 with confidence 0.25 on that split. At each global budget, tied confidence scores stay together. The score rule is fixed, while the attained thresholds can vary by method and split. Native metrics use the top 300. The separate ignore-region comparison uses the top 500 after filtering. The paired image bootstrap reports pointwise 95% intervals for 29 contrasts and 986 endpoints.

The public [protocol](../evaluation/protocol.json) retains the archival settings and relative identities. The original authorization mechanism is not distributed. The software supports independent experiments with explicitly supplied inputs, using the original digests by default or a separately labelled independent-weight check. Publishing the code does not reopen the historical evaluation. The public manifest is independently hashed. Its original source hashes are archival identifiers, not checksums of the reorganized Python files.
