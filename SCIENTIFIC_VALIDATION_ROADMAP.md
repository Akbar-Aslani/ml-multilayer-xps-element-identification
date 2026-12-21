# Scientific validation roadmap

## Stage A — software validation
- Re-run the generator with a fixed seed and verify identical outputs.
- Confirm all spectra from one sample remain in one split.
- Report micro/macro F1, precision, recall, exact-match accuracy and per-element scores.

## Stage B — forward-model validation
- Compare peak positions and line shapes with documented reference spectra.
- Replace illustrative chemical shifts and doublet parameters with source-traceable values for each chemical state.
- Benchmark multilayer spectra against NIST SESSA or other validated forward calculations.
- Model analyzer response, inelastic background, charging, roughness and sputter mixing with explicit assumptions.

## Stage C — external validation
- Use measured spectra only where redistribution and publication are permitted.
- Keep all spectra from a physical specimen in a single data partition.
- Freeze the model before evaluating the independent test set.
- Report confusion matrices, calibration, uncertainty and failure cases.
- Do not claim experimental performance from synthetic-only evaluation.

## Stage D — inverse problem extensions
- Estimate elemental fractions and layer thicknesses, not just element presence.
- Quantify parameter identifiability and uncertainty.
- Compare ML outputs with constrained physical fitting / optimization.
