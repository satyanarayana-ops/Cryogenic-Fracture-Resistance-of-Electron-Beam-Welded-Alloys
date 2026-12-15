PHOTON-Frac: README
Physics-Guided Multimodal Transformer Learning for Uncertainty-Calibrated Prediction of Cryogenic Fracture Performance in Electron-Beam-Welded Multicomponent Alloys
1. Overview
PHOTON-Frac is a research-grade deep learning framework for predicting cryogenic fracture performance in electron-beam-welded multicomponent alloys. It fuses three imaging modalities (XCT, EBSD, EPMA) with physics-derived features using a transformer-based multimodal architecture, providing calibrated uncertainty estimates and interpretability.

The pipeline is organized into 11 outline steps (searchable via [OUTLINE STEP N] in the code).

2. Key Features
Feature	Description
SAM 2 Segmentation	Automatic mask generation for welding/microstructural images, with disk cache and graceful fallback to classical CV (Otsu)
Self-Supervised MAE	Masked-image learning pretraining (75% masking) to extract visual representations
HL-HGAT	Hodge-Laplacian Heterogeneous Graph Attention Network modelling defect–grain–grain-boundary relationships
Physics-Constrained Alignment	Cross-modal alignment layer injecting physics priors into every modality
Multimodal Transformer Fusion	6-layer, 8-head transformer encoder over modality tokens
Fracture-Regime Gating	Mechanism-sensitive gating layer identifying fracture regimes
Physics-Consistency Regularization	Penalizes physically implausible predictions (e.g., negative K_IC, porosity mismatch)
Multi-Target Prediction	K_IC, ductility, P_init, anisotropy
SWA + Split Conformal Prediction	Stabilized weights + calibrated prediction intervals (α = 0.05)
SHAP Explainability	Permutation-based feature importance
Detection Evaluation	Precision, Recall, F1, IoU, mAP@0.5, mAP@0.5:0.95
