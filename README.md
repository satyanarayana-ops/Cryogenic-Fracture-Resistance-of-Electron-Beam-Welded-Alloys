# Cryogenic-Fracture-Resistance-of-Electron-Beam-Welded-Alloys
Uncertainty-Calibrated Assessment of Cryogenic Fracture Resistance in Electron-Beam-Welded Multicomponent Alloys Using Physics-Guided Integration of Heterogeneous Material Characterization Data
PHOTON-Frac
Physics-Guided Multimodal Transformer Learning for Uncertainty-Calibrated Prediction of Cryogenic Fracture Performance in Electron-Beam-Welded Multicomponent Alloys
1. Overview
PHOTON-Frac is a physics-guided multimodal deep learning framework designed to investigate fracture-related performance in electron-beam-welded multicomponent alloys.

The framework integrates three complementary characterization modalities:

X-ray Computed Tomography (XCT): Captures internal defects, pores, and crack-related structural information.
Electron Backscatter Diffraction (EBSD): Provides microstructural crack descriptors, including crack length and initiation characteristics.
Electron Probe Microanalysis (EPMA): Extracts image-based intensity and microstructural proxy features.
These modalities are combined using transformer-based visual encoders, a heterogeneous graph attention network, physics-constrained multimodal alignment, and fracture-regime gating.

The framework predicts four fracture-related targets and incorporates split conformal prediction to estimate uncertainty intervals.

Main Features
Multimodal XCT, EBSD, and EPMA data integration.
Transformer-based visual feature extraction.
U-Net-based XCT defect segmentation.
Heterogeneous Graph Attention Network (HL-HGAT).
Physics-constrained feature alignment.
Multimodal transformer fusion.
Fracture-regime mixture-of-experts gating.
Multi-target regression.
Split conformal uncertainty estimation.
Detection metrics and permutation-based feature importance.
Stochastic Weight Averaging (SWA).
CPU development and GPU training configurations.
2. Framework Architecture
The PHOTON-Frac architecture consists of the following major modules:

Multimodal Data Acquisition
Feature Extraction
Physics-Constrained Alignment
Multimodal Transformer Fusion
Fracture-Regime Gating
Multi-Target Prediction
Uncertainty Quantification

