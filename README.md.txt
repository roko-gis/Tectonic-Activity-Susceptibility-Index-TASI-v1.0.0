# Tectonic Activity Susceptibility Index (TASI) v1.0.0

**A QGIS Processing Toolbox algorithm for research-grade spatial modelling of relative tectonic activity susceptibility**

**Version:** 1.0.0
**Platform:** QGIS 3.x with Python and Processing support
**Developed and tested with:** QGIS 3.44.13
**Author:** Rosen Iliev
**Affiliation:** Space Research and Technology Institute, Bulgarian Academy of Sciences (SRTI-BAS), Remote Sensing and GIS Department
**Contact:** ilievrosen@space.bas.bg

---

## Funding and Acknowledgements

This software was developed within the framework of the COST Action CA24144 – ANTICIPATE: Extended-range Multi-hazard Predictions and Early Warnings and was nationally co-funded by the project “Space and Ground Technologies for Studying Cascading Multi-hazard Events – Models, Applications, Precursors (SPARC)”, supported under Co-funding Contract No. KP-06-COST/23, dated 18 August 2026, concluded between the Space Research and Technology Institute at the Bulgarian Academy of Sciences (SRTI-BAS) and the Bulgarian National Science Fund (BNSF) within the framework of BNSF-1.009 – “Procedure for Providing National Co-Funding for the Participation of Bulgarian Research Teams in Established Actions in Science and Technology.”

The SPARC project provides national co-funding for the participation of Bulgarian research teams in COST Action CA24144 – ANTICIPATE, supported by COST (European Cooperation in Science and Technology).

For more information, please visit the official COST Action CA24144 page and the ANTICIPATE website.

---

## Overview

The Tectonic Activity Susceptibility Index (TASI) is a research-oriented QGIS Processing Toolbox algorithm developed for the spatial modelling of relative susceptibility to tectonic activity.

The software integrates historical earthquake epicentres with geophysical, topographic, and geomorphometric predictor variables inside a spatially blocked machine-learning framework. TASI produces a spatially continuous surface in which each pixel expresses a model-derived relative measure of tectonic activity susceptibility. Together with this surface, the algorithm generates companion products describing ensemble disagreement, spatial diagnostics, and calibration behaviour.

TASI was designed with three scientific priorities in mind:

1. **Spatial honesty.** Because neighbouring locations in geoscientific datasets are rarely statistically independent, conventional random cross-validation tends to overestimate model skill. TASI therefore organises model training and validation around spatially disjoint blocks, and reports the resulting (generally more conservative) performance metrics.

2. **Explicit acknowledgement of uncertainty.** The algorithm does not present a single "best" model. Instead, it trains an ensemble of spatially bootstrapped models and reports their disagreement as a per-pixel uncertainty estimate.

3. **Clear separation between relative susceptibility and absolute hazard.** The output of TASI is a *relative* index conditioned on a case-control sampling design. It is **not** an earthquake probability, a recurrence rate, or a ground-motion estimate.

TASI is intended to serve as a spatial predictor or conditioning layer within broader seismic-hazard, multi-hazard, and cascading-hazard analytical frameworks. It is **not** a substitute for probabilistic seismic hazard assessment (PSHA), deterministic seismic hazard assessment, or earthquake recurrence modelling.

---

## Role in Multi-Hazard and Cascading-Hazard Frameworks

TASI is conceived first and foremost as a **conditioning layer for multi-hazard and cascading-hazard analysis**. Its design reflects the specific requirements of these frameworks, which often need a spatially continuous, uncertainty-aware, and reproducible representation of where tectonic activity is most likely to interact with other environmental processes.

### Why tectonic susceptibility matters for multi-hazard analysis

In many regions, earthquakes are not isolated hazards. They act as **initiating** or **conditioning** processes that can trigger or amplify other natural hazards. A spatially explicit representation of tectonic susceptibility is therefore a natural first layer in any multi-hazard assessment: it identifies where subsequent hazard chains are most likely to begin or be modulated by tectonic activity.

Typical multi-hazard combinations in which TASI can participate:

```
                         TASI
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
        ▼                 ▼                 ▼
   Seismic             Landslide          Liquefaction
   Hazard              Susceptibility     Susceptibility
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
                          ▼
              Multi-Hazard Spatial Integration
                          │
                          ▼
              Exposure · Vulnerability · Risk
```

Examples of specific interactions that benefit from a TASI conditioning layer:

- **Earthquake-triggered landslides** — TASI identifies source regions for co-seismic slope failures, feeding into landslide-susceptibility models through a shared tectonic conditioning layer.
- **Earthquake-triggered liquefaction** — TASI provides a spatial prior on where strong ground motion may occur, complementing soil- and groundwater-based liquefaction models.
- **Earthquake-triggered rockfalls and slope instability** — TASI can serve as a seismic-source proxy in rockfall hazard frameworks, especially where active faults are poorly mapped.
- **Earthquake and flood interaction** — in regions where seismic activity can destabilise river banks, lakes or dams, TASI provides the seismic conditioning component of the compound hazard.
- **Earthquake and wildfire interaction** — in dryland or Mediterranean settings, seismic activity may precondition slopes and fuels for post-seismic fire behaviour.

### Why tectonic susceptibility matters for cascading-hazard analysis

Cascading hazards are chains in which the occurrence of one hazard alters the probability or intensity of subsequent hazards. Tectonic activity frequently acts as the **trigger** of such chains. Because TASI provides a spatially continuous and reproducible susceptibility surface, it can be inserted as the first node in a cascade model without requiring the user to fit a separate tectonic susceptibility model for each downstream hazard.

A conceptual cascade pathway that TASI can initiate:

```
        Tectonic Activity Susceptibility (TASI)
                          │
                          ▼
                   Earthquake Hazard
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
        ▼                 ▼                 ▼
   Landslides        Liquefaction        Rockfalls
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
                          ▼
          Infrastructure Damage · Disruption
                          │
                          ▼
              Secondary Environmental Hazards
                          │
                          ▼
                Cascading Consequences
```

Additional cascade pathways that TASI can support:

- earthquake → landslide dam → outburst flood;
- earthquake → liquefaction → foundation failure → structural collapse;
- earthquake → rockfall → road / railway blockage → emergency-response delay;
- earthquake → sediment triggering → debris flow during subsequent rainfall;
- earthquake → reservoir / dam damage → downstream flood;
- earthquake → pipeline rupture → industrial / environmental release;
- earthquake → cascading infrastructure failure (power, water, communication).

### What TASI provides to these frameworks

For multi-hazard and cascading-hazard analyses, TASI contributes:

- a **spatially continuous** susceptibility surface, ready for raster algebra and overlay with other hazard layers;
- an **explicit uncertainty layer** (ensemble disagreement), so downstream users can weight or mask low-confidence regions;
- **reproducible metadata** (JSON + Excel), ensuring that the tectonic component of a multi-hazard study is fully documented;
- a **spatially validated** product, so that its performance claims are honest and its contribution to the integrated analysis is transparent;
- **calibration diagnostics**, allowing downstream users to reason about how TASI's predicted probabilities behave under the case-control design.

### What TASI does **not** provide in these frameworks

It is equally important to be explicit about the boundaries. TASI does **not**:

- compute multi-hazard indices or combined risk metrics;
- model interactions or dependencies between hazard processes;
- simulate cascade propagation, timing, or runout;
- calculate exposure, vulnerability, or consequences;
- replace process-based models for landslides, liquefaction, floods, or rockfalls;
- substitute for probabilistic seismic hazard assessment (PSHA).

---

## Scientific Background

### Why relative susceptibility?

Historical earthquake catalogues record where earthquakes have occurred, not where they have not. A catalogue is therefore a sample of *presence* observations. To apply supervised machine learning, TASI constructs a **case-control** (or *presence-background*) classification problem by pairing earthquake locations with spatially distributed background samples drawn from the same valid analysis domain.

This sampling design has an important consequence. The probabilities produced by the classifier are **conditional on the sampling scheme** and cannot be interpreted directly as physical earthquake probabilities. They express, rather than the likelihood of an earthquake occurring at a location within a given time interval, the extent to which that location resembles the environmental and geophysical characteristics of historical earthquake locations, relative to the background sample.

### Why spatial blocking?

Spatial autocorrelation is intrinsic to geoscientific data. If training and validation samples are drawn at random across the study area, spatially proximate observations may end up in both sets, and the model may effectively be evaluated on data that closely resembles its training data. This produces optimistic metrics that do not reflect the model's true ability to generalise to unseen regions.

TASI addresses this by dividing the study area into spatial blocks and using block-wise grouping in cross-validation. Validation observations are therefore spatially separated from their corresponding training observations. The default block size is approximately 50 km, but the algorithm can estimate an adaptive block size from the spatial density of the training events — large enough that each block contains a meaningful number of observations, while remaining small enough to preserve a reasonable number of folds.

### Why declustering?

Earthquake catalogues commonly contain sequences — mainshock–aftershock clusters, foreshock sequences, and swarms — in which many recorded events represent a single underlying seismic episode. If such events are treated as independent training samples, the model may learn local patterns associated with individual sequences rather than broader tectonic controls.

TASI includes an optional space-time declustering step, offering both the classical **Gardner–Knopoff (1974)** windows and the revised **Uhrhammer (1986)** windows. Declustering is applied *before* pixel-level spatial deduplication, so that when several events of the same sequence fall within a single pixel, only the largest remaining mainshock contributes to the training set.

Declustering is **disabled by default**. Whether it is scientifically appropriate depends on the objective: when the goal is to model broad tectonic susceptibility, declustering is usually recommended; when aftershocks and sequences are themselves the phenomenon of interest, removing them may discard relevant information.

### Why calibration?

Tree-based classifiers such as Random Forest (Breiman, 2001) and LightGBM (Ke et al., 2017) produce probability-like outputs whose numerical values need not be well calibrated, especially at the extremes of the predicted range. TASI optionally applies **sigmoid** (Platt, 1999) or **isotonic** calibration inside each ensemble member, and reports calibration diagnostics such as the Brier score, the Expected Calibration Error, and a binned calibration curve.

It is essential to distinguish calibration from hazard estimation. Calibrating a classifier improves the statistical interpretation of its predicted class probabilities under the case-control design. It does **not** transform those probabilities into absolute earthquake occurrence rates.

### Why an ensemble?

A single trained model represents one realisation of a stochastic learning procedure and provides no intrinsic indication of how sensitive its predictions are to perturbations of the training data. TASI instead trains an ensemble of spatially bootstrapped models — by default nine — and computes the per-pixel standard deviation of their predictions as an **ensemble disagreement** layer. Regions of low disagreement indicate consistent predictions across model realisations, while high disagreement identifies areas where the estimate is sensitive to the specific composition of the training data.

In multi-hazard and cascading-hazard workflows, this disagreement layer is particularly valuable: it allows downstream analyses to propagate uncertainty from the tectonic component into the integrated hazard or risk assessment.

### Why spatial diagnostics?

After model fitting, the residuals (observed minus predicted values) may still exhibit spatial structure that the predictors have not captured. TASI reports **Moran's I** (Moran, 1950) on out-of-fold residuals, using row-standardised k-nearest-neighbour weights (k = 8 by default), together with analytical and — for smaller samples — permutation-based p-values. A second, global Moran's I is computed on the final smoothed susceptibility surface to describe its overall spatial structure.

### Multicollinearity control

When several predictors are strongly correlated, the estimated importance of individual features becomes unstable. TASI reports the **Variance Inflation Factor** (VIF) for each feature, using established interpretive thresholds (O'Brien, 2007), so that the user can identify and, if necessary, revise redundant predictors before relying on feature-importance results.

---

## Methodological Workflow

The TASI workflow separates catalogue conditioning, feature generation, model development, prediction, uncertainty estimation, and diagnostics into distinct analytical stages. This separation is deliberate: each stage influences the statistical interpretation of the final surface, and documenting them independently supports reproducibility.

```
Historical earthquake catalogue
            ↓
   Catalogue validation and optional
   space-time declustering
            ↓
   Spatial deduplication
            ↓
   Predictor raster stack
            ↓
   Local feature engineering
            ↓
   Presence + background sampling
            ↓
   Spatially blocked cross-validation
            ↓
   Random Forest  /  LightGBM
            ↓
   Probability calibration
            ↓
   Spatially bootstrapped ensemble
            ↓
   ┌────────────────┬────────────────┐
   │                │                │
   ↓                ↓                ↓
Susceptibility  Ensemble        Spatial
  surface       disagreement    diagnostics
   ↓
 Smoothing and 5-class classification
            ↓
 Excel report and JSON metadata
```

---

## Input Data

TASI requires three categories of input.

**Historical earthquake epicentres.** A point vector layer representing the catalogue of earthquakes used to define the spatial distribution of observed tectonic activity. The algorithm records the number of raw catalogue events, the number successfully extracted onto the analysis grid, the number remaining after optional declustering, and the number of unique spatial training locations.

**Base raster.** A raster layer that defines the analysis grid, the extent of the outputs, and the projected coordinate reference system. The base raster **must** use a projected CRS with metric linear units, because the algorithm relies on metric distances for spatial blocking, declustering windows, neighbourhood operations, edge-buffer construction, and distance-based sampling.

**Predictor rasters.** One or more raster layers representing geophysical, topographic, geomorphometric, or other spatially continuous variables that are scientifically justified for the study region. Typical geophysical predictors include gravity anomalies, crustal thickness, heat-flow maps, and magnetic anomalies. Typical topographic and geomorphometric predictors include digital elevation models, slope, curvature, terrain derivatives, and lineament-density products. The algorithm does not assume that any particular predictor set is universally optimal — predictor selection should be grounded in the geological and geophysical context of the region.

An optional user-supplied **background point layer** may be provided in place of the internal background sampling routine.

---

## Predictor Feature Engineering

For every predictor raster, TASI can derive a set of local statistical features within a moving window. These features are designed to let the model represent not only the value of a predictor at a location, but also aspects of its local spatial structure.

The available statistics are:

- **Mean** — the local window average of the predictor.
- **Standard deviation** — local spatial variability within the window.
- **Gradient mean** — the window-averaged magnitude of the spatial gradient.
- **Gradient standard deviation** — local variability of gradient magnitude.
- **Laplacian mean** — the window-averaged Laplacian (a measure of local curvature).
- **Laplacian standard deviation** — local variability of the Laplacian.

The **mean** is the default feature. Additional statistics should be enabled only when local spatial variability or second-order structure is scientifically justified for the study, as each additional statistic increases the feature space and may introduce multicollinearity.

---

## Model Selection

TASI supports two machine-learning classifiers.

**Random Forest** (Breiman, 2001) is a robust nonlinear ensemble of decision trees. It is generally the more stable choice when the number of independent earthquake observations is limited, and it handles moderate predictor dimensionality well.

**LightGBM** (Ke et al., 2017) is a gradient-boosting implementation that can exploit larger training samples and capture finer nonlinear interactions among predictors. It becomes increasingly attractive as the number of independent events grows.

The implementation provides the following empirical guidance, based on the number of independent earthquake events:

| Independent events | Practical recommendation |
|---|---|
| 50 – 150 | Random Forest is generally preferred |
| 150 – 300 | Comparison zone — evaluate both models by spatial cross-validation |
| > 300 | LightGBM becomes increasingly suitable |

These ranges are empirical and should not be interpreted as universal statistical thresholds. The appropriate model depends on the number of independent events, predictor dimensionality, the spatial distribution of observations, predictor quality, the extent of the study area, the sampling design, and the validation design. Final model selection should be based on the complete set of spatial validation and diagnostic results.

The algorithm can automatically downgrade LightGBM to Random Forest when the number of available events is below a configurable threshold.

---

## Output Products

A TASI run produces a set of complementary spatial and analytical outputs.

**Relative susceptibility raster.** The principal output. A continuous raster whose values express the modelled relative susceptibility to tectonic activity within the analysis domain. Higher values indicate locations that the trained model associates more strongly with the spatial characteristics represented by the historical earthquake locations and the selected predictor set. The values are comparative, not absolute.

**Smoothed relative susceptibility raster.** A spatially smoothed version of the relative susceptibility raster. Its values express the modelled relative susceptibility to tectonic activity after reducing local-scale spatial variability. Higher values indicate locations that remain more strongly associated with the spatial characteristics represented by the historical earthquake locations and the selected predictor set. The values are comparative, not absolute.

**Ensemble disagreement raster.** The per-pixel standard deviation of the ensemble predictions. This layer is intended to be read together with the susceptibility surface, not independently. High disagreement signals sensitivity to model perturbation; low disagreement indicates consistency across ensemble members. In multi-hazard workflows, this layer can be used to weight or mask the tectonic contribution to the integrated hazard.

**Five-class cartographic map.** A quantile-based classification of the smoothed surface into five classes. The classification is intended primarily for visualisation; quantile breaks are defined by the rank distribution of the pixel values and do not correspond to physical thresholds.

**Excel analytical report.** A multi-sheet workbook containing performance metrics, cross-validation results, calibration diagnostics, feature importance, multicollinearity diagnostics, declustering statistics, spatial autocorrelation diagnostics, out-of-fold predictions and residuals, and a written scientific description with limitations.

**JSON metadata.** A machine-readable record of the processing configuration, environment versions, and diagnostic results, intended to support reproducibility. In integrated multi-hazard studies, this metadata ensures that the tectonic component of the analysis is fully documented.

**Trained model archive.** A joblib file containing the fitted ensemble, the imputers, the feature names, the out-of-fold threshold, and the feature-importance vectors.

---

## Performance Metrics and Diagnostics

TASI reports several complementary metrics, each addressing a different aspect of model behaviour.

**Discrimination** is summarised by the ROC AUC and the Precision-Recall AUC (Average Precision). ROC AUC describes the model's ability to rank positive and background observations across thresholds; it does not describe calibration. PR-AUC is more informative when positives are relatively rare, but its value depends on the sampling design and should be interpreted accordingly.

**Calibration** is summarised by the Brier score, the Expected Calibration Error, and a binned calibration curve. Lower Brier scores indicate better probabilistic accuracy. The calibration curve compares predicted and observed rates across probability bins.

**Classification performance** at a threshold derived from the out-of-fold predictions is summarised by the F1 score, the Matthews Correlation Coefficient (MCC), sensitivity, specificity, precision, and the elements of the confusion matrix. MCC is preferred when class proportions are unequal, as it uses all four confusion-matrix cells.

**Multicollinearity** is assessed through the Variance Inflation Factor (VIF) for each feature. High VIF values indicate that a feature is strongly predictable from the others; the algorithm reports the number of features above common thresholds and flags potential issues.

**Residual spatial autocorrelation** is evaluated through Moran's I on out-of-fold residuals. A residual pattern consistent with spatial randomness suggests that the model has captured a substantial portion of the spatial structure present in the data. Significant positive autocorrelation may indicate remaining unexplained spatial structure; significant negative autocorrelation is unusual and warrants caution.

**Global spatial autocorrelation** is evaluated on a random subsample of the smoothed susceptibility surface, providing a coarse description of the overall spatial organisation of the final map.

In addition, TASI reports a **baseline** comparison with a logistic regression, an **independent hold-out** evaluation on spatially disjoint blocks, a **quick leakage diagnostic** based on a sampled Gardner–Knopoff clustering ratio, an **edge-effect diagnostic** comparing boundary-band and interior predictions, and the results of a **built-in declustering self-test**.

---

## Interpretation

The TASI value at a pixel is a model-derived measure of relative susceptibility. Higher values indicate stronger modelled association between the location's predictor characteristics and those of historical earthquake locations, under the chosen predictor set and sampling design. They do not imply that an earthquake is more likely to occur at that location within a particular time interval by the same numerical proportion.

For scientific interpretation, the susceptibility surface should always be considered together with its companion products: the ensemble disagreement layer, the predictor importance results, the validation and calibration metrics, the residual and global spatial diagnostics, the catalogue limitations, and independent geological knowledge of the study region.

The five-class cartographic classification is not a set of hazard classes. It is a quantile division of the modelled surface, useful for visual communication but not for quantitative comparison across studies.

In multi-hazard and cascading-hazard applications, the TASI surface should be treated as **one conditioning input among several**. Its contribution to the final integrated assessment should be documented, and its uncertainty should be propagated into downstream analyses whenever possible.

---

## Limitations and Scientific Considerations

TASI is a research tool, and its outputs are subject to a number of important limitations that should be understood before interpretation.

The most fundamental limitation is that TASI produces a **relative** susceptibility index rather than an absolute earthquake probability. The classifier is trained on presence and background samples, and the resulting probabilities depend on the case-control sampling design. They should not be interpreted as annual earthquake probabilities, return periods, recurrence probabilities, seismicity rates, or ground-motion exceedance probabilities.

TASI does **not** perform temporal earthquake forecasting. It represents spatial relationships. It does not model seismic-cycle evolution, earthquake recurrence intervals, time-dependent fault loading, aftershock forecasting, stress-transfer dynamics, or earthquake sequence behaviour. Optional declustering reduces the influence of earthquake sequences in the training catalogue but does not constitute a temporal forecasting model.

The quality of the susceptibility surface depends strongly on the quality of the training catalogue. Spatial completeness, temporal completeness, magnitude completeness, epicentral and hypocentral accuracy, reporting practices, and catalogue duration all influence the resulting model. Spatial patterns in the catalogue may reflect both tectonic processes and observation practices.

The model cannot compensate for poor-quality or inappropriate predictor datasets. Predictors should be evaluated for spatial resolution, positional accuracy, completeness, temporal relevance, measurement uncertainty, and compatibility with the analysis grid.

Machine-learning predictions are less reliable when applied to predictor conditions substantially different from those represented in the training data. TASI does not guarantee reliable extrapolation outside the predictor-space range represented by the training observations.

Spatial blocking reduces, but does not eliminate, spatial dependence in the underlying data. Residual Moran's I is retained as an additional diagnostic and should be treated as a relative rather than an absolute measure of remaining structure.

Whether earthquakes should be declustered depends on the scientific question. If aftershocks or earthquake sequences are themselves relevant to the phenomenon being modelled, removing them may eliminate information of interest. The choice should be justified according to the intended interpretation of the susceptibility model.

Ensemble disagreement provides information about model variability but does not represent all sources of uncertainty. A complete uncertainty assessment would require explicit treatment of catalogue uncertainty, predictor uncertainty, geological uncertainty, structural model uncertainty, parameter uncertainty, and temporal non-stationarity.

**In multi-hazard and cascading-hazard applications specifically**, TASI should not be interpreted as a substitute for the downstream process models (landslide, liquefaction, flood, wildfire, etc.). It provides a tectonic conditioning layer; the physical modelling of each downstream hazard remains the responsibility of dedicated tools and datasets. Likewise, TASI does not model hazard interactions, cascade propagation, exposure, vulnerability, or consequences.

---

## Applications

### Multi-hazard and cascading-hazard analysis

TASI's primary design motivation is to serve as a conditioning layer in multi-hazard and cascading-hazard workflows. It provides a spatially continuous, uncertainty-aware, and reproducible representation of relative tectonic susceptibility that can be integrated with other hazard layers — landslide susceptibility, liquefaction, rockfall and slope instability, flood, wildfire, and others — through standard GIS raster algebra or more elaborate probabilistic combination schemes.

TASI is particularly relevant to cascading-hazard research, where tectonic activity acts as an initiating or conditioning process. A conceptual cascade may begin with tectonic susceptibility (TASI), proceed through earthquake hazard, and then branch into landslides, liquefaction, rockfalls, infrastructure disruption, or secondary environmental hazards, potentially culminating in cascading consequences for society and the environment. TASI supplies the first node of such a framework, while the propagation of the cascade itself requires dedicated modelling.

### Seismic hazard analysis

TASI can also be used as a spatial predictor or conditioning layer in seismic-hazard workflows more narrowly defined. Its output can be combined with information describing earthquake recurrence, seismic source zones, active faults, magnitude-frequency relationships, ground-motion models, site conditions, exposure, and vulnerability. It should not be substituted directly for a probabilistic seismic hazard model; rather, it can contribute an additional spatial representation of relative tectonic susceptibility to source characterisation or spatial conditioning.

### Predictor integration for remote sensing and geomorphometry

TASI can incorporate remotely sensed and GIS-derived raster predictors, including digital elevation models, satellite-derived terrain products, geomorphometric derivatives, geological and geophysical rasters, lineament-density products, gravity and magnetic anomaly datasets, and crustal and lithospheric models. Geomorphometric variables can complement geophysical predictors by providing information about terrain organisation and spatial gradients. 

---

## References

Bishnu, K. K., Das, B. C., Islam, M. S., Chowdhury, M. S. A., Islam, S., & Khan, M. A. (2025). Seismic intelligence: Machine learning models for earthquake magnitude estimation. *Mathematical Modelling of Engineering Problems*, *12*(10), 3447–3460. https://doi.org/10.18280/mmep.121011

Breiman, L. (1996). Bagging predictors. *Machine Learning*, *24*(2), 123–140. https://doi.org/10.1007/BF00058655

Breiman, L. (2001). Random forests. *Machine Learning*, *45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Brenning, A. (2005). Spatial prediction models for landslide hazards: Review, comparison and evaluation. *Natural Hazards and Earth System Sciences*, *5*(6), 853–862. https://doi.org/10.5194/nhess-5-853-2005

Cliff, A. D., & Ord, J. K. (1981). *Spatial processes: Models & applications*. Pion.

Elith, J., Phillips, S. J., Hastie, T., Dudík, M., Chee, Y. E., & Yates, C. J. (2011). A statistical explanation of MaxEnt for ecologists. *Diversity and Distributions*, *17*(1), 43–57. https://doi.org/10.1111/j.1472-4642.2010.00725.x

Gardner, J. K., & Knopoff, L. (1974). Is the sequence of earthquakes in Southern California, with aftershocks removed, Poissonian? *Bulletin of the Seismological Society of America*, *64*(5), 1363–1367. https://doi.org/10.1785/BSSA0640051363

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30* (pp. 3146–3154). Curran Associates.

Moran, P. A. P. (1950). Notes on continuous stochastic phenomena. *Biometrika*, *37*(1–2), 17–23. https://doi.org/10.1093/biomet/37.1-2.17

Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. In *Proceedings of the 22nd International Conference on Machine Learning* (pp. 625–632). Association for Computing Machinery. https://doi.org/10.1145/1102351.1102430

O'Brien, R. M. (2007). A caution regarding rules of thumb for variance inflation factors. *Quality & Quantity*, *41*(5), 673–690. https://doi.org/10.1007/s11135-006-9018-6

Phillips, S. J., Anderson, R. P., & Schapire, R. E. (2006). Maximum entropy modeling of species geographic distributions. *Ecological Modelling*, *190*(3–4), 231–259. https://doi.org/10.1016/j.ecolmodel.2005.03.026

Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In A. J. Smola, P. Bartlett, B. Schölkopf, & D. Schuurmans (Eds.), *Advances in large margin classifiers* (pp. 61–74). MIT Press.

Ploton, P., Mortier, F., Réjou-Méchain, M., Barbier, N., Picard, N., Rossi, V., Dormann, C., Cornu, G., Viennois, G., Bayol, N., Lyapustin, A., Gourlet-Fleury, S., & Pélissier, R. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, *11*(1), 4540. https://doi.org/10.1038/s41467-020-18321-y

Ramzi, O., Hamida, S., Khiat, A., & Bahi, S. (2026). Leakage-aware comparative machine learning for earthquake susceptibility mapping in the Rif region, Northern Morocco. *Scientific African*, *34*, e03637. https://doi.org/10.1016/j.sciaf.2026.e03637

Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, *40*(8), 913–929. https://doi.org/10.1111/ecog.02881

Uhrhammer, R. (1986). Characteristics of northern and central California seismicity. *Earthquake Notes*, *57*(1), 21.

Wang, G., Fan, Z., Wang, G., Wei, X., Fan, Y., & Xu, L. (2026). A catalogue-verified multiverse audit of machine-learning seismic susceptibility modelling in western Yunnan, China [Preprint]. *EGUsphere*. https://doi.org/10.5194/egusphere-2026-3866

---

## License

**MIT License**

Copyright (c) 2027 Rosen Iliev

See the `LICENSE` file for the complete license text.

---

## Citation

If TASI is used in a scientific publication, technical report, research project, or derived analytical product, please cite the software according to the citation information provided with the repository and the associated project documentation.

---

## Contact

**Rosen Iliev**
Space Research and Technology Institute
Bulgarian Academy of Sciences (SRTI-BAS)
Remote Sensing and GIS Department
Email: ilievrosen@space.bas.bg

---
