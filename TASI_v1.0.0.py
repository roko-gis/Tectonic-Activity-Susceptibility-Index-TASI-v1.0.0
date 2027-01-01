# -*- coding: utf-8 -*-
"""
Tectonic Activity Susceptibility Index (TASI) v1.0.0
QGIS Processing Toolbox algorithm
"""

import time
import sys
import json
import re
import traceback
import logging
import shutil
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Tuple, Dict, List, Any

import numpy as np
from osgeo import gdal, osr

from scipy.ndimage import (
    uniform_filter, sobel, laplace, gaussian_filter,
    distance_transform_edt, binary_erosion
)
from scipy.sparse import csr_matrix, diags as sparse_diags
from scipy.spatial import cKDTree
from scipy.stats import norm as _norm
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    matthews_corrcoef, confusion_matrix, f1_score
)
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import joblib

try:
    import lightgbm as lgb
    from lightgbm import LGBMClassifier, early_stopping
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    USE_EXCEL = True
except ImportError:
    USE_EXCEL = False

from qgis.PyQt.QtCore import QCoreApplication, QVariant
from qgis.core import (
    QgsProcessing, QgsProcessingAlgorithm, QgsProcessingException,
    QgsProcessingParameterRasterLayer, QgsProcessingParameterVectorLayer,
    QgsProcessingParameterFeatureSource, QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterFolderDestination, QgsProcessingParameterEnum,
    QgsProcessingParameterNumber, QgsProcessingParameterBoolean,
    QgsProcessingParameterField, QgsProcessingParameterString,
    QgsProcessingOutputFolder, QgsProcessingOutputString,
    QgsProcessingContext, QgsProcessingFeedback,
    QgsProcessingParameterDefinition,
    QgsProject, QgsVectorLayer, QgsRasterLayer,
    QgsColorRampShader, QgsRasterShader,
    QgsSingleBandPseudoColorRenderer,
    QgsCoordinateTransform, QgsPalettedRasterRenderer,
    QgsVectorFileWriter, QgsWkbTypes, QgsCoordinateReferenceSystem,
    QgsFeatureRequest,
)
from qgis.PyQt.QtWidgets import QApplication
from qgis.PyQt.QtGui import QColor


TASI_NAME = "Tectonic Activity Susceptibility Index"
TASI_ABBR = "TASI"
TASI_VERSION = "1.0.0"

TASI_DESCRIPTION_SHORT = (
    "TASI (Tectonic Activity Susceptibility Index) produces a spatially "
    "continuous, data-driven relative susceptibility index of tectonic "
    "activity. The index integrates historical seismicity (as training "
    "labels) with geophysical and/or topographic predictors using "
    "spatially-blocked machine learning, probability calibration and "
    "ensemble uncertainty estimation. It is NOT a seismic hazard map and "
    "does NOT represent absolute earthquake probabilities."
)

TASI_DESCRIPTION_FULL = (
    "TECTONIC ACTIVITY SUSCEPTIBILITY INDEX (TASI) v1.0.0\n"
    "=======================================================\n\n"

    "PURPOSE\n"
    "-------\n"
    "TASI produces a spatially continuous, data-driven relative "
    "susceptibility index for tectonic activity. The index is trained on "
    "historical earthquake locations (presence-only) together with "
    "geophysical and/or topographic predictors using spatially-blocked "
    "machine learning with probability calibration and ensemble "
    "uncertainty estimation.\n\n"

    "INPUTS\n"
    "------\n"
    "  • Training epicentres — point layer of historical earthquakes "
    "(optionally declustered).\n"
    "  • Base raster — defines the analysis grid; must be in a projected "
    "CRS with metric units.\n"
    "  • Predictors — geophysical (gravity, crustal thickness, heat flow, "
    "magnetic anomalies) and/or topographic / geomorphological (DEM, "
    "slope, curvature, lineament density).\n\n"

    "METHODOLOGY\n"
    "-----------\n"
    "  • Nested spatially-blocked cross-validation to reduce spatial "
    "autocorrelation bias.\n"
    "  • Ensemble of spatially-bootstrapped models with probability "
    "calibration (sigmoid / isotonic).\n"
    "  • Optional space-time declustering (Gardner-Knopoff 1974 / "
    "Uhrhammer 1986) applied BEFORE pixel-level deduplication.\n"
    "  • Residual spatial autocorrelation monitored via Moran's I on "
    "out-of-fold residuals.\n\n"

    "OUTPUTS\n"
    "-------\n"
    "  • Relative susceptibility raster (raw + smoothed).\n"
    "  • Ensemble disagreement raster (model uncertainty).\n"
    "  • 5-class cartographic classification (quantile breaks).\n"
    "  • Excel report with metrics, calibration, feature importance and "
    "diagnostics.\n"
    "  • JSON metadata with full reproducibility information.\n\n"

    "MODEL SELECTION GUIDANCE (empirical, based on spatial-CV practice)\n"
    "------------------------------------------------------------------\n"
    "  • 50–150 independent events   → Random Forest preferred.\n"
    "  • 150–300 independent events  → comparison zone; evaluate both\n"
    "    models by spatial cross-validation AUC and select the better.\n"
    "  • > 300 independent events    → LightGBM preferred; captures\n"
    "    non-linear interactions and benefits from early stopping.\n\n"

    "IMPORTANT LIMITATIONS\n"
    "---------------------\n"
    "  • The output is a RELATIVE susceptibility index, NOT an absolute "
    "earthquake probability.\n"
    "  • Calibration does NOT convert case-control predictions into "
    "earthquake occurrence rates.\n"
    "  • Requires projected CRS; distances are converted to metres via "
    "the CRS linear unit factor.\n"
    "  • Declustering is optional but strongly recommended; without it, "
    "spatial cross-validation cannot remove aftershock correlation and "
    "performance metrics will be optimistically biased.\n"
    "  • Temporal aspects (seismic cycle, aftershocks) are not modelled "
    "beyond optional declustering.\n"
    "  • No guarantee of extrapolation outside the training data range.\n\n"

    "This tool is intended to serve as a predictor layer in subsequent "
    "seismic hazard, multi-hazard and cascade analyses."
)

TASI_MODEL_GUIDANCE = (
    "Model selection guidance (empirical, based on spatial-CV practice):\n"
    "  • 50–150 independent events   → Random Forest preferred.\n"
    "  • 150–300 independent events  → comparison zone; evaluate both\n"
    "    models by spatial cross-validation AUC and select the better.\n"
    "  • > 300 independent events    → LightGBM preferred.\n\n"
    "Event count = independent earthquake locations. High spatial "
    "autocorrelation effectively reduces the usable sample size."
)

TASI_MORAN_GUIDANCE = (
    "Moran's I on out-of-fold residuals – interpretation:\n"
    "  • I ≈ E[I] = −1/(N−1) and p ≥ 0.05\n"
    "      → residuals spatially random (good: model captured spatial "
    "structure).\n"
    "  • I > 0 and p < 0.05\n"
    "      → significant residual clustering; model misses some spatial "
    "signal.\n"
    "  • I < 0 and p < 0.05\n"
    "      → negative autocorrelation (unusual).\n\n"
    "Weights: row-standardized k-nearest-neighbour (default k = 8), "
    "computed on projected coordinates."
)

TASI_DECLUSTERING_GUIDANCE = (
    "Space-time declustering – interpretation:\n"
    "  • Gardner-Knopoff (1974): classic window method, widely used in "
    "regional catalogues.\n"
    "  • Uhrhammer (1986): revised windows, better suited for local / "
    "high-resolution catalogues.\n\n"
    "Algorithm: events are sorted by decreasing magnitude; the largest "
    "unflagged event is a mainshock, all smaller events within its "
    "distance-time window are flagged as aftershocks (removed).\n\n"
    "All time values are converted to a CANONICAL scale = days since "
    "1970-01-01 (Unix epoch)."
)

TASI_LEAKAGE_GUIDANCE = (
    "CRITICAL – Spatial leakage / optimistic bias warning:\n"
    "  When declustering is DISABLED, TASI assumes the input catalogue "
    "contains only INDEPENDENT mainshocks. If the catalogue still contains "
    "aftershocks, foreshocks or swarms:\n"
    "    • spatial cross-validation does NOT remove the correlation;\n"
    "    • AUC, PR-AUC, MCC and the calibration curve will be "
    "OPTIMISTICALLY BIASED (often by 0.05–0.20 AUC);\n"
    "    • the final susceptibility map inherits that bias.\n"
    "  Remedy: provide a pre-declustered catalogue, OR enable TASI's "
    "internal declustering. A quick 'clustering ratio' diagnostic is "
    "reported; values > ~0.15 strongly suggest residual clustering."
)

TASI_LIMITATIONS = [
    "Case-control design with synthetic or user-supplied background – output values are relative, not absolute probabilities.",
    "Calibration does NOT convert case-control predictions into absolute earthquake probabilities.",
    "Spatial autocorrelation is mitigated by spatial block CV and monitored via residual Moran's I, but not eliminated.",
    "Residual Moran's I under case-control sampling is biased; treat it as a relative diagnostic.",
    "Space-time declustering (Gardner-Knopoff / Uhrhammer) is OPTIONAL.",
    "Temporal aspects (seismic cycle, aftershocks) are not modelled beyond optional declustering.",
    "Requires projected CRS.",
    "No guarantee of extrapolation outside the training data range.",
]

cfg = {
    'seed': 42,
    'version': TASI_VERSION,
    'output_dir': Path.home() / "TASI_Output",
    'chunk_rows': 256,
    'n_splits': 5,
    'spatial_block_km': 50.0,
    'adaptive_block_size': True,
    'target_events_per_block': 8,
    'holdout_fraction': 0.20,
    'inner_val_fraction': 0.20,
    'background_ratio': 12,
    'max_samples': 60000,
    'min_distance_km': 5.0,
    'use_distance_constraint': True,
    'dedupe_earthquake_cells': True,
    'use_user_background': False,
    'patch_size_m': 500.0,
    'smooth_sigma_m': 200.0,
    'use_edge_buffer': True,
    'shrink_output': False,
    'edge_buffer_extra_px': 1,
    'window_coverage_min': 0.55,
    'compute_moran': True,
    'moran_k': 8,
    'moran_permutations': 0,
    'compute_global_moran': True,
    'global_moran_sample': 15000,
    'global_moran_k': 8,
    'model_type': 'LightGBM',
    'calibration': 'sigmoid',
    'n_uncertainty_models': 9,
    'n_estimators': 2000,
    'learning_rate': 0.05,
    'num_leaves': 15,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 30,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'early_stopping_rounds': 50,
    'rf_n_estimators': 800,
    'nodata_val': -9999.0,
    'n_jobs': -1,
    'enforce_projected_crs': True,
    'auto_downgrade_model': True,
    'min_events_for_ml': 50,
    'min_positives_per_fold': 5,
    'apply_declustering': False,
    'declustering_method': 'GardnerKnopoff',
    'declustering_time_field': None,
    'declustering_mag_field': None,
    'declustering_strict_mag': True,
    'declustering_report_only_no_aftershock_removal': False,
    'run_declustering_self_test': True,
    'declustering_confirm_threshold': 30000,
    'declustering_leakage_diagnostic': True,
    'declustering_skip_if_too_large': False,
    'declustering_max_events': 200000,
    # NEW: which predictor feature statistics to compute
    # Default: only "mean" — safest, lowest multicollinearity
    'feature_statistics': ['mean'],
    # Classification method for 5-class map: 'quantile' (default) or 'jenks'
    'classification_method': 'quantile',
}

_DECLUSTERING_METHODS = ('GardnerKnopoff', 'Uhrhammer')
_GK_MAX_DIST_M = 5.0e6
_GK_MAX_TIME_DAYS = 365.25 * 200.0
_DECLUSTERING_O_N2_WARN = 50000
_DECLUSTERING_YEAR_MIN = 1800
_DECLUSTERING_YEAR_MAX = 2100
_UNIX_EPOCH_ORDINAL = 719163
_DAYS_PER_YEAR = 365.25

# NEW: canonical ordering of feature statistics (must match GUI order)
_FEATURE_STAT_NAMES = ['mean', 'std', 'grad_mean', 'grad_std',
                       'lap_mean', 'lap_std']

_TIME_FORMAT_COUNTS = Counter()
_TIME_FORMAT_SAMPLES = defaultdict(list)


def jenks_breaks(values, n_classes=5, max_samples=3000):
    """Approximate Fisher-Jenks natural breaks (sampled DP).
    Returns the n_classes-1 interior break values (sorted ascending).
    Falls back to quantiles on failure or tiny samples.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return [0.0] * (n_classes - 1)
    if len(values) <= n_classes * 2:
        qs = np.linspace(0, 100, n_classes + 1)[1:-1]
        return list(np.percentile(values, qs))
    try:
        if len(values) > max_samples:
            rng = np.random.RandomState(42)
            values = rng.choice(values, size=max_samples, replace=False)
        data = np.sort(values)
        n = len(data)
        lower_class_limits = np.zeros((n + 1, n_classes + 1), dtype=np.int32)
        variance_combinations = np.full((n + 1, n_classes + 1), np.inf)
        variance_combinations[0, :] = 0.0
        for i in range(1, n + 1):
            sum_ = 0.0
            sum_squares = 0.0
            w = 0
            for j in range(1, i + 1):
                idx = i - j
                val = data[idx]
                sum_ += val
                sum_squares += val * val
                w += 1
                variance = sum_squares - (sum_ * sum_) / w
                if i == j:
                    variance_combinations[i, 1] = variance
                    lower_class_limits[i, 1] = 1
                else:
                    for k in range(2, n_classes + 1):
                        prev = variance_combinations[idx, k - 1]
                        if np.isfinite(prev) and (
                                variance_combinations[i, k] > variance + prev):
                            variance_combinations[i, k] = variance + prev
                            lower_class_limits[i, k] = idx + 1
        kclass = n
        breaks = []
        for i in range(n_classes, 1, -1):
            id_ = int(lower_class_limits[kclass, i]) - 2
            if 0 <= id_ < n:
                breaks.append(float(data[id_]))
            kclass = int(lower_class_limits[kclass, i]) - 1
            if kclass <= 0:
                break
        breaks = sorted(set(b for b in breaks if np.isfinite(b)))
        if len(breaks) < n_classes - 1:
            qs = np.linspace(0, 100, n_classes + 1)[1:-1]
            extra = list(np.percentile(data, qs))
            breaks = sorted(set(breaks + extra))[:n_classes - 1]
        return breaks[:n_classes - 1]
    except Exception:
        qs = np.linspace(0, 100, n_classes + 1)[1:-1]
        return list(np.percentile(values, qs))

np.random.seed(cfg['seed'])

log = logging.getLogger("TASI")


def setup_logging(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"tasi_log_{int(time.time())}.txt"
    root = logging.getLogger("TASI")
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setFormatter(fmt)
    root.addHandler(fh)
    return root


_FEEDBACK = None


def log_msg(msg: str):
    if _FEEDBACK is not None:
        try:
            _FEEDBACK.pushInfo(str(msg))
        except Exception:
            pass
    if log.handlers:
        log.info(msg)
    else:
        print(msg)


def _safe_inv_geotransform(gt):
    result = gdal.InvGeoTransform(gt)
    if (isinstance(result, tuple) and len(result) == 2
            and isinstance(result[0], (int, bool))):
        ok, inv_gt = result
        return bool(ok) and inv_gt is not None and len(inv_gt) == 6, inv_gt
    inv_gt = result
    ok = inv_gt is not None and len(inv_gt) == 6
    return bool(ok), inv_gt


def _safe_apply_geotransform(gt, x, y):
    res = gdal.ApplyGeoTransform(gt, x, y)
    if isinstance(res, (tuple, list)):
        return float(res[0]), float(res[1])
    return float(res), float(res)


def same_crs(wkt1: str, wkt2: str) -> bool:
    if not wkt1 or not wkt2:
        return False
    try:
        srs1 = osr.SpatialReference()
        srs2 = osr.SpatialReference()
        if srs1.ImportFromWkt(wkt1) != 0 or srs2.ImportFromWkt(wkt2) != 0:
            return False
        return bool(srs1.IsSame(srs2))
    except Exception:
        return False


def check_crs_is_projected(proj_wkt: str, raise_on_geographic: bool = True):
    srs = osr.SpatialReference()
    if srs.ImportFromWkt(proj_wkt) != 0:
        raise RuntimeError("Invalid WKT of base raster – cannot load CRS.")
    is_geographic = bool(srs.IsGeographic())
    try:
        units = float(srs.GetLinearUnits())
    except Exception:
        units = 1.0
    unit_name = srs.GetLinearUnitsName() or "unknown"
    if raise_on_geographic and is_geographic:
        raise RuntimeError(
            "Base raster is in geographic CRS (degrees). "
            "TASI requires a projected CRS in meters.")
    if not is_geographic and abs(units - 1.0) > 0.05:
        log_msg(f"⚠ CRS units = {unit_name} ({units:.6f} m). "
                f"Distances will be converted to metres using this factor.")
    return (not is_geographic), units, unit_name


def get_pixel_size_m(gt, units_to_m: float) -> float:
    px = np.hypot(gt[1], gt[4]) * units_to_m
    py = np.hypot(gt[2], gt[5]) * units_to_m
    return float((px + py) / 2.0)


def _geotransforms_almost_equal(gt1, gt2, tol=1e-6) -> bool:
    if gt1 is None or gt2 is None:
        return False
    return all(abs(a - b) <= tol for a, b in zip(gt1, gt2))


def build_block_index(rows: int, cols: int, block_pixels: int) -> np.ndarray:
    rb = np.arange(rows) // block_pixels
    cb = np.arange(cols) // block_pixels
    n_cb = int(cb.max()) + 1
    rr, cc = np.meshgrid(rb, cb, indexing='ij')
    return (rr * n_cb + cc).astype(np.int64)


def estimate_adaptive_block_size_km(
    pos_coords: np.ndarray,
    pixel_size_m: float,
    target_events_per_block: int = 8,
    min_km: float = 10.0,
    max_km: float = 500.0,
    safety_factor: float = 2.88,
) -> float:
    """
    Estimate a spatial block size (km) such that on average
    ``target_events_per_block`` events fall inside one block.

    The estimator is based on the median nearest-neighbour distance
    ``m`` of the epicentres. For a homogeneous Poisson point process,
    the intensity is λ ≈ (0.347/m)², so the side length that contains
    N events is L ≈ m · √N / 0.347 ≈ 2.88 · m · √N.

    The default ``min_km``/``max_km`` match the GUI range of the
    "Spatial block size (km)" parameter so that the adaptive estimate
    cannot silently fall outside the user-facing bounds.
    """
    n = len(pos_coords)
    if n < 20:
        return 50.0
    coords_m = pos_coords.astype(np.float64) * pixel_size_m
    nn = NearestNeighbors(n_neighbors=2, algorithm='kd_tree').fit(coords_m)
    dists, _ = nn.kneighbors(coords_m)
    mean_nn = float(np.median(dists[:, 1]))
    if not np.isfinite(mean_nn) or mean_nn <= 0.0:
        # Degenerate case: all events in one pixel → cannot estimate.
        return float(min_km)
    side_m = mean_nn * np.sqrt(max(target_events_per_block, 4)) * safety_factor
    side_km = np.clip(side_m / 1000.0, min_km, max_km)
    return float(side_km)


def _reset_time_format_tracking():
    global _TIME_FORMAT_COUNTS, _TIME_FORMAT_SAMPLES
    _TIME_FORMAT_COUNTS = Counter()
    _TIME_FORMAT_SAMPLES = defaultdict(list)


def _record_time_format(tag: str, raw_value):
    _TIME_FORMAT_COUNTS[tag] += 1
    if len(_TIME_FORMAT_SAMPLES[tag]) < 3:
        try:
            _TIME_FORMAT_SAMPLES[tag].append(repr(raw_value)[:60])
        except Exception:
            pass


def _days_since_1970_from_datetime(dt: datetime) -> float:
    return (dt.toordinal() - _UNIX_EPOCH_ORDINAL) + (
        dt.hour * 3600 + dt.minute * 60 + dt.second
    ) / 86400.0


def _parse_time_value(val) -> float:
    if val is None:
        _record_time_format('none', val)
        return np.nan

    try:
        from qgis.PyQt.QtCore import QDate, QDateTime
        if isinstance(val, QDateTime):
            dt = val.toPyDateTime()
            _record_time_format('QDateTime', val)
            return _days_since_1970_from_datetime(dt)
        if isinstance(val, QDate):
            d = val.toPyDate()
            _record_time_format('QDate', val)
            return float(d.toordinal() - _UNIX_EPOCH_ORDINAL)
    except Exception:
        pass

    s = str(val).strip()
    candidate_strs = [s]
    f_val = None
    try:
        f_val = float(val)
        if f_val == int(f_val):
            candidate_strs.append(str(int(f_val)))
    except (ValueError, TypeError):
        f_val = None

    for cs in candidate_strs:
        if re.match(r'^\d{8}$', cs):
            try:
                dt = datetime.strptime(cs, '%Y%m%d')
                _record_time_format('YYYYMMDD', val)
                return _days_since_1970_from_datetime(dt)
            except ValueError:
                pass

    if f_val is not None:
        if 1000.0 <= f_val <= 3000.0:
            _record_time_format('decimal_year', val)
            return (f_val - 1970.0) * _DAYS_PER_YEAR
        _record_time_format('days_since_1970', val)
        return f_val

    s_norm = re.sub(r'Z$', '+00:00', s)
    formats = (
        '%Y-%m-%dT%H:%M:%S.%f%z',
        '%Y-%m-%dT%H:%M:%S%z',
        '%Y-%m-%dT%H:%M:%S.%f',
        '%Y-%m-%dT%H:%M:%S',
        '%Y-%m-%d %H:%M:%S',
        '%Y-%m-%d',
        '%Y/%m/%d',
        '%d-%m-%Y',
        '%d/%m/%Y',
    )
    for fmt in formats:
        try:
            dt = datetime.strptime(s_norm, fmt)
            _record_time_format('string_date', val)
            return _days_since_1970_from_datetime(dt)
        except ValueError:
            continue

    _record_time_format('unparsed', val)
    return np.nan


def _log_time_format_distribution():
    if not _TIME_FORMAT_COUNTS:
        return
    total = sum(_TIME_FORMAT_COUNTS.values())
    log_msg("=" * 60)
    log_msg("TIME FIELD FORMAT DISTRIBUTION")
    log_msg(f"  Total parsed values: {total}")
    for tag, cnt in _TIME_FORMAT_COUNTS.most_common():
        pct = 100.0 * cnt / max(total, 1)
        samples = _TIME_FORMAT_SAMPLES.get(tag, [])
        sample_str = (" | examples: " + ", ".join(samples)) if samples else ""
        log_msg(f"    {tag:20s}: {cnt:6d} ({pct:5.1f}%){sample_str}")
    n_distinct = sum(1 for k, v in _TIME_FORMAT_COUNTS.items()
                     if k not in ('unparsed', 'none') and v > 0)
    if n_distinct > 1:
        log_msg(f"  ⚠ MIXED time formats detected ({n_distinct} distinct).")
    if _TIME_FORMAT_COUNTS.get('unparsed', 0) > 0:
        log_msg(f"  ⚠ {_TIME_FORMAT_COUNTS['unparsed']} values could NOT be "
                f"parsed and will be treated as NaN.")
    log_msg("=" * 60)


def _gk_windows(mags: np.ndarray):
    mags = np.asarray(mags, dtype=np.float64)
    dist_km = 10.0 ** (0.1238 * mags + 0.983)
    t_high = 10.0 ** (0.032 * mags + 2.7389)
    t_low = 10.0 ** (0.5409 * mags - 0.5479)
    time_days = np.where(mags >= 6.5, t_high, t_low)
    return dist_km * 1000.0, time_days


def _uhr_windows(mags: np.ndarray):
    mags = np.asarray(mags, dtype=np.float64)
    dist_km = np.exp(-1.024 + 0.804 * mags)
    time_days = np.exp(-2.87 + 1.235 * mags)
    return dist_km * 1000.0, time_days


def decluster_catalogue(
    x_m: np.ndarray, y_m: np.ndarray,
    times_days: np.ndarray, mags: np.ndarray,
    method: str = 'GardnerKnopoff', strict_mag: bool = True,
) -> Dict[str, Any]:
    if method not in _DECLUSTERING_METHODS:
        raise ValueError(f"Unknown declustering method '{method}'.")

    x_m = np.asarray(x_m, dtype=np.float64)
    y_m = np.asarray(y_m, dtype=np.float64)
    t = np.asarray(times_days, dtype=np.float64)
    m = np.asarray(mags, dtype=np.float64)

    n = len(m)
    out = {
        'is_mainshock': np.zeros(n, dtype=bool),
        'is_aftershock': np.zeros(n, dtype=bool),
        'method': method, 'n_total': int(n),
        'n_mainshock': 0, 'n_aftershock': 0,
        'dist_m': np.full(n, np.nan),
        'time_days': np.full(n, np.nan),
        'warnings': [],
    }
    if n == 0:
        return out

    if n > _DECLUSTERING_O_N2_WARN:
        out['warnings'].append(
            f"Very large catalogue (N={n}); declustering may take time.")

    valid = np.isfinite(t) & np.isfinite(m) & np.isfinite(x_m) & np.isfinite(y_m)
    n_invalid = int((~valid).sum())
    if n_invalid > 0:
        out['warnings'].append(
            f"{n_invalid} events with NaN time/magnitude/coord — treated as mainshock.")

    mags_safe = np.where(np.isfinite(m), m, -np.inf)

    if method == 'GardnerKnopoff':
        d_m, tw = _gk_windows(mags_safe)
    else:
        d_m, tw = _uhr_windows(mags_safe)

    d_m = np.where(np.isfinite(d_m), np.clip(d_m, 0.0, _GK_MAX_DIST_M), 0.0)
    tw = np.where(np.isfinite(tw), np.clip(tw, 0.0, _GK_MAX_TIME_DAYS), 0.0)
    out['dist_m'] = d_m
    out['time_days'] = tw

    is_aft = np.zeros(n, dtype=bool)
    is_main = np.zeros(n, dtype=bool)
    order = np.argsort(-mags_safe, kind='stable')

    valid_idx = np.flatnonzero(valid)
    tree = (cKDTree(np.column_stack([x_m[valid_idx], y_m[valid_idx]]))
            if len(valid_idx) > 0 else None)

    for i in order:
        if is_aft[i]:
            continue
        if not valid[i]:
            is_main[i] = True
            continue
        is_main[i] = True
        if tree is None:
            continue
        radius = float(d_m[i])
        if radius <= 0.0:
            continue
        try:
            cand_local = tree.query_ball_point(np.array([x_m[i], y_m[i]]), r=radius)
        except Exception:
            cand_local = list(range(len(valid_idx)))
        if not cand_local:
            continue
        cand_global = valid_idx[np.asarray(cand_local, dtype=np.int64)]
        dt_abs = np.abs(t[cand_global] - t[i])
        within_time = dt_abs <= tw[i]
        cand_global = cand_global[within_time]
        if len(cand_global) == 0:
            continue
        if strict_mag:
            cand_global = cand_global[mags_safe[cand_global] < mags_safe[i]]
            if len(cand_global) == 0:
                continue
        cand_global = cand_global[~is_main[cand_global]]
        if len(cand_global) == 0:
            continue
        is_aft[cand_global] = True

    out['is_aftershock'] = is_aft
    out['is_mainshock'] = is_main
    out['n_mainshock'] = int(is_main.sum())
    out['n_aftershock'] = int(is_aft.sum())
    return out


def quick_gk_clustering_ratio(
    x_m: np.ndarray, y_m: np.ndarray,
    times_days: np.ndarray, mags: np.ndarray,
    method: str = 'GardnerKnopoff',
    sample_size: int = 500, seed: int = 42,
) -> Optional[Dict[str, Any]]:
    n = len(mags)
    if n < 20:
        return None
    finite = (np.isfinite(x_m) & np.isfinite(y_m) &
              np.isfinite(times_days) & np.isfinite(mags))
    if finite.sum() < 20:
        return None
    x_m = x_m[finite]; y_m = y_m[finite]
    t = times_days[finite]; m = mags[finite]
    n = len(m)

    if method == 'GardnerKnopoff':
        d_m, tw = _gk_windows(m)
    else:
        d_m, tw = _uhr_windows(m)
    d_m = np.clip(d_m, 0.0, _GK_MAX_DIST_M)
    tw = np.clip(tw, 0.0, _GK_MAX_TIME_DAYS)

    rng = np.random.RandomState(seed)
    sample = rng.choice(n, size=min(sample_size, n), replace=False)
    coords = np.column_stack([x_m, y_m])
    tree = cKDTree(coords)

    n_clustered = 0
    for i in sample:
        radius = float(d_m[i])
        if radius <= 0:
            continue
        try:
            cand = tree.query_ball_point(coords[i], radius)
        except Exception:
            continue
        for j in cand:
            if j == i:
                continue
            if m[j] <= m[i]:
                continue
            if abs(t[j] - t[i]) <= max(tw[i], tw[j]):
                n_clustered += 1
                break

    ratio = float(n_clustered) / max(len(sample), 1)
    return {
        'ratio': ratio, 'n_sampled': int(len(sample)),
        'n_total': int(n), 'method': method,
    }


def _self_test_declustering_cases() -> List[Dict[str, Any]]:
    results = []

    def _record(name, fn):
        try:
            ok, msg = fn()
            results.append({'name': name, 'ok': bool(ok), 'msg': msg or ''})
        except Exception as e:
            results.append({'name': name, 'ok': False, 'msg': str(e)})

    _record("empty_catalogue", lambda: (
        (lambda r: (r['n_total'] == 0 and r['n_mainshock'] == 0
                    and r['n_aftershock'] == 0, ""))
        (decluster_catalogue(np.array([]), np.array([]),
                             np.array([]), np.array([])))))
    _record("single_mainshock", lambda: (
        (lambda r: (r['n_mainshock'] == 1 and r['n_aftershock'] == 0, ""))
        (decluster_catalogue(np.array([0.0]), np.array([0.0]),
                             np.array([0.0]), np.array([6.0])))))
    _record("gk_aftershock_inside_window", lambda: (
        (lambda r: (r['n_mainshock'] == 1 and r['n_aftershock'] == 1, ""))
        (decluster_catalogue(
            np.array([0.0, 10000.0]), np.array([0.0, 0.0]),
            np.array([0.0, 100.0]), np.array([6.0, 4.0])))))
    _record("gk_aftershock_outside_window", lambda: (
        (lambda r: (r['n_mainshock'] == 2 and r['n_aftershock'] == 0, ""))
        (decluster_catalogue(
            np.array([0.0, 100000.0]), np.array([0.0, 0.0]),
            np.array([0.0, 1000.0]), np.array([6.0, 4.0])))))
    _record("gk_chain_of_three", lambda: (
        (lambda r: (r['n_mainshock'] == 1 and r['n_aftershock'] == 2, ""))
        (decluster_catalogue(
            np.array([0.0, 8000.0, 15000.0]), np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 50.0, 90.0]), np.array([6.0, 5.0, 4.0])))))
    _record("equal_mag_strict", lambda: (
        (lambda r: (r['n_mainshock'] == 2 and r['n_aftershock'] == 0, ""))
        (decluster_catalogue(
            np.array([0.0, 10000.0]), np.array([0.0, 0.0]),
            np.array([0.0, 100.0]), np.array([6.0, 6.0]), strict_mag=True))))
    _record("equal_mag_loose", lambda: (
        (lambda r: (r['n_mainshock'] == 1 and r['n_aftershock'] == 1, ""))
        (decluster_catalogue(
            np.array([0.0, 10000.0]), np.array([0.0, 0.0]),
            np.array([0.0, 100.0]), np.array([6.0, 6.0]), strict_mag=False))))
    _record("nan_time_treated_as_mainshock", lambda: (
        (lambda r: (r['n_mainshock'] == 2 and r['n_aftershock'] == 0, ""))
        (decluster_catalogue(
            np.array([0.0, 10000.0]), np.array([0.0, 0.0]),
            np.array([np.nan, 100.0]), np.array([4.0, 6.0])))))
    _record("uhr_aftershock_inside_window", lambda: (
        (lambda r: (r['n_mainshock'] == 1 and r['n_aftershock'] == 1, ""))
        (decluster_catalogue(
            np.array([0.0, 5000.0]), np.array([0.0, 0.0]),
            np.array([0.0, 20.0]), np.array([6.0, 4.0]), method='Uhrhammer'))))
    _record("uhr_aftershock_outside_window", lambda: (
        (lambda r: (r['n_mainshock'] == 2 and r['n_aftershock'] == 0, ""))
        (decluster_catalogue(
            np.array([0.0, 200000.0]), np.array([0.0, 0.0]),
            np.array([0.0, 3000.0]), np.array([6.0, 4.0]), method='Uhrhammer'))))
    return results


def _self_test_declustering() -> bool:
    detailed = _self_test_declustering_cases()
    n_pass = sum(1 for d in detailed if d['ok'])
    n_total = len(detailed)
    log_msg("=" * 60)
    log_msg(f"DECLUSTERING SELF-TEST: {n_pass}/{n_total} passed")
    for d in detailed:
        status = "✓" if d['ok'] else "✗"
        extra = f"  ({d['msg']})" if d['msg'] else ""
        log_msg(f"  {status} {d['name']}{extra}")
    log_msg("=" * 60)
    return n_pass == n_total


def extract_points(vector_layer, inv_gt, cols, rows, train_flat,
                   transform=None,
                   time_field: Optional[str] = None,
                   mag_field: Optional[str] = None,
                   valid_mask_flat=None) -> Dict:
    _reset_time_format_tracking()

    events = []
    n_total = 0
    n_no_geom = 0
    n_no_time = 0
    n_no_mag = 0
    n_transform_err = 0
    n_outside_raster = 0
    n_outside_valid = 0
    n_outside_train = 0

    fields = vector_layer.fields()
    time_idx = fields.indexFromName(time_field) if time_field else -1
    mag_idx = fields.indexFromName(mag_field) if mag_field else -1

    log_msg(f"  extract_points: layer='{vector_layer.name()}' "
            f"| total features={vector_layer.featureCount()} "
            f"| fields={fields.count()} "
            f"| time_idx={time_idx} ('{time_field}') "
            f"| mag_idx={mag_idx} ('{mag_field}')")

    if time_field and time_idx < 0:
        log_msg(f"    ⚠ Time field '{time_field}' NOT FOUND in layer!")
    if mag_field and mag_idx < 0:
        log_msg(f"    ⚠ Magnitude field '{mag_field}' NOT FOUND in layer!")

    sample_pts = []

    for i, f in enumerate(vector_layer.getFeatures()):
        n_total += 1
        try:
            geom = f.geometry()
            if geom is None:
                n_no_geom += 1
                continue
            pt = (geom.asMultiPoint()[0] if geom.isMultipart() else geom.asPoint())
            x, y = pt.x(), pt.y()
            if transform is not None:
                try:
                    pt_tr = transform.transform(pt)
                    x, y = pt_tr.x(), pt_tr.y()
                except Exception:
                    n_transform_err += 1
                    continue

            if len(sample_pts) < 3:
                sample_pts.append((round(x, 2), round(y, 2)))

            col_f, row_f = _safe_apply_geotransform(inv_gt, x, y)
            c_ = int(np.floor(col_f))
            r_ = int(np.floor(row_f))
            if not (0 <= c_ < cols and 0 <= r_ < rows):
                n_outside_raster += 1
                continue
            fi = r_ * cols + c_

            if valid_mask_flat is not None and not valid_mask_flat[fi]:
                n_outside_valid += 1
                continue

            if not train_flat[fi]:
                n_outside_train += 1
                continue

            t_val = np.nan
            m_val = np.nan
            if time_idx >= 0:
                t_val = _parse_time_value(f[time_idx])
                if not np.isfinite(t_val):
                    n_no_time += 1
            if mag_idx >= 0:
                try:
                    m_val = float(f[mag_idx])
                except (ValueError, TypeError):
                    n_no_mag += 1
                    m_val = np.nan

            events.append({
                'idx': fi, 'r': r_, 'c': c_,
                'x': x, 'y': y, 'feat_idx': i,
                'time': t_val, 'mag': m_val,
            })
        except Exception:
            continue

    if sample_pts:
        log_msg(f"  First transformed sample coords: {sample_pts}")

    n_final = len(events)
    log_msg(f"  extract_points diagnostics:")
    log_msg(f"    total features          : {n_total}")
    log_msg(f"    no geometry             : {n_no_geom}")
    log_msg(f"    transform errors        : {n_transform_err}")
    log_msg(f"    outside raster extent   : {n_outside_raster}")
    log_msg(f"    outside valid mask      : {n_outside_valid}")
    log_msg(f"    outside training buffer : {n_outside_train}")
    log_msg(f"    no time value           : {n_no_time}")
    log_msg(f"    no magnitude value      : {n_no_mag}")
    log_msg(f"    FINAL kept              : {n_final}")

    stats = {
        'n_raw': n_total, 'n_final': n_final,
        'n_no_geom': n_no_geom, 'n_no_time': n_no_time,
        'n_no_mag': n_no_mag,
        'n_transform_err': n_transform_err,
        'n_outside_raster': n_outside_raster,
        'n_outside_valid': n_outside_valid,
        'n_outside_train': n_outside_train,
    }

    if n_final == 0:
        return {
            'pos_indices': np.array([], dtype=np.int64),
            'pos_coords': np.array([], dtype=np.int64).reshape(0, 2),
            'xs': np.array([], dtype=np.float64),
            'ys': np.array([], dtype=np.float64),
            'times': np.array([], dtype=np.float64),
            'mags': np.array([], dtype=np.float64),
            'stats': stats,
        }

    pos_indices = np.array([e['idx'] for e in events], dtype=np.int64)
    pos_coords = np.array([[e['r'], e['c']] for e in events], dtype=np.int64)
    xs = np.array([e['x'] for e in events], dtype=np.float64)
    ys = np.array([e['y'] for e in events], dtype=np.float64)
    times = np.array([e['time'] for e in events], dtype=np.float64)
    mags = np.array([e['mag'] for e in events], dtype=np.float64)

    return {
        'pos_indices': pos_indices, 'pos_coords': pos_coords,
        'xs': xs, 'ys': ys, 'times': times, 'mags': mags,
        'stats': stats,
    }


def compute_vif(X: np.ndarray, feature_names: List[str], max_report: int = 20) -> Dict:
    X = np.asarray(X, dtype=np.float64)
    n_features = X.shape[1]
    if n_features < 2 or X.shape[0] < n_features + 5:
        return {'vif_list': [], 'n_vif_gt5': 0, 'n_vif_gt10': 0,
                'max_vif': None, 'warning': "Insufficient samples/features."}
    stds = np.nanstd(X, axis=0)
    valid_cols = stds > 1e-8
    if valid_cols.sum() < 2:
        return {'vif_list': [], 'n_vif_gt5': 0, 'n_vif_gt10': 0,
                'max_vif': None, 'warning': "Too many constant features."}
    X_valid = X[:, valid_cols]
    names_valid = [feature_names[i] for i in range(n_features) if valid_cols[i]]
    vif_values = []
    for i in range(X_valid.shape[1]):
        try:
            y = X_valid[:, i]
            X_i = np.delete(X_valid, i, axis=1)
            reg = LinearRegression(fit_intercept=True)
            reg.fit(X_i, y)
            r2 = reg.score(X_i, y)
            vif = np.inf if r2 >= 0.999999 else 1.0 / (1.0 - r2)
            vif_values.append((names_valid[i], float(vif)))
        except Exception:
            vif_values.append((names_valid[i], np.nan))
    vif_values.sort(key=lambda x: -x[1] if np.isfinite(x[1]) else -1e9)
    n_gt5 = sum(1 for _, v in vif_values if np.isfinite(v) and v > 5)
    n_gt10 = sum(1 for _, v in vif_values if np.isfinite(v) and v > 10)
    max_vif = max((v for _, v in vif_values if np.isfinite(v)), default=None)
    warning = None
    if n_gt10 >= 5:
        warning = "Strong multicollinearity (VIF > 10)."
    elif n_gt5 >= 8:
        warning = "Moderate multicollinearity (VIF > 5)."
    return {'vif_list': vif_values[:max_report], 'n_vif_gt5': n_gt5,
            'n_vif_gt10': n_gt10, 'max_vif': max_vif, 'warning': warning}


def _fill_nan_nearest(arr: np.ndarray) -> np.ndarray:
    mask = np.isfinite(arr)
    if mask.all():
        return arr.copy()
    if not mask.any():
        return np.zeros_like(arr)
    idx = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return arr[tuple(idx)]


def _windowed_stats(arr: np.ndarray, size: int, coverage_min: float = 0.55):
    valid = np.isfinite(arr)
    filled = np.where(valid, arr, 0.0).astype(np.float32)
    filled_sq = filled * filled
    valid_f = valid.astype(np.float32)
    count = uniform_filter(valid_f, size=size, mode='constant', cval=0.0)
    sum_x = uniform_filter(filled, size=size, mode='constant', cval=0.0)
    sum_x2 = uniform_filter(filled_sq, size=size, mode='constant', cval=0.0)
    count_safe = np.maximum(count, 1e-6)
    mean = sum_x / count_safe
    var = np.maximum(sum_x2 / count_safe - mean * mean, 0.0)
    std = np.sqrt(var)
    invalid = count < coverage_min
    mean = np.where(invalid, np.nan, mean).astype(np.float32)
    std = np.where(invalid, np.nan, std).astype(np.float32)
    return mean, std


def compute_feature_maps(raster_data: dict, window_px: int, pixel_size_m: float,
                         coverage_min: float = 0.55,
                         enabled_stats: Optional[List[str]] = None):
    """
    Compute per-predictor feature statistics.

    Returns
    -------
    feature_maps : dict
        { predictor_name : { stat_name : 2D np.ndarray } }
        Only the requested statistics (``enabled_stats``) are present.
    """
    if window_px % 2 == 0:
        window_px += 1
    if enabled_stats is None:
        enabled_stats = list(_FEATURE_STAT_NAMES)
    enabled_set = set(enabled_stats)

    need_mean = 'mean' in enabled_set
    need_std = 'std' in enabled_set
    need_grad = ('grad_mean' in enabled_set) or ('grad_std' in enabled_set)
    need_lap = ('lap_mean' in enabled_set) or ('lap_std' in enabled_set)

    feature_maps = {}
    for name, arr in raster_data.items():
        arr = arr.astype(np.float32)
        nan_mask = ~np.isfinite(arr)
        stat_dict: Dict[str, np.ndarray] = {}

        # Window statistics (mean / std)
        if need_mean or need_std:
            mean_map, std_map = _windowed_stats(arr, window_px, coverage_min)
            if need_mean:
                stat_dict['mean'] = mean_map
            if need_std:
                stat_dict['std'] = std_map

        # Derived maps (gradient / laplacian) share the filled array
        if need_grad or need_lap:
            arr_filled = _fill_nan_nearest(arr)
        else:
            arr_filled = None

        if need_grad:
            gx = sobel(arr_filled, axis=1, mode='reflect') / max(pixel_size_m, 1e-6)
            gy = sobel(arr_filled, axis=0, mode='reflect') / max(pixel_size_m, 1e-6)
            grad_mag = np.hypot(gx, gy).astype(np.float32)
            grad_mag[nan_mask] = np.nan
            g_mean, g_std = _windowed_stats(grad_mag, window_px, coverage_min)
            if 'grad_mean' in enabled_set:
                stat_dict['grad_mean'] = g_mean
            if 'grad_std' in enabled_set:
                stat_dict['grad_std'] = g_std

        if need_lap:
            lap = (laplace(arr_filled, mode='reflect') / (pixel_size_m ** 2)).astype(np.float32)
            lap[nan_mask] = np.nan
            l_mean, l_std = _windowed_stats(lap, window_px, coverage_min)
            if 'lap_mean' in enabled_set:
                stat_dict['lap_mean'] = l_mean
            if 'lap_std' in enabled_set:
                stat_dict['lap_std'] = l_std

        # Preserve canonical order
        feature_maps[name] = {s: stat_dict[s]
                              for s in _FEATURE_STAT_NAMES if s in stat_dict}
        log_msg(f"  ✓ feature maps: {name} "
                f"({', '.join(feature_maps[name].keys())})")
    return feature_maps


def sample_features(feature_maps: dict, coords: np.ndarray) -> np.ndarray:
    if len(coords) == 0:
        n_cols = sum(len(d) for d in feature_maps.values())
        return np.zeros((0, n_cols), dtype=np.float32)
    rows = coords[:, 0].astype(np.int64)
    cols = coords[:, 1].astype(np.int64)
    n_cols = sum(len(d) for d in feature_maps.values())
    X = np.zeros((len(coords), n_cols), dtype=np.float32)
    j = 0
    for _, stat_dict in feature_maps.items():
        for s in _FEATURE_STAT_NAMES:
            if s in stat_dict:
                X[:, j] = stat_dict[s][rows, cols]
                j += 1
    return X


def feature_names_from(maps: dict) -> List[str]:
    names = []
    for name, stat_dict in maps.items():
        for s in _FEATURE_STAT_NAMES:
            if s in stat_dict:
                names.append(f"{name}_{s}")
    return names


def group_feature_importance(feature_names: List[str], importance: np.ndarray) -> Dict[str, float]:
    """Aggregate per-statistic importances up to the predictor family name.

    Feature names are ``{predictor}_{stat}`` where ``stat`` is one of
    mean / std / grad_mean / grad_std / lap_mean / lap_std. Longest
    suffixes are matched first so that ``grad_mean`` is not reduced to
    ``{predictor}_grad``.
    """
    groups = defaultdict(float)
    _suffixes = (
        '_grad_mean', '_grad_std', '_lap_mean', '_lap_std', '_mean', '_std',
    )
    for name, imp in zip(feature_names, importance):
        family = name
        for suf in _suffixes:
            if family.endswith(suf):
                family = family[:-len(suf)]
                break
        groups[family] += float(imp)
    total = sum(groups.values()) or 1.0
    return {k: v / total for k, v in sorted(groups.items(), key=lambda x: -x[1])}


def sample_negatives_in_blocks(
    valid_mask, block_index, allowed_blocks,
    pos_indices, n_samples, rng, min_dist_pixels=0
):
    rows, cols = valid_mask.shape
    allowed_list = list(allowed_blocks)
    if len(allowed_list) == 0:
        return np.array([], dtype=np.int64)
    allowed_mask = valid_mask & np.isin(block_index, allowed_list)
    if not allowed_mask.any():
        return np.array([], dtype=np.int64)
    if min_dist_pixels > 0 and len(pos_indices) > 0:
        pos_mask = np.zeros_like(valid_mask, dtype=bool)
        for idx in pos_indices:
            r, c = divmod(int(idx), cols)
            if 0 <= r < rows and 0 <= c < cols:
                pos_mask[r, c] = True
        dist = distance_transform_edt(~pos_mask)
        allowed_mask &= (dist >= min_dist_pixels)
    allowed_flat = allowed_mask.ravel()
    chunk = 5_000_000
    candidates = []
    total_found = 0
    for start in range(0, rows * cols, chunk):
        end = min(start + chunk, rows * cols)
        cm = allowed_flat[start:end].copy()
        pos_in = pos_indices[(pos_indices >= start) & (pos_indices < end)]
        if len(pos_in) > 0:
            cm[pos_in - start] = False
        idx = np.nonzero(cm)[0] + start
        if len(idx):
            candidates.append(idx)
            total_found += len(idx)
        if total_found > n_samples * 20:
            break
    candidates = (np.concatenate(candidates) if candidates
                  else np.array([], dtype=np.int64))
    if len(candidates) == 0:
        return np.array([], dtype=np.int64)
    return rng.choice(candidates, size=min(n_samples, len(candidates)), replace=False)


def _extent_from_gt(gt, w, h):
    x_min = gt[0]; y_max = gt[3]
    x_max = gt[0] + w * gt[1] + h * gt[2]
    y_min = gt[3] + w * gt[4] + h * gt[5]
    return (x_min, y_min, x_max, y_max)


def warp_to_match(src_ds, ref_ds, out_path, resampling=gdal.GRA_Bilinear):
    ref_gt = ref_ds.GetGeoTransform()
    bounds = _extent_from_gt(ref_gt, ref_ds.RasterXSize, ref_ds.RasterYSize)
    gdal.Warp(
        str(out_path), src_ds, format='GTiff',
        width=ref_ds.RasterXSize, height=ref_ds.RasterYSize,
        dstSRS=ref_ds.GetProjection(), outputBounds=bounds,
        resampleAlg=resampling, dstNodata=cfg['nodata_val'],
        creationOptions=['COMPRESS=DEFLATE', 'TILED=YES']
    )
    return out_path


def load_predictor(layer, base_ds, temp_dir: Path):
    src_path = layer.source()
    ds = gdal.Open(src_path)
    if ds is None:
        raise RuntimeError(f"Cannot open {layer.name()}")
    same_size = (ds.RasterXSize == base_ds.RasterXSize and
                 ds.RasterYSize == base_ds.RasterYSize)
    same_proj = same_crs(ds.GetProjection(), base_ds.GetProjection())
    same_gt = _geotransforms_almost_equal(ds.GetGeoTransform(),
                                          base_ds.GetGeoTransform())
    bands = []
    if same_size and same_proj and same_gt:
        log_msg(f"    → {layer.name()}: already on same grid")
        for b in range(1, ds.RasterCount + 1):
            band = ds.GetRasterBand(b)
            arr = band.ReadAsArray().astype(np.float32)
            nd = band.GetNoDataValue()
            if nd is not None:
                arr[arr == nd] = np.nan
            arr[~np.isfinite(arr)] = np.nan
            bands.append(arr)
    else:
        reasons = []
        if not same_size: reasons.append("size")
        if not same_proj: reasons.append("CRS")
        if not same_gt: reasons.append("geotransform")
        log_msg(f"    → {layer.name()}: automatic alignment ({' + '.join(reasons)})")
        for b in range(1, ds.RasterCount + 1):
            band = ds.GetRasterBand(b)
            nd = band.GetNoDataValue()
            arr_src = band.ReadAsArray().astype(np.float32)
            if nd is not None:
                arr_src[arr_src == nd] = np.nan
            tmp = temp_dir / f"tmp_{layer.name()}_b{b}.tif"
            drv = gdal.GetDriverByName('GTiff')
            tmp_ds = drv.Create(str(tmp), ds.RasterXSize, ds.RasterYSize, 1, gdal.GDT_Float32)
            tmp_ds.SetGeoTransform(ds.GetGeoTransform())
            tmp_ds.SetProjection(ds.GetProjection())
            tmp_band = tmp_ds.GetRasterBand(1)
            tmp_band.SetNoDataValue(cfg['nodata_val'])
            tmp_band.WriteArray(np.where(np.isfinite(arr_src), arr_src, cfg['nodata_val']))
            tmp_ds = None
            warped = temp_dir / f"warped_{layer.name()}_b{b}.tif"
            src_tmp_ds = gdal.Open(str(tmp))
            warp_to_match(src_tmp_ds, base_ds, warped)
            src_tmp_ds = None
            wds = gdal.Open(str(warped))
            wb = wds.GetRasterBand(1)
            wa = wb.ReadAsArray().astype(np.float32)
            wnd = wb.GetNoDataValue()
            if wnd is not None:
                wa[wa == wnd] = np.nan
            wa[~np.isfinite(wa)] = np.nan
            bands.append(wa)
            wds = None
    ds = None
    return bands


_RF_DEPTHS = [6, 8, 10, 12, 14, 16, 18, 10, 12, 14, 8, 16]
_RF_MAX_FEATURES = [0.3, 0.5, 0.7, 'sqrt', 0.4, 0.6, 'sqrt', 0.5, 0.3, 0.6, 0.4, 0.5]
_RF_MIN_LEAF = [10, 15, 20, 12, 18, 15, 20, 12, 18, 15, 10, 20]
_LGBM_LEAVES = [7, 15, 31, 15, 7, 31, 15, 7, 31, 15, 7, 31]
_LGBM_MIN_CHILD = [20, 30, 40, 25, 35, 30, 20, 40, 25, 30, 35, 20]


def create_model(model_type: str, scale_pos_weight: float, seed: int, model_index: int = 0):
    if model_type == "LightGBM":
        if not HAS_LGBM:
            raise RuntimeError("LightGBM is not installed")
        nl = _LGBM_LEAVES[model_index % len(_LGBM_LEAVES)]
        mc = _LGBM_MIN_CHILD[model_index % len(_LGBM_MIN_CHILD)]
        return LGBMClassifier(
            objective='binary', n_estimators=cfg['n_estimators'],
            learning_rate=cfg['learning_rate'], num_leaves=nl,
            subsample=cfg['subsample'], colsample_bytree=cfg['colsample_bytree'],
            min_child_samples=mc, reg_alpha=cfg['reg_alpha'],
            reg_lambda=cfg['reg_lambda'], scale_pos_weight=scale_pos_weight,
            random_state=seed, verbose=-1, n_jobs=cfg['n_jobs'],
            force_col_wise=True,
        )
    else:
        d = _RF_DEPTHS[model_index % len(_RF_DEPTHS)]
        mf = _RF_MAX_FEATURES[model_index % len(_RF_MAX_FEATURES)]
        ml = _RF_MIN_LEAF[model_index % len(_RF_MIN_LEAF)]
        return RandomForestClassifier(
            n_estimators=cfg['rf_n_estimators'], max_depth=d,
            max_features=mf, min_samples_leaf=ml,
            class_weight='balanced_subsample',
            random_state=seed, n_jobs=cfg['n_jobs'], oob_score=False,
        )


def _calibrate(base, X_cal, y_cal, method: str):
    if method == 'none' or len(np.unique(y_cal)) < 2:
        return base
    try:
        cal = CalibratedClassifierCV(estimator=base, cv='prefit', method=method)
    except TypeError:
        try:
            cal = CalibratedClassifierCV(base_estimator=base, cv='prefit', method=method)
        except TypeError:
            return base
    try:
        cal.fit(X_cal, y_cal)
        return cal
    except Exception as e:
        log_msg(f"  Calibration failed ({e}), using raw model")
        return base


def fit_model(X_tr, y_tr, X_cal, y_cal, sample_weight,
              model_type, scale_pos_weight, seed, model_index,
              calibration, X_es=None, y_es=None):
    base = None
    try:
        base = create_model(model_type, scale_pos_weight, seed, model_index)
        if model_type == "LightGBM" and HAS_LGBM and X_es is not None:
            try:
                base.fit(X_tr, y_tr, sample_weight=sample_weight,
                         eval_set=[(X_es, y_es)], eval_metric='auc',
                         callbacks=[early_stopping(cfg['early_stopping_rounds'],
                                                   verbose=False)])
            except TypeError:
                base.fit(X_tr, y_tr, sample_weight=sample_weight)
        else:
            base.fit(X_tr, y_tr, sample_weight=sample_weight)
    except Exception as e:
        log_msg(f"  Base fit failed ({e}); falling back to RandomForest.")
        base = create_model("RandomForest", scale_pos_weight, seed, 0)
        base.fit(X_tr, y_tr, sample_weight=sample_weight)
    try:
        return _calibrate(base, X_cal, y_cal, calibration)
    except Exception as e:
        log_msg(f"  Calibration wrapper failed ({e}); using raw model.")
        return base


def _extract_importance(model):
    base = (model.calibrated_classifiers_[0].estimator
            if hasattr(model, 'calibrated_classifiers_') else model)
    if hasattr(base, 'feature_importances_'):
        return np.asarray(base.feature_importances_, dtype=np.float64)
    if hasattr(base, 'named_steps') and 'lr' in base.named_steps:
        coefs = np.abs(base.named_steps['lr'].coef_.ravel())
        if coefs.sum() > 0:
            coefs = coefs / coefs.sum() * len(coefs)
        return coefs
    if hasattr(base, 'coef_'):
        coefs = np.abs(np.asarray(base.coef_).ravel())
        if coefs.sum() > 0:
            coefs = coefs / coefs.sum() * len(coefs)
        return coefs
    return None


def find_best_threshold(y_true, y_prob, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.70, 50)
    best_t, best_f1 = 0.3, 0.0
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        if pred.sum() < 2:
            continue
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


def compute_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = 0
    return {
        'auc': float(roc_auc_score(y_true, y_prob)),
        'pr_auc': float(average_precision_score(y_true, y_prob)),
        'brier': float(brier_score_loss(y_true, y_prob)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'mcc': float(matthews_corrcoef(y_true, y_pred)),
        'sensitivity': float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        'precision': float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        'threshold': float(threshold),
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
    }


def calibration_curve_data(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    obs = np.zeros(n_bins); cnt = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = idx == b
        cnt[b] = int(m.sum())
        if cnt[b] > 0:
            obs[b] = float(y_true[m].mean())
    return centers, obs, cnt


def expected_calibration_error(y_true, y_prob, n_bins=10):
    centers, obs, cnt = calibration_curve_data(y_true, y_prob, n_bins)
    total = cnt.sum()
    if total == 0:
        return 0.0
    return float(np.sum(np.abs(obs - centers) * cnt) / total)


def morans_i_residuals(residuals, coords_xy, k=8, n_permutations=0):
    try:
        N = int(len(residuals))
        if N < k + 5:
            return None
        residuals = np.asarray(residuals, dtype=np.float64)
        coords_xy = np.asarray(coords_xy, dtype=np.float64)
        e = residuals - residuals.mean()
        e_sq_sum = float(e @ e)
        if e_sq_sum <= 0 or not np.isfinite(e_sq_sum):
            return None
        nn = NearestNeighbors(n_neighbors=min(k + 1, N), algorithm='kd_tree', n_jobs=-1)
        nn.fit(coords_xy)
        _, indices = nn.kneighbors(coords_xy)
        neighbors = indices[:, 1:k + 1]
        if neighbors.shape[1] < 1:
            return None
        row_idx = np.repeat(np.arange(N), neighbors.shape[1])
        col_idx = neighbors.ravel()
        data = np.ones(len(row_idx), dtype=np.float64)
        W = csr_matrix((data, (row_idx, col_idx)), shape=(N, N))
        row_sums = np.asarray(W.sum(axis=1)).flatten()
        row_sums = np.maximum(row_sums, 1.0)
        D_inv = sparse_diags(1.0 / row_sums)
        W = (D_inv @ W).tocsr()
        We = W @ e
        I = float((e @ We) / e_sq_sum)
        EI = -1.0 / (N - 1)
        S0 = float(W.sum())
        Wt = W.T.tocsr()
        WT_plus = (W + Wt).tocsr()
        S1 = 0.5 * float(WT_plus.multiply(WT_plus).sum())
        row_s = np.asarray(W.sum(axis=1)).flatten()
        col_s = np.asarray(W.sum(axis=0)).flatten()
        S2 = float(((row_s + col_s) ** 2).sum())
        N_sq = float(N) * float(N)
        S0_sq = S0 * S0
        denom = S0_sq * (N_sq - 1.0)
        if denom <= 0:
            return None
        VI = (N_sq * S1 - N * S2 + 3.0 * S0_sq) / denom - EI * EI
        VI = float(max(VI, 1e-12))
        Z = (I - EI) / np.sqrt(VI)
        p_value = float(2.0 * (1.0 - _norm.cdf(abs(Z))))
        result = {
            'I': float(I), 'EI': float(EI), 'VI': float(VI),
            'Z': float(Z), 'p_value': p_value, 'N': int(N),
            'k': int(k), 'p_permutation': None
        }
        if n_permutations > 0 and N < 8000:
            null_I = []
            rng = np.random.RandomState(cfg['seed'] + 999)
            for _ in range(n_permutations):
                e_perm = rng.permutation(e)
                We_p = W @ e_perm
                null_I.append(float((e_perm @ We_p) / e_sq_sum))
            null_I = np.array(null_I)
            p_perm = float((np.sum(np.abs(null_I) >= abs(I)) + 1) / (n_permutations + 1))
            result['p_permutation'] = p_perm
        return result
    except Exception as e:
        log_msg(f"  Moran's I failed: {e}")
        return None


def interpret_moran(moran):
    if moran is None:
        return "Not computed (insufficient samples or error)."
    I = moran['I']
    p = moran.get('p_permutation') or moran['p_value']
    N = moran['N']
    if p >= 0.05:
        return ("No significant residual spatial autocorrelation "
                "(p >= 0.05) – residuals spatially random.")
    if I > 0.10:
        base = "Significant POSITIVE residual autocorrelation."
    elif I > 0.0:
        base = "Significant weak positive residual autocorrelation."
    else:
        base = "Significant NEGATIVE residual autocorrelation (unusual)."
    if N > 10000:
        base += " NOTE: at large N even tiny |I| is significant."
    base += " NOTE: case-control sampling biases Moran's I."
    return base


def interpret_global_moran(moran):
    if moran is None:
        return "Not computed (insufficient samples or error)."
    I = moran['I']
    p = moran.get('p_permutation') or moran['p_value']
    if p >= 0.05:
        return "No significant spatial autocorrelation in the susceptibility map."
    if I > 0.15:
        return "Strong positive spatial autocorrelation."
    elif I > 0.05:
        return "Moderate positive spatial autocorrelation."
    elif I > 0.0:
        return "Weak but statistically significant positive spatial autocorrelation."
    return "Significant NEGATIVE spatial autocorrelation (unusual)."


def create_excel_report(filepath, data):
    if not USE_EXCEL:
        log_msg("openpyxl not available — skipping Excel report.")
        return None

    wb = Workbook()
    header_font = Font(name='Calibri', size=12, bold=True, color='FFFFFF')
    header_fill = PatternFill(start_color='1F4E79', end_color='1F4E79', fill_type='solid')
    red_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
    red_fill = PatternFill(start_color='B00000', end_color='B00000', fill_type='solid')
    subheader_font = Font(name='Calibri', size=11, bold=True, color='1F3864')
    subheader_fill = PatternFill(start_color='D6E4F0', end_color='D6E4F0', fill_type='solid')
    number_format = '#,##0.0000'
    number_format_6 = '#,##0.000000'
    wrap_align = Alignment(wrap_text=True, vertical='top')

    moran = data.get('moran_oof')
    moran_interp = interpret_moran(moran)
    global_moran = data.get('global_moran')
    global_moran_interp = interpret_global_moran(global_moran)
    cat_stats = data.get('catalogue_stats', {})
    vif_data = data.get('vif', {})
    dcl = data.get('declustering', {}) or {}
    leakage = data.get('leakage_diagnostic', {}) or {}

    ws1 = wb.active
    ws1.title = "Summary"

    ws1.merge_cells('A1:C1')
    ws1['A1'] = ("⚠  TASI = RELATIVE SUSCEPTIBILITY (CASE-CONTROL) – "
                 "NOT AN ABSOLUTE EARTHQUAKE PROBABILITY")
    ws1['A1'].font = red_font
    ws1['A1'].fill = red_fill
    ws1['A1'].alignment = Alignment(horizontal='center', vertical='center',
                                    wrap_text=True)
    ws1.row_dimensions[1].height = 32

    ws1.merge_cells('A2:C2')
    ws1['A2'] = f"{TASI_ABBR} v{cfg['version']} – {data.get('model_type', '')}"
    ws1['A2'].font = Font(name='Calibri', size=14, bold=True, color='1F4E79')
    ws1.merge_cells('A3:C3')
    ws1['A3'] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    ws1['A3'].font = Font(name='Calibri', size=10, italic=True)

    row = 5

    if not dcl.get('enabled'):
        ws1.merge_cells(f'A{row}:C{row}')
        ws1[f'A{row}'] = ("⚠  DECLUSTERING DISABLED — catalogue assumed "
                          "pre-declustered. Metrics may be optimistically biased "
                          "if aftershocks remain.")
        ws1[f'A{row}'].font = red_font
        ws1[f'A{row}'].fill = red_fill
        ws1[f'A{row}'].alignment = wrap_align
        ws1.row_dimensions[row].height = 32
        row += 1
        if leakage.get('ratio') is not None:
            ratio = leakage['ratio']
            hint = ("RESIDUAL CLUSTERING DIAGNOSTIC: {:.1%} of sampled events "
                    "fall inside the space-time window of a larger event. "
                    "Values > ~0.15 suggest residual aftershock clustering."
                    ).format(ratio)
            ws1.merge_cells(f'A{row}:C{row}')
            ws1[f'A{row}'] = hint
            ws1[f'A{row}'].font = Font(italic=True, size=10, color='B00000')
            ws1[f'A{row}'].alignment = wrap_align
            ws1.row_dimensions[row].height = 40
            row += 1
        row += 1

    sections = [
        ("CATALOGUE", [
            ("Raw events in layer", cat_stats.get('n_raw', 0)),
            ("Extracted in interior", cat_stats.get('n_extracted', 0)),
            ("After declustering",
             cat_stats.get('n_after_declustering', cat_stats.get('n_extracted', 0))),
            ("Final events used", cat_stats.get('n_final', 0)),
            ("No geometry", cat_stats.get('n_no_geom', 0)),
            ("Transform errors", cat_stats.get('n_transform_err', 0)),
            ("Outside raster extent", cat_stats.get('n_outside_raster', 0)),
            ("Outside valid mask", cat_stats.get('n_outside_valid', 0)),
            ("Outside training buffer", cat_stats.get('n_outside_train', 0)),
        ]),
        ("SPACE-TIME DECLUSTERING", [
            ("Enabled", "yes" if dcl.get('enabled') else "no"),
            ("Method", dcl.get('method') or "—"),
            ("Time field", dcl.get('time_field') or "—"),
            ("Magnitude field", dcl.get('mag_field') or "—"),
            ("Strict magnitude rule", "yes" if dcl.get('strict_mag') else "no"),
            ("Report only (no aftershock removal)",
             "yes" if dcl.get('report_only_no_aftershock_removal') else "no"),
            ("Events before declustering", dcl.get('n_before', 0)),
            ("Mainshocks (kept)", dcl.get('n_mainshock', 0)),
            ("Aftershocks (removed)", dcl.get('n_aftershock', 0)),
            ("Events after declustering", dcl.get('n_after', 0)),
            ("Catalogue actually filtered",
             "yes" if dcl.get('filtered') else "no"),
        ]),
        ("LEAKAGE DIAGNOSTIC (quick GK)", [
            ("Clustering ratio", leakage.get('ratio', None)),
            ("Sample size", leakage.get('n_sampled', 0)),
            ("Method", leakage.get('method', "—")),
        ]),
        ("SPATIAL CROSS-VALIDATION (NESTED)", [
            ("Mean Fold AUC", data['spatial_cv_mean_auc']),
            ("Std Fold AUC", data['spatial_cv_std_auc']),
            ("Min Fold AUC", data['spatial_cv_min_auc']),
            ("Max Fold AUC", data['spatial_cv_max_auc']),
            ("Block Size used (km)", data['block_km']),
            ("Adaptive block size",
             "yes" if data.get('adaptive_block_size') else "no"),
            ("GUI Block Size (km)", data.get('block_km_gui', data['block_km'])),
            ("CV Folds", data['cv_splits']),
        ]),
        ("DISCRIMINATION", [
            ("ROC-AUC", data['overall']['auc']),
            ("PR-AUC", data['overall']['pr_auc']),
        ]),
        ("CALIBRATION", [
            ("Brier score", data['overall']['brier']),
            ("Expected Calibration Error (ECE)", data['ece']),
        ]),
        ("CLASSIFICATION (at OOF threshold)", [
            ("F1", data['overall']['f1']),
            ("MCC", data['overall']['mcc']),
            ("Sensitivity", data['overall']['sensitivity']),
            ("Specificity", data['overall']['specificity']),
            ("Precision", data['overall']['precision']),
            ("Threshold (from OOF)", data['overall']['threshold']),
        ]),
        ("MULTICOLLINEARITY (VIF)", [
            ("Features with VIF > 5", vif_data.get('n_vif_gt5', 0)),
            ("Features with VIF > 10", vif_data.get('n_vif_gt10', 0)),
            ("Max VIF", vif_data.get('max_vif', float('nan'))),
            ("Warning", vif_data.get('warning') or "None"),
        ]),
        ("RESIDUAL SPATIAL AUTOCORRELATION (Moran's I on OOF)", [
            ("N samples", moran['N'] if moran else 0),
            ("k (nearest neighbours)", moran['k'] if moran else 0),
            ("Moran's I", moran['I'] if moran else float('nan')),
            ("Expected I under null", moran['EI'] if moran else float('nan')),
            ("Z-score", moran['Z'] if moran else float('nan')),
            ("p-value (analytical)", moran['p_value'] if moran else float('nan')),
            ("p-value (permutation)", moran.get('p_permutation') if moran else None),
            ("Interpretation", moran_interp),
        ]),
        ("GLOBAL MORAN'S I ON SUSCEPTIBILITY MAP", [
            ("N samples", global_moran['N'] if global_moran else 0),
            ("Moran's I", global_moran['I'] if global_moran else float('nan')),
            ("p-value", global_moran['p_value'] if global_moran else float('nan')),
            ("Interpretation", global_moran_interp),
        ]),
        ("5-CLASS MAP – cartographic only", [
            ("Classification method", data.get('classification_method', 'quantile')),
            ("Threshold p20 / break 1", data.get('class_t20', float('nan'))),
            ("Threshold p40 / break 2", data.get('class_t40', float('nan'))),
            ("Threshold p60 / break 3", data.get('class_t60', float('nan'))),
            ("Threshold p80 / break 4", data.get('class_t80', float('nan'))),
            ("% area Very Low", data.get('pct_vlow', float('nan'))),
            ("% area Low", data.get('pct_low', float('nan'))),
            ("% area Moderate", data.get('pct_moderate', float('nan'))),
            ("% area High", data.get('pct_high', float('nan'))),
            ("% area Very High", data.get('pct_vhigh', float('nan'))),
        ]),
        ("EDGE-EFFECT DIAGNOSTIC", [
            ("Training buffer (px)", data.get('buffer_px', 0)),
            ("Training buffer (m)", data.get('buffer_m', 0.0)),
            ("Shrink output to buffer", "yes" if data.get('shrink_output') else "no"),
            ("Interior pixels (training)", data.get('n_interior_pixels', 0)),
            ("Boundary pixels excluded", data.get('n_boundary_excluded', 0)),
        ]),
    ]

    if data.get('baseline') is not None:
        b = data['baseline']
        sections.append(("BASELINE (LogisticRegression)", [
            ("Baseline CV AUC", b['auc']),
            ("Baseline CV PR-AUC", b['pr_auc']),
            ("Baseline CV MCC", b['mcc']),
        ]))

    if data.get('holdout') is not None:
        h = data['holdout']
        sections.append(("HOLD-OUT (independent spatial blocks)", [
            ("AUC", h['auc']),
            ("PR-AUC", h['pr_auc']),
            ("F1", h['f1']),
            ("MCC", h['mcc']),
            ("Sensitivity", h['sensitivity']),
            ("Specificity", h['specificity']),
            ("Precision", h['precision']),
            ("Brier", h['brier']),
            ("N positives (holdout)", h['n_pos']),
            ("N negatives (holdout)", h['n_neg']),
        ]))

    sections.append(("DATA SUMMARY", [
        ("Active structures (train)", data['n_pos']),
        ("Background samples (train)", data['n_neg']),
        ("Holdout positives", data['n_val_pos']),
        ("Holdout negatives", data['n_val_neg']),
        ("Total features", data['n_features']),
        ("Model Type", data.get('model_type', '')),
        ("Model auto-downgraded",
         "yes" if data.get('model_auto_downgraded') else "no"),
        ("Calibration", data.get('calibration', 'none')),
        ("Pixel size (m)", f"{data['pixel_size_m']:.2f}"),
        ("Patch size (m)", f"{data['patch_size_m']:.1f}"),
        ("Smooth sigma (m)", f"{data['smooth_sigma_m']:.1f}"),
        ("CRS units", data.get('crs_units', 'unknown')),
        ("Total time (s)", f"{data['total_time']:.0f}"),
    ]))

    for title, items in sections:
        ws1.merge_cells(f'A{row}:C{row}')
        ws1[f'A{row}'] = title
        ws1[f'A{row}'].font = header_font
        ws1[f'A{row}'].fill = header_fill
        row += 1
        for label, value in items:
            ws1[f'A{row}'] = label
            ws1[f'B{row}'] = value
            if isinstance(value, float):
                ws1[f'B{row}'].number_format = number_format
            ws1[f'A{row}'].alignment = wrap_align
            ws1[f'B{row}'].alignment = wrap_align
            row += 1
        row += 1

    ws1.column_dimensions['A'].width = 48
    ws1.column_dimensions['B'].width = 60

    ws2 = wb.create_sheet("Cross-Validation")
    ws2['A1'] = "NESTED SPATIAL CROSS-VALIDATION (per fold)"
    ws2['A1'].font = header_font
    ws2['A1'].fill = header_fill
    headers = ["Fold", "AUC", "PR-AUC", "F1", "Sensitivity", "Specificity",
               "MCC", "Brier", "Threshold"]
    for c, h in enumerate(headers, 1):
        cell = ws2.cell(row=2, column=c, value=h)
        cell.font = subheader_font
        cell.fill = subheader_fill
    for i, m in enumerate(data['fold_metrics'], 3):
        vals = [m['fold'], m['auc'], m['pr_auc'], m['f1'],
                m['sensitivity'], m['specificity'], m['mcc'],
                m['brier'], m['threshold']]
        for c, v in enumerate(vals, 1):
            cell = ws2.cell(row=i, column=c, value=v)
            if c > 1:
                cell.number_format = number_format

    ws_cal = wb.create_sheet("Calibration")
    ws_cal['A1'] = "CALIBRATION CURVE (OOF predictions)"
    ws_cal['A1'].font = header_font
    ws_cal['A1'].fill = header_fill
    ws_cal['A2'] = ("NOTE: case-control / background sampling – conditional "
                    "calibration, not absolute probability")
    ws_cal['A2'].font = Font(italic=True, size=9)
    for c, h in enumerate(["Bin center", "Observed rate", "Count"], 1):
        cell = ws_cal.cell(row=4, column=c, value=h)
        cell.font = subheader_font
        cell.fill = subheader_fill
    for i, (c_, o_, n_) in enumerate(zip(data['cal_centers'], data['cal_obs'],
                                          data['cal_counts']), 5):
        ws_cal.cell(row=i, column=1, value=float(c_)).number_format = number_format
        ws_cal.cell(row=i, column=2, value=float(o_)).number_format = number_format
        ws_cal.cell(row=i, column=3, value=int(n_))
    ws_cal.column_dimensions['A'].width = 16
    ws_cal.column_dimensions['B'].width = 16

    ws3 = wb.create_sheet("Feature Importance")
    ws3['A1'] = "FEATURE IMPORTANCE (mean ± std from ensemble) + PREDICTOR FAMILIES"
    ws3['A1'].font = header_font
    ws3['A1'].fill = header_fill
    for c, h in enumerate(["Rank", "Feature", "Mean", "Std", "N models"], 1):
        cell = ws3.cell(row=2, column=c, value=h)
        cell.font = subheader_font
        cell.fill = subheader_fill
    imp_mean = data['importance_mean']
    imp_std = data['importance_std']
    top = np.argsort(imp_mean)[::-1][:40]
    for r, idx in enumerate(top, 1):
        rr = r + 2
        ws3.cell(row=rr, column=1, value=r)
        ws3.cell(row=rr, column=2, value=data['feature_names'][idx])
        cell = ws3.cell(row=rr, column=3, value=float(imp_mean[idx]))
        cell.number_format = number_format_6
        cell = ws3.cell(row=rr, column=4, value=float(imp_std[idx]))
        cell.number_format = number_format_6
        ws3.cell(row=rr, column=5, value=int(data['n_models']))

    row_f = len(top) + 5
    ws3.cell(row=row_f, column=1, value="PREDICTOR FAMILY CONTRIBUTION").font = subheader_font
    ws3.cell(row=row_f, column=1).fill = subheader_fill
    families = data.get('importance_by_family', {})
    for i, (fam, contrib) in enumerate(families.items()):
        ws3.cell(row=row_f + 1 + i, column=1, value=fam)
        ws3.cell(row=row_f + 1 + i, column=2, value=float(contrib)).number_format = '0.0%'

    ws3.column_dimensions['B'].width = 45

    ws_vif = wb.create_sheet("Multicollinearity (VIF)")
    ws_vif['A1'] = "VARIANCE INFLATION FACTOR (VIF) – Multicollinearity Diagnostic"
    ws_vif['A1'].font = header_font
    ws_vif['A1'].fill = header_fill
    ws_vif.merge_cells('A1:C1')
    ws_vif['A2'] = ("VIF > 5 indicates moderate multicollinearity; VIF > 10 "
                    "indicates strong multicollinearity.")
    ws_vif['A2'].font = Font(italic=True, size=9)
    ws_vif.merge_cells('A2:C2')

    ws_vif['A4'] = "Summary"
    ws_vif['A4'].font = subheader_font
    ws_vif['A4'].fill = subheader_fill
    ws_vif['A5'] = "Features with VIF > 5"
    ws_vif['B5'] = vif_data.get('n_vif_gt5', 0)
    ws_vif['A6'] = "Features with VIF > 10"
    ws_vif['B6'] = vif_data.get('n_vif_gt10', 0)
    ws_vif['A7'] = "Maximum VIF"
    ws_vif['B7'] = vif_data.get('max_vif', float('nan'))
    if isinstance(vif_data.get('max_vif'), float):
        ws_vif['B7'].number_format = number_format
    ws_vif['A8'] = "Warning"
    ws_vif['B8'] = vif_data.get('warning') or "None"
    ws_vif['B8'].alignment = wrap_align

    ws_vif['A10'] = "Top features by VIF"
    ws_vif['A10'].font = subheader_font
    ws_vif['A10'].fill = subheader_fill
    for c, h in enumerate(["Rank", "Feature", "VIF"], 1):
        cell = ws_vif.cell(row=11, column=c, value=h)
        cell.font = subheader_font
        cell.fill = subheader_fill
    vif_list = vif_data.get('vif_list', [])
    for i, (fname, vif_val) in enumerate(vif_list, 1):
        rr = 11 + i
        ws_vif.cell(row=rr, column=1, value=i)
        ws_vif.cell(row=rr, column=2, value=fname)
        cell = ws_vif.cell(row=rr, column=3, value=vif_val if np.isfinite(vif_val) else "Inf")
        if isinstance(vif_val, float) and np.isfinite(vif_val):
            cell.number_format = number_format

    ws_vif.column_dimensions['A'].width = 12
    ws_vif.column_dimensions['B'].width = 45
    ws_vif.column_dimensions['C'].width = 14

    ws_dcl = wb.create_sheet("Declustering")
    ws_dcl['A1'] = "SPACE-TIME DECLUSTERING (Gardner-Knopoff / Uhrhammer)"
    ws_dcl['A1'].font = header_font
    ws_dcl['A1'].fill = header_fill
    ws_dcl.merge_cells('A1:B1')
    dd = data.get('declustering_details', {}) or {}
    r = 3

    def _dcl_row(label, value, fmt=None):
        nonlocal r
        ws_dcl.cell(row=r, column=1, value=label).font = subheader_font
        cell = ws_dcl.cell(row=r, column=2, value=value)
        if fmt:
            cell.number_format = fmt
        cell.alignment = wrap_align
        r += 1

    _dcl_row("Enabled", "yes" if dcl.get('enabled') else "no")
    _dcl_row("Method", dcl.get('method') or "—")
    _dcl_row("Time field", dcl.get('time_field') or "—")
    _dcl_row("Magnitude field", dcl.get('mag_field') or "—")
    _dcl_row("Strict magnitude rule (M_aft < M_main)",
             "yes" if dcl.get('strict_mag') else "no")
    _dcl_row("Report only (no aftershock removal)",
             "yes" if dcl.get('report_only_no_aftershock_removal') else "no")
    _dcl_row("Catalogue actually filtered",
             "yes" if dcl.get('filtered') else "no")
    r += 1
    _dcl_row("Events before declustering", dcl.get('n_before', 0))
    _dcl_row("Mainshocks (kept)", dcl.get('n_mainshock', 0))
    _dcl_row("Aftershocks (removed)", dcl.get('n_aftershock', 0))
    _dcl_row("Events after declustering", dcl.get('n_after', 0))
    r += 1
    if leakage:
        _dcl_row("Quick GK clustering ratio",
                 leakage.get('ratio', None), number_format)
        _dcl_row("Leakage diagnostic sample size", leakage.get('n_sampled', 0))

    warnings = (dcl.get('warnings') or []) + (dd.get('warnings') or [])
    if warnings:
        ws_dcl.merge_cells(f'A{r}:B{r}')
        ws_dcl[f'A{r}'] = "WARNINGS"
        ws_dcl[f'A{r}'].font = subheader_font
        ws_dcl[f'A{r}'].fill = subheader_fill
        r += 1
        for w in warnings:
            ws_dcl.merge_cells(f'A{r}:B{r}')
            ws_dcl[f'A{r}'] = "• " + str(w)
            ws_dcl[f'A{r}'].alignment = wrap_align
            r += 1
        r += 1

    ws_dcl.merge_cells(f'A{r}:B{r}')
    ws_dcl[f'A{r}'] = "GUIDANCE"
    ws_dcl[f'A{r}'].font = subheader_font
    ws_dcl[f'A{r}'].fill = subheader_fill
    r += 1
    for line in TASI_DECLUSTERING_GUIDANCE.split("\n"):
        ws_dcl.merge_cells(f'A{r}:B{r}')
        ws_dcl[f'A{r}'] = line
        ws_dcl[f'A{r}'].alignment = wrap_align
        r += 1
    r += 1

    ws_dcl.merge_cells(f'A{r}:B{r}')
    ws_dcl[f'A{r}'] = "LEAKAGE GUIDANCE"
    ws_dcl[f'A{r}'].font = subheader_font
    ws_dcl[f'A{r}'].fill = subheader_fill
    r += 1
    for line in TASI_LEAKAGE_GUIDANCE.split("\n"):
        ws_dcl.merge_cells(f'A{r}:B{r}')
        ws_dcl[f'A{r}'] = line
        ws_dcl[f'A{r}'].alignment = wrap_align
        r += 1

    ws_dcl.column_dimensions['A'].width = 48
    ws_dcl.column_dimensions['B'].width = 70

    ws_m = wb.create_sheet("Residual Autocorrelation")
    ws_m['A1'] = "RESIDUAL SPATIAL AUTOCORRELATION (Moran's I on OOF)"
    ws_m['A1'].font = header_font
    ws_m['A1'].fill = header_fill
    ws_m.merge_cells('A1:B1')
    r = 4
    if moran is not None:
        m_items = [
            ("N samples (OOF)", moran['N']),
            ("k (nearest neighbours)", moran['k']),
            ("Moran's I", moran['I']),
            ("Expected I (E[I] = -1/(N-1))", moran['EI']),
            ("Z-score", moran['Z']),
            ("p-value (analytical)", moran['p_value']),
            ("p-value (permutation)", moran.get('p_permutation')),
        ]
        for label, value in m_items:
            ws_m.cell(row=r, column=1, value=label).font = subheader_font
            cell = ws_m.cell(row=r, column=2, value=value)
            if isinstance(value, float):
                cell.number_format = number_format_6
            r += 1
        r += 1
        ws_m.merge_cells(f'A{r}:B{r}')
        ws_m[f'A{r}'] = "Interpretation"
        ws_m[f'A{r}'].font = subheader_font
        ws_m[f'A{r}'].fill = subheader_fill
        r += 1
        ws_m.merge_cells(f'A{r}:B{r}')
        ws_m[f'A{r}'] = moran_interp
        ws_m[f'A{r}'].alignment = wrap_align
        ws_m.row_dimensions[r].height = 80
        r += 2
    else:
        ws_m.cell(row=r, column=1, value="Moran's I was not computed.")
        r += 2

    for line in TASI_MORAN_GUIDANCE.split("\n"):
        ws_m.merge_cells(f'A{r}:B{r}')
        ws_m[f'A{r}'] = line
        ws_m[f'A{r}'].alignment = wrap_align
        r += 1

    ws_m.column_dimensions['A'].width = 40
    ws_m.column_dimensions['B'].width = 70

    ws_oof = wb.create_sheet("OOF Predictions")
    ws_oof['A1'] = "OUT-OF-FOLD PREDICTIONS AND RESIDUALS"
    ws_oof['A1'].font = header_font
    ws_oof['A1'].fill = header_fill
    ws_oof.merge_cells('A1:G1')
    oof_headers = ["Index", "Row", "Col", "y_true", "y_pred", "Residual", "Abs Residual"]
    for c, h in enumerate(oof_headers, 1):
        cell = ws_oof.cell(row=4, column=c, value=h)
        cell.font = subheader_font
        cell.fill = subheader_fill

    oof_y_true = data.get('oof_y_true', [])
    oof_y_pred = data.get('oof_y_pred', [])
    oof_coords = data.get('oof_coords', [])
    n_oof = min(len(oof_y_true), 50000)

    for i in range(n_oof):
        rr = i + 5
        y_t = float(oof_y_true[i])
        y_p = float(oof_y_pred[i])
        res = y_t - y_p
        row_c, col_c = (int(oof_coords[i][0]), int(oof_coords[i][1])) if i < len(oof_coords) else (0, 0)
        ws_oof.cell(row=rr, column=1, value=i + 1)
        ws_oof.cell(row=rr, column=2, value=row_c)
        ws_oof.cell(row=rr, column=3, value=col_c)
        ws_oof.cell(row=rr, column=4, value=y_t).number_format = number_format
        ws_oof.cell(row=rr, column=5, value=y_p).number_format = number_format
        ws_oof.cell(row=rr, column=6, value=res).number_format = number_format
        ws_oof.cell(row=rr, column=7, value=abs(res)).number_format = number_format

    if n_oof >= 50000:
        ws_oof.cell(row=n_oof + 6, column=1,
                    value=f"NOTE: Only first 50,000 of {len(oof_y_true)} OOF samples shown.")

    for col in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
        ws_oof.column_dimensions[col].width = 14

    ws_sci = wb.create_sheet("Scientific Description & Limitations")
    ws_sci.merge_cells('A1:B1')
    ws_sci['A1'] = f"{TASI_NAME} ({TASI_ABBR}) v{cfg['version']}"
    ws_sci['A1'].font = Font(name='Calibri', size=14, bold=True, color='1F4E79')
    r = 4
    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = "SHORT DESCRIPTION"
    ws_sci[f'A{r}'].font = header_font
    ws_sci[f'A{r}'].fill = header_fill
    r += 1
    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = TASI_DESCRIPTION_SHORT
    ws_sci[f'A{r}'].alignment = wrap_align
    ws_sci.row_dimensions[r].height = 110
    r += 2

    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = "DETAILED DESCRIPTION"
    ws_sci[f'A{r}'].font = header_font
    ws_sci[f'A{r}'].fill = header_fill
    r += 1
    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = TASI_DESCRIPTION_FULL
    ws_sci[f'A{r}'].alignment = wrap_align
    ws_sci.row_dimensions[r].height = 560
    r += 2

    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = "MODEL SELECTION GUIDANCE"
    ws_sci[f'A{r}'].font = header_font
    ws_sci[f'A{r}'].fill = header_fill
    r += 1
    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = TASI_MODEL_GUIDANCE
    ws_sci[f'A{r}'].alignment = wrap_align
    ws_sci.row_dimensions[r].height = 180
    r += 2

    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = "DECLUSTERING GUIDANCE"
    ws_sci[f'A{r}'].font = header_font
    ws_sci[f'A{r}'].fill = header_fill
    r += 1
    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = TASI_DECLUSTERING_GUIDANCE
    ws_sci[f'A{r}'].alignment = wrap_align
    ws_sci.row_dimensions[r].height = 320
    r += 2

    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = "LEAKAGE / OPTIMISTIC BIAS GUIDANCE"
    ws_sci[f'A{r}'].font = header_font
    ws_sci[f'A{r}'].fill = header_fill
    r += 1
    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = TASI_LEAKAGE_GUIDANCE
    ws_sci[f'A{r}'].alignment = wrap_align
    ws_sci.row_dimensions[r].height = 260
    r += 2

    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = "MORAN'S I GUIDANCE"
    ws_sci[f'A{r}'].font = header_font
    ws_sci[f'A{r}'].fill = header_fill
    r += 1
    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = TASI_MORAN_GUIDANCE
    ws_sci[f'A{r}'].alignment = wrap_align
    ws_sci.row_dimensions[r].height = 220
    r += 2

    ws_sci.merge_cells(f'A{r}:B{r}')
    ws_sci[f'A{r}'] = "SCIENTIFIC LIMITATIONS"
    ws_sci[f'A{r}'].font = header_font
    ws_sci[f'A{r}'].fill = header_fill
    r += 1
    for txt in TASI_LIMITATIONS:
        ws_sci.cell(row=r, column=1, value="• " + txt)
        r += 1

    ws_sci.column_dimensions['A'].width = 95

    wb.save(filepath)
    return filepath


def _percentile_range(layer, p_low=2.0, p_high=98.0):
    try:
        provider = layer.dataProvider()
        block = provider.block(1, layer.extent(), layer.width(), layer.height())
        arr = np.array(block.data(), dtype=np.float32).reshape(
            (layer.height(), layer.width()))
    except Exception:
        ds = gdal.Open(layer.source())
        arr = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
        nd = ds.GetRasterBand(1).GetNoDataValue()
        if nd is not None:
            arr[arr == nd] = np.nan
        ds = None
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 1.0
    lo = float(np.percentile(arr, p_low))
    hi = float(np.percentile(arr, p_high))
    if hi <= lo:
        lo = float(np.min(arr)); hi = float(np.max(arr))
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def apply_susceptibility_ramp(layer):
    lo, hi = _percentile_range(layer, 2.0, 98.0)
    shader = QgsRasterShader()
    ramp = QgsColorRampShader()
    ramp.setColorRampType(QgsColorRampShader.Interpolated)
    ramp.setMinimumValue(lo); ramp.setMaximumValue(hi)
    span = hi - lo
    items = [
        QgsColorRampShader.ColorRampItem(lo, QColor(0, 0, 180), "Very Low"),
        QgsColorRampShader.ColorRampItem(lo + 0.20*span, QColor(0, 150, 255), "Low"),
        QgsColorRampShader.ColorRampItem(lo + 0.40*span, QColor(0, 255, 200), "Mod-Low"),
        QgsColorRampShader.ColorRampItem(lo + 0.55*span, QColor(255, 255, 0), "Moderate"),
        QgsColorRampShader.ColorRampItem(lo + 0.70*span, QColor(255, 140, 0), "High"),
        QgsColorRampShader.ColorRampItem(lo + 0.85*span, QColor(220, 30, 0), "Very High"),
        QgsColorRampShader.ColorRampItem(hi, QColor(120, 0, 0), "Extreme"),
    ]
    ramp.setColorRampItemList(items)
    shader.setRasterShaderFunction(ramp)
    renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
    renderer.setClassificationMin(lo); renderer.setClassificationMax(hi)
    layer.setRenderer(renderer); layer.triggerRepaint()


def apply_disagreement_ramp(layer):
    lo, hi = _percentile_range(layer, 5.0, 95.0)
    shader = QgsRasterShader()
    ramp = QgsColorRampShader()
    ramp.setColorRampType(QgsColorRampShader.Interpolated)
    ramp.setMinimumValue(lo); ramp.setMaximumValue(hi)
    span = hi - lo
    items = [
        QgsColorRampShader.ColorRampItem(lo, QColor(255, 255, 255), "Very Low"),
        QgsColorRampShader.ColorRampItem(lo + 0.25*span, QColor(255, 255, 150), "Low"),
        QgsColorRampShader.ColorRampItem(lo + 0.50*span, QColor(255, 180, 0), "Moderate"),
        QgsColorRampShader.ColorRampItem(lo + 0.75*span, QColor(255, 80, 0), "High"),
        QgsColorRampShader.ColorRampItem(hi, QColor(150, 0, 0), "Very High"),
    ]
    ramp.setColorRampItemList(items)
    shader.setRasterShaderFunction(ramp)
    renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
    renderer.setClassificationMin(lo); renderer.setClassificationMax(hi)
    layer.setRenderer(renderer); layer.triggerRepaint()


def apply_class_ramp(layer):
    classes = [
        QgsPalettedRasterRenderer.Class(1, QColor(0, 70, 160), "Very Low"),
        QgsPalettedRasterRenderer.Class(2, QColor(70, 180, 230), "Low"),
        QgsPalettedRasterRenderer.Class(3, QColor(255, 255, 80), "Moderate"),
        QgsPalettedRasterRenderer.Class(4, QColor(255, 140, 0), "High"),
        QgsPalettedRasterRenderer.Class(5, QColor(180, 0, 30), "Very High"),
    ]
    renderer = QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes)
    layer.setRenderer(renderer); layer.triggerRepaint()


_EQ_KEYWORDS = ['earthquake', 'seismic', 'event', 'catalog', 'epicenter',
                'magnitude', 'hypocenter', 'quake', 'aftershock']


def check_predictor_blacklist(predictor_layers):
    warnings_found = []
    for layer in predictor_layers:
        name_lc = layer.name().lower()
        for kw in _EQ_KEYWORDS:
            if kw in name_lc:
                warnings_found.append(layer.name())
                break
    if warnings_found:
        log_msg("⚠ WARNING: potential earthquake-derived predictors detected:")
        for n in warnings_found:
            log_msg(f"   - {n}")


def _parse_user_background(bg_layer, inv_gt, cols, rows,
                           train_flat, transform_fn, block_index):
    bg_idx_list = []; bg_row_list = []; bg_col_list = []
    for f in bg_layer.getFeatures():
        try:
            geom = f.geometry()
            if geom is None:
                continue
            pt = (geom.asMultiPoint()[0] if geom.isMultipart() else geom.asPoint())
            x, y = pt.x(), pt.y()
            if transform_fn is not None:
                pt_tr = transform_fn.transform(pt)
                x, y = pt_tr.x(), pt_tr.y()
            col_f, row_f = _safe_apply_geotransform(inv_gt, x, y)
            c_ = int(np.floor(col_f)); r_ = int(np.floor(row_f))
            if 0 <= c_ < cols and 0 <= r_ < rows:
                fi = r_ * cols + c_
                if train_flat[fi]:
                    bg_idx_list.append(fi)
                    bg_row_list.append(r_); bg_col_list.append(c_)
        except Exception:
            continue
    bg_idx = np.array(bg_idx_list, dtype=np.int64)
    bg_coords = (np.column_stack([bg_row_list, bg_col_list]).astype(np.int64)
                 if len(bg_idx_list) else np.zeros((0, 2), dtype=np.int64))
    bg_blocks = (block_index[bg_coords[:, 0], bg_coords[:, 1]]
                 if len(bg_idx) > 0 else np.array([], dtype=np.int64))
    return bg_idx, bg_coords, bg_blocks


def _check_time_range_sanity(times, year_min=_DECLUSTERING_YEAR_MIN,
                             year_max=_DECLUSTERING_YEAR_MAX):
    finite = times[np.isfinite(times)]
    if len(finite) < 2:
        return None
    t_min = float(np.min(finite)); t_max = float(np.max(finite))
    yr_min = 1970.0 + t_min / _DAYS_PER_YEAR
    yr_max = 1970.0 + t_max / _DAYS_PER_YEAR
    if yr_min < year_min or yr_max > year_max:
        return (f"Canonical time range ≈{yr_min:.0f}–{yr_max:.0f} CE outside typical "
                f"{year_min}–{year_max}. Verify time field.")
    return None


def _fold_has_enough_positives(y, min_pos=5):
    n_pos = int(np.sum(y == 1)); n_neg = int(np.sum(y == 0))
    return n_pos >= min_pos and n_neg >= min_pos


class TASIAlgorithm(QgsProcessingAlgorithm):

    EPICENTERS = 'EPICENTERS'
    BASE_RASTER = 'BASE_RASTER'
    PREDICTORS = 'PREDICTORS'

    # NEW: feature statistics selection
    FEATURE_STATISTICS = 'FEATURE_STATISTICS'

    USE_USER_BACKGROUND = 'USE_USER_BACKGROUND'
    BACKGROUND = 'BACKGROUND'
    OUTPUT_DIR = 'OUTPUT_DIR'

    MODEL_TYPE = 'MODEL_TYPE'
    AUTO_DOWNGRADE = 'AUTO_DOWNGRADE'
    CALIBRATION = 'CALIBRATION'

    APPLY_DECLUSTERING = 'APPLY_DECLUSTERING'
    DECLUSTERING_METHOD = 'DECLUSTERING_METHOD'
    DECLUSTERING_TIME_FIELD = 'DECLUSTERING_TIME_FIELD'
    DECLUSTERING_MAG_FIELD = 'DECLUSTERING_MAG_FIELD'
    DECLUSTERING_STRICT_MAG = 'DECLUSTERING_STRICT_MAG'
    DECLUSTERING_REPORT_ONLY = 'DECLUSTERING_REPORT_ONLY'
    DECLUSTERING_LEAKAGE_DIAGNOSTIC = 'DECLUSTERING_LEAKAGE_DIAGNOSTIC'
    DECLUSTERING_SKIP_LARGE = 'DECLUSTERING_SKIP_LARGE'

    SPATIAL_BLOCK_KM = 'SPATIAL_BLOCK_KM'
    ADAPTIVE_BLOCK_SIZE = 'ADAPTIVE_BLOCK_SIZE'
    CV_FOLDS = 'CV_FOLDS'
    HOLDOUT_FRACTION = 'HOLDOUT_FRACTION'

    BACKGROUND_RATIO = 'BACKGROUND_RATIO'
    MAX_SAMPLES = 'MAX_SAMPLES'
    MIN_DISTANCE_KM = 'MIN_DISTANCE_KM'
    USE_DISTANCE_CONSTRAINT = 'USE_DISTANCE_CONSTRAINT'
    DEDUPE_EARTHQUAKE_CELLS = 'DEDUPE_EARTHQUAKE_CELLS'

    PATCH_SIZE_M = 'PATCH_SIZE_M'
    SMOOTH_SIGMA_M = 'SMOOTH_SIGMA_M'
    N_UNCERTAINTY_MODELS = 'N_UNCERTAINTY_MODELS'

    USE_EDGE_BUFFER = 'USE_EDGE_BUFFER'
    SHRINK_OUTPUT = 'SHRINK_OUTPUT'

    COMPUTE_MORAN = 'COMPUTE_MORAN'
    MORAN_K = 'MORAN_K'

    # Classification method for 5-class relative susceptibility map
    CLASSIFICATION_METHOD = 'CLASSIFICATION_METHOD'

    # Advanced model / runtime parameters
    SEED = 'SEED'
    N_ESTIMATORS = 'N_ESTIMATORS'
    RF_N_ESTIMATORS = 'RF_N_ESTIMATORS'
    NUM_LEAVES = 'NUM_LEAVES'
    LEARNING_RATE = 'LEARNING_RATE'
    MIN_CHILD_SAMPLES = 'MIN_CHILD_SAMPLES'
    EARLY_STOPPING_ROUNDS = 'EARLY_STOPPING_ROUNDS'

    OUT_SUMMARY = 'OUT_SUMMARY'

    def tr(self, string):
        return QCoreApplication.translate('Processing', string)

    def createInstance(self):
        return TASIAlgorithm()

    def name(self):
        return 'tasi_relative_susceptibility'

    def displayName(self):
        return self.tr('Tectonic Activity Susceptibility Index')

    def group(self):
        return self.tr('TASI')

    def groupId(self):
        return 'tasi'

    def shortHelpString(self):
        return self.tr(TASI_DESCRIPTION_SHORT + "\n\n" + TASI_MODEL_GUIDANCE)

    def helpString(self):
        return self.tr(TASI_DESCRIPTION_FULL)

    def initAlgorithm(self, config=None):

        self.addParameter(QgsProcessingParameterVectorLayer(
            self.EPICENTERS,
            self.tr('Training earthquake epicentres (point layer)'),
            [QgsProcessing.TypeVectorPoint]))

        self.addParameter(QgsProcessingParameterRasterLayer(
            self.BASE_RASTER,
            self.tr('Base raster (projected CRS, defines grid)')))

        self.addParameter(QgsProcessingParameterMultipleLayers(
            self.PREDICTORS,
            self.tr('Predictor rasters (geophysical and/or topographic)'),
            QgsProcessing.TypeRaster))

        # NEW: multi-select enum for predictor feature statistics
        # Default: ONLY "Mean" is checked (index 0). All other statistics
        # are unchecked — user can opt-in if they carry model information.
        stat_options = [
            'Mean (window average)',
            'Std (window standard deviation)',
            'Gradient mean (window-averaged |∇|)',
            'Gradient std (window std of |∇|)',
            'Laplacian mean (window-averaged ∇²)',
            'Laplacian std (window std of ∇²)',
        ]
        self.addParameter(QgsProcessingParameterEnum(
            self.FEATURE_STATISTICS,
            self.tr('Predictor feature statistics to compute '
                    '(deselect statistics that do not carry model information)'),
            options=stat_options,
            defaultValue=[0],          # <-- САМО "Mean" е отметнат по подразбиране
            allowMultiple=True))

        self.addParameter(QgsProcessingParameterBoolean(
            self.USE_USER_BACKGROUND,
            self.tr('Use user-supplied background points'),
            defaultValue=False))

        self.addParameter(QgsProcessingParameterVectorLayer(
            self.BACKGROUND,
            self.tr('Optional background points'),
            [QgsProcessing.TypeVectorPoint],
            optional=True))

        model_options = ['Random Forest', 'LightGBM']
        self.addParameter(QgsProcessingParameterEnum(
            self.MODEL_TYPE, self.tr('Model type'),
            options=model_options, defaultValue=1))

        self.addParameter(QgsProcessingParameterBoolean(
            self.AUTO_DOWNGRADE,
            self.tr('Auto-downgrade LightGBM → Random Forest for < 50 events'),
            defaultValue=True))

        cal_options = ['Sigmoid', 'Isotonic', 'None']
        self.addParameter(QgsProcessingParameterEnum(
            self.CALIBRATION, self.tr('Probability calibration'),
            options=cal_options, defaultValue=0))

        self.addParameter(QgsProcessingParameterBoolean(
            self.APPLY_DECLUSTERING,
            self.tr('Apply space-time declustering (Gardner-Knopoff / Uhrhammer)'),
            defaultValue=False))

        method_options = ['Gardner-Knopoff (1974)', 'Uhrhammer (1986)']
        self.addParameter(QgsProcessingParameterEnum(
            self.DECLUSTERING_METHOD,
            self.tr('Declustering method'),
            options=method_options, defaultValue=0))

        self.addParameter(QgsProcessingParameterField(
            self.DECLUSTERING_TIME_FIELD,
            self.tr('Time field (origin time)'),
            parentLayerParameterName=self.EPICENTERS,
            type=QgsProcessingParameterField.Any,
            optional=True))

        self.addParameter(QgsProcessingParameterField(
            self.DECLUSTERING_MAG_FIELD,
            self.tr('Magnitude field'),
            parentLayerParameterName=self.EPICENTERS,
            type=QgsProcessingParameterField.Numeric,
            optional=True))

        self.addParameter(QgsProcessingParameterBoolean(
            self.DECLUSTERING_STRICT_MAG,
            self.tr('Strict magnitude rule (M_aft < M_main)'),
            defaultValue=True))

        self.addParameter(QgsProcessingParameterBoolean(
            self.DECLUSTERING_REPORT_ONLY,
            self.tr('Report only (do NOT remove aftershocks)'),
            defaultValue=False))

        self.addParameter(QgsProcessingParameterBoolean(
            self.DECLUSTERING_LEAKAGE_DIAGNOSTIC,
            self.tr('Run quick clustering-ratio leakage diagnostic'),
            defaultValue=True))

        self.addParameter(QgsProcessingParameterBoolean(
            self.DECLUSTERING_SKIP_LARGE,
            self.tr('Skip declustering silently for very large catalogues'),
            defaultValue=False))

        param = QgsProcessingParameterNumber(
            self.SPATIAL_BLOCK_KM,
            self.tr('Spatial block size (km)'),
            QgsProcessingParameterNumber.Double,
            defaultValue=50.0, minValue=10.0, maxValue=500.0)
        param.setMetadata({'widget_wrapper': {'decimals': 2}})
        self.addParameter(param)

        self.addParameter(QgsProcessingParameterBoolean(
            self.ADAPTIVE_BLOCK_SIZE,
            self.tr('Adaptive block size (from event density)'),
            defaultValue=True))

        self.addParameter(QgsProcessingParameterNumber(
            self.CV_FOLDS,
            self.tr('CV folds'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=5, minValue=3, maxValue=10))

        param = QgsProcessingParameterNumber(
            self.HOLDOUT_FRACTION,
            self.tr('Hold-out fraction of blocks'),
            QgsProcessingParameterNumber.Double,
            defaultValue=0.20, minValue=0.05, maxValue=0.40)
        param.setMetadata({'widget_wrapper': {'decimals': 2}})
        self.addParameter(param)

        self.addParameter(QgsProcessingParameterNumber(
            self.BACKGROUND_RATIO,
            self.tr('Background ratio (negatives per positive)'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=12, minValue=1, maxValue=30))

        self.addParameter(QgsProcessingParameterNumber(
            self.MAX_SAMPLES,
            self.tr('Maximum total samples'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=60000, minValue=1000, maxValue=200000))

        param = QgsProcessingParameterNumber(
            self.MIN_DISTANCE_KM,
            self.tr('Minimum distance to positives (km)'),
            QgsProcessingParameterNumber.Double,
            defaultValue=5.0, minValue=0.0, maxValue=50.0)
        param.setMetadata({'widget_wrapper': {'decimals': 2}})
        self.addParameter(param)

        self.addParameter(QgsProcessingParameterBoolean(
            self.USE_DISTANCE_CONSTRAINT,
            self.tr('Enable distance constraint'),
            defaultValue=True))

        self.addParameter(QgsProcessingParameterBoolean(
            self.DEDUPE_EARTHQUAKE_CELLS,
            self.tr('Deduplicate earthquake cells (keep max magnitude)'),
            defaultValue=True))

        param = QgsProcessingParameterNumber(
            self.PATCH_SIZE_M,
            self.tr('Patch size (m)'),
            QgsProcessingParameterNumber.Double,
            defaultValue=500.0, minValue=50.0, maxValue=20000.0)
        param.setMetadata({'widget_wrapper': {'decimals': 2}})
        self.addParameter(param)

        param = QgsProcessingParameterNumber(
            self.SMOOTH_SIGMA_M,
            self.tr('Output smoothing sigma (m)'),
            QgsProcessingParameterNumber.Double,
            defaultValue=200.0, minValue=0.0, maxValue=10000.0)
        param.setMetadata({'widget_wrapper': {'decimals': 2}})
        self.addParameter(param)

        self.addParameter(QgsProcessingParameterNumber(
            self.N_UNCERTAINTY_MODELS,
            self.tr('Ensemble models'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=9, minValue=1, maxValue=15))

        self.addParameter(QgsProcessingParameterBoolean(
            self.USE_EDGE_BUFFER,
            self.tr('Buffer training samples (recommended)'),
            defaultValue=True))

        self.addParameter(QgsProcessingParameterBoolean(
            self.SHRINK_OUTPUT,
            self.tr('Shrink output to buffered interior'),
            defaultValue=False))

        self.addParameter(QgsProcessingParameterBoolean(
            self.COMPUTE_MORAN,
            self.tr("Compute Moran's I on OOF residuals"),
            defaultValue=True))

        self.addParameter(QgsProcessingParameterNumber(
            self.MORAN_K,
            self.tr("Moran's I k (nearest neighbours)"),
            QgsProcessingParameterNumber.Integer,
            defaultValue=8, minValue=4, maxValue=30))

        # Classification method for the 5-class cartographic map
        class_method_options = [
            'Quantile (20/40/60/80 %)',
            'Natural Breaks (Jenks)',
        ]
        self.addParameter(QgsProcessingParameterEnum(
            self.CLASSIFICATION_METHOD,
            self.tr('5-class map classification method'),
            options=class_method_options,
            defaultValue=0))

        # ---------- Advanced parameters ----------
        param = QgsProcessingParameterNumber(
            self.SEED,
            self.tr('Random seed'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=42, minValue=0, maxValue=999999)
        param.setFlags(param.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(param)

        param = QgsProcessingParameterNumber(
            self.N_ESTIMATORS,
            self.tr('LightGBM n_estimators (trees)'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=2000, minValue=50, maxValue=10000)
        param.setFlags(param.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(param)

        param = QgsProcessingParameterNumber(
            self.RF_N_ESTIMATORS,
            self.tr('Random Forest n_estimators (trees)'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=800, minValue=50, maxValue=5000)
        param.setFlags(param.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(param)

        param = QgsProcessingParameterNumber(
            self.NUM_LEAVES,
            self.tr('LightGBM num_leaves'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=15, minValue=7, maxValue=127)
        param.setFlags(param.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(param)

        param = QgsProcessingParameterNumber(
            self.LEARNING_RATE,
            self.tr('LightGBM learning_rate'),
            QgsProcessingParameterNumber.Double,
            defaultValue=0.05, minValue=0.001, maxValue=0.5)
        param.setMetadata({'widget_wrapper': {'decimals': 4}})
        param.setFlags(param.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(param)

        param = QgsProcessingParameterNumber(
            self.MIN_CHILD_SAMPLES,
            self.tr('LightGBM min_child_samples'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=30, minValue=5, maxValue=200)
        param.setFlags(param.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(param)

        param = QgsProcessingParameterNumber(
            self.EARLY_STOPPING_ROUNDS,
            self.tr('LightGBM early_stopping_rounds'),
            QgsProcessingParameterNumber.Integer,
            defaultValue=50, minValue=5, maxValue=500)
        param.setFlags(param.flags() | QgsProcessingParameterDefinition.FlagAdvanced)
        self.addParameter(param)

        self.addParameter(QgsProcessingParameterFolderDestination(
            self.OUTPUT_DIR,
            self.tr('Output directory')))

        self.addOutput(QgsProcessingOutputFolder(
            self.OUTPUT_DIR, self.tr('Output folder')))

        self.addOutput(QgsProcessingOutputString(
            self.OUT_SUMMARY, self.tr('Run summary (text)')))

    def processAlgorithm(self, parameters, context, feedback):
        global _FEEDBACK, log
        _FEEDBACK = feedback

        try:
            epicenters_layer = self.parameterAsVectorLayer(
                parameters, self.EPICENTERS, context)
            if epicenters_layer is None or not epicenters_layer.isValid():
                raise QgsProcessingException(
                    "Invalid epicentres layer. Check that the .shp, .shx, "
                    ".dbf and .prj files are all present.")

            n_feat = epicenters_layer.featureCount()
            if n_feat is None or n_feat == 0:
                raise QgsProcessingException(
                    "Epicentres layer contains 0 features.")

            feedback.pushInfo(
                f"Epicentres: {n_feat} features | "
                f"CRS={epicenters_layer.crs().authid()}")

            base_raster = self.parameterAsRasterLayer(
                parameters, self.BASE_RASTER, context)
            if base_raster is None:
                raise QgsProcessingException("Invalid base raster")

            predictor_layers_raw = self.parameterAsLayerList(
                parameters, self.PREDICTORS, context) or []
            predictor_layers = [lyr for lyr in predictor_layers_raw
                                if isinstance(lyr, QgsRasterLayer)]
            if not predictor_layers:
                raise QgsProcessingException("No predictor rasters provided")

            # NEW: parse feature-statistics multi-selection
            try:
                stat_indices = self.parameterAsEnums(
                    parameters, self.FEATURE_STATISTICS, context)
            except AttributeError:
                # very old QGIS fallback
                single = self.parameterAsEnum(
                    parameters, self.FEATURE_STATISTICS, context)
                stat_indices = [single]
            if stat_indices is None:
                stat_indices = list(range(len(_FEATURE_STAT_NAMES)))
            if isinstance(stat_indices, int):
                stat_indices = [stat_indices]
            enabled_stats = [_FEATURE_STAT_NAMES[i]
                             for i in stat_indices
                             if 0 <= i < len(_FEATURE_STAT_NAMES)]
            if not enabled_stats:
                raise QgsProcessingException(
                    "At least one predictor feature statistic must be selected.")
            feedback.pushInfo(
                f"Feature statistics enabled: {', '.join(enabled_stats)}")

            use_user_bg = self.parameterAsBool(
                parameters, self.USE_USER_BACKGROUND, context)
            bg_layer = None
            if use_user_bg:
                bg_layer = self.parameterAsVectorLayer(
                    parameters, self.BACKGROUND, context)
                if bg_layer is None or not bg_layer.isValid():
                    raise QgsProcessingException("Invalid background layer")

            output_dir = Path(self.parameterAsString(
                parameters, self.OUTPUT_DIR, context))
            output_dir.mkdir(parents=True, exist_ok=True)

            model_idx = self.parameterAsEnum(parameters, self.MODEL_TYPE, context)
            model_type = ['RandomForest', 'LightGBM'][model_idx]
            if model_type == 'LightGBM' and not HAS_LGBM:
                feedback.pushWarning(
                    "LightGBM not installed → falling back to RandomForest")
                model_type = 'RandomForest'

            cal_idx = self.parameterAsEnum(parameters, self.CALIBRATION, context)
            calibration = ['sigmoid', 'isotonic', 'none'][cal_idx]

            apply_dcl = self.parameterAsBool(
                parameters, self.APPLY_DECLUSTERING, context)
            dcl_method_idx = self.parameterAsEnum(
                parameters, self.DECLUSTERING_METHOD, context)
            dcl_method = 'Uhrhammer' if dcl_method_idx == 1 else 'GardnerKnopoff'

            time_field = self.parameterAsString(
                parameters, self.DECLUSTERING_TIME_FIELD, context) or None
            mag_field = self.parameterAsString(
                parameters, self.DECLUSTERING_MAG_FIELD, context) or None

            cfg['output_dir'] = output_dir
            cfg['model_type'] = model_type
            cfg['calibration'] = calibration
            cfg['auto_downgrade_model'] = self.parameterAsBool(
                parameters, self.AUTO_DOWNGRADE, context)
            cfg['apply_declustering'] = apply_dcl
            cfg['declustering_method'] = dcl_method
            cfg['declustering_time_field'] = time_field
            cfg['declustering_mag_field'] = mag_field
            cfg['declustering_strict_mag'] = self.parameterAsBool(
                parameters, self.DECLUSTERING_STRICT_MAG, context)
            cfg['declustering_report_only_no_aftershock_removal'] = \
                self.parameterAsBool(parameters, self.DECLUSTERING_REPORT_ONLY, context)
            cfg['declustering_leakage_diagnostic'] = self.parameterAsBool(
                parameters, self.DECLUSTERING_LEAKAGE_DIAGNOSTIC, context)
            cfg['declustering_skip_if_too_large'] = self.parameterAsBool(
                parameters, self.DECLUSTERING_SKIP_LARGE, context)
            cfg['spatial_block_km'] = self.parameterAsDouble(
                parameters, self.SPATIAL_BLOCK_KM, context)
            cfg['adaptive_block_size'] = self.parameterAsBool(
                parameters, self.ADAPTIVE_BLOCK_SIZE, context)
            cfg['n_splits'] = self.parameterAsInt(
                parameters, self.CV_FOLDS, context)
            cfg['holdout_fraction'] = self.parameterAsDouble(
                parameters, self.HOLDOUT_FRACTION, context)
            cfg['background_ratio'] = self.parameterAsInt(
                parameters, self.BACKGROUND_RATIO, context)
            cfg['max_samples'] = self.parameterAsInt(
                parameters, self.MAX_SAMPLES, context)
            cfg['min_distance_km'] = self.parameterAsDouble(
                parameters, self.MIN_DISTANCE_KM, context)
            cfg['use_distance_constraint'] = self.parameterAsBool(
                parameters, self.USE_DISTANCE_CONSTRAINT, context)
            cfg['dedupe_earthquake_cells'] = self.parameterAsBool(
                parameters, self.DEDUPE_EARTHQUAKE_CELLS, context)
            cfg['patch_size_m'] = self.parameterAsDouble(
                parameters, self.PATCH_SIZE_M, context)
            cfg['smooth_sigma_m'] = self.parameterAsDouble(
                parameters, self.SMOOTH_SIGMA_M, context)
            cfg['n_uncertainty_models'] = self.parameterAsInt(
                parameters, self.N_UNCERTAINTY_MODELS, context)
            cfg['use_edge_buffer'] = self.parameterAsBool(
                parameters, self.USE_EDGE_BUFFER, context)
            cfg['shrink_output'] = self.parameterAsBool(
                parameters, self.SHRINK_OUTPUT, context)
            cfg['compute_moran'] = self.parameterAsBool(
                parameters, self.COMPUTE_MORAN, context)
            cfg['moran_k'] = self.parameterAsInt(
                parameters, self.MORAN_K, context)
            # NEW: propagate selection into cfg so _run_pipeline can read it
            cfg['feature_statistics'] = enabled_stats

            # Classification method for 5-class map
            class_method_idx = self.parameterAsEnum(
                parameters, self.CLASSIFICATION_METHOD, context)
            cfg['classification_method'] = (
                'jenks' if class_method_idx == 1 else 'quantile')

            # Advanced model parameters
            cfg['seed'] = self.parameterAsInt(parameters, self.SEED, context)
            cfg['n_estimators'] = self.parameterAsInt(
                parameters, self.N_ESTIMATORS, context)
            cfg['rf_n_estimators'] = self.parameterAsInt(
                parameters, self.RF_N_ESTIMATORS, context)
            cfg['num_leaves'] = self.parameterAsInt(
                parameters, self.NUM_LEAVES, context)
            cfg['learning_rate'] = self.parameterAsDouble(
                parameters, self.LEARNING_RATE, context)
            cfg['min_child_samples'] = self.parameterAsInt(
                parameters, self.MIN_CHILD_SAMPLES, context)
            cfg['early_stopping_rounds'] = self.parameterAsInt(
                parameters, self.EARLY_STOPPING_ROUNDS, context)

            # Re-seed numpy with the user-chosen seed
            np.random.seed(cfg['seed'])

            log = setup_logging(output_dir)

            summary = self._run_pipeline(
                vector_layer=epicenters_layer,
                base_raster=base_raster,
                predictor_layers=predictor_layers,
                bg_layer=bg_layer,
                output_dir=output_dir,
                feedback=feedback)

            return {self.OUTPUT_DIR: str(output_dir),
                    self.OUT_SUMMARY: summary}

        except QgsProcessingException:
            raise
        except Exception as e:
            traceback.print_exc()
            raise QgsProcessingException(f"TASI error: {e}")
        finally:
            _FEEDBACK = None

    def _run_pipeline(self, vector_layer, base_raster, predictor_layers,
                      bg_layer, output_dir, feedback):
        TS = int(time.time())
        t_start = time.time()
        rng = np.random.RandomState(cfg['seed'])

        model_type = cfg['model_type']
        calibration = cfg['calibration']
        enabled_stats = list(cfg.get('feature_statistics', _FEATURE_STAT_NAMES))

        log_msg(f"{TASI_NAME} ({TASI_ABBR}) v{cfg['version']} | "
                f"Model: {model_type} | Calibration: {calibration}")
        log_msg(f"Input: {vector_layer.name()} | "
                f"Predictors: {len(predictor_layers)}")
        log_msg(f"Feature statistics: {', '.join(enabled_stats)}")

        if cfg.get('apply_declustering', False):
            log_msg(f"Declustering: {cfg.get('declustering_method')} "
                    f"(time='{cfg.get('declustering_time_field')}', "
                    f"mag='{cfg.get('declustering_mag_field')}')")
        else:
            log_msg("Declustering: DISABLED — catalogue assumed pre-declustered.")

        try:
            detailed = _self_test_declustering_cases()
            n_pass = sum(1 for d in detailed if d['ok'])
            n_tot = len(detailed)
            log_msg(f"DECLUSTERING SELF-TEST: {n_pass}/{n_tot} passed")
            for d in detailed:
                mark = "✓" if d['ok'] else "✗"
                extra = f"  ({d['msg']})" if d['msg'] else ""
                log_msg(f"  {mark} {d['name']}{extra}")
            if n_pass < n_tot:
                feedback.pushWarning(
                    f"Declustering self-test: {n_pass}/{n_tot} passed.")
        except Exception as e:
            log_msg(f"Self-test failed: {e}")

        check_predictor_blacklist(predictor_layers)

        feedback.setProgressText("Loading base raster & predictors...")
        base_ds = gdal.Open(base_raster.source())
        if base_ds is None:
            raise QgsProcessingException("Cannot open base raster")
        rows, cols = base_ds.RasterYSize, base_ds.RasterXSize
        gt = base_ds.GetGeoTransform()
        proj = base_ds.GetProjection()
        base_nodata = base_ds.GetRasterBand(1).GetNoDataValue()
        if base_nodata is None:
            base_nodata = cfg['nodata_val']

        is_proj, units_to_m, unit_name = check_crs_is_projected(
            proj, raise_on_geographic=cfg['enforce_projected_crs'])
        pixel_size_m = get_pixel_size_m(gt, units_to_m)
        log_msg(f"CRS: projected={is_proj} | units={unit_name} | "
                f"1 unit = {units_to_m:.6f} m | pixel ≈ {pixel_size_m:.2f} m")

        ok, inv_gt = _safe_inv_geotransform(gt)
        if not ok:
            raise QgsProcessingException("Cannot invert geotransform")

        base_data = base_ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
        valid_mask = (base_data != base_nodata) & np.isfinite(base_data)
        n_valid = int(valid_mask.sum())
        log_msg(f"Raster: {rows}×{cols} | valid: {n_valid:,}")

        temp_dir = output_dir / f"temp_{TS}"
        temp_dir.mkdir(exist_ok=True)

        raster_data = {}
        for i, layer in enumerate(predictor_layers):
            try:
                bands = load_predictor(layer, base_ds, temp_dir)
                for bi, arr in enumerate(bands):
                    name = f"{layer.name()}_b{bi+1}" if len(bands) > 1 else layer.name()
                    arr = arr.copy()
                    arr[~valid_mask] = np.nan
                    raster_data[name] = arr
                    log_msg(f"  ✓ {name} | valid: {int(np.isfinite(arr).sum()):,}")
            except Exception as e:
                log_msg(f"  ✗ {layer.name()}: {e}")
            feedback.setProgress(5 + int(10 * (i + 1) / max(len(predictor_layers), 1)))
        base_ds = None

        if not raster_data:
            raise QgsProcessingException("No predictors loaded")

        window_px = max(3, int(round(cfg['patch_size_m'] / pixel_size_m)))
        if window_px % 2 == 0:
            window_px += 1
        log_msg(f"Patch: {cfg['patch_size_m']:.0f} m → {window_px} px")

        if cfg['use_edge_buffer']:
            buffer_px = int(np.ceil(window_px / 2.0)) + int(cfg['edge_buffer_extra_px'])
            max_buffer = max(1, min(rows, cols) // 8)
            if buffer_px > max_buffer:
                log_msg(f"⚠ Buffer {buffer_px} px capped to {max_buffer} px")
                buffer_px = max_buffer
            valid_mask_for_training = binary_erosion(
                valid_mask, structure=np.ones((3, 3), dtype=bool),
                iterations=buffer_px)
            n_interior = int(valid_mask_for_training.sum())
            n_boundary = n_valid - n_interior
            buffer_m = buffer_px * pixel_size_m
            log_msg(f"Training buffer: {buffer_px} px (~{buffer_m:.0f} m) → "
                    f"excluded {n_boundary:,} boundary pixels")
            log_msg(f"Interior pixels for training: {n_interior:,}")
            if n_interior < 100:
                raise QgsProcessingException(
                    f"Buffer ({buffer_px} px) removed nearly all pixels.")
        else:
            valid_mask_for_training = valid_mask.copy()
            n_interior = n_valid; n_boundary = 0
            buffer_px = 0; buffer_m = 0.0
            log_msg("⚠ Training buffer disabled.")

        if cfg['shrink_output'] and cfg['use_edge_buffer']:
            prediction_mask = valid_mask_for_training
        else:
            prediction_mask = valid_mask.copy()

        n_pred_pixels = int(prediction_mask.sum())

        feedback.setProgressText("Computing feature maps...")
        feature_maps = compute_feature_maps(
            raster_data, window_px, pixel_size_m,
            coverage_min=float(cfg['window_coverage_min']),
            enabled_stats=enabled_stats)

        # NEW: feature count/names derived from actual maps (order-stable)
        n_features = sum(len(d) for d in feature_maps.values())
        feature_names = feature_names_from(feature_maps)
        log_msg(f"Total features: {n_features} "
                f"({len(feature_maps)} predictors × "
                f"{', '.join(enabled_stats)})")
        feedback.setProgress(20)

        feedback.setProgressText("Extracting epicentres...")
        train_flat = valid_mask_for_training.ravel()
        valid_flat = valid_mask.ravel()

        base_crs = base_raster.crs()
        v_crs = vector_layer.crs()
        log_msg(f"Base CRS: {base_crs.authid()} | Vector CRS: {v_crs.authid()}")

        def _need_transform(lyr_crs):
            return (lyr_crs.isValid() and base_crs.isValid() and lyr_crs != base_crs)

        def _make_transform(lyr_crs):
            return QgsCoordinateTransform(
                lyr_crs, base_crs, QgsProject.instance().transformContext())

        tr_main = _make_transform(v_crs) if _need_transform(v_crs) else None
        if tr_main is not None:
            log_msg("Coordinate transform: vector → base raster CRS")
        else:
            log_msg("Coordinate transform: not needed (CRS match)")

        qc_result = extract_points(
            vector_layer, inv_gt, cols, rows, train_flat,
            transform=tr_main,
            time_field=cfg.get('declustering_time_field'),
            mag_field=cfg.get('declustering_mag_field'),
            valid_mask_flat=valid_flat,
        )
        pos_indices = qc_result['pos_indices']
        pos_coords = qc_result['pos_coords']
        xs_all = qc_result['xs']; ys_all = qc_result['ys']
        times_all = qc_result['times']; mags_all = qc_result['mags']
        catalogue_stats = dict(qc_result['stats'])
        catalogue_stats['n_extracted'] = int(len(pos_indices))

        if cfg.get('declustering_time_field'):
            _log_time_format_distribution()

        n_extracted = len(pos_indices)
        decluster_stats = {
            'enabled': bool(cfg.get('apply_declustering', False)),
            'method': cfg.get('declustering_method'),
            'time_field': cfg.get('declustering_time_field'),
            'mag_field': cfg.get('declustering_mag_field'),
            'strict_mag': bool(cfg.get('declustering_strict_mag', True)),
            'report_only_no_aftershock_removal': bool(
                cfg.get('declustering_report_only_no_aftershock_removal', False)),
            'n_before': int(n_extracted), 'n_after': int(n_extracted),
            'n_mainshock': 0, 'n_aftershock': 0,
            'filtered': False, 'warnings': [],
        }
        declustering_result = None
        leakage_diagnostic = {}
        skip_declustering = False

        if (cfg.get('apply_declustering', False) and n_extracted > 0):
            need_time = cfg.get('declustering_time_field')
            need_mag = cfg.get('declustering_mag_field')
            if not need_time or not need_mag:
                log_msg("⚠ Declustering enabled but fields missing — skipping.")
                decluster_stats['warnings'].append("Fields not specified.")
            else:
                finite_t = times_all[np.isfinite(times_all)]
                if len(finite_t) >= 2:
                    t_min = float(np.min(finite_t)); t_max = float(np.max(finite_t))
                    span_days = t_max - t_min
                    log_msg(f"Time range (days since 1970): {t_min:.2f} .. {t_max:.2f} "
                            f"(span ≈ {span_days:.1f} d ≈ "
                            f"{span_days / _DAYS_PER_YEAR:.2f} yr)")
                    range_warn = _check_time_range_sanity(finite_t)
                    if range_warn:
                        log_msg(f"⚠ {range_warn}")
                        decluster_stats['warnings'].append(range_warn)

                n_invalid_t = int((~np.isfinite(times_all)).sum())
                n_invalid_m = int((~np.isfinite(mags_all)).sum())
                if n_invalid_t > 0:
                    decluster_stats['warnings'].append(
                        f"{n_invalid_t} no-time events.")
                if n_invalid_m > 0:
                    decluster_stats['warnings'].append(
                        f"{n_invalid_m} no-mag events.")

                if n_extracted > cfg.get('declustering_confirm_threshold', 30000):
                    feedback.pushWarning(
                        f"Large catalogue (N={n_extracted}); "
                        f"declustering may take time.")

                decl = decluster_catalogue(
                    x_m=xs_all * units_to_m, y_m=ys_all * units_to_m,
                    times_days=times_all, mags=mags_all,
                    method=cfg['declustering_method'],
                    strict_mag=cfg.get('declustering_strict_mag', True),
                )
                declustering_result = {
                    'method': decl['method'], 'n_total': int(decl['n_total']),
                    'n_mainshock': int(decl['n_mainshock']),
                    'n_aftershock': int(decl['n_aftershock']),
                    'warnings': list(decl['warnings']),
                }
                decluster_stats['n_mainshock'] = int(decl['n_mainshock'])
                decluster_stats['n_aftershock'] = int(decl['n_aftershock'])
                decluster_stats['warnings'].extend(list(decl['warnings']))

                log_msg("=" * 60)
                log_msg(f"SPACE-TIME DECLUSTERING ({decl['method']})")
                log_msg(f"  Total events          : {decl['n_total']}")
                log_msg(f"  Mainshocks (kept)     : {decl['n_mainshock']}")
                log_msg(f"  Aftershocks (removed) : {decl['n_aftershock']}")
                for w in decl['warnings']:
                    log_msg(f"  ⚠ {w}")
                log_msg("=" * 60)

                report_only = bool(
                    cfg.get('declustering_report_only_no_aftershock_removal',
                            False))
                if not report_only:
                    keep = decl['is_mainshock']
                    pos_indices = pos_indices[keep]
                    pos_coords = pos_coords[keep]
                    xs_all = xs_all[keep]; ys_all = ys_all[keep]
                    times_all = times_all[keep]; mags_all = mags_all[keep]
                    decluster_stats['filtered'] = True
                    decluster_stats['n_after'] = int(len(pos_indices))
                    log_msg(f"Catalogue filtered → {len(pos_indices)} mainshocks.")

        catalogue_stats['n_after_declustering'] = int(len(pos_indices))

        if cfg.get('declustering_leakage_diagnostic', True):
            try:
                finite_ok = (np.isfinite(times_all) & np.isfinite(mags_all)
                             & np.isfinite(xs_all) & np.isfinite(ys_all))
                if finite_ok.sum() >= 20:
                    leak = quick_gk_clustering_ratio(
                        xs_all[finite_ok] * units_to_m,
                        ys_all[finite_ok] * units_to_m,
                        times_all[finite_ok], mags_all[finite_ok],
                        method=cfg.get('declustering_method', 'GardnerKnopoff'),
                        sample_size=500, seed=cfg['seed'])
                    if leak:
                        leakage_diagnostic = leak
                        log_msg("=" * 60)
                        log_msg("LEAKAGE DIAGNOSTIC (quick GK clustering ratio)")
                        log_msg(f"  Sampled events          : {leak['n_sampled']}")
                        log_msg(f"  Events in a larger window: {leak['ratio']:.3f}")
                        if leak['ratio'] > 0.15:
                            log_msg(f"  ⚠ Ratio > 0.15 — residual clustering likely.")
                            feedback.pushWarning(
                                f"Leakage ratio {leak['ratio']:.3f} > 0.15 — "
                                f"residual aftershock clustering likely.")
                        log_msg("=" * 60)
            except Exception as ee:
                log_msg(f"Leakage diagnostic failed: {ee}")

        if cfg['dedupe_earthquake_cells'] and len(pos_indices) > 0:
            n_before = len(pos_indices)
            finite_m = np.isfinite(mags_all)
            if finite_m.sum() > 0:
                sort_mags = np.where(finite_m, mags_all, -np.inf)
                order = np.argsort(-sort_mags, kind='stable')
                log_msg("Deduplication rule: keep highest-magnitude event per pixel.")
            else:
                order = np.arange(len(pos_indices))
            seen = set()
            keep = np.zeros(len(pos_indices), dtype=bool)
            for k in order:
                cell = int(pos_indices[k])
                if cell not in seen:
                    seen.add(cell); keep[k] = True
            pos_indices = pos_indices[keep]
            pos_coords = pos_coords[keep]
            xs_all = xs_all[keep]; ys_all = ys_all[keep]
            times_all = times_all[keep]; mags_all = mags_all[keep]
            log_msg(f"Deduplicated earthquake cells: {n_before} → {len(pos_indices)}")

        catalogue_stats['n_final'] = int(len(pos_indices))
        n_pos = len(pos_indices)

        log_msg("=" * 60)
        log_msg("CATALOGUE SUMMARY")
        log_msg(f"  Raw features           : {catalogue_stats.get('n_raw', 0)}")
        log_msg(f"  Extracted in interior  : {catalogue_stats.get('n_extracted', 0)}")
        if decluster_stats['enabled']:
            log_msg(f"  After declustering     : "
                    f"{catalogue_stats.get('n_after_declustering', n_pos)}")
        log_msg(f"  Final (after dedupe)   : {n_pos}")
        log_msg("=" * 60)

        if n_pos < 10:
            st = catalogue_stats
            raise QgsProcessingException(
                f"Only {n_pos} unique training locations. Need at least 10.\n\n"
                f"Diagnostics from extraction:\n"
                f"  total features          : {st.get('n_raw', 0)}\n"
                f"  no geometry             : {st.get('n_no_geom', 0)}\n"
                f"  transform errors        : {st.get('n_transform_err', 0)}\n"
                f"  outside raster extent   : {st.get('n_outside_raster', 0)}\n"
                f"  outside valid mask      : {st.get('n_outside_valid', 0)}\n"
                f"  outside training buffer : {st.get('n_outside_train', 0)}\n\n"
                f"Suggestions:\n"
                f"  • If 'outside raster extent' is large → epicentres and raster "
                f"do NOT overlap (check CRS).\n"
                f"  • If 'outside training buffer' is large → reduce patch_size_m "
                f"or disable 'Buffer training samples'.\n"
                f"  • If 'outside valid mask' is large → raster has NoData where "
                f"earthquakes are located."
            )

        model_auto_downgraded = False
        if (cfg.get('auto_downgrade_model', True)
                and model_type == 'LightGBM'
                and n_pos < cfg.get('min_events_for_ml', 50)):
            log_msg(f"⚠ Only {n_pos} events → auto-downgrading from "
                    f"LightGBM to RandomForest.")
            feedback.pushWarning(
                f"Only {n_pos} events → downgrading LightGBM to RandomForest.")
            model_type = 'RandomForest'
            cfg['model_type'] = model_type
            model_auto_downgraded = True

        if n_pos < 50:
            log_msg(f"⚠ Only {n_pos} events → interpret ML results with caution.")
        elif n_pos < 150:
            log_msg(f"ℹ {n_pos} events → Random Forest typically more stable.")
        elif n_pos < 300:
            log_msg(f"ℹ {n_pos} events → grey zone; evaluate both models.")
        else:
            log_msg(f"ℹ {n_pos} events → LightGBM expected to perform well.")

        # Keep GUI value separate; do not permanently overwrite global cfg.
        block_km_gui = float(cfg['spatial_block_km'])
        block_km_used = block_km_gui
        adaptive_block_applied = bool(cfg.get('adaptive_block_size', False))
        if adaptive_block_applied:
            estimated_km = estimate_adaptive_block_size_km(
                pos_coords, pixel_size_m,
                target_events_per_block=cfg.get('target_events_per_block', 8))
            block_km_used = float(estimated_km)
            if abs(block_km_used - block_km_gui) > 1e-6:
                log_msg(f"Adaptive block size: {block_km_used:.1f} km "
                        f"(overrides GUI value {block_km_gui:.1f} km, "
                        f"target ≈{cfg.get('target_events_per_block', 8)} events/block)")
            else:
                log_msg(f"Adaptive block size: {block_km_used:.1f} km "
                        f"(matches GUI value)")

        block_px = max(int((block_km_used * 1000.0) / pixel_size_m), 1)
        log_msg(f"Block: {block_km_used:.1f} km → {block_px} px")
        block_index = build_block_index(rows, cols, block_px)

        pos_block_ids = block_index[pos_coords[:, 0], pos_coords[:, 1]]
        unique_pos_blocks = np.unique(pos_block_ids).copy()
        rng.shuffle(unique_pos_blocks)
        n_hold = max(1, int(len(unique_pos_blocks) * cfg['holdout_fraction']))
        holdout_blocks = set(unique_pos_blocks[:n_hold].tolist())
        is_hold = np.array([b in holdout_blocks for b in pos_block_ids])
        train_mask = ~is_hold; val_mask = is_hold

        if train_mask.sum() < 5 or val_mask.sum() < 3:
            raise QgsProcessingException(
                "Insufficient spatial blocks for holdout. Reduce block_km.")

        train_indices = pos_indices[train_mask]
        train_coords = pos_coords[train_mask]
        val_indices = pos_indices[val_mask]
        val_coords = pos_coords[val_mask]

        train_block_ids = set(unique_pos_blocks.tolist()) - holdout_blocks
        if not train_block_ids:
            raise QgsProcessingException("No training blocks left.")
        n_train_pos = len(train_indices)
        n_val_pos = len(val_indices)
        log_msg(f"Train positives: {n_train_pos} in {len(train_block_ids)} blocks")
        log_msg(f"Holdout positives: {n_val_pos} in {len(holdout_blocks)} blocks")
        feedback.setProgress(25)

        feedback.setProgressText("Sampling background...")
        min_dist_px = (int((cfg['min_distance_km'] * 1000.0) / pixel_size_m)
                       if cfg['use_distance_constraint'] else 0)

        if cfg.get('use_user_background') and bg_layer is not None:
            log_msg("Using user-supplied background points.")
            bg_crs = bg_layer.crs()
            tr_bg = _make_transform(bg_crs) if _need_transform(bg_crs) else None
            all_bg_idx, all_bg_coords, all_bg_blocks = _parse_user_background(
                bg_layer, inv_gt, cols, rows, train_flat, tr_bg, block_index)
            if min_dist_px > 0 and len(all_bg_idx) > 0:
                pos_mask = np.zeros((rows, cols), dtype=bool)
                for idx in train_indices:
                    r_, c_ = divmod(int(idx), cols)
                    if 0 <= r_ < rows and 0 <= c_ < cols:
                        pos_mask[r_, c_] = True
                dist_map = distance_transform_edt(~pos_mask)
                bg_dists = dist_map[all_bg_coords[:, 0], all_bg_coords[:, 1]]
                keep_dist = bg_dists >= min_dist_px
                all_bg_idx = all_bg_idx[keep_dist]
                all_bg_coords = all_bg_coords[keep_dist]
                all_bg_blocks = all_bg_blocks[keep_dist]
            train_bg_mask = np.array(
                [int(b) in train_block_ids for b in all_bg_blocks])
            holdout_bg_mask = np.array(
                [int(b) in holdout_blocks for b in all_bg_blocks])
            neg_indices = all_bg_idx[train_bg_mask]
            neg_coords = all_bg_coords[train_bg_mask]
            val_neg_indices = all_bg_idx[holdout_bg_mask]
            val_neg_coords = all_bg_coords[holdout_bg_mask]
            n_neg = len(neg_indices)
            log_msg(f"User background: train={n_neg}, "
                    f"holdout={len(val_neg_indices)}")
        else:
            n_neg_target = min(n_train_pos * cfg['background_ratio'],
                               cfg['max_samples'])
            neg_indices = sample_negatives_in_blocks(
                valid_mask_for_training, block_index, train_block_ids,
                train_indices, n_neg_target, rng, min_dist_px)
            n_neg = len(neg_indices)
            neg_coords = np.column_stack([neg_indices // cols, neg_indices % cols])
            n_val_neg_target = min(n_val_pos * cfg['background_ratio'],
                                   cfg['max_samples'] // 4)
            val_neg_indices = sample_negatives_in_blocks(
                valid_mask_for_training, block_index, holdout_blocks,
                val_indices, n_val_neg_target, rng, min_dist_px)
            val_neg_coords = np.column_stack([val_neg_indices // cols,
                                              val_neg_indices % cols])
            log_msg(f"Synthetic negatives: train={n_neg}, "
                    f"holdout={len(val_neg_indices)}")

        if n_neg < 10:
            raise QgsProcessingException(
                f"Only {n_neg} training negatives. Reduce min_distance_km.")

        feedback.setProgress(30)

        feedback.setProgressText("Sampling features...")
        all_coords_train = np.vstack([train_coords, neg_coords])
        y_train_all = np.concatenate([np.ones(n_train_pos), np.zeros(n_neg)])
        X_train_all = sample_features(feature_maps, all_coords_train)
        log_msg(f"X_train: {X_train_all.shape} | "
                f"NaN% = {100 * np.isnan(X_train_all).mean():.2f}")

        val_coords_all = np.vstack([val_coords, val_neg_coords])
        y_val_all = np.concatenate([np.ones(n_val_pos),
                                    np.zeros(len(val_neg_indices))])
        X_val_all = sample_features(feature_maps, val_coords_all)
        log_msg(f"X_holdout: {X_val_all.shape}")
        feedback.setProgress(38)

        feedback.setProgressText("Computing VIF...")
        vif_result = {}
        try:
            imp_vif = SimpleImputer(strategy='median')
            X_vif = imp_vif.fit_transform(X_train_all)
            vif_result = compute_vif(X_vif, feature_names, max_report=20)
            log_msg("=" * 60)
            log_msg("MULTICOLLINEARITY DIAGNOSTIC (VIF)")
            log_msg(f"  Features with VIF > 5 : {vif_result.get('n_vif_gt5', 0)}")
            log_msg(f"  Features with VIF > 10: {vif_result.get('n_vif_gt10', 0)}")
            if vif_result.get('max_vif') is not None:
                log_msg(f"  Maximum VIF           : {vif_result['max_vif']:.2f}")
            if vif_result.get('warning'):
                log_msg(f"  ⚠ {vif_result['warning']}")
            log_msg("=" * 60)
        except Exception as e:
            log_msg(f"VIF computation failed: {e}")
            vif_result = {'vif_list': [], 'n_vif_gt5': 0, 'n_vif_gt10': 0,
                          'max_vif': None, 'warning': str(e)}

        feedback.setProgress(42)

        train_groups = block_index[all_coords_train[:, 0], all_coords_train[:, 1]]
        n_unique_groups = len(np.unique(train_groups))
        cv_splits = min(cfg['n_splits'], n_unique_groups)
        if cv_splits < 2:
            raise QgsProcessingException("Not enough spatial groups for CV.")
        if cv_splits < cfg['n_splits']:
            log_msg(f"⚠ Requested {cfg['n_splits']} CV folds, but only "
                    f"{n_unique_groups} spatial blocks available → using "
                    f"{cv_splits} folds.")
        log_msg(f"Nested spatial CV: {cv_splits} outer folds over "
                f"{n_unique_groups} blocks")
        cv = GroupKFold(n_splits=cv_splits)
        scale_pos_weight = n_neg / max(n_train_pos, 1)

        fold_metrics = []
        all_y_true, all_y_pred, all_coords_oof = [], [], []
        min_pos_per_fold = int(cfg.get('min_positives_per_fold', 5))

        feedback.setProgressText(f"Nested spatial CV ({model_type})...")
        for fold_i, (tr, te) in enumerate(
                cv.split(X_train_all, y_train_all, train_groups), 1):
            if feedback.isCanceled():
                raise QgsProcessingException("Cancelled by user")
            if len(np.unique(y_train_all[tr])) < 2 or len(y_train_all[tr]) < 30:
                log_msg(f"  Fold {fold_i}: too few samples, skip")
                continue
            if not _fold_has_enough_positives(y_train_all[tr], min_pos_per_fold):
                log_msg(f"  Fold {fold_i}: too few positives/negatives, skip")
                continue
            tr_groups = train_groups[tr]
            uniq_tr = np.unique(tr_groups)
            if len(uniq_tr) < 3:
                continue
            rng_f = np.random.RandomState(cfg['seed'] + fold_i * 101)
            rng_f.shuffle(uniq_tr)
            n_inner = max(1, int(len(uniq_tr) * cfg['inner_val_fraction']))
            inner_val_blocks = set(uniq_tr[:n_inner].tolist())
            inner_val_mask = np.array([g in inner_val_blocks for g in tr_groups])
            inner_tr_mask = ~inner_val_mask
            if inner_tr_mask.sum() < 20 or inner_val_mask.sum() < 5:
                continue

            X_in_tr = X_train_all[tr][inner_tr_mask]
            y_in_tr = y_train_all[tr][inner_tr_mask]
            X_in_val = X_train_all[tr][inner_val_mask]
            y_in_val = y_train_all[tr][inner_val_mask]
            X_te = X_train_all[te]; y_te = y_train_all[te]

            if not _fold_has_enough_positives(y_te, 2):
                continue

            imp_f = SimpleImputer(strategy='median')
            Xi_tr = imp_f.fit_transform(X_in_tr)
            Xi_val = imp_f.transform(X_in_val)
            Xte = imp_f.transform(X_te)

            if len(np.unique(y_in_val)) < 2:
                n_cal = max(20, int(len(y_in_tr) * 0.2))
                cal_idx = np.random.RandomState(cfg['seed'] + fold_i).choice(
                    len(y_in_tr), n_cal, replace=False)
                tr_only = np.setdiff1d(np.arange(len(y_in_tr)), cal_idx)
                X_es = Xi_tr[cal_idx]; y_es = y_in_tr[cal_idx]
                X_tr_fit = Xi_tr[tr_only]; y_tr_fit = y_in_tr[tr_only]
            else:
                X_es = Xi_val; y_es = y_in_val
                X_tr_fit = Xi_tr; y_tr_fit = y_in_tr

            try:
                model = fit_model(
                    X_tr_fit, y_tr_fit, X_es, y_es, None,
                    model_type, scale_pos_weight,
                    cfg['seed'] + fold_i, fold_i,
                    calibration, X_es=X_es, y_es=y_es)
                p_te = model.predict_proba(Xte)[:, 1]
                best_t, _ = find_best_threshold(
                    y_es, model.predict_proba(X_es)[:, 1])
                m = compute_metrics(y_te, p_te, best_t)
                m['fold'] = fold_i
                fold_metrics.append(m)
                all_y_true.extend(y_te.tolist())
                all_y_pred.extend(p_te.tolist())
                all_coords_oof.extend(all_coords_train[te].tolist())
                log_msg(f"  Fold {fold_i}: AUC={m['auc']:.3f} | "
                        f"PR-AUC={m['pr_auc']:.3f} | MCC={m['mcc']:.3f}")
            except Exception as e:
                log_msg(f"  Fold {fold_i} failed: {e}")
            feedback.setProgress(42 + int(15 * fold_i / cv_splits))

        if not fold_metrics:
            raise QgsProcessingException(
                "No valid CV folds produced metrics. "
                "Catalogue too small or imbalanced.")

        fold_aucs = [m['auc'] for m in fold_metrics]
        spatial_cv_mean_auc = float(np.mean(fold_aucs))
        spatial_cv_std_auc = float(np.std(fold_aucs))
        all_y_true_arr = np.array(all_y_true)
        all_y_pred_arr = np.array(all_y_pred)
        all_coords_oof_arr = np.array(all_coords_oof, dtype=np.float64)

        best_threshold, _ = find_best_threshold(all_y_true_arr, all_y_pred_arr)
        overall = compute_metrics(all_y_true_arr, all_y_pred_arr, best_threshold)
        ece = expected_calibration_error(all_y_true_arr, all_y_pred_arr)
        log_msg(f"CV mean AUC: {spatial_cv_mean_auc:.3f} ± {spatial_cv_std_auc:.3f}")
        log_msg(f"OOF threshold: {best_threshold:.3f} | ECE: {ece:.4f}")

        moran_result = None
        if cfg['compute_moran'] and len(all_y_true_arr) >= (cfg['moran_k'] + 5):
            feedback.setProgressText("Moran's I on OOF residuals...")
            try:
                oof_rows = all_coords_oof_arr[:, 0]
                oof_cols = all_coords_oof_arr[:, 1]
                x_m = gt[0] + oof_cols * gt[1] + oof_rows * gt[2]
                y_m = gt[3] + oof_cols * gt[4] + oof_rows * gt[5]
                coords_xy = np.column_stack([x_m, y_m])
                residuals = (all_y_true_arr.astype(np.float64) -
                             all_y_pred_arr.astype(np.float64))
                moran_perms = int(cfg.get('moran_permutations', 0))
                if moran_perms == 0 and len(all_y_true_arr) < 500:
                    moran_perms = 199
                    log_msg("Auto-enabling permutation test (N<500).")
                moran_result = morans_i_residuals(
                    residuals, coords_xy, k=int(cfg['moran_k']),
                    n_permutations=moran_perms)
                if moran_result is not None:
                    log_msg("=" * 60)
                    log_msg("MORAN'S I ON OOF RESIDUALS")
                    log_msg(f"  N = {moran_result['N']}, k = {moran_result['k']}")
                    log_msg(f"  I          = {moran_result['I']:.6f}")
                    log_msg(f"  E[I]       = {moran_result['EI']:.6f}")
                    log_msg(f"  Z          = {moran_result['Z']:+.4f}")
                    log_msg(f"  p-value    = {moran_result['p_value']:.4g}")
                    if moran_result.get('p_permutation') is not None:
                        log_msg(f"  p-perm     = {moran_result['p_permutation']:.4g}")
                    log_msg(f"  {interpret_moran(moran_result)}")
                    log_msg("=" * 60)
            except Exception as e:
                log_msg(f"Moran's I failed: {e}")

        feedback.setProgress(60)

        feedback.setProgressText("Baseline (LogisticRegression)...")
        baseline_metrics = None
        try:
            base_aucs, base_pr, base_mcc = [], [], []
            for fold_i, (tr, te) in enumerate(
                    cv.split(X_train_all, y_train_all, train_groups), 1):
                if len(np.unique(y_train_all[tr])) < 2:
                    continue
                if not _fold_has_enough_positives(y_train_all[tr], 3):
                    continue
                pipe = Pipeline([
                    ('imp', SimpleImputer(strategy='median')),
                    ('sc', StandardScaler()),
                    ('lr', LogisticRegression(
                        max_iter=4000, class_weight='balanced',
                        random_state=cfg['seed'] + fold_i))
                ])
                pipe.fit(X_train_all[tr], y_train_all[tr])
                p = pipe.predict_proba(X_train_all[te])[:, 1]
                base_aucs.append(roc_auc_score(y_train_all[te], p))
                base_pr.append(average_precision_score(y_train_all[te], p))
                base_mcc.append(matthews_corrcoef(
                    y_train_all[te], (p >= 0.5).astype(int)))
            if base_aucs:
                baseline_metrics = {
                    'auc': float(np.mean(base_aucs)),
                    'pr_auc': float(np.mean(base_pr)),
                    'mcc': float(np.mean(base_mcc)),
                }
                log_msg(f"Baseline (LR) CV AUC: {baseline_metrics['auc']:.3f}")
        except Exception as e:
            log_msg(f"Baseline failed: {e}")

        feedback.setProgressText(f"Spatial bootstrap ensemble ({model_type})...")
        unique_train_blocks = np.unique(train_groups)
        n_blocks = len(unique_train_blocks)
        models, imputers, importances_list = [], [], []
        for m_i in range(cfg['n_uncertainty_models']):
            if feedback.isCanceled():
                raise QgsProcessingException("Cancelled by user")
            seed = cfg['seed'] + m_i * 17
            m_rng = np.random.RandomState(seed)
            boot_blocks = m_rng.choice(
                unique_train_blocks, size=n_blocks, replace=True)
            weight_map = Counter(boot_blocks.tolist())
            sample_weights = np.array(
                [weight_map.get(int(g), 0) for g in train_groups],
                dtype=np.float32)
            keep = sample_weights > 0
            if keep.sum() < 20:
                continue
            rng_cal = np.random.RandomState(seed + 1000)
            keep_groups = np.unique(train_groups[keep])
            if len(keep_groups) < 3:
                continue
            rng_cal.shuffle(keep_groups)
            n_cal_g = max(1, int(len(keep_groups) * 0.15))
            cal_groups = set(keep_groups[:n_cal_g].tolist())
            is_cal = np.array([int(g) in cal_groups for g in train_groups])
            tr_mask = keep & ~is_cal
            cal_mask = keep & is_cal
            if tr_mask.sum() < 20 or cal_mask.sum() < 10:
                continue
            imp = SimpleImputer(strategy='median')
            X_tr = imp.fit_transform(X_train_all[tr_mask])
            y_tr = y_train_all[tr_mask]
            w_tr = sample_weights[tr_mask]
            X_cal = imp.transform(X_train_all[cal_mask])
            y_cal = y_train_all[cal_mask]
            if len(np.unique(y_tr)) < 2:
                continue
            try:
                model = fit_model(
                    X_tr, y_tr, X_cal, y_cal, w_tr,
                    model_type, scale_pos_weight, seed, m_i,
                    calibration, X_es=X_cal, y_es=y_cal)
                models.append(model); imputers.append(imp)
                imp_vec = _extract_importance(model)
                if imp_vec is not None and len(imp_vec) == n_features:
                    importances_list.append(imp_vec)
            except Exception as e:
                log_msg(f"  Ensemble model {m_i} failed: {e}")
            feedback.setProgress(
                60 + int(8 * (m_i + 1) / cfg['n_uncertainty_models']))

        if not models:
            raise QgsProcessingException("No ensemble models trained.")

        if importances_list:
            imp_stack = np.vstack(importances_list)
            importance_mean = imp_stack.mean(axis=0)
            importance_std = imp_stack.std(axis=0)
        else:
            importance_mean = np.zeros(n_features)
            importance_std = np.zeros(n_features)
        importance_by_family = group_feature_importance(
            feature_names, importance_mean)

        feedback.setProgressText("Holdout evaluation...")
        holdout_metrics = None
        if n_val_pos >= 3 and len(val_neg_indices) > 0:
            preds_h_list = []
            for m, imp in zip(models, imputers):
                X_h = imp.transform(X_val_all)
                preds_h_list.append(m.predict_proba(X_h)[:, 1])
            preds_h = np.array(preds_h_list)
            p_h = preds_h.mean(axis=0)
            try:
                holdout_metrics = compute_metrics(y_val_all, p_h, best_threshold)
                holdout_metrics['n_pos'] = int(n_val_pos)
                holdout_metrics['n_neg'] = int(len(val_neg_indices))
                log_msg(f"HOLDOUT AUC: {holdout_metrics['auc']:.3f} | "
                        f"PR-AUC: {holdout_metrics['pr_auc']:.3f} | "
                        f"MCC: {holdout_metrics['mcc']:.3f}")
            except Exception as e:
                log_msg(f"Holdout failed: {e}")

        feedback.setProgress(70)

        model_path = output_dir / f"TASI_{model_type}_v{cfg['version']}_{TS}.pkl"
        joblib.dump({
            'models': models, 'imputers': imputers,
            'feature_names': feature_names,
            'feature_statistics': enabled_stats,
            'tasi_threshold': best_threshold,
            'feature_importance_mean': importance_mean,
            'feature_importance_std': importance_std,
            'importance_by_family': importance_by_family,
            'vif': vif_result,
            'model_type': model_type,
            'model_auto_downgraded': bool(model_auto_downgraded),
            'calibration': calibration,
            'moran_oof': moran_result,
            'catalogue_stats': catalogue_stats,
            'declustering': decluster_stats,
            'declustering_details': declustering_result,
            'leakage_diagnostic': leakage_diagnostic,
        }, model_path)
        log_msg(f"Model saved: {model_path.name}")

        feedback.setProgressText("Generating maps...")
        raw_path = output_dir / f"TASI_Relative_Susceptibility_RAW_{model_type}_v{cfg['version']}_{TS}.tif"
        sm_path = output_dir / f"TASI_Relative_Susceptibility_SMOOTHED_{model_type}_v{cfg['version']}_{TS}.tif"
        unc_path = output_dir / f"TASI_Ensemble_Disagreement_{model_type}_v{cfg['version']}_{TS}.tif"
        class_path = output_dir / f"TASI_Relative_Susceptibility_5CLASS_{model_type}_v{cfg['version']}_{TS}.tif"

        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(str(raw_path), cols, rows, 1, gdal.GDT_Float32,
                               ["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=YES"])
        out_ds.SetGeoTransform(gt); out_ds.SetProjection(proj)
        out_band = out_ds.GetRasterBand(1)
        out_band.SetNoDataValue(cfg['nodata_val'])

        unc_ds = driver.Create(str(unc_path), cols, rows, 1, gdal.GDT_Float32,
                               ["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=YES"])
        unc_ds.SetGeoTransform(gt); unc_ds.SetProjection(proj)
        unc_band = unc_ds.GetRasterBand(1)
        unc_band.SetNoDataValue(cfg['nodata_val'])

        ssi_map = np.full((rows, cols), cfg['nodata_val'], dtype=np.float32)
        unc_map = np.full((rows, cols), cfg['nodata_val'], dtype=np.float32)

        models_with_imputers = list(zip(models, imputers))

        def process_chunk(r0, r1):
            lssi = np.full((r1 - r0, cols), cfg['nodata_val'], dtype=np.float32)
            lunc = np.full((r1 - r0, cols), cfg['nodata_val'], dtype=np.float32)
            bv = prediction_mask[r0:r1]
            rr, cc = np.nonzero(bv)
            if len(rr) == 0:
                return r0, r1, lssi, lunc
            rr = rr + r0
            coords = np.column_stack([rr, cc])
            feats = sample_features(feature_maps, coords)
            preds_list = []
            for m, imp in models_with_imputers:
                Xc = imp.transform(feats)
                preds_list.append(m.predict_proba(Xc)[:, 1])
            preds = np.array(preds_list)
            lssi[rr - r0, cc] = preds.mean(axis=0)
            lunc[rr - r0, cc] = preds.std(axis=0)
            return r0, r1, lssi, lunc

        chunk_h = cfg['chunk_rows']
        n_chunks = (rows + chunk_h - 1) // chunk_h
        with ThreadPoolExecutor(max_workers=min(4, n_chunks)) as ex:
            futures = [ex.submit(process_chunk, rs, min(rs + chunk_h, rows))
                       for rs in range(0, rows, chunk_h)]
            done = 0
            for fut in as_completed(futures):
                if feedback.isCanceled():
                    raise QgsProcessingException("Cancelled")
                r0, r1, lssi, lunc = fut.result()
                ssi_map[r0:r1] = lssi
                unc_map[r0:r1] = lunc
                done += 1
                feedback.setProgress(70 + int(12 * done / n_chunks))
                feedback.setProgressText(f"Predicting... {done}/{n_chunks}")

        out_band.WriteArray(ssi_map); out_ds = None
        unc_band.WriteArray(unc_map); unc_ds = None

        feedback.setProgressText("Smoothing...")
        sigma_px = max(0.0, float(cfg['smooth_sigma_m']) / pixel_size_m)
        if sigma_px > 0.05:
            mask = (ssi_map != cfg['nodata_val']).astype(np.float32)
            filled = np.where(mask > 0, ssi_map, 0.0)
            sd = gaussian_filter(filled, sigma=sigma_px,
                                 mode='constant', cval=0.0)
            sm = gaussian_filter(mask, sigma=sigma_px,
                                 mode='constant', cval=0.0)
            smoothed = sd / np.maximum(sm, 1e-6)
            smoothed[mask == 0] = cfg['nodata_val']
        else:
            smoothed = ssi_map.copy()

        sm_ds = driver.Create(str(sm_path), cols, rows, 1, gdal.GDT_Float32,
                              ["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=YES"])
        sm_ds.SetGeoTransform(gt); sm_ds.SetProjection(proj)
        sm_b = sm_ds.GetRasterBand(1)
        sm_b.SetNoDataValue(cfg['nodata_val'])
        sm_b.WriteArray(smoothed.astype(np.float32))
        sm_ds = None

        feedback.setProgress(88)

        edge_mean_near = float('nan')
        edge_mean_far = float('nan')
        edge_bias = float('nan')
        try:
            if cfg['use_edge_buffer'] and buffer_px > 0:
                dist_to_train_edge = distance_transform_edt(
                    valid_mask_for_training)
                pred_flat = np.flatnonzero(prediction_mask.ravel())
                if len(pred_flat) > 20000:
                    step = max(1, len(pred_flat) // 20000)
                    pred_flat = pred_flat[::step]
                s_rows, s_cols = np.unravel_index(pred_flat, (rows, cols))
                s_preds = smoothed[s_rows, s_cols]
                s_dist = dist_to_train_edge[s_rows, s_cols]
                finite = np.isfinite(s_preds) & (s_preds != cfg['nodata_val'])
                s_preds = s_preds[finite]; s_dist = s_dist[finite]
                if len(s_preds) > 100:
                    thresh = float(window_px * 2)
                    near = s_dist < thresh
                    far = s_dist >= thresh
                    if near.sum() > 20 and far.sum() > 20:
                        edge_mean_near = float(np.mean(s_preds[near]))
                        edge_mean_far = float(np.mean(s_preds[far]))
                        edge_bias = edge_mean_near - edge_mean_far
                        log_msg("=" * 60)
                        log_msg("EDGE-EFFECT DIAGNOSTIC (on smoothed map)")
                        log_msg(f"  Boundary band: {edge_mean_near:.4f}")
                        log_msg(f"  Interior:      {edge_mean_far:.4f}")
                        log_msg(f"  Bias:          {edge_bias:+.4f}")
                        log_msg("=" * 60)
        except Exception as e:
            log_msg(f"Edge diagnostic failed: {e}")

        feedback.setProgressText("Creating 5-class map...")
        class_t20 = class_t40 = class_t60 = class_t80 = float('nan')
        pct_vlow = pct_low = pct_moderate = pct_high = pct_vhigh = float('nan')
        class_method = cfg.get('classification_method', 'quantile')
        try:
            valid_vals = smoothed[np.isfinite(smoothed) &
                                  (smoothed != cfg['nodata_val'])]
            if len(valid_vals) > 100:
                if class_method == 'jenks':
                    breaks = jenks_breaks(valid_vals, n_classes=5)
                    if len(breaks) >= 4:
                        class_t20, class_t40, class_t60, class_t80 = (
                            float(breaks[0]), float(breaks[1]),
                            float(breaks[2]), float(breaks[3]))
                    else:
                        # fallback
                        class_t20 = float(np.percentile(valid_vals, 20))
                        class_t40 = float(np.percentile(valid_vals, 40))
                        class_t60 = float(np.percentile(valid_vals, 60))
                        class_t80 = float(np.percentile(valid_vals, 80))
                        class_method = 'quantile (fallback)'
                else:
                    class_t20 = float(np.percentile(valid_vals, 20))
                    class_t40 = float(np.percentile(valid_vals, 40))
                    class_t60 = float(np.percentile(valid_vals, 60))
                    class_t80 = float(np.percentile(valid_vals, 80))
                class_map = np.full((rows, cols), 0, dtype=np.uint8)
                fm = np.isfinite(smoothed) & (smoothed != cfg['nodata_val'])
                class_map[fm & (smoothed < class_t20)] = 1
                class_map[fm & (smoothed >= class_t20) &
                          (smoothed < class_t40)] = 2
                class_map[fm & (smoothed >= class_t40) &
                          (smoothed < class_t60)] = 3
                class_map[fm & (smoothed >= class_t60) &
                          (smoothed < class_t80)] = 4
                class_map[fm & (smoothed >= class_t80)] = 5
                n_tot = int(fm.sum())
                pct_vlow = 100.0 * np.sum(class_map == 1) / max(n_tot, 1)
                pct_low = 100.0 * np.sum(class_map == 2) / max(n_tot, 1)
                pct_moderate = 100.0 * np.sum(class_map == 3) / max(n_tot, 1)
                pct_high = 100.0 * np.sum(class_map == 4) / max(n_tot, 1)
                pct_vhigh = 100.0 * np.sum(class_map == 5) / max(n_tot, 1)
                class_ds = driver.Create(str(class_path), cols, rows, 1,
                                         gdal.GDT_Byte,
                                         ["COMPRESS=DEFLATE", "TILED=YES"])
                class_ds.SetGeoTransform(gt); class_ds.SetProjection(proj)
                c_b = class_ds.GetRasterBand(1)
                c_b.SetNoDataValue(0)
                c_b.WriteArray(class_map)
                class_ds = None
                method_label = (
                    "Natural Breaks (Jenks)" if class_method.startswith('jenks')
                    else "quantile breaks 20/40/60/80 %")
                log_msg("=" * 60)
                log_msg(f"5-CLASS MAP ({method_label})")
                log_msg(f"  Very Low   < {class_t20:.4f}          → {pct_vlow:.1f}%")
                log_msg(f"  Low        {class_t20:.4f} – {class_t40:.4f}  → {pct_low:.1f}%")
                log_msg(f"  Moderate   {class_t40:.4f} – {class_t60:.4f}  → {pct_moderate:.1f}%")
                log_msg(f"  High       {class_t60:.4f} – {class_t80:.4f}  → {pct_high:.1f}%")
                log_msg(f"  Very High  ≥ {class_t80:.4f}          → {pct_vhigh:.1f}%")
                log_msg("=" * 60)
        except Exception as e:
            log_msg(f"5-class map failed: {e}")

        global_moran_result = None
        if cfg.get('compute_global_moran', True):
            feedback.setProgressText("Global Moran's I on susceptibility map...")
            try:
                valid_idx = np.flatnonzero(np.isfinite(smoothed) &
                                           (smoothed != cfg['nodata_val']))
                n_sample = min(int(cfg.get('global_moran_sample', 15000)),
                               len(valid_idx))
                if n_sample >= (cfg.get('global_moran_k', 8) + 5):
                    sample_idx = rng.choice(valid_idx, size=n_sample, replace=False)
                    s_rows, s_cols = np.unravel_index(sample_idx, (rows, cols))
                    s_vals = smoothed[s_rows, s_cols].astype(np.float64)
                    x_m = gt[0] + s_cols * gt[1] + s_rows * gt[2]
                    y_m = gt[3] + s_cols * gt[4] + s_rows * gt[5]
                    coords_xy = np.column_stack([x_m, y_m])
                    global_moran_result = morans_i_residuals(
                        s_vals, coords_xy, k=int(cfg.get('global_moran_k', 8)))
                    if global_moran_result is not None:
                        log_msg("=" * 60)
                        log_msg("GLOBAL MORAN'S I ON SUSCEPTIBILITY MAP")
                        log_msg(f"  N = {global_moran_result['N']}, "
                                f"k = {global_moran_result['k']}")
                        log_msg(f"  I          = {global_moran_result['I']:.6f}")
                        log_msg(f"  p-value    = {global_moran_result['p_value']:.4g}")
                        log_msg(f"  {interpret_global_moran(global_moran_result)}")
                        log_msg("=" * 60)
            except Exception as e:
                log_msg(f"Global Moran's I failed: {e}")

        feedback.setProgress(95)

        try:
            if QApplication.instance() is not None:
                ssi_layer = QgsRasterLayer(
                    str(sm_path),
                    f"TASI Relative Susceptibility ({model_type})")
                if ssi_layer.isValid():
                    QgsProject.instance().addMapLayer(ssi_layer)
                    apply_susceptibility_ramp(ssi_layer)
                unc_layer = QgsRasterLayer(
                    str(unc_path), f"TASI Ensemble Disagreement ({model_type})")
                if unc_layer.isValid():
                    QgsProject.instance().addMapLayer(unc_layer)
                    apply_disagreement_ramp(unc_layer)
                if class_path.exists():
                    cl = QgsRasterLayer(
                        str(class_path), f"TASI 5-Class ({model_type})")
                    if cl.isValid():
                        QgsProject.instance().addMapLayer(cl)
                        apply_class_ramp(cl)
        except Exception as e:
            log_msg(f"Could not add rasters to project: {e}")

        total_time = time.time() - t_start
        cal_c, cal_o, cal_n = calibration_curve_data(
            all_y_true_arr, all_y_pred_arr)

        report_data = {
            'overall': overall, 'fold_metrics': fold_metrics,
            'feature_names': feature_names,
            'feature_statistics': enabled_stats,
            'importance_mean': importance_mean,
            'importance_std': importance_std,
            'importance_by_family': importance_by_family,
            'n_models': len(models), 'n_pos': n_train_pos, 'n_neg': n_neg,
            'n_val_pos': n_val_pos, 'n_val_neg': len(val_neg_indices),
            'n_features': n_features, 'pixel_size_m': pixel_size_m,
            'patch_size_m': cfg['patch_size_m'],
            'smooth_sigma_m': cfg['smooth_sigma_m'],
            'crs_units': unit_name, 'cv_splits': cv_splits,
            'block_km': block_km_used,
            'block_km_gui': block_km_gui,
            'adaptive_block_size': adaptive_block_applied,
            'total_time': total_time,
            'spatial_cv_mean_auc': spatial_cv_mean_auc,
            'spatial_cv_std_auc': spatial_cv_std_auc,
            'spatial_cv_min_auc': float(np.min(fold_aucs)),
            'spatial_cv_max_auc': float(np.max(fold_aucs)),
            'model_type': model_type,
            'model_auto_downgraded': bool(model_auto_downgraded),
            'calibration': calibration, 'holdout': holdout_metrics,
            'baseline': baseline_metrics, 'ece': ece,
            'cal_centers': cal_c.tolist(), 'cal_obs': cal_o.tolist(),
            'cal_counts': cal_n.tolist(),
            'buffer_px': int(buffer_px), 'buffer_m': float(buffer_m),
            'shrink_output': bool(cfg['shrink_output']),
            'n_interior_pixels': int(n_interior),
            'n_boundary_excluded': int(n_boundary),
            'n_pred_pixels': int(n_pred_pixels),
            'edge_mean_near': float(edge_mean_near),
            'edge_mean_far': float(edge_mean_far),
            'edge_bias': float(edge_bias),
            'moran_oof': moran_result, 'global_moran': global_moran_result,
            'classification_method': class_method,
            'class_t20': class_t20, 'class_t40': class_t40,
            'class_t60': class_t60, 'class_t80': class_t80,
            'pct_vlow': pct_vlow, 'pct_low': pct_low,
            'pct_moderate': pct_moderate, 'pct_high': pct_high,
            'pct_vhigh': pct_vhigh, 'catalogue_stats': catalogue_stats,
            'vif': vif_result, 'declustering': decluster_stats,
            'declustering_details': declustering_result,
            'leakage_diagnostic': leakage_diagnostic,
            'oof_y_true': all_y_true_arr.tolist(),
            'oof_y_pred': all_y_pred_arr.tolist(),
            'oof_coords': all_coords_oof_arr.tolist(),
        }
        try:
            xlsx_path = output_dir / f"TASI_Report_{model_type}_v{cfg['version']}_{TS}.xlsx"
            create_excel_report(xlsx_path, report_data)
            log_msg(f"Excel report saved: {xlsx_path.name}")
        except Exception as e:
            log_msg(f"Excel report failed: {e}")

        metadata = {
            'name': TASI_NAME, 'abbreviation': TASI_ABBR,
            'version': cfg['version'],
            'generated': datetime.now().isoformat(),
            'model_type': model_type,
            'model_auto_downgraded': bool(model_auto_downgraded),
            'calibration': calibration,
            'feature_statistics': enabled_stats,
            'threshold_oof': float(best_threshold),
            'pixel_size_m': float(pixel_size_m),
            'patch_size_m': float(cfg['patch_size_m']),
            'window_px': int(window_px),
            'smooth_sigma_m': float(cfg['smooth_sigma_m']),
            'block_km': float(block_km_used),
            'block_km_gui': float(block_km_gui),
            'adaptive_block_size': bool(adaptive_block_applied),
            'block_px': int(block_px),
            'n_train_pos': int(n_train_pos), 'n_train_neg': int(n_neg),
            'n_val_pos': int(n_val_pos),
            'n_val_neg': int(len(val_neg_indices)),
            'n_features': int(n_features),
            'cv_mean_auc': float(spatial_cv_mean_auc),
            'cv_std_auc': float(spatial_cv_std_auc),
            'ece': float(ece),
            'holdout_auc': (float(holdout_metrics['auc'])
                            if holdout_metrics else None),
            'baseline_auc': (baseline_metrics['auc']
                             if baseline_metrics else None),
            'crs_units': unit_name, 'crs_units_to_m': float(units_to_m),
            'raster': {'rows': int(rows), 'cols': int(cols)},
            'catalogue_stats': catalogue_stats, 'vif': vif_result,
            'edge_effect': {
                'use_edge_buffer': bool(cfg['use_edge_buffer']),
                'shrink_output': bool(cfg['shrink_output']),
                'buffer_px': int(buffer_px), 'buffer_m': float(buffer_m),
                'n_interior_pixels': int(n_interior),
                'n_boundary_excluded': int(n_boundary),
                'n_pred_pixels': int(n_pred_pixels),
                'edge_bias': (float(edge_bias) if np.isfinite(edge_bias) else None),
            },
            'residual_autocorrelation': {
                'method': "Moran's I on OOF residuals",
                'weights': 'row-standardized k-NN',
                'k': int(cfg['moran_k']),
                'result': moran_result,
                'interpretation': interpret_moran(moran_result),
                'guidance': TASI_MORAN_GUIDANCE,
            },
            'global_moran': {
                'method': "Global Moran's I on susceptibility map (subsample)",
                'weights': 'row-standardized k-NN',
                'k': int(cfg.get('global_moran_k', 8)),
                'result': global_moran_result,
                'interpretation': interpret_global_moran(global_moran_result),
            },
            'five_class_map': {
                'method': (
                    'natural breaks (Jenks)' if class_method.startswith('jenks')
                    else 'quantile (20/40/60/80 %)'),
                'classification_method': class_method,
                'thresholds': {'p20': class_t20, 'p40': class_t40,
                               'p60': class_t60, 'p80': class_t80},
                'percentages': {'Very Low': pct_vlow, 'Low': pct_low,
                                'Moderate': pct_moderate, 'High': pct_high,
                                'Very High': pct_vhigh},
            },
            'declustering': decluster_stats,
            'declustering_details': declustering_result,
            'declustering_guidance': TASI_DECLUSTERING_GUIDANCE,
            'leakage_diagnostic': leakage_diagnostic,
            'leakage_guidance': TASI_LEAKAGE_GUIDANCE,
            'scientific_description_short': TASI_DESCRIPTION_SHORT,
            'scientific_description_full': TASI_DESCRIPTION_FULL,
            'model_selection_guidance': TASI_MODEL_GUIDANCE,
            'limitations': TASI_LIMITATIONS,
            'importance_by_family': importance_by_family,
        }
        try:
            import scipy as _scipy
            import sklearn as _sklearn
            metadata['environment'] = {
                'python': sys.version,
                'numpy': np.__version__,
                'scipy': _scipy.__version__,
                'sklearn': _sklearn.__version__,
                'gdal': gdal.__version__,
                'lightgbm': (lgb.__version__ if HAS_LGBM else None),
            }
        except Exception:
            pass

        meta_path = output_dir / f"TASI_metadata_{TS}.json"
        with open(meta_path, 'w', encoding='utf-8') as fp:
            json.dump(metadata, fp, indent=2, ensure_ascii=False, default=str)
        log_msg(f"Metadata: {meta_path.name}")

        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass

        feedback.setProgress(100)

        summary_lines = [
            f"{TASI_NAME} ({TASI_ABBR}) v{cfg['version']}",
            f"Model: {model_type}"
            + (" (auto-downgraded)" if model_auto_downgraded else ""),
            f"Calibration: {calibration}",
            f"Feature statistics: {', '.join(enabled_stats)}",
            f"CV AUC: {spatial_cv_mean_auc:.3f} ± {spatial_cv_std_auc:.3f}",
            f"ECE: {ece:.4f}",
        ]
        if holdout_metrics:
            summary_lines.append(f"Holdout AUC: {holdout_metrics['auc']:.3f}")
        if baseline_metrics:
            summary_lines.append(f"Baseline LR AUC: {baseline_metrics['auc']:.3f}")
        if moran_result:
            summary_lines.append(
                f"Moran's I (OOF): {moran_result['I']:.4f} "
                f"(p={moran_result['p_value']:.3g})")
        if global_moran_result:
            summary_lines.append(
                f"Global Moran's I (map): {global_moran_result['I']:.4f} "
                f"(p={global_moran_result['p_value']:.3g})")
        if decluster_stats['enabled']:
            summary_lines.append(
                f"Declustering: {decluster_stats['method']} | "
                f"kept={decluster_stats['n_mainshock']} | "
                f"removed={decluster_stats['n_aftershock']}")
        if leakage_diagnostic.get('ratio') is not None:
            summary_lines.append(
                f"Leakage ratio: {leakage_diagnostic['ratio']:.3f}")
        summary_lines.append(f"Total time: {total_time:.0f}s")
        summary_lines.append(f"Output: {output_dir}")

        summary_text = "\n".join(summary_lines)
        log_msg(summary_text)
        log_msg("=" * 60)
        log_msg(f"{TASI_NAME} ({TASI_ABBR}) v{cfg['version']} "
                f"({model_type}) COMPLETE")
        log_msg("=" * 60)

        return summary_text


def name():
    return 'Tectonic Activity Susceptibility Index'


def displayName():
    return 'Tectonic Activity Susceptibility Index'


def group():
    return 'TASI'


def groupId():
    return 'tasi'


def description():
    return TASI_DESCRIPTION_SHORT


def shortHelpString():
    return TASI_DESCRIPTION_SHORT


def version():
    return TASI_VERSION


def icon():
    return None


def createAlgorithm():
    return TASIAlgorithm()


algorithm = TASIAlgorithm