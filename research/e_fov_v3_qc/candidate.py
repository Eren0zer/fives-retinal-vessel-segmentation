"""E FOV-only QC candidate on the exact 512-nearest model input grid.

Reuses the immutable RGB detector. No augmentation, GT input or training entry.
"""
import hashlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'scripts/fov_ransac_candidate_v3.py'
SOURCE_SHA = '4f1650ec9958a965d138b21fd4bcb323955a4bb879e413f75e128265333ccf63'
VERSION = 'E_v2_FOV_rgb_circle_v3_grid512_QC_1'


def load_detector():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Immutable FOV detector source changed')
    spec = importlib.util.spec_from_file_location('e_qc_pinned_fov_v3', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def estimate_candidate(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (512, 512, 3):
        raise ValueError('E FOV QC requires original RGB resized with nearest to 512x512')
    module = load_detector()
    mask, trace = module.detect_fov(rgb)
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2,
                                    cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    t = np.clip(distance / 8., 0., 1.)
    alpha = (t*t*(3.-2.*t)).astype(np.float32)
    alpha[~mask] = 0.
    core = bool(np.any(alpha >= 1.))
    trace.update(e_candidate_version=VERSION, input_grid='original RGB -> INTER_NEAREST 512',
                 inward_transition_pixels=8, alpha_sha256=module.array_hash(alpha),
                 screening_pass=bool(trace['geometry_pass'] and core), has_interior_core=core,
                 training_approved=False, valid_for_training=False,
                 scope='RGB-only FOV QC; no augmentation, GT, quality or model performance input')
    return mask, alpha, trace


def require_screened(trace):
    load_detector().require_geometry(trace)
    if not trace.get('screening_pass') or not trace.get('has_interior_core'):
        raise ValueError('FOV_BLOCKED: empty/invalid interior; no fallback')


def require_training_release(trace):
    require_screened(trace)
    raise ValueError('QC_ONLY: visual acceptance and train480 audit required; training remains blocked')
