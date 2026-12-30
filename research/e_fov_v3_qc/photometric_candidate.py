"""QC-only private execution of immutable E_v2 photometry with the pinned new FOV.

The original module/file is never patched. No training entry, GT or label input.
"""
import importlib.util
from pathlib import Path

import candidate

SOURCE = candidate.ROOT/'benchmark/datasets/degrade_v2.py'
SOURCE_SHA = '4c2318b19a93314d0453e16abb92f4460f14d80c4a1d6d451ff9296a6e46cc8d'
VERSION = 'E_v2_unchanged_photometry_FOV_v3_QC_1'


def load_photometry():
    import hashlib
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Immutable E_v2 photometric source changed')
    spec = importlib.util.spec_from_file_location('e_qc_private_photometry', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _new_fov(rgb):
    mask,alpha,trace=candidate.estimate_candidate(rgb)
    candidate.require_screened(trace)
    # Legacy 'valid' means computable preview only. Training stays explicitly false.
    trace=dict(trace,valid=True,warnings=['QC_ONLY: visual/GT limitations retained; no training release'])
    return mask,alpha,trace


def augment_candidate(rgb, *, generator, gate_override=None, stress=None, qc_preview=False):
    if qc_preview is not True:
        raise ValueError('QC_ONLY: explicit diagnostic preview required; training remains blocked')
    module=load_photometry()
    module.estimate_fov=_new_fov  # Private module namespace only, never datasets.degrade_v2.
    result,trace=module.augment_v2(rgb,generator=generator,gate_override=gate_override,
                                 stress=stress,diagnostic_preview=True)
    trace.update(qc_wrapper_version=VERSION,photometric_source_sha256=SOURCE_SHA,
                 FOV_source_sha256=candidate.SOURCE_SHA,training_approved=False,
                 gate_parameter_rng_matching='exact E_v2 replay; contrast FOV-core means may differ')
    return result,trace


def sampled_trace(trace):
    """Exclude only contrast's FOV-derived mean, never a sampled parameter."""
    return {key:trace[key] for key in ('gate_draw','active','gate_override','stress',
                                      'selection','applied_order','rng_before','rng_after')} | {
        'operations':[{k:v for k,v in op.items() if k!='FOV_core_channel_means'}
                      for op in trace['operations']]}
