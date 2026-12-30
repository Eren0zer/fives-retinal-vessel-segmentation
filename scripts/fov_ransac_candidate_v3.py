"""V3 QC FOV: observed RGB exterior plus circular completion; never circle-only cropping."""
import copy
import hashlib

import cv2
import numpy as np


VERSION = 'rgb_circle_completion_qc_v3'
SPEC = dict(work_size=512, boundary_points='observed_convex_hull_vertices',
            final_mask='circle_union_largest_native_rgb_component',
            corner_fraction=1/16, excess_floor=4.0,
            noise_mad_multiplier=4.0, median_kernel=5,
            seed=23, iterations=768, max_points=2048, residual_px512=2.0,
            min_inlier_fraction=0.75, sectors=12, min_supported_sectors=8,
            min_points_per_sector=3, area_min=0.65, area_max=0.85,
            center_offset_max=0.10)
D_SPEC = dict(sigma=60.0, bg_size=512, gamma=1.0, fov_thresh=15)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _circle(points):
    """Algebraic least squares in centered coordinates; degenerate fits fail."""
    origin = points.mean(axis=0)
    p = points - origin
    matrix = np.column_stack((2*p[:, 0], 2*p[:, 1], np.ones(len(p))))
    solution, _, rank, _ = np.linalg.lstsq(matrix, (p*p).sum(axis=1), rcond=None)
    if rank != 3:
        return None
    radius2 = solution[2] + np.dot(solution[:2], solution[:2])
    if not np.isfinite(solution).all() or radius2 <= 0:
        return None
    return origin + solution[:2], float(np.sqrt(radius2))


def detect_fov(rgb):
    """Return diagnostic native bool mask and trace. Takes no GT/quality/seed input.

    Area/center/circularity checks are acquisition-specific screening assumptions,
    NOT anatomical validation. Geometry failures never trigger a second detector.
    """
    require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and
            rgb.ndim == 3 and rgb.shape[2] == 3 and
            rgb.shape[0] == rgb.shape[1] and rgb.shape[0] >= 64,
            'Expected square uint8 original RGB, at least 64 pixels')
    size = min(SPEC['work_size'], rgb.shape[0])
    work = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    corner = max(1, int(size*SPEC['corner_fraction']))
    samples = np.concatenate([work[:corner, :corner].reshape(-1, 3),
                              work[:corner, -corner:].reshape(-1, 3),
                              work[-corner:, :corner].reshape(-1, 3),
                              work[-corner:, -corner:].reshape(-1, 3)])
    background = np.median(samples, axis=0)
    mad = np.median(np.abs(samples.astype(np.float64)-background), axis=0)
    threshold = max(SPEC['excess_floor'], SPEC['noise_mad_multiplier']*float(mad.max()))
    excess = (work.astype(np.float32)-background.astype(np.float32)).max(axis=2)
    signal = cv2.medianBlur(excess, SPEC['median_kernel'])
    seed_mask = (signal > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(seed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rng = np.random.Generator(np.random.PCG64(SPEC['seed']))
    trace = dict(version=VERSION, parameters=dict(SPEC), source_rgb_sha256=array_hash(rgb),
                 working_shape=[size, size], geometry_pass=False, approved_for_training=False,
                 status='BLOCKED_GEOMETRY', failures=[],
                 rng_algorithm='numpy.PCG64', rng_state_before=copy.deepcopy(rng.bit_generator.state),
                 external_components=len(contours), seed_fraction=float(seed_mask.mean()),
                 background_rgb=background.tolist(), background_mad_rgb=mad.tolist(),
                 background_corner_size=corner, excess_threshold=threshold,
                 mask_kind='observed native RGB support union circle completion; NOT anatomical annotation', fallback_used=False)
    mask = np.zeros(rgb.shape[:2], dtype=bool)

    def finish():
        trace['rng_state_after'] = copy.deepcopy(rng.bit_generator.state)
        trace['mask_sha256'] = array_hash(mask)
        return mask, trace

    if not contours:
        trace['failures'] = ['EMPTY_RGB_SUPPORT']
        return finish()
    # Largest external contour is part of this fixed candidate definition.
    # Bright detached labels/noise are recorded, not used to change the circle.
    contour = max(contours, key=cv2.contourArea)
    raw_points = contour[:, 0, :].astype(np.float64)
    raw_points = raw_points[((raw_points > 1) & (raw_points < size-2)).all(axis=1)]
    # Hull vertices are observed contour pixels, never interpolated hull edges.
    # This separates inward dark cuts from outer support BEFORE seeing the fit.
    points = cv2.convexHull(contour)[:, 0, :].astype(np.float64)
    trace['selected_external_contour_area'] = float(cv2.contourArea(contour))
    trace['all_boundary_points'] = len(contour)
    trace['observed_convex_support_vertices'] = len(points)
    trace['boundary_validation_definition'] = 'all observed hull vertices; NOT filtered RANSAC inliers'
    # Canvas boundaries are crop edges, not evidence for retinal circumference.
    points = points[((points > 1) & (points < size-2)).all(axis=1)]
    if len(points) > SPEC['max_points']:
        points = points[np.linspace(0, len(points)-1, SPEC['max_points'], dtype=int)]
    trace['fitted_boundary_points'] = len(points)
    if len(points) < 24:
        trace['failures'] = ['INSUFFICIENT_EXTERNAL_BOUNDARY']
        return finish()
    tolerance = SPEC['residual_px512'] * size / 512
    best, best_key = None, (-1, -float('inf'))
    for _ in range(SPEC['iterations']):
        fit = _circle(points[rng.choice(len(points), 3, replace=False)])
        if fit is None:
            continue
        center, radius = fit
        # Broad numerical bound only; final screening is applied below.
        if not (0.1*size < radius < size and np.all(center > -size) and np.all(center < 2*size)):
            continue
        residual = np.abs(np.linalg.norm(points-center, axis=1)-radius)
        inside = residual <= tolerance
        count = int(inside.sum())
        key = (count, -float(np.median(residual[inside])) if count else -float('inf'))
        if key > best_key:
            best, best_key = (center, radius, inside), key
    if best is None:
        trace['failures'] = ['NO_CIRCLE_FIT']
        return finish()
    center, radius, inside = best
    for _ in range(3):
        if inside.sum() < 3:
            break
        fit = _circle(points[inside])
        if fit is None:
            break
        center, radius = fit
        residual = np.abs(np.linalg.norm(points-center, axis=1)-radius)
        inside = residual <= tolerance
    residual = np.abs(np.linalg.norm(points-center, axis=1)-radius)
    inside = residual <= tolerance
    angle = np.mod(np.arctan2(points[:, 1]-center[1], points[:, 0]-center[0]), 2*np.pi)
    sector = np.minimum((angle/(2*np.pi)*SPEC['sectors']).astype(int), SPEC['sectors']-1)
    support = np.bincount(sector[inside], minlength=SPEC['sectors'])
    supported = int((support >= SPEC['min_points_per_sector']).sum())
    scale = rgb.shape[0]/size
    # OpenCV resize pixel-center mapping, rather than rounding/resizing a binary mask.
    native_center = (center+0.5)*scale-0.5
    native_radius = radius*scale
    yy, xx = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    circle_mask = (xx-native_center[0])**2 + (yy-native_center[1])**2 <= native_radius**2
    native_excess = (rgb.astype(np.float32)-background.astype(np.float32)).max(axis=2)
    native_seed = (cv2.medianBlur(native_excess, SPEC['median_kernel']) > threshold).astype(np.uint8)
    n_components, labels, stats, _ = cv2.connectedComponentsWithStats(native_seed, connectivity=8)
    observed = np.zeros_like(circle_mask)
    if n_components > 1:
        selected = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        observed = labels == selected
    # The circle fills missing dark retina; it cannot delete detected exterior support.
    mask = circle_mask | observed
    circle_fraction = float(circle_mask.mean())
    fraction = float(mask.mean())
    raw_residual = np.abs(np.linalg.norm(raw_points-center, axis=1)-radius)
    trace.update(circle_fraction=circle_fraction, circle_mask_sha256=array_hash(circle_mask),
                 native_rgb_components=n_components-1, observed_rgb_pixels=int(observed.sum()),
                 observed_outside_circle_pixels=int((observed & ~circle_mask).sum()),
                 raw_boundary_inlier_fraction=float((raw_residual <= tolerance).mean()) if len(raw_residual) else None,
                 raw_boundary_p90_px512=float(np.percentile(raw_residual, 90)*512/size) if len(raw_residual) else None)
    offset = np.abs((center+0.5)/size-0.5)
    inlier_fraction = float(inside.mean())
    p90 = float(np.percentile(residual, 90)*512/size)
    failures = []
    if not observed.any():
        failures.append('EMPTY_NATIVE_RGB_SUPPORT')
    if not SPEC['area_min'] <= circle_fraction <= SPEC['area_max']:
        failures.append('CIRCLE_AREA_OUT_OF_RANGE')
    if not SPEC['area_min'] <= fraction <= SPEC['area_max']:
        failures.append('FOV_AREA_OUT_OF_RANGE')
    if np.any(offset > SPEC['center_offset_max']):
        failures.append('OFF_CENTER_FOV')
    if inlier_fraction < SPEC['min_inlier_fraction']:
        failures.append('INSUFFICIENT_BOUNDARY_INLIERS')
    if supported < SPEC['min_supported_sectors']:
        failures.append('INSUFFICIENT_ANGULAR_SUPPORT')
    # P90 is a separate all-boundary check, not the tautological inlier residual.
    if p90 > SPEC['residual_px512']:
        failures.append('BOUNDARY_P90_RESIDUAL_TOO_LARGE')
    trace.update(center_xy_work=center.tolist(), radius_work=radius,
                 center_xy_native=native_center.tolist(), radius_native=native_radius,
                 center_offset_fraction=offset.tolist(), fov_fraction=fraction,
                 inlier_fraction=inlier_fraction, boundary_residual_p90_px512=p90,
                 sector_inlier_counts=support.tolist(), supported_sectors=supported,
                 failures=failures, geometry_pass=not failures,
                 status='GEOMETRY_PASS_REVIEW_REQUIRED' if not failures else 'BLOCKED_GEOMETRY')
    return finish()


def require_geometry(trace):
    require(trace.get('version') == VERSION and trace.get('parameters') == SPEC and
            trace.get('geometry_pass') is True and not trace.get('failures'),
            'FOV_BLOCKED: ' + ', '.join(trace.get('failures') or ['unverified geometry']))


def illum_with_fov(bgr, fov, parameters=None):
    """QC-only D arithmetic; only the FOV input differs from historical D.

    Not a production preprocessing entry point. Empty or malformed masks fail.
    fov_thresh is retained for recording legacy D, not used by the RGB detector.
    """
    parameters = dict(D_SPEC) if parameters is None else parameters
    require(parameters == D_SPEC, 'D illumination parameters changed')
    require(isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8 and bgr.ndim == 3 and
            bgr.shape[2] == 3 and isinstance(fov, np.ndarray) and fov.dtype == bool and
            fov.shape == bgr.shape[:2] and fov.any(), 'Invalid/empty D FOV input')
    fov = fov.astype(np.float32)
    h, w = fov.shape
    small = (parameters['bg_size'], parameters['bg_size'])
    fov_s = cv2.resize(fov, small, interpolation=cv2.INTER_AREA)
    norm = cv2.GaussianBlur(fov_s, (0, 0), parameters['sigma'])
    out = np.zeros_like(bgr, dtype=np.float32)
    for c in range(3):
        ch = bgr[..., c].astype(np.float32)
        ch_s = cv2.resize(ch*fov, small, interpolation=cv2.INTER_AREA)
        bg_s = cv2.GaussianBlur(ch_s, (0, 0), parameters['sigma'])/(norm+1e-3)
        bg = cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)
        mean = ch[fov > 0].mean()
        out[..., c] = ch/(bg+1.0)*mean
    out = np.clip(out, 0, 255)/255.0
    out = 255.0*np.power(out, parameters['gamma'])
    return (out*fov[..., None]).clip(0, 255).astype(np.uint8)


def d_candidate(bgr):
    """RGB-only detection then mandatory screening; no mask/label argument."""
    require(isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8 and
            bgr.ndim == 3 and bgr.shape[2] == 3, 'Invalid original BGR')
    fov, trace = detect_fov(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    require_geometry(trace)
    return illum_with_fov(bgr, fov), fov, trace
