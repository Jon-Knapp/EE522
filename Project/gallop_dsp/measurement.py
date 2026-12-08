"""
measurement.py - Converts a conductor's pixel track into vertical displacement in metres.

The camera is calibrated (intrinsics K, extrinsics R and t from metadata.json) and
the line data say which vertical plane the conductor hangs in (y = attach_y_m).
Each pixel (u, v) defines a ray from the camera centre; intersecting that ray with
the conductor's plane gives the point's world height z. Subtracting the rest height
(the median over a calm opening window) leaves the displacement signal x[n] that
the filters work on. This is exact for motion inside the plane; blowout swing and
the small transverse part of the gallop orbit move the wire out of the plane and
show up as low-frequency or small in-band errors.

Camera shake is deliberately NOT removed: it reaches the signal as noise. Sub-pixel
wire-localization error is modelled as white Gaussian noise on u and v.

decompose_measurement() splits the measurement error into its sources (shake,
blowout and geometry, localization noise) using ground-truth columns. It is for
analysis and figures only; the pipeline never sees the ground truth.
"""

from dataclasses import dataclass

import numpy as np

from .io import station_tag


def camera_centre(R, t):
    """Return the camera centre in world coordinates, C = -R^T t."""
    return -np.asarray(R, float).T @ np.asarray(t, float)


def backproject_to_plane(u, v, K, R, t, plane_y):
    """Intersect the camera rays through pixels (u, v) with the vertical plane y = plane_y.

    Returns world (x, z) arrays in metres. The ray direction in world coordinates is
    R^T K^-1 [u, v, 1]^T, starting from the camera centre C = -R^T t.
    """
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    K, R = np.asarray(K, float), np.asarray(R, float)
    pixels = np.vstack([u.ravel(), v.ravel(), np.ones(u.size)])
    rays = R.T @ np.linalg.solve(K, pixels)
    centre = camera_centre(R, t)
    scale = (plane_y - centre[1]) / rays[1]
    points = centre[:, None] + rays * scale
    return points[0].reshape(u.shape), points[2].reshape(u.shape)


def unshake_pixels(u, v, dx, dy, rot_deg, width, height):
    """Undo the simulator's per-frame camera shake (rotation about the image centre, then translation).

    Analysis only: a field system does not know the shake. Mirrors cv2.getRotationMatrix2D,
    where a positive angle rotates the image content anticlockwise.
    """
    cx, cy = width / 2.0, height / 2.0
    a = np.radians(rot_deg)
    alpha, beta = np.cos(a), np.sin(a)
    # Forward map: [u', v'] = M [u, v, 1] with M = [[alpha, beta, (1-alpha)cx - beta cy + dx],
    #                                              [-beta, alpha, beta cx + (1-alpha)cy + dy]]
    tx = (1 - alpha) * cx - beta * cy + dx
    ty = beta * cx + (1 - alpha) * cy + dy
    du, dv = u - tx, v - ty
    # Inverse of the rotation block [[alpha, beta], [-beta, alpha]] is [[alpha, -beta], [beta, alpha]].
    return alpha * du - beta * dv, beta * du + alpha * dv


def rest_height(z, fs, window_s):
    """Return the rest height as the median of the first window_s seconds of the height signal."""
    count = max(1, int(round(window_s * fs)))
    return float(np.median(z[:count]))


@dataclass
class Measurement:
    """A measured displacement signal and, for analysis, its true value and error sources."""

    time_s: np.ndarray
    fs: float
    displacement_m: np.ndarray      # What the pipeline processes: measured height minus rest height
    true_dz_m: np.ndarray           # Ground-truth gallop displacement (analysis only)
    error_shake_m: np.ndarray       # Part of the error caused by camera shake (analysis only)
    error_geometry_m: np.ndarray    # Blowout swing, out-of-plane orbit, rest-height offset (analysis only)
    error_noise_m: np.ndarray       # Localization noise (analysis only)
    rest_height_m: float
    metres_per_px: float            # Local vertical scale at the rest position, for reporting
    conductor: str
    station: str


def localization_noise(shape, noise_px, seed):
    """Return two independent white Gaussian noise arrays (for u and v) with std noise_px."""
    rng = np.random.default_rng(seed)
    if noise_px <= 0:
        return np.zeros(shape), np.zeros(shape)
    return rng.normal(0.0, noise_px, shape), rng.normal(0.0, noise_px, shape)


def measure(run, conductor, fraction, noise_px=0.0, seed=0, reference_window_s=10.0):
    """Measure a conductor's vertical displacement at one span position from its pixel track.

    Uses only the pixel track, the calibration, and the conductor's plane for the signal; ground
    truth is read only to fill in the analysis fields of the returned Measurement.
    """
    tag = station_tag(fraction)
    cols = run.columns
    cam = run.meta["camera"]
    K, R, t = cam["K"], cam["R"], cam["t"]
    plane_y = float(run.conductor_config(conductor)["attach_y_m"])

    u = cols[f"{conductor}_{tag}_u_px"]
    v = cols[f"{conductor}_{tag}_v_px"]
    noise_u, noise_v = localization_noise(u.shape, noise_px, seed)

    _, z_measured = backproject_to_plane(u + noise_u, v + noise_v, K, R, t, plane_y)
    _, z_clean = backproject_to_plane(u, v, K, R, t, plane_y)
    u0, v0 = unshake_pixels(u, v, cols["shake_dx_px"], cols["shake_dy_px"], cols["shake_rot_deg"],
                            cam["width_px"], cam["height_px"])
    _, z_unshaken = backproject_to_plane(u0, v0, K, R, t, plane_y)

    ref = rest_height(z_measured, run.fs, reference_window_s)
    displacement = z_measured - ref
    true_dz = cols[f"{conductor}_{tag}_dz_m"]

    # Local scale: metres of height per pixel of v at the rest position.
    _, z_a = backproject_to_plane(np.array([u0[0]]), np.array([v0[0] - 0.5]), K, R, t, plane_y)
    _, z_b = backproject_to_plane(np.array([u0[0]]), np.array([v0[0] + 0.5]), K, R, t, plane_y)

    return Measurement(
        time_s=run.time_s.copy(), fs=run.fs, displacement_m=displacement, true_dz_m=true_dz,
        error_shake_m=z_clean - z_unshaken,
        error_geometry_m=(z_unshaken - ref) - true_dz,
        error_noise_m=z_measured - z_clean,
        rest_height_m=ref, metres_per_px=float(abs(z_a[0] - z_b[0])),
        conductor=conductor, station=tag)
