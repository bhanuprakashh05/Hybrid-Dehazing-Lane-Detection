import cv2
import numpy as np


def dark_channel(image, size=15):
    """Compute dark channel prior of an image (float or uint8)."""
    min_channel = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    dark = cv2.erode(min_channel, kernel)
    return dark


def estimate_atmosphere(image, dark, top_percent=0.001):
    """Estimate atmospheric light A from the brightest dark-channel pixels."""
    h, w = dark.shape
    num_pixels = h * w
    num_brightest = max(int(num_pixels * top_percent), 1)

    flat_dark = dark.ravel()
    flat_img = image.reshape(-1, 3)

    indices = np.argpartition(flat_dark, -num_brightest)[-num_brightest:]
    brightest = flat_img[indices]
    A = brightest[np.argmax(np.sum(brightest, axis=1))]
    return A.astype(np.float64)


def estimate_transmission(image, A, omega=0.85, patch_size=15):
    """
    Estimate raw transmission map.
    Normalises uint8 image to [0,1] before dividing by A to avoid noise.
    omega < 1 retains slight haze for realism and avoids colour blowout.
    """
    img_float = image.astype(np.float64) / 255.0
    A_norm = A / 255.0

    norm_img = img_float / (A_norm + 1e-6)
    norm_img = np.clip(norm_img, 0, 1)

    t_raw = 1.0 - omega * dark_channel(norm_img, size=patch_size)
    return t_raw.astype(np.float32)


def refine_transmission(image, t_raw, radius=40, eps=1e-3):
    """
    Guided-filter refinement of transmission map.
    Removes block artefacts and suppresses noise while preserving edges.
    Falls back gracefully if ximgproc is unavailable.
    """
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        t_refined = cv2.ximgproc.guidedFilter(
            guide=gray,
            src=t_raw,
            radius=radius,
            eps=eps
        )
    except AttributeError:
        # ximgproc not installed — use bilateral filter as fallback
        t_u8 = (t_raw * 255).astype(np.uint8)
        t_refined = cv2.bilateralFilter(t_u8, 9, 75, 75).astype(np.float32) / 255.0

    return np.clip(t_refined, 0.1, 1.0)


def recover(image, t, A, t0=0.1):
    """Scene radiance recovery: J = (I - A) / max(t, t0) + A"""
    img_float = image.astype(np.float64)
    t_clamped = np.maximum(t, t0)
    J = (img_float - A) / t_clamped[:, :, np.newaxis] + A
    return np.clip(J, 0, 255).astype(np.uint8)


def dehaze_image(image):
    """Full dehazing pipeline: DCP → atmosphere → transmission → guided refine → recover."""
    dark = dark_channel(image)
    A = estimate_atmosphere(image, dark)
    t_raw = estimate_transmission(image, A)
    t = refine_transmission(image, t_raw)
    return recover(image, t, A)
