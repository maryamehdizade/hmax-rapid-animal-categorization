"""HMAX features through C2, following Serre, Oliva, and Poggio (PNAS 2007).

S1 uses the Gabor bank from Serre, Wolf, Bileschi, Riesenhuber, and Poggio
(PAMI 2007, Table I): four orientations and filter sizes 7 through 37.
Each S1 response is the absolute Gabor correlation divided by the local
luminance standard deviation. C1 takes a maximum inside each scale band,
over a spatial window and over that band's two neighboring filter sizes.
S2 compares L2-normalized patches of C1 with prototypes using Gaussian
tuning. C2 keeps one global maximum per prototype.

Call ``fit`` with training images only, or install a saved bank with
``use_prototypes``. The stored prototypes are then applied unchanged to
every later image.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

ORIENTATIONS: tuple[int, ...] = (0, 45, 90, 135)
ASPECT_RATIO = 0.3
PATCH_SIZES: tuple[int, ...] = (4, 8, 12, 16)
N_ORIENTATIONS = len(ORIENTATIONS)


@dataclass(frozen=True)
class ScaleBand:
    """One C1 scale band and the two S1 filters it pools."""

    filter_sizes: tuple[int, int]
    sigmas: tuple[float, float]
    wavelengths: tuple[float, float]
    pool: int
    step: int


# Published S1/C1 table. ``step`` is the paper's overlap Δs, half the window.
SCALE_BANDS: tuple[ScaleBand, ...] = (
    ScaleBand((7, 9), (2.8, 3.6), (3.5, 4.6), pool=8, step=4),
    ScaleBand((11, 13), (4.5, 5.4), (5.6, 6.8), pool=10, step=5),
    ScaleBand((15, 17), (6.3, 7.3), (7.9, 9.1), pool=12, step=6),
    ScaleBand((19, 21), (8.2, 9.2), (10.3, 11.5), pool=14, step=7),
    ScaleBand((23, 25), (10.2, 11.3), (12.7, 14.1), pool=16, step=8),
    ScaleBand((27, 29), (12.3, 13.4), (15.4, 16.8), pool=18, step=9),
    ScaleBand((31, 33), (14.6, 15.8), (18.2, 19.7), pool=20, step=10),
    ScaleBand((35, 37), (17.0, 18.2), (21.2, 22.8), pool=22, step=11),
)

FILTER_SIZES: tuple[int, ...] = tuple(
    size for band in SCALE_BANDS for size in band.filter_sizes
)


@dataclass
class HMAXStages:
    """S1, C1, S2, and C2 activity for one image.

    S1 and C1 arrays have shape (orientations, height, width). Each S2 entry
    is a list aligned with the eight scale bands; an entry is None when that
    band is smaller than the patch. An S2 array has shape
    (prototypes, height, width). C2 has shape (n_prototypes,).
    """

    s1: list[np.ndarray] = field(repr=False)
    c1: list[np.ndarray] = field(repr=False)
    s2: dict[int, list[np.ndarray | None]] = field(repr=False)
    c2: np.ndarray = field(repr=False)

    def __repr__(self) -> str:
        return f"HMAXStages(c2={tuple(self.c2.shape)})"


def gabor_kernel(
    size: int,
    theta: float,
    sigma: float,
    wavelength: float,
    aspect_ratio: float = ASPECT_RATIO,
) -> np.ndarray:
    """Even Gabor with a circular aperture, zero mean, and unit L2 norm.

    ``theta`` is in radians. The carrier follows Serre et al.:
    x' = x cos θ + y sin θ, y' = -x sin θ + y cos θ.
    """
    if size < 1 or size % 2 == 0:
        raise ValueError(f"Gabor size must be a positive odd integer, got {size}")
    coords = np.arange(size, dtype=np.float64) - (size // 2)
    y_grid, x_grid = np.meshgrid(coords, coords, indexing="ij")
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    x_prime = x_grid * cos_theta + y_grid * sin_theta
    y_prime = -x_grid * sin_theta + y_grid * cos_theta
    envelope = np.exp(
        -(x_prime**2 + (aspect_ratio**2) * y_prime**2) / (2.0 * sigma**2)
    )
    kernel = envelope * np.cos(2.0 * np.pi * x_prime / wavelength)
    radius = np.sqrt(x_grid**2 + y_grid**2)
    kernel[radius > (size / 2.0)] = 0.0
    kernel -= kernel.mean()
    norm = np.sqrt(np.sum(kernel**2))
    if norm == 0.0:
        raise RuntimeError(f"Gabor of size {size} has zero norm")
    kernel /= norm
    return kernel


def load_grayscale(path: str | Path) -> np.ndarray:
    """Load one stimulus as a float64 luminance image in [0, 1]."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    with Image.open(file_path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float64)
    return gray / 255.0


def format_stages(stages: HMAXStages) -> str:
    """Multiline S1, C1, S2, and C2 shapes for one image."""
    if len(stages.s1) != len(FILTER_SIZES):
        raise ValueError(
            f"expected {len(FILTER_SIZES)} S1 maps, got {len(stages.s1)}"
        )
    if len(stages.c1) != len(SCALE_BANDS):
        raise ValueError(f"expected {len(SCALE_BANDS)} C1 maps, got {len(stages.c1)}")
    lines = ["S1 (orientations, height, width):"]
    for size, activity in zip(FILTER_SIZES, stages.s1):
        lines.append(f"  filter {size}: {tuple(activity.shape)}")
    lines.append("C1 (orientations, height, width):")
    for index, (band, activity) in enumerate(zip(SCALE_BANDS, stages.c1), start=1):
        lines.append(
            f"  band {index}, filters {band.filter_sizes[0]}/{band.filter_sizes[1]}, "
            f"pool {band.pool}, step {band.step}: {tuple(activity.shape)}"
        )
    lines.append("S2 (prototypes, height, width):")
    for patch_size, band_maps in stages.s2.items():
        if len(band_maps) != len(SCALE_BANDS):
            raise ValueError(
                f"patch {patch_size} has {len(band_maps)} bands, "
                f"expected {len(SCALE_BANDS)}"
            )
        for index, activity in enumerate(band_maps, start=1):
            shape = None if activity is None else tuple(activity.shape)
            lines.append(f"  patch {patch_size}, band {index}: {shape}")
    lines.append(f"C2 (features,): {tuple(stages.c2.shape)}")
    return "\n".join(lines)


def _as_image(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(
            f"expected a grayscale image shaped (height, width), got {values.shape}"
        )
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("image must be non-empty and finite")
    if values.min() < -1e-6 or values.max() > 1.0 + 1e-6:
        raise ValueError("image values must lie in [0, 1]")
    if min(values.shape) < FILTER_SIZES[-1]:
        raise ValueError(
            f"image is {values.shape}, smaller than the largest Gabor "
            f"({FILTER_SIZES[-1]})"
        )
    return values


def _even_filter_valid(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Valid convolution with an even kernel (the flip leaves it unchanged)."""
    return fftconvolve(image, kernel, mode="valid")


def _local_rms(image: np.ndarray, size: int) -> np.ndarray:
    """Zero-mean root-mean-square of every valid size×size window."""
    window = np.ones((size, size), dtype=np.float64)
    total = _even_filter_valid(image, window)
    total_sq = _even_filter_valid(image * image, window)
    count = float(size * size)
    variance = np.maximum(total_sq - (total * total) / count, 0.0)
    return np.sqrt(variance)


def _max_pool(values: np.ndarray, window: int, step: int) -> np.ndarray:
    height, width = values.shape
    out_h = (height - window) // step + 1
    out_w = (width - window) // step + 1
    if out_h < 1 or out_w < 1:
        raise ValueError(f"cannot pool a {height}×{width} map with window {window}")
    windows = np.lib.stride_tricks.sliding_window_view(values, (window, window))
    pooled = windows[::step, ::step].max(axis=(2, 3))
    if pooled.shape != (out_h, out_w):
        raise RuntimeError(f"pooled shape {pooled.shape} != {(out_h, out_w)}")
    return np.ascontiguousarray(pooled)


def _center_crop(values: np.ndarray, height: int, width: int) -> np.ndarray:
    y0 = (values.shape[-2] - height) // 2
    x0 = (values.shape[-1] - width) // 2
    return values[..., y0 : y0 + height, x0 : x0 + width]


def _pool_scale_pair(
    map_a: np.ndarray,
    map_b: np.ndarray,
    window: int,
    step: int,
) -> np.ndarray:
    """Max-pool two orientation stacks, then max across the two scales."""
    height = min(map_a.shape[-2], map_b.shape[-2])
    width = min(map_a.shape[-1], map_b.shape[-1])
    cropped_a = _center_crop(map_a, height, width)
    cropped_b = _center_crop(map_b, height, width)
    pooled = [
        np.maximum(
            _max_pool(cropped_a[orient], window, step),
            _max_pool(cropped_b[orient], window, step),
        )
        for orient in range(cropped_a.shape[0])
    ]
    return np.ascontiguousarray(np.stack(pooled, axis=0))


def _unit_rows(values: np.ndarray) -> np.ndarray:
    """L2-normalize each row. A zero row stays zero."""
    norms = np.sqrt(np.sum(values * values, axis=1, keepdims=True))
    return values / np.maximum(norms, 1e-12)


def _gaussian_tuning(
    patches: np.ndarray,
    prototypes: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """RBF response of shape (n_positions, n_prototypes).

    Patches and prototypes are L2-normalized, then
    ``exp(-||X̂ - P̂||^2 / (2 σ^2))``. Normalization keeps the sharpness
    comparable across patch sizes. Serre et al. write ``exp(-β ||X - P||^2)``
    and note that a normalized comparison is an equivalent bell-shaped tuning.
    """
    if patches.ndim != 2 or prototypes.ndim != 2:
        raise ValueError("patches and prototypes must be matrices")
    if patches.shape[1] != prototypes.shape[1]:
        raise ValueError(
            f"patch dim {patches.shape[1]} != prototype dim {prototypes.shape[1]}"
        )
    patches = _unit_rows(patches)
    prototypes = _unit_rows(prototypes)
    patch_energy = np.sum(patches * patches, axis=1)[:, None]
    prototype_energy = np.sum(prototypes * prototypes, axis=1)[None, :]
    cross = patches @ prototypes.T
    distance_sq = np.maximum(patch_energy + prototype_energy - 2.0 * cross, 0.0)
    return np.exp(-distance_sq / (2.0 * sigma * sigma))


def _build_kernels() -> list[np.ndarray]:
    kernels: list[np.ndarray] = []
    for band in SCALE_BANDS:
        for size, sigma, wavelength in zip(
            band.filter_sizes, band.sigmas, band.wavelengths, strict=True
        ):
            bank = [
                gabor_kernel(size, np.deg2rad(theta), sigma, wavelength)
                for theta in ORIENTATIONS
            ]
            kernels.append(np.stack(bank, axis=0))
    return kernels


class HMAX:
    """S1–C2 model with S2 prototypes fit on the images passed to ``fit``.

    ``use_prototypes`` installs a bank saved from an earlier fit and does not
    sample new patches.
    """

    def __init__(
        self,
        prototypes_per_size: int = 250,
        sigma: float = 0.5,
        seed: int = 42,
    ) -> None:
        if prototypes_per_size < 1:
            raise ValueError("prototypes_per_size must be at least 1")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.prototypes_per_size = int(prototypes_per_size)
        self.sigma = float(sigma)
        self.seed = int(seed)
        self.orientations = ORIENTATIONS
        self.filter_sizes = FILTER_SIZES
        self.patch_sizes = PATCH_SIZES
        self.scale_bands = SCALE_BANDS
        self._kernels = _build_kernels()
        self._prototypes: dict[int, np.ndarray] | None = None

    @property
    def n_features(self) -> int:
        """Length of every C2 vector. Available after ``fit`` or ``use_prototypes``."""
        prototypes = self._require_fit()
        return sum(patches.shape[0] for patches in prototypes.values())

    @property
    def prototypes(self) -> dict[int, np.ndarray]:
        """S2 prototypes stored by ``fit`` or ``use_prototypes``, keyed by patch size.

        Each array has shape
        ``(n_prototypes, n_orientations, patch_size, patch_size)``.
        """
        return self._require_fit()

    @property
    def s2_tuning(self) -> str:
        return (
            "L2-normalize X and P, then "
            f"exp(-||X - P||^2 / (2 * {self.sigma:g}^2))"
        )

    def fit(self, images: list[np.ndarray] | tuple[np.ndarray, ...]) -> HMAX:
        """Sample S2 prototypes from C1 of these images.

        Pass training images only. A later ``stages`` call does not add
        prototypes.
        """
        prepared = [_as_image(image) for image in images]
        if not prepared:
            raise ValueError("fit requires at least one training image")
        pyramids = [self._c1(image) for image in prepared]
        rng = np.random.default_rng(self.seed)
        prototypes: dict[int, np.ndarray] = {}
        for patch_size in self.patch_sizes:
            selected = _sample_locations(
                pyramids, patch_size, self.prototypes_per_size, rng
            )
            patches = np.empty(
                (self.prototypes_per_size, N_ORIENTATIONS, patch_size, patch_size),
                dtype=np.float64,
            )
            for slot, (image_index, band_index, top, left) in enumerate(selected):
                band_map = pyramids[image_index][band_index]
                patches[slot] = band_map[
                    :, top : top + patch_size, left : left + patch_size
                ]
            if not np.isfinite(patches).all():
                raise RuntimeError(f"non-finite S2 prototypes at patch size {patch_size}")
            prototypes[patch_size] = patches
        self._prototypes = prototypes
        return self

    def use_prototypes(self, prototypes: dict[int, np.ndarray]) -> HMAX:
        """Install S2 prototypes saved from an earlier ``fit``.

        ``prototypes`` maps each patch size to an array of shape
        ``(n_prototypes, n_orientations, patch_size, patch_size)``. Every
        patch size must be present, and every array must contain the same
        number of prototypes. This does not sample new patches.
        """
        if not isinstance(prototypes, dict):
            raise TypeError(
                f"prototypes must be a dict of arrays, got {type(prototypes).__name__}"
            )
        try:
            provided = {
                int(patch_size): patches for patch_size, patches in prototypes.items()
            }
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"prototype keys must be patch sizes, got {tuple(prototypes)}"
            ) from error
        if set(provided) != set(self.patch_sizes):
            raise ValueError(
                f"prototypes must be keyed by patch sizes {self.patch_sizes}, "
                f"got {tuple(sorted(provided))}"
            )
        stored: dict[int, np.ndarray] = {}
        count: int | None = None
        for patch_size in self.patch_sizes:
            patches = np.array(provided[patch_size], dtype=np.float64, copy=True)
            expected_tail = (N_ORIENTATIONS, patch_size, patch_size)
            if patches.ndim != 4 or patches.shape[1:] != expected_tail:
                raise ValueError(
                    f"patch size {patch_size} has shape {patches.shape}, "
                    f"expected (n, {N_ORIENTATIONS}, {patch_size}, {patch_size})"
                )
            if patches.shape[0] < 1:
                raise ValueError(f"patch size {patch_size} has no prototypes")
            if count is None:
                count = int(patches.shape[0])
            elif patches.shape[0] != count:
                raise ValueError(
                    f"patch size {patch_size} has {patches.shape[0]} prototypes, "
                    f"expected {count}"
                )
            if not np.isfinite(patches).all():
                raise ValueError(f"non-finite prototypes at patch size {patch_size}")
            stored[patch_size] = np.ascontiguousarray(patches)
        if count is None:
            raise ValueError("prototypes did not include a patch size")
        self._prototypes = stored
        self.prototypes_per_size = count
        return self

    def stages(self, image: np.ndarray) -> HMAXStages:
        """Run S1, C1, S2, and C2 with the prototypes stored by ``fit``."""
        prototypes = self._require_fit()
        prepared = _as_image(image)
        s1 = self._s1(prepared)
        c1 = _c1_from_s1(s1)
        s2: dict[int, list[np.ndarray | None]] = {}
        c2_parts: list[np.ndarray] = []
        for patch_size in self.patch_sizes:
            band_maps, band_maxes = _s2_maps(
                c1, prototypes[patch_size], patch_size, self.sigma
            )
            s2[patch_size] = band_maps
            c2_parts.append(band_maxes)
        c2 = np.concatenate(c2_parts)
        if c2.shape != (self.n_features,) or not np.isfinite(c2).all():
            raise RuntimeError(f"bad C2 vector of shape {c2.shape}")
        return HMAXStages(s1=s1, c1=c1, s2=s2, c2=c2)

    def _require_fit(self) -> dict[int, np.ndarray]:
        if self._prototypes is None:
            raise RuntimeError(
                "call fit on training images, or use_prototypes, "
                "before extracting features"
            )
        return self._prototypes

    def _s1(self, image: np.ndarray) -> list[np.ndarray]:
        maps: list[np.ndarray] = []
        for kernels in self._kernels:
            size = kernels.shape[-1]
            rms = _local_rms(image, size)
            numer = np.stack(
                [np.abs(_even_filter_valid(image, kernel)) for kernel in kernels],
                axis=0,
            )
            if numer.shape[-2:] != rms.shape:
                raise RuntimeError(
                    f"S1 numerator {numer.shape} does not match RMS {rms.shape}"
                )
            response = np.zeros_like(numer)
            np.divide(numer, rms, out=response, where=rms > 1e-8)
            maps.append(response)
        return maps

    def _c1(self, image: np.ndarray) -> list[np.ndarray]:
        return _c1_from_s1(self._s1(image))


def _c1_from_s1(s1: list[np.ndarray]) -> list[np.ndarray]:
    if len(s1) != len(FILTER_SIZES):
        raise ValueError(f"expected {len(FILTER_SIZES)} S1 scales, got {len(s1)}")
    pooled: list[np.ndarray] = []
    for band_index, band in enumerate(SCALE_BANDS):
        map_a = s1[2 * band_index]
        map_b = s1[2 * band_index + 1]
        pooled.append(_pool_scale_pair(map_a, map_b, band.pool, band.step))
    return pooled


class _LocationSpan(NamedTuple):
    image_index: int
    band_index: int
    n_y: int
    n_x: int
    start: int


def _sample_locations(
    pyramids: list[list[np.ndarray]],
    patch_size: int,
    count: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, int, int]]:
    """Pick ``count`` C1 windows without replacement.

    Each location is (image index, band index, top, left).
    """
    spans: list[_LocationSpan] = []
    total = 0
    for image_index, c1 in enumerate(pyramids):
        for band_index, band_map in enumerate(c1):
            band_h, band_w = band_map.shape[-2:]
            n_y = band_h - patch_size + 1
            n_x = band_w - patch_size + 1
            if n_y < 1 or n_x < 1:
                continue
            spans.append(_LocationSpan(image_index, band_index, n_y, n_x, total))
            total += n_y * n_x
    if total < count:
        raise ValueError(
            f"patch size {patch_size} has {total} C1 locations, "
            f"fewer than the {count} prototypes requested"
        )
    picks = np.sort(rng.choice(total, size=count, replace=False))
    selected: list[tuple[int, int, int, int]] = []
    span_index = 0
    span = spans[0]
    for pick in picks:
        while span.start + span.n_y * span.n_x <= int(pick):
            span_index += 1
            span = spans[span_index]
        local = int(pick) - span.start
        top = local // span.n_x
        left = local % span.n_x
        selected.append((span.image_index, span.band_index, top, left))
    return selected


def _s2_maps(
    c1: list[np.ndarray],
    prototypes: np.ndarray,
    patch_size: int,
    sigma: float,
) -> tuple[list[np.ndarray | None], np.ndarray]:
    flat_prototypes = prototypes.reshape(prototypes.shape[0], -1)
    band_maps: list[np.ndarray | None] = []
    band_maxes: list[np.ndarray] = []
    for band_map in c1:
        out_h = band_map.shape[-2] - patch_size + 1
        out_w = band_map.shape[-1] - patch_size + 1
        if out_h < 1 or out_w < 1:
            band_maps.append(None)
            continue
        windows = np.lib.stride_tricks.sliding_window_view(
            band_map, (patch_size, patch_size), axis=(1, 2)
        )
        # (orient, y, x, patch, patch) -> (y, x, orient, patch, patch)
        ordered = np.moveaxis(windows, 0, 2)
        flat = ordered.reshape(out_h * out_w, -1)
        response = _gaussian_tuning(flat, flat_prototypes, sigma)
        activity = np.ascontiguousarray(
            response.reshape(out_h, out_w, -1).transpose(2, 0, 1)
        )
        band_maps.append(activity)
        band_maxes.append(activity.max(axis=(1, 2)))
    if not band_maxes:
        raise RuntimeError(
            f"no C1 band is large enough for an S2 patch of size {patch_size}"
        )
    return band_maps, np.stack(band_maxes, axis=0).max(axis=0)
