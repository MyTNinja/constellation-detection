"""Unit tests for image validation and configurable preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from constellation_detection.image import (
    SUPPORTED_IMAGE_EXTENSIONS,
    ImageValidationError,
    PreprocessingConfig,
    ValidatedImage,
    run_preprocessing_pipeline,
    to_uint8_bgr_or_gray,
    validate_and_load_image,
)


def _make_synthetic_starfield(
    height: int = 96,
    width: int = 128,
    channels: int | None = 3,
    dtype: np.dtype[object] | type = np.uint8,
) -> np.ndarray:
    rng = np.random.default_rng(42)
    if channels is None:
        img = rng.integers(5, 18, size=(height, width), dtype=np.uint8)
        stars = [(25, 30, 230), (60, 45, 210), (95, 70, 245)]
        for x, y, val in stars:
            cv2.circle(img, (x, y), 2, int(val), -1)
    else:
        img = rng.integers(5, 18, size=(height, width, channels), dtype=np.uint8)
        stars = [(25, 30, 230), (60, 45, 210), (95, 70, 245)]
        for x, y, val in stars:
            color = tuple([int(val)] * min(channels, 3) + ([255] if channels == 4 else []))
            cv2.circle(img, (x, y), 2, color, -1)

    if dtype == np.uint16:
        return (img.astype(np.uint16)) * 257
    if dtype == np.float32:
        return (img.astype(np.float32)) / 255.0
    if dtype == np.float64:
        return (img.astype(np.float64)) / 255.0
    return img


@pytest.mark.parametrize("ext", [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".PNG", ".JPG"])
def test_validate_and_load_supported_file_formats(tmp_path: Path, ext: str) -> None:
    """All supported extensions load cleanly with correct format and metadata."""
    bgr = _make_synthetic_starfield(80, 100, channels=3)
    path = tmp_path / f"sample{ext}"
    assert cv2.imwrite(str(path), bgr)

    loaded = validate_and_load_image(path)
    assert isinstance(loaded, ValidatedImage)
    assert loaded.source_path == str(path)
    assert loaded.native_shape == (80, 100, 3)
    assert loaded.dtype == "uint8"
    assert loaded.file_size_bytes is not None and loaded.file_size_bytes > 0
    assert loaded.coordinate_frame == "opencv_top_left_px"

    expected_fmt = {".jpg": "JPG", ".jpeg": "JPG", ".png": "PNG", ".tif": "TIFF", ".tiff": "TIFF"}[
        ext.lower()
    ]
    assert loaded.image_format == expected_fmt
    assert frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"}) == SUPPORTED_IMAGE_EXTENSIONS


def test_validate_and_load_non_ascii_unicode_path(tmp_path: Path) -> None:
    """Valid image files at non-ASCII Unicode paths load reliably on Windows."""
    bgr = _make_synthetic_starfield(48, 64, channels=3)
    ok, encoded = cv2.imencode(".png", bgr)
    assert ok

    unicode_path = tmp_path / "stella_αβγ_é.png"
    unicode_path.write_bytes(encoded.tobytes())

    loaded = validate_and_load_image(unicode_path)
    assert loaded.source_path == str(unicode_path)
    assert loaded.image_format == "PNG"
    assert loaded.native_shape == (48, 64, 3)
    np.testing.assert_array_equal(loaded.array, bgr)


@pytest.mark.parametrize("ext", [".jpg", ".png", ".tif"])
def test_validate_and_load_from_bytes_and_memoryview(ext: str) -> None:
    """Encoded JPG, PNG, and TIFF bytes/bytearray/memoryview decode with magic sniffing."""
    bgr = _make_synthetic_starfield(64, 80, channels=3)
    ok, encoded = cv2.imencode(ext, bgr)
    assert ok
    raw_bytes = encoded.tobytes()

    for payload in (raw_bytes, bytearray(raw_bytes), memoryview(raw_bytes)):
        loaded = validate_and_load_image(payload)
        assert loaded.source_path is None
        assert loaded.native_shape == (64, 80, 3)
        assert loaded.file_size_bytes == len(raw_bytes)


@pytest.mark.parametrize(
    "shape_channels,dtype",
    [
        (None, np.uint8),
        (1, np.uint8),
        (3, np.uint8),
        (4, np.uint8),
        (None, np.uint16),
        (3, np.uint16),
        (None, np.float32),
        (3, np.float64),
    ],
)
def test_validate_and_load_ndarray_does_not_mutate_input(
    shape_channels: int | None,
    dtype: type,
) -> None:
    """Array validation supports 2D/3D channels/dtypes and returns an independent copy."""
    arr = _make_synthetic_starfield(64, 72, channels=shape_channels, dtype=dtype)
    snapshot = arr.copy()

    loaded = validate_and_load_image(arr)
    assert loaded.image_format == "ARRAY"
    assert loaded.array is not arr
    np.testing.assert_array_equal(loaded.array, arr)

    loaded.array[0, 0] = 0
    np.testing.assert_array_equal(arr, snapshot)


def test_validate_and_load_rejects_invalid_files_and_arrays(tmp_path: Path) -> None:
    """Corrupt, missing, spoofed, oversized, tiny, or malformed inputs raise ImageValidationError."""
    # Unsupported extension
    bmp_path = tmp_path / "img.bmp"
    bmp_path.write_bytes(b"BM123456")
    with pytest.raises(ImageValidationError, match="Unsupported image extension"):
        validate_and_load_image(bmp_path)

    # Blank path / missing / directory / 0-byte file
    with pytest.raises(ImageValidationError, match="must not be empty"):
        validate_and_load_image("   ")
    with pytest.raises(ImageValidationError, match="not found"):
        validate_and_load_image(tmp_path / "missing.png")
    with pytest.raises(ImageValidationError, match="not a regular file"):
        validate_and_load_image(tmp_path)

    empty_png = tmp_path / "empty.png"
    empty_png.write_bytes(b"")
    with pytest.raises(ImageValidationError, match="empty"):
        validate_and_load_image(empty_png)

    # Spoofed magic header (.jpg containing plain text)
    spoof_jpg = tmp_path / "spoof.jpg"
    spoof_jpg.write_bytes(b"not actually a jpeg payload")
    with pytest.raises(ImageValidationError, match="File header does not match"):
        validate_and_load_image(spoof_jpg)

    # Valid magic header but corrupt payload
    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\ncorrupt_payload_bytes")
    with pytest.raises(ImageValidationError, match="Failed to decode"):
        validate_and_load_image(corrupt_png)

    # Oversized file limit
    valid_png = tmp_path / "valid.png"
    assert cv2.imwrite(str(valid_png), _make_synthetic_starfield(64, 64, channels=3))
    with pytest.raises(ImageValidationError, match="exceeds limit"):
        validate_and_load_image(valid_png, max_file_size_bytes=32)

    # Corrupt bytes & empty bytes
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"not an image")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"\x89PNG\r\n\x1a\nbad")

    # Array invalid cases
    with pytest.raises(ImageValidationError):
        validate_and_load_image(np.zeros((8, 8), dtype=np.uint8))  # below min_dim_px=16
    with pytest.raises(ImageValidationError):
        validate_and_load_image(np.zeros((32, 32), dtype=np.uint8), max_pixels=500)
    with pytest.raises(ImageValidationError):
        validate_and_load_image(np.zeros((24, 24, 2), dtype=np.uint8))
    with pytest.raises(ImageValidationError):
        validate_and_load_image(np.zeros((24, 24, 5), dtype=np.uint8))
    with pytest.raises(ImageValidationError):
        validate_and_load_image(np.zeros((24,), dtype=np.uint8))
    with pytest.raises(ImageValidationError):
        validate_and_load_image(np.zeros((24, 24), dtype=bool))
    with pytest.raises(ImageValidationError):
        validate_and_load_image(np.zeros((24, 24), dtype=np.complex128))

    nan_img = np.zeros((24, 24), dtype=np.float32)
    nan_img[5, 5] = np.nan
    with pytest.raises(ImageValidationError, match="NaN or Inf"):
        validate_and_load_image(nan_img)

    with pytest.raises(ImageValidationError, match="Unsupported image input type"):
        validate_and_load_image(12345)  # type: ignore[arg-type]


def test_to_uint8_bgr_or_gray_conversions() -> None:
    """16-bit and float images convert cleanly to uint8 without mutating inputs."""
    u16 = np.array([[0, 65535], [32768, 257]], dtype=np.uint16)
    u16_copy = u16.copy()
    u8 = to_uint8_bgr_or_gray(u16)
    assert u8.dtype == np.uint8
    assert int(u8[0, 0]) == 0
    assert int(u8[0, 1]) == 255
    np.testing.assert_array_equal(u16, u16_copy)

    const_f = np.full((20, 20), 500.0, dtype=np.float32)
    u8_const = to_uint8_bgr_or_gray(const_f)
    assert u8_const.dtype == np.uint8
    assert np.all(u8_const == 0)


def test_preprocessing_config_roundtrip_and_validation() -> None:
    """PreprocessingConfig serializes cleanly and rejects invalid field values."""
    cfg = PreprocessingConfig(
        target_max_dim=640,
        gaussian_blur_ksize=5,
        clahe_enabled=True,
        background_subtraction="tophat",
        morph_op="open",
        normalize_mode="percentile_float",
    )
    assert cfg.has_active_filters() is True
    assert PreprocessingConfig().has_active_filters() is False

    as_dict = cfg.to_dict()
    restored = PreprocessingConfig.from_dict(as_dict)
    assert restored == cfg

    with pytest.raises(ValueError, match="gaussian_blur_ksize"):
        PreprocessingConfig(gaussian_blur_ksize=4)
    with pytest.raises(ValueError, match="median_ksize"):
        PreprocessingConfig(median_ksize=2)
    with pytest.raises(ValueError, match="gaussian_sigma"):
        PreprocessingConfig(gaussian_sigma=-0.5)
    with pytest.raises(ValueError, match="background_subtraction"):
        PreprocessingConfig(background_subtraction="invalid")
    with pytest.raises(ValueError, match="threshold_mode"):
        PreprocessingConfig(threshold_mode="otsu")
    with pytest.raises(ValueError, match="morph_op"):
        PreprocessingConfig(morph_op="gradient")
    with pytest.raises(ValueError, match="normalize_mode"):
        PreprocessingConfig(normalize_mode="zscore")
    with pytest.raises(ValueError, match="Unknown PreprocessingConfig"):
        PreprocessingConfig.from_dict({"unknown_field": 1})


@pytest.mark.parametrize("bg_mode", ["none", "tophat", "median_mesh"])
@pytest.mark.parametrize("thresh_mode", ["none", "global", "adaptive"])
@pytest.mark.parametrize("norm_mode", ["none", "minmax_uint8", "percentile_float"])
def test_run_preprocessing_pipeline_stages_and_intermediates(
    bg_mode: str,
    thresh_mode: str,
    norm_mode: str,
) -> None:
    """All configurable preprocessing stages retain intermediates without mutating input."""
    bgr = _make_synthetic_starfield(120, 160, channels=3)
    snapshot = bgr.copy()

    cfg = PreprocessingConfig(
        target_max_dim=100,
        gaussian_blur_ksize=3,
        gaussian_sigma=0.8,
        median_ksize=3,
        clahe_enabled=True,
        background_subtraction=bg_mode,
        threshold_mode=thresh_mode,
        morph_op="open",
        morph_kernel_size=3,
        normalize_mode=norm_mode,
    )
    out = run_preprocessing_pipeline(bgr, cfg)
    np.testing.assert_array_equal(bgr, snapshot)

    intermediates = out["intermediates"]
    assert "working_input" in intermediates
    assert "grayscale" in intermediates
    assert "gaussian_blur" in intermediates
    assert "median_filter" in intermediates
    assert "clahe" in intermediates
    assert "morphology" in intermediates
    assert "normalized" in intermediates

    if bg_mode != "none":
        assert "background_estimate" in intermediates
        assert "background_subtracted" in intermediates
    if thresh_mode != "none":
        assert "threshold" in intermediates

    final_u8 = out["final_gray_uint8"]
    assert final_u8.dtype == np.uint8
    assert final_u8.ndim == 2
    assert list(final_u8.shape) == out["working_shape"]
    assert out["working_shape"] == [75, 100]


@pytest.mark.parametrize("fill_val", [0, 255])
@pytest.mark.parametrize("norm_mode", ["minmax_uint8", "percentile_float"])
def test_run_preprocessing_constant_images_are_numerically_safe(
    fill_val: int,
    norm_mode: str,
) -> None:
    """All-black and all-saturated bright images produce finite arrays without division by zero."""
    const_img = np.full((48, 64), fill_val, dtype=np.uint8)
    cfg = PreprocessingConfig(normalize_mode=norm_mode)
    out = run_preprocessing_pipeline(const_img, cfg)

    norm_arr = out["intermediates"]["normalized"]
    assert np.isfinite(norm_arr).all()
    assert out["final_gray_uint8"].dtype == np.uint8
    assert np.all(out["final_gray_uint8"] == 0)
