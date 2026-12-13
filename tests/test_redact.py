import numpy as np

from utils.redact import HEADER_FRAC, mask_scanner_header


def test_header_rows_are_zeroed_and_input_untouched():
    img = np.full((800, 1280), 200, np.uint8)
    out = mask_scanner_header(img)
    cut = int(round(800 * HEADER_FRAC))
    assert out[:cut].max() == 0
    assert (out[cut:] == 200).all()
    assert (img == 200).all()


def test_color_frames():
    img = np.full((575, 928, 3), 255, np.uint8)
    out = mask_scanner_header(img)
    assert out[: int(round(575 * HEADER_FRAC))].max() == 0
    assert out.shape == img.shape
