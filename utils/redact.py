"""Remove the text that the ultrasound device burns into the top of each frame.

Exported B-scan frames carry the patient name, patient ID, exam date and time,
and the examiner's name in their top rows. Every figure this repository saves
(augmentation previews, prediction panels) passes its source frames through
``mask_scanner_header`` first, so that no saved figure carries that text.
"""
import numpy as np

# Fraction of the frame height, from the top, that holds the device header.
HEADER_FRAC = 0.07


def mask_scanner_header(img, frac: float = HEADER_FRAC):
    """Return a copy of ``img`` with its top ``frac`` of rows set to zero."""
    out = np.array(img, copy=True)
    out[: int(round(out.shape[0] * frac))] = 0
    return out
