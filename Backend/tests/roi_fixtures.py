import numpy as np

from app.services.vision.dart_tip_model import TARGET_SIZE


def roi_heatmap(crop, *peaks):
    """Put synthetic peaks at source-image coordinates in the actual cropped view."""
    source = crop.base
    assert source is not None and source.ndim == 3 and np.shares_memory(crop, source)
    offset = crop.ctypes.data - source.ctypes.data
    top, row_offset = divmod(offset, source.strides[0])
    left = row_offset // source.strides[1]
    height, width = crop.shape[:2]
    heatmap = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
    for x, y, strength in peaks:
        col = round((x - left + 0.5) * TARGET_SIZE / width - 0.5)
        row = round((y - top + 0.5) * TARGET_SIZE / height - 0.5)
        if 0 <= row < TARGET_SIZE and 0 <= col < TARGET_SIZE:
            heatmap[row, col] = strength
    return heatmap
