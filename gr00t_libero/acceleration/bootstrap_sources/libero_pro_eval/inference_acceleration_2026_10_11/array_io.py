"""Write and verify NumPy arrays before replacing the destination."""

import io
import os
from pathlib import Path

import numpy as np


def durable_numpy_save(path, array):
    # numpy ndarray.tofile can leave a short direct write on the shared filesystem.
    # Keep exactly the existing NPY format/data; validate before committing.
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    payload = buffer.getvalue()
    path = Path(path)
    temp = path.with_suffix(".npy.tmp")
    with temp.open("wb") as f:
        view = memoryview(payload)
        while view:
            count = f.write(view)
            if not count:
                raise OSError("Short reference write")
            view = view[count:]
        f.flush()
        os.fsync(f.fileno())
    actual = np.load(temp, allow_pickle=False)
    if not np.array_equal(actual, array):
        raise RuntimeError("Saved reference bytes mismatch")
    if temp.stat().st_size != len(payload):
        raise RuntimeError("Reference file size mismatch")
    os.replace(temp, path)
