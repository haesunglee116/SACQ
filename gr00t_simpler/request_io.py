"""Create a Google Robot observation for GR00T inference."""
import argparse
from pathlib import Path

from sacq.gr00t import read_request


def create(image, position, quaternion, gripper, instruction, output):
    import msgpack
    import numpy as np
    from PIL import Image

    with Image.open(image) as camera:
        frame = np.asarray(camera.convert('RGB'))
    observation = {'video.image': frame[None, None],
                   'annotation.human.action.task_description': [instruction]}
    coordinates = (*position, *quaternion, gripper)
    for name, value in zip(('x', 'y', 'z', 'rx', 'ry', 'rz', 'rw', 'gripper'), coordinates, strict=True):
        observation['state.' + name] = np.array([[[value]]], dtype=np.float32)

    def encode(array):
        return {b'nd': True, b'type': array.dtype.str, b'kind': b'',
                b'shape': array.shape, b'data': array.tobytes()}

    raw = msgpack.packb(dict(observation=observation, request_id=output.stem, options=None),
                        default=encode, use_bin_type=True)
    read_request(raw, suite='simpler_google')
    with output.open('xb') as stream:
        stream.write(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', required=True, type=Path, help='320 × 256 RGB camera frame')
    p.add_argument('--position', required=True, nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    p.add_argument('--quaternion', required=True, nargs=4, type=float, metavar=('X', 'Y', 'Z', 'W'))
    p.add_argument('--gripper', required=True, type=float)
    p.add_argument('--instruction', required=True)
    p.add_argument('--output', required=True, type=Path)
    create(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
