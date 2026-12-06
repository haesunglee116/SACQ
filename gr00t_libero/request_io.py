"""Read and create Spatial observation batches in the GR00T message format."""
import argparse
import io
from pathlib import Path
import sys


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sacq.gr00t import read_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--wrist-image', required=True, type=Path)
    parser.add_argument('--pose', required=True, type=float, nargs=6, metavar=('X', 'Y', 'Z', 'ROLL', 'PITCH', 'YAW'))
    parser.add_argument('--gripper', required=True, type=float, nargs=2)
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    import msgpack
    import numpy as np
    from PIL import Image

    obs = {'annotation.human.action.task_description': [args.instruction]}
    for name, path in [('image', args.image), ('wrist_image', args.wrist_image)]:
        with Image.open(path) as image:
            obs['video.' + name] = np.asarray(image.convert('RGB'))[None, None]
    for key, value in zip(('x', 'y', 'z', 'roll', 'pitch', 'yaw'), args.pose):
        obs['state.' + key] = np.array([[[value]]], dtype=np.float32)
    obs['state.gripper'] = np.asarray(args.gripper, dtype=np.float32)[None, None]

    def encode_array(value):
        buffer = io.BytesIO()
        np.save(buffer, value, allow_pickle=False)
        return {'__ndarray_class__': True, 'as_npy': buffer.getvalue()}

    raw = msgpack.packb(dict(request_id=args.output.stem, options=None, observation=obs), default=encode_array)
    read_request(raw)
    with args.output.open('xb') as f:
        f.write(raw)


if __name__ == '__main__':
    main()
