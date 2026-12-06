"""Read and create Spatial observation batches in the GR00T message format."""
import argparse
import io
from pathlib import Path


def read_request(raw):
    import msgpack
    import numpy as np

    def unpack(obj):
        if '__ndarray_class__' in obj:
            return np.load(io.BytesIO(obj['as_npy']), allow_pickle=False)
        return obj

    request = msgpack.unpackb(raw, object_hook=unpack)
    if not isinstance(request, dict) or not isinstance(request.get('request_id'), str):
        raise ValueError('Expected a GR00T request with a string request_id')
    obs = request.get('observation')
    key = 'annotation.human.action.task_description'
    if not isinstance(obs, dict) or not isinstance(obs.get(key), list):
        raise ValueError(f'Expected observation[{key!r}] to contain the batch of instructions')
    batch = len(obs[key])
    if not batch or not all(isinstance(s, str) and s.strip() for s in obs[key]):
        raise ValueError('Provide a nonempty instruction for each observation')
    for name in ('image', 'wrist_image'):
        image = obs.get('video.' + name)
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (batch, 1, 256, 256, 3):
            raise ValueError(f'video.{name} requires a uint8 array shaped (B, 1, 256, 256, 3)')
    for name in ('x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper'):
        state = obs.get('state.' + name)
        width = 2 if name == 'gripper' else 1
        if (not isinstance(state, np.ndarray) or state.dtype != np.float32
                or state.shape != (batch, 1, width) or not np.isfinite(state).all()):
            raise ValueError(f'state.{name} requires finite float32 values shaped (B, 1, {width})')
    if request.get('options') is not None and not isinstance(request['options'], dict):
        raise ValueError('options must be null or a mapping')
    request.setdefault('options', None)
    return request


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
