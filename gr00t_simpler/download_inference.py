"""Download SACQ weights and a Google Robot observation."""
import argparse
import json
from pathlib import Path

from gr00t_libero.download_inference import materialize


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--bits', required=True, choices=('1.5', '2'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--local-model', type=Path)
    parser.add_argument('--local-processor', type=Path)
    args = parser.parse_args()
    rate = args.bits.replace('.', 'p')
    preset = Path(__file__).with_name('presets') / f'inference_simpler_google_w{rate}.json'
    materialize(json.loads(preset.read_text()), args.output, local_model=args.local_model,
                local_processor=args.local_processor)


if __name__ == '__main__':
    main()
