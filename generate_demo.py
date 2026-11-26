"""Render two known, opposite crossings on a fixed camera."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def generate(path, width=640, height=480):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 25, (width, height))
    if not writer.isOpened():
        raise RuntimeError('No mp4v encoder available')
    try:
        for t in range(150):
            frame = np.full((480, 640, 3), 30, dtype=np.uint8)
            if 20 <= t <= 132:
                for x, y in [(160, int(438 - 3.5 * (t - 20))), (430, int(36 + 3.5 * (t - 20)))]:
                    cv2.rectangle(frame, (x, y), (x + 62, y + 38), (220, 210, 200), -1)
                    cv2.rectangle(frame, (x + 12, y + 7), (x + 50, y + 17), (90, 115, 110), -1)
            writer.write(cv2.resize(frame, (width, height)))
    finally:
        writer.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/synthetic.mp4'))
    args = parser.parse_args()
    generate(args.output)
    print(args.output)
