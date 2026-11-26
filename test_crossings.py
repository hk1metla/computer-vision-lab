"""Exercise the video CLI, including resizing and finite line endpoints."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from generate_demo import generate

class CrossingTests(unittest.TestCase):
    def test_two_directions_and_line_endpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / 'input.mp4'
            generate(clip, width=1280, height=960)
            for end_x, counts in [(1278, (1, 1)), (600, (1, 0)), (140, (0, 0))]:
                with self.subTest(end_x=end_x):
                    summary = root / 'counts.json'
                    subprocess.run([sys.executable, str(Path(__file__).with_name('track_video.py')), str(clip),
                                    '--line-space', 'original', '--line', json.dumps([[0, 600], [end_x, 600]]),
                                    '--roi', '[[0,0],[1278,0],[1278,958],[0,958]]',
                                    '--output', str(root / 'clip.mp4'), '--summary', str(summary)],
                                   check=True, stdout=subprocess.DEVNULL)
                    result = json.loads(summary.read_text())
                    self.assertEqual((result['forward'], result['reverse']), counts)

if __name__ == '__main__':
    unittest.main()
