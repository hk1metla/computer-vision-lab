# Directional video tracking

This OpenCV pipeline tracks moving foreground regions from a fixed camera. It associates centroids across frames, then counts tracks crossing a finite line segment in each direction. The bundled generator draws two objects moving in opposite directions. Both cross the line once.

![Annotated synthetic clip with bounding boxes, track IDs and forward and reverse counts](assets/crossings.jpg)

## Reproduce the two crossings

```bash
python -m pip install -r requirements.txt
python generate_demo.py
python track_video.py outputs/synthetic.mp4 --output outputs/annotated.mp4 --summary outputs/counts.json
python -m unittest test_crossings -v
```

The reference clip processes 149 frames after the initial sizing frame. Its JSON summary reports **1 forward and 1 reverse**. The test also runs a 1280-pixel-wide clip and shortens the line: only one crossing remains, then zero when both tracks miss the segment.

## Run on another video

```bash
python track_video.py input.mp4 --line-space original --line '[[100,350],[880,350]]' --output outputs/tracked.mp4
```

Provide an optional polygon with `--roi '[[20,50],[900,50],[900,580],[20,580]]'` in original-frame pixels. `--line-space original` lets you mark the line on that same frame. The historical default for an explicitly supplied line is processed-frame pixels. Forward means the track crosses from the positive to the negative side of the directed segment. Each ID can contribute one crossing.

## Method and limits

MOG2 estimates foreground extent. Frame differences gate moving components. Morphology cleans the foreground before centroid tracking. The same scaled polygon supplies both the detection mask and its drawn outline.

These tests check counting geometry in controlled footage. Shadows, camera motion and occlusion can merge or split tracks. Real-road precision and recall require labelled crossings from each deployment scene. Earlier notebook experiments and source history are documented in [SOURCES.md](SOURCES.md).
