![Computer Vision Lab](assets/banner.svg)

# Computer Vision Lab

Classical video motion analysis with **MOG2 background subtraction, frame differencing, morphology and centroid tracking**.

**Python · OpenCV · NumPy · video analytics**

## Included projects

| Project | Output |
| --- | --- |
| Motion tracking notebook | Foreground masks, tracked object IDs and annotated video |
| Directional counting notebook | Line-crossing events and a rate estimate |
| Local video runner | The recovered directional pipeline with explicit input/output paths |
| Synthetic fixture generator | A short artificial motion video for software checks |

## Run a local demonstration

```bash
python -m pip install -r requirements.txt
python generate_demo.py
python track_video.py outputs/synthetic.mp4 --output outputs/annotated.mp4
```

For your own video:

```bash
python track_video.py path/to/video.mp4 --output outputs/annotated.mp4 \
  --roi '[[130,420],[910,420],[950,520],[90,520]]' \
  --line '[[200,470],[900,470]]'
```

ROI coordinates use the original frame; counting-line coordinates use the resized processing frame (maximum width 960). The default ROI covers the whole frame and the default line is horizontal at 65% height. Line endpoint order determines the counted direction. Supply scene-specific coordinates before interpreting counts.

The notebooks retain their Colab upload workflow. Install dependencies and provide input videos; original traffic footage and saved outputs are not redistributed.

## Pipeline and engineering decisions

Grayscale conversion and Gaussian smoothing precede MOG2 and frame differencing. Binary masks are intersected, opened and dilated, then contours become bounding boxes. Distance-based association maintains centroid IDs. Crossing the signed side of a directed line produces the count.

The maintained runner fixes a directional check that previously projected motion along the counting line. A crossing is a change of side, including motion perpendicular to that line. The original notebooks remain as recovered source references.

## Verification and limits

The CLI read a generated video, processed **149 frames** and wrote a readable annotated MP4. This is an execution check; the synthetic fixture produced zero counts with the recovered thresholds. It does not validate traffic-count accuracy.

These are foreground-blob trackers, not trained vehicle classifiers. Shadows, camera shake, occlusion, object merging, scene calibration and track fragmentation can change counts. A useful next step is manually labelled crossing events and precision/recall by scene, with tracking association and line-crossing checks tested separately.


## Source and maintenance

Recovered implementations from Shahzaib Naeem’s project backups, maintained for public review. See [SOURCES.md](SOURCES.md) for origins, third-party components and preparation changes. Run records describe software checks, not independently validated research outcomes.
