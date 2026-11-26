"""CLI wrapper around the recovered MOG2/frame-difference tracking implementation."""
import argparse,time,math,json
from pathlib import Path
from collections import defaultdict,deque
import cv2,numpy as np,imutils
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('video',type=Path)
parser.add_argument('--output',type=Path,default=Path('outputs/annotated.mp4'))
parser.add_argument('--roi',help='JSON polygon [[x,y],...] in original-frame pixels')
parser.add_argument('--line',help='JSON directed line [[x,y],[x,y]] in resized-frame pixels')
parser.add_argument('--line-space', choices=['processed', 'original'], default='processed',
                    help='Coordinate space of a supplied counting line')
parser.add_argument('--summary', type=Path, help='Optional JSON output with counts in both directions')
args=parser.parse_args();VIDEO_PATH=args.video
args.output.parent.mkdir(parents=True,exist_ok=True)
probe=cv2.VideoCapture(str(VIDEO_PATH));ok,frame0=probe.read();probe.release()
if not ok:raise ValueError('Video has no readable first frame')
# Set the output file path for the annotated video
OUTPUT_PATH = "exercise_1_2_Traffic_Laramie_2_annotated.mp4"

# Processing parameters for motion detection and object tracking

# Downscale width for faster processing; set None to keep original resolution
DOWNSCALE_WIDTH     = 960      # This reduces video width to 960 pixels for optimized processing speed

# Kernel size for Gaussian blur used to reduce noise and smooth frames
BLUR_KSIZE          = (5, 5)   # A 5x5 kernel is a common choice to smooth out small noise and prevent false positives in motion detection

# Parameters for Background Subtractor MOG2
MOG2_HISTORY        = 600      # Number of frames used to maintain the background model
MOG2_VAR_THRESHOLD  = 25       # Threshold for determining which pixels belong to the foreground
MOG2_DETECT_SHADOWS = True     # Enable shadow detection to differentiate shadows from moving objects

# Parameters for frame differencing
DIFF_THRESH         = 25       # Pixel intensity difference threshold to identify motion between frames

# Foreground mask threshold
FG_THRESH           = 200      # This sets the minimum area in pixels to qualify as foreground, filtering out small movements

# Minimum contour area to be considered a valid object (e.g., a car)
MIN_CONTOUR_AREA    = 800      # Ensures only significant contours are considered (filtering out small objects)

# Morphological operation iterations for refining foreground mask
OPEN_ITERS          = 2        # Number of iterations for morphological opening (removes small white regions)
DILATE_ITERS        = 2        # Number of iterations for dilation (expands detected foreground areas)

# Tracking parameters for moving objects (cars)
MAX_DISAPPEARED     = 20       # Maximum number of frames an object can disappear before being considered lost
MAX_DISTANCE        = 80       # Maximum distance (in pixels) an object can travel between frames to still be considered the same object

# Toggle drawing of bounding boxes around detected objects
DRAW                = True     # When set to True, bounding boxes will be drawn around detected objects in the video


# Output Path: Indicates the location of the finished annotated video's storage.

# Parameters for processing:

# Downscale Width: Lowers the video resolution to process it more quickly without significantly sacrificing detection quality.

# Blur Kernel: Enhances motion detection accuracy by smoothing the frames to lower noise.

# By optimizing background removal, MOG2 parameters enable the detection of moving items, such as autos, while disregarding static elements.

# Foreground and difference thresholds are essential for differentiating between motion and still elements in the frame.

# Contour & Object Size: By concentrating on contours of a minimum size, this feature eliminates tiny, superfluous movements (such as trees or shadows).

# The binary mask produced by the background subtraction is cleaned up using morphological operations.

# Function to open video using OpenCV
def open_video(path):
    cap = cv2.VideoCapture(str(path))  # Initialize video capture object
    if not cap.isOpened():  # Check if video was opened successfully
        raise RuntimeError(f"Cannot open video: {path}")  # Raise error if video can't be opened
    return cap  # Return video capture object

# Function to read a frame from the video, with optional downscaling
def read_frame(cap, downscale_width=DOWNSCALE_WIDTH):
    ok, frame = cap.read()  # Read a frame from the video
    if not ok: return False, None  # Return False if frame reading fails
    if downscale_width is not None and frame.shape[1] > downscale_width:  # Downscale if required
        frame = imutils.resize(frame, width=downscale_width)  # Resize the frame to the desired width
    return True, frame  # Return True and the frame if successful

# Function to preprocess the frame by converting to grayscale and applying Gaussian blur
def preprocess(frame, roi_mask=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert the frame to grayscale
    gray = cv2.GaussianBlur(gray, BLUR_KSIZE, 0)  # Apply Gaussian blur to reduce noise
    if roi_mask is not None:  # If a region of interest (ROI) mask is provided
        gray = cv2.bitwise_and(gray, gray, mask=roi_mask)  # Apply the mask to the grayscale image
    return gray  # Return the preprocessed frame


# open_video(path): Opens the video file at the given path. If unsuccessful, raises an error. This ensures the video file is valid before processing.

# read_frame(cap, downscale_width): Reads the next frame from the video. Optionally downsizes the frame for quicker processing. Useful for real-time video processing where frame size reduction can optimize performance.

# preprocess(frame, roi_mask): Converts the frame to grayscale and applies Gaussian blur to reduce noise, which is critical for accurate motion detection. Optionally applies a region of interest (ROI) mask, limiting processing to specific areas (useful in traffic monitoring to focus on certain lanes or regions).
# CentroidTracker class for tracking objects across frames using centroids and distance-based matching
class CentroidTracker:
    def __init__(self, max_disappeared=MAX_DISAPPEARED, max_distance=MAX_DISTANCE):
        self.next_id = 1  # Start the object tracking IDs from 1
        self.objects = {}  # Dictionary to store objects as {id: (cx, cy)}, where cx, cy are the object's centroid
        self.disappeared = {}  # Dictionary to track how many frames each object has disappeared for
        self.max_disappeared = max_disappeared  # Maximum allowed frames before an object is removed
        self.max_distance = max_distance  # Maximum allowed distance between objects in consecutive frames

    def update(self, boxes):
        # Compute the centroids of all input bounding boxes (x, y, w, h)
        input_centroids = np.array([(x + w // 2, y + h // 2) for (x, y, w, h) in boxes])

        # If no objects are being tracked, initialize them with the centroids from the current frame
        if len(self.objects) == 0:
            for c in input_centroids:
                self.objects[self.next_id] = c  # Assign a new object ID
                self.disappeared[self.next_id] = 0  # Object just appeared, so mark disappeared as 0
                self.next_id += 1
            return self.objects  # Return the initialized objects

        # Extract object IDs and their centroids from the tracker
        obj_ids = list(self.objects.keys())
        obj_centroids = np.array(list(self.objects.values()))

        # If no centroids are detected in the current frame, update the disappearance counter
        if len(input_centroids) == 0:
            for oid in list(self.objects.keys()):
                self.disappeared[oid] += 1  # Increment the disappearance counter for each object
                if self.disappeared[oid] > self.max_disappeared:
                    # If an object has disappeared for too many frames, remove it from the tracker
                    self.objects.pop(oid, None)
                    self.disappeared.pop(oid, None)
            return self.objects  # Return updated objects

        # Compute the distance matrix between the current and new centroids
        D = np.linalg.norm(obj_centroids[:, None, :] - input_centroids[None, :, :], axis=2)
        rows = D.min(axis=1).argsort()  # Get the sorted row indices based on minimum distances
        cols = D.argmin(axis=1)[rows]  # Get the corresponding column indices based on minimum distances

        used_rows, used_cols = set(), set()  # Keep track of the matched rows and columns
        for r, c in zip(rows, cols):
            if r in used_rows or c in used_cols: continue  # Skip already used rows/columns
            if D[r, c] > self.max_distance: continue  # Skip if the distance is larger than the allowed max_distance
            oid = obj_ids[r]  # Get the object ID corresponding to the row
            self.objects[oid] = input_centroids[c]  # Update the object's centroid
            self.disappeared[oid] = 0  # Reset disappearance counter since the object was matched
            used_rows.add(r); used_cols.add(c)  # Mark the row and column as used

        # For objects that weren't matched, increment their disappearance counter
        for r, oid in enumerate(obj_ids):
            if r not in used_rows:
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    # If an object has disappeared for too many frames, remove it from the tracker
                    self.objects.pop(oid, None)
                    self.disappeared.pop(oid, None)

        # For new objects that weren't matched, assign them new IDs
        for c in range(len(input_centroids)):
            if c not in used_cols:
                self.objects[self.next_id] = input_centroids[c]  # Assign new ID to the new object
                self.disappeared[self.next_id] = 0  # New objects haven't disappeared yet
                self.next_id += 1  # Increment the next ID

        return self.objects  # Return the updated objects with assigned IDs


# Centroids, or the centers of bounding boxes, are used by the CentroidTracker Class to track moving objects across video frames. It gives each object a unique ID, keeps track of how long they've been gone, and updates their locations according to the separation between centroids.
# __init__ Method: Starts the tracker by configuring the maximum movement distance between frames and the maximum disappearance time.
# Method of update:
# Centroid Matching: The algorithm determines the Euclidean distance between the centroids of new and existing objects if the objects are already being tracked. If the new centroids fall within the max_distance, they are assigned to the existing objects.
# For video processing tasks like motion detection and vehicle tracking, this tracker is crucial for maintaining consistent object IDs across frames.

OUTPUT_PATH=str(args.output)
height,width=frame0.shape[:2]
ROI_POLY=json.loads(args.roi) if args.roi else [[0,0],[width-1,0],[width-1,height-1],[0,height-1]]
polygon = np.asarray(ROI_POLY, dtype=float)
if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
    raise ValueError('ROI must contain at least three finite [x, y] points')
# Open the video file and get the FPS
cap = open_video(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)

# Read the first frame to initialize video properties
ok, first_frame = read_frame(cap)
if not ok:
    cap.release()
    raise RuntimeError("Cannot read first frame for sizing.")
h, w = first_frame.shape[:2]

scale = np.array([w / width, h / height])
roi_polygon = np.rint(polygon * scale).astype(np.int32)
roi_mask_proc = np.zeros((h, w), dtype=np.uint8)
cv2.fillPoly(roi_mask_proc, [roi_polygon], 255)
line = np.array(json.loads(args.line) if args.line else [[0, int(h * .65)], [w - 1, int(h * .65)]], dtype=float)
if line.shape != (2, 2) or not np.isfinite(line).all() or np.array_equal(line[0], line[1]):
    raise ValueError('The counting line must have two distinct finite [x, y] endpoints')
if args.line and args.line_space == 'original':
    line *= scale
A, B = line
AB = B - A

def signed_side(point):
    return AB[0] * (point[1] - A[1]) - AB[1] * (point[0] - A[0])

# Initialize video writer for the output video with the specified codec and FPS
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps if fps and fps > 0 else 25.0, (w, h))
if not writer.isOpened():
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps if fps and fps > 0 else 25.0, (w, h))
    assert writer.isOpened(), "Failed to open VideoWriter."

# Initialize background subtractor and tracker
bg = cv2.createBackgroundSubtractorMOG2(
    history=MOG2_HISTORY, varThreshold=MOG2_VAR_THRESHOLD, detectShadows=MOG2_DETECT_SHADOWS
)

# Preprocess the first frame
prev_gray = preprocess(first_frame, roi_mask=roi_mask_proc)
tracker = CentroidTracker()

# Structuring elements for morphological operations
kernel3 = np.ones((3,3), np.uint8)
kernel5 = np.ones((5,5), np.uint8)

# Initialize variables for counting
last_off_line = {}
reverse_count = 0
count_total = 0
counted_ids = set()

frame_idx = 0
t0 = time.time()

# Main loop to process each frame in the video
while True:
    ok, frame = read_frame(cap)
    if not ok:
        break

    gray = preprocess(frame, roi_mask=roi_mask_proc)

    # Apply background subtraction and thresholding
    fg = bg.apply(gray)
    _, fg_th = cv2.threshold(fg, FG_THRESH, 255, cv2.THRESH_BINARY)

    # Frame differencing for motion detection
    diff = cv2.absdiff(gray, prev_gray)
    _, df_th = cv2.threshold(diff, DIFF_THRESH, 255, cv2.THRESH_BINARY)
    prev_gray = gray

    # Combine foreground and frame difference results
    motion = fg_th
    motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, kernel3, iterations=OPEN_ITERS)
    motion = cv2.dilate(motion, kernel5, iterations=DILATE_ITERS)

    # Find contours of moving objects
    cnts, _ = cv2.findContours(motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for c in cnts:
        if cv2.contourArea(c) < MIN_CONTOUR_AREA:
            continue
        x, y, wbox, hbox = cv2.boundingRect(c)
        if not cv2.countNonZero(df_th[y:y + hbox, x:x + wbox]):
            continue
        cx, cy = x + wbox // 2, y + hbox // 2
        if roi_mask_proc[cy, cx] == 0:
            continue
        detections.append((x, y, wbox, hbox))

    # Update the tracker with new detections
    objects = tracker.update(detections)

    # Use consecutive off-line observations so a centroid landing on the line still counts.
    for oid in set(last_off_line) - set(objects):
        last_off_line.pop(oid)
        counted_ids.discard(oid)
    for oid, point in objects.items():
        if tracker.disappeared[oid] or oid in counted_ids:
            continue
        current = np.asarray(point, dtype=float)
        side = signed_side(current)
        if side == 0:
            continue
        previous = last_off_line.get(oid)
        last_off_line[oid] = current
        if previous is None:
            continue
        before = signed_side(previous)
        if before * side >= 0:
            continue
        crossing = previous + (current - previous) * (before / (before - side))
        fraction = np.dot(crossing - A, AB) / np.dot(AB, AB)
        if 0 <= fraction <= 1:
            counted_ids.add(oid)
            if before > 0:
                count_total += 1
            else:
                reverse_count += 1

    # Visualization
    vis = frame.copy()
    if DRAW:
        # Draw ROI and counting line
        cv2.polylines(vis, [roi_polygon], True, (0,255,255), 2)
        cv2.line(vis, tuple(A.astype(int)), tuple(B.astype(int)), (255,0,0), 2)
        # Draw bounding boxes and IDs
        for (x, y, wbox, hbox) in detections:
            cv2.rectangle(vis, (x, y), (x + wbox, y + hbox), (0,255,0), 2)
        for oid, (cx, cy) in objects.items():
            cv2.circle(vis, (int(cx), int(cy)), 3, (0,0,255), -1)
            cv2.putText(vis, f"{oid}", (int(cx)-8, int(cy)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        # Overlay counts and rate (Cars per minute)
        minutes = (frame_idx / (fps if fps and fps > 0 else 25.0)) / 60.0
        cpm = (count_total / minutes) if minutes > 0 else 0.0
        cv2.putText(vis, f"Forward {count_total}  Reverse {reverse_count}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40,220,40), 2)
        if minutes >= 1:
            cv2.putText(vis, f"Cars/min: {cpm:.2f}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40,220,40), 2)

    # Write the frame to the output video
    writer.write(vis if DRAW else frame)
    frame_idx += 1

# Release the video capture and writer
cap.release(); writer.release()
t1 = time.time()
minutes = (frame_idx / (fps if fps and fps > 0 else 25.0)) / 60.0
cpm = (count_total / minutes) if minutes > 0 else 0.0

# Print summary statistics
print(f"Processed {frame_idx} frames in {t1 - t0:.2f}s")
print(f"VIDEO: {Path(VIDEO_PATH).name}")
print(f"Total (City Centre -> Downtown): {count_total}")
print(f"Reverse: {reverse_count}")
if minutes >= 1:
    print(f"Cars/min: {cpm:.3f}")
if args.summary:
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps({"forward": count_total, "reverse": reverse_count,
                                      "frames_processed": frame_idx}, indent=2) + "\n")
print(f"Annotated video saved to: {OUTPUT_PATH}")


# Video Processing: After opening the video, important parameters like the frame size and ROI mask are initialized using the first frame. Frame by frame, the video is processed, and motion is detected using contour detection, frame differencing, and background subtraction.

# Counting Logic: The total count is updated when an object crosses the designated counting line (from City Centre to Downtown), which is determined by tracking the object's centroids.

# Visualization: The number of cars crossing the counting line is shown in the output video, and bounding boxes are drawn around detected objects.

# Output: The processed frames are saved to the output video file, and a summary of the statistics, such as the number of automobiles and the CPM, is printed.
