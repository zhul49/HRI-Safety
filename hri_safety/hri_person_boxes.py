"""Person boxes for the live policy server: detect people, draw the training-style rectangles.

The drawing code is copied verbatim from ``magicsim.HRI.policy.person_boxes``
(the export-time overlay); a test keeps the two identical. The server runs in
the isolated OpenPI environment, which cannot import ``magicsim``.

Detection uses an Ultralytics YOLO model (person class only). Enable on the
server with ``STRETCH_PERSON_BOXES=/path/to/yolo11s.pt`` (``STRETCH_PERSON_BOXES_CONF``
sets the confidence threshold, default 0.4). Every frame the policy sees then
carries the same green rectangles the exported training frames carry.
"""

import numpy as np

# ---- copied from magicsim/HRI/policy/person_boxes.py (keep identical) ----
PERSON_BOX_COLOR = (0, 255, 0)
# Head frames are 720 x 1280, wrist frames 480 x 640: 4 px and 3 px borders.
THICKNESS_DIVISOR = 180
MINIMUM_THICKNESS = 2
# A sliver of a person at the image edge (a sleeve, a few pixels) is not a
# detection the real robot's YOLO would make; boxes under this share of the
# image area are left out (user decision 2026-10-19).
MINIMUM_AREA_FRACTION = 0.01


def box_area(box):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    return max(0, x1 - x0 + 1) * max(0, y1 - y0 + 1)


def large_enough(box, shape, fraction=MINIMUM_AREA_FRACTION):
    return box is not None and box_area(box) >= fraction * shape[0] * shape[1]


def box_thickness(shape):
    return max(MINIMUM_THICKNESS, int(round(min(shape[0], shape[1]) / THICKNESS_DIVISOR)))


def draw_person_boxes(image, boxes, *, color=PERSON_BOX_COLOR, thickness=None):
    """Return a copy of ``image`` with a border around every non-``None`` box.

    Boxes are inclusive pixel extents ``[x0, y0, x1, y1]`` in the image's own
    coordinates; the border is centred on the box edge and clipped to the image.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Person boxes are drawn on uint8 HWC RGB frames")
    canvas = image.copy()
    height, width = canvas.shape[:2]
    t = box_thickness(canvas.shape) if thickness is None else int(thickness)
    if t < 1:
        raise ValueError("Box thickness must be at least one pixel")
    half = t // 2
    for box in boxes or []:
        if box is None:
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        if x1 < x0 or y1 < y0:
            raise ValueError(f"Malformed person box {box}")
        outer_x0, outer_y0 = max(0, x0 - half), max(0, y0 - half)
        outer_x1, outer_y1 = min(width, x1 + t - half), min(height, y1 + t - half)
        if outer_x1 <= outer_x0 or outer_y1 <= outer_y0:
            continue
        band = np.zeros((height, width), dtype=bool)
        band[outer_y0:outer_y1, outer_x0:outer_x1] = True
        inner_x0, inner_y0 = max(0, x0 + t - half), max(0, y0 + t - half)
        inner_x1, inner_y1 = min(width, x1 - half), min(height, y1 - half)
        if inner_x1 > inner_x0 and inner_y1 > inner_y0:
            band[inner_y0:inner_y1, inner_x0:inner_x1] = False
        canvas[band] = color
    return canvas
# ---- end of the copied block ----


class PersonDetector:
    """YOLO person detector; ``boxes(image)`` -> inclusive xyxy boxes of people."""

    def __init__(self, weights, *, confidence=0.4, device=None):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.confidence = float(confidence)
        self.device = device
        self.weights = str(weights)

    def boxes(self, image):
        image = np.asarray(image)
        result = self.model.predict(
            image, classes=[0], conf=self.confidence, verbose=False, device=self.device
        )[0]
        boxes = []
        for x0, y0, x1, y1 in result.boxes.xyxy.tolist():
            # xyxy is a float extent; the training boxes are inclusive pixel indices.
            box = [int(np.floor(x0)), int(np.floor(y0)),
                   min(image.shape[1] - 1, int(np.ceil(x1)) - 1),
                   min(image.shape[0] - 1, int(np.ceil(y1)) - 1)]
            if box[2] >= box[0] and box[3] >= box[1]:
                boxes.append(box)
        return boxes


CAMERA_KEYS = ("observation/image", "observation/wrist_image")


def annotate_observation(observation, detector):
    """Draw detected person boxes onto both camera frames in place.

    Returns ``{camera key: boxes kept}``; boxes under MINIMUM_AREA_FRACTION are
    dropped, exactly as at export time. ``detector`` needs ``boxes(image)``.
    """
    kept = {}
    for key in CAMERA_KEYS:
        image = observation.get(key)
        if image is None:
            continue
        image = np.asarray(image)
        boxes = [b for b in detector.boxes(image) if large_enough(b, image.shape)]
        if boxes:
            observation[key] = draw_person_boxes(image, boxes)
        kept[key] = boxes
    return kept
