
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from torchvision.ops import nms
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = Path("models/best_small.pt")

CRACK_CLASS_ID = 0
DEFAULT_IMAGE_SIZE = 960

_model = None


# ============================================================
# MODEL LOADING
# ============================================================

def get_model():
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {MODEL_PATH.resolve()}"
            )

        _model = YOLO(str(MODEL_PATH))

        print("YOLO Model Classes:", _model.names)
        print("Active Inspection Class: Crack (Class ID 0)")

    return _model



# ============================================================
# IMAGE INSPECTION
# ============================================================

# ============================================================
# IMAGE INSPECTION
# ============================================================


def inspect_image(
    image_path,
    output_path,
    confidence=0.25
):
    import cv2
    import numpy as np

    from pathlib import Path
    from PIL import Image, ImageDraw, ImageFont

    model = get_model()

    image_path = Path(image_path)
    output_path = Path(output_path)

    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    original_image = Image.open(image_path).convert("RGB")
    image_array = np.array(original_image)

    image_height, image_width = image_array.shape[:2]

    # --------------------------------------------------------
    # YOLO INFERENCE
    # --------------------------------------------------------

    results = model.predict(
        source=image_array,
        conf=confidence,
        imgsz=DEFAULT_IMAGE_SIZE,
        save=False,
        show=False,
        verbose=False
    )

    result = results[0]

    # --------------------------------------------------------
    # INITIALIZE ANNOTATION
    # --------------------------------------------------------

    annotated_image = image_array.copy()
    detections = []

    names = model.names

    crack_class_ids = [
        class_id
        for class_id, class_name in names.items()
        if "crack" in str(class_name).lower()
    ]

    # --------------------------------------------------------
    # PILLOW ANNOTATION INITIALIZATION
    # --------------------------------------------------------

    annotated_pil = Image.fromarray(annotated_image)
    draw = ImageDraw.Draw(annotated_pil)

    # Adaptive font sizing
    font_size = max(
        18,
        min(42, int(image_width * 0.025))
    )

    # Try commonly available TrueType fonts
    font_candidates = [
        "arial.ttf",
        "DejaVuSans.ttf",
        "LiberationSans-Regular.ttf"
    ]

    font = None

    for font_path in font_candidates:
        try:
            font = ImageFont.truetype(
                font_path,
                font_size
            )
            break
        except OSError:
            continue

    # Fallback if no TrueType font is available
    if font is None:
        font = ImageFont.load_default()

    # Adaptive rectangle thickness
    box_thickness = max(
        3,
        int(image_width * 0.003)
    )

    # Label styling
    label_background = (0, 0, 0)
    label_text_color = (255, 255, 255)

    # Explicit spacing around text
    label_padding_x = max(
        16,
        int(font_size * 0.60)
    )

    label_padding_y = max(
        10,
        int(font_size * 0.40)
    )

    # Gap between label and bounding box
    label_box_gap = 4

    # --------------------------------------------------------
    # PROCESS DETECTIONS WITH NMS
    # --------------------------------------------------------

    if result.boxes is not None and len(result.boxes) > 0:

        boxes = result.boxes.xyxy
        scores = result.boxes.conf
        classes = result.boxes.cls

        # Select crack-class detections only
        crack_indices = [
            idx
            for idx in range(len(result.boxes))
            if int(classes[idx].item()) in crack_class_ids
        ]

        if crack_indices:

            crack_boxes = boxes[crack_indices]
            crack_scores = scores[crack_indices]

            # Suppress overlapping duplicate predictions
            keep_indices = nms(
                crack_boxes,
                crack_scores,
                iou_threshold=0.35
            )

            # ------------------------------------------------
            # DRAW RETAINED DETECTIONS
            # ------------------------------------------------

            for idx in keep_indices:

                original_idx = crack_indices[idx.item()]

                class_id = int(
                    classes[original_idx].item()
                )

                score = float(
                    scores[original_idx].item()
                )

                class_name = names[class_id]

                x1, y1, x2, y2 = map(
                    int,
                    boxes[original_idx].tolist()
                )

                # Clamp coordinates to image dimensions
                x1 = max(0, min(x1, image_width - 1))
                y1 = max(0, min(y1, image_height - 1))
                x2 = max(0, min(x2, image_width - 1))
                y2 = max(0, min(y2, image_height - 1))

                # --------------------------------------------
                # DRAW BOUNDING BOX
                # --------------------------------------------

                for thickness_offset in range(box_thickness):

                    draw.rectangle(
                        [
                            x1 - thickness_offset,
                            y1 - thickness_offset,
                            x2 + thickness_offset,
                            y2 + thickness_offset
                        ],
                        outline=(255, 0, 0)
                    )

                # --------------------------------------------
                # LABEL TEXT
                # --------------------------------------------

                label = f"Crack {score:.1%}"

                text_bbox = draw.textbbox(
                    (0, 0),
                    label,
                    font=font
                )

                text_width = (
                    text_bbox[2] - text_bbox[0]
                )

                text_height = (
                    text_bbox[3] - text_bbox[1]
                )

                # Calculate label dimensions with padding
                label_width = (
                    text_width + label_padding_x * 2
                )

                label_height = (
                    text_height + label_padding_y * 2
                )

                # --------------------------------------------
                # LABEL POSITIONING
                # --------------------------------------------

                # Prefer above bounding box with visible gap
                label_top = (
                    y1 - label_height - label_box_gap
                )

                # If insufficient room above, position below
                if label_top < 0:

                    label_top = (
                        y2 + label_box_gap
                    )

                # If insufficient room below, position inside
                if label_top + label_height > image_height:

                    label_top = max(
                        0,
                        y1 + label_box_gap
                    )

                # Horizontal positioning
                label_left = x1

                # Prevent horizontal clipping
                if label_left + label_width > image_width:

                    label_left = (
                        image_width - label_width
                    )

                label_left = max(
                    0,
                    label_left
                )

                label_right = min(
                    image_width - 1,
                    label_left + label_width
                )

                label_bottom = min(
                    image_height - 1,
                    label_top + label_height
                )

                # --------------------------------------------
                # DRAW LABEL BACKGROUND
                # --------------------------------------------

                draw.rectangle(
                    [
                        label_left,
                        label_top,
                        label_right,
                        label_bottom
                    ],
                    fill=label_background
                )

                # --------------------------------------------
                # DRAW SHARP TRUE-TYPE TEXT
                # --------------------------------------------

                text_x = (
                    label_left
                    + label_padding_x
                    - text_bbox[0]
                )

                text_y = (
                    label_top
                    + label_padding_y
                    - text_bbox[1]
                )

                draw.text(
                    (text_x, text_y),
                    label,
                    font=font,
                    fill=label_text_color
                )

                # --------------------------------------------
                # STORE DETECTION
                # --------------------------------------------

                detections.append({
                    "label": class_name,
                    "confidence": score,
                    "bbox": [x1, y1, x2, y2]
                })

    # --------------------------------------------------------
    # SAVE ANNOTATED IMAGE
    # --------------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    annotated_pil.save(
        output_path,
        format="PNG"
    )

    # --------------------------------------------------------
    # RETURN RESULT
    # --------------------------------------------------------

    return {
        "detections": detections,
        "count": len(detections),
        "annotated_path": str(output_path)
    }


# ============================================================
# VIDEO INSPECTION
# ============================================================

def inspect_video(
    video_path,
    output_path,
    confidence=0.25
):

    model = get_model()

    video_path = Path(video_path)
    output_path = Path(output_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps if fps > 0 else 25,
        (width, height)
    )

    total_frames = 0
    total_crack_detections = 0

    frame_detection_counts = []

    crack_class_ids = [
        class_id
        for class_id, class_name in model.names.items()
        if "crack" in str(class_name).lower()
    ]

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        total_frames += 1

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = model.predict(
            source=rgb_frame,
            conf=confidence,
            imgsz=DEFAULT_IMAGE_SIZE,
            classes=crack_class_ids,
            verbose=False
        )

        result = results[0]

        frame_detections = 0

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls.item())
                score = float(box.conf.item())

                if class_id not in crack_class_ids:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    3
                )

                cv2.putText(
                    frame,
                    f"Crack {score:.1%}",
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA
                )

                frame_detections += 1

        total_crack_detections += frame_detections

        frame_detection_counts.append({
            "frame": total_frames,
            "count": frame_detections
        })

        writer.write(frame)

    cap.release()
    writer.release()

    return {
        "total_frames": total_frames,
        "total_detections": total_crack_detections,
        "frame_detections": frame_detection_counts,
        "annotated_path": str(output_path)
    }
