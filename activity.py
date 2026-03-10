import cv2
import numpy as np
import argparse
from collections import defaultdict, deque
from ultralytics import YOLO


# ----------------------------
# Activity Classification
# ----------------------------

def classify_activity(sequence, fps=30):

    if len(sequence) < 20:
        return "Analyzing..."

    sequence = np.array(sequence)

    L_SHOULDER = 5
    R_SHOULDER = 6
    L_HIP = 11
    L_ANKLE = 15
    R_ANKLE = 16

    # Body center per frame
    centers = np.mean(sequence[:, :, :2], axis=1)

    # Frame-to-frame displacement
    velocities = np.diff(centers, axis=0)
    vx = velocities[:, 0]
    vy = velocities[:, 1]

    mean_vx = np.mean(np.abs(vx))
    mean_vy = np.mean(np.abs(vy))

    # Ankle vertical velocity
    ankle_y = sequence[:, L_ANKLE, 1]
    ankle_v = np.abs(np.diff(ankle_y))
    mean_ankle_v = np.mean(ankle_v)

    # Body orientation
    shoulder = sequence[-1, L_SHOULDER]
    hip = sequence[-1, L_HIP]

    body_angle = abs(np.arctan2(
        hip[1] - shoulder[1],
        hip[0] - shoulder[0]
    ))

    # Convert to degrees
    body_angle = np.degrees(body_angle)

    # ---------------------------------
    # Improved Decision Logic
    # ---------------------------------

    # PUSH-UP → body almost horizontal (angle near 0 or 180)
    if body_angle < 30 or body_angle > 150:
        if mean_vy < 5:
            return "PUSH-UP"

    # JUMPING → strong vertical body velocity + ankle velocity
    if mean_vy > 5 and mean_ankle_v > 5:
        return "JUMPING"

    # JOGGING → strong horizontal velocity
    if mean_vx > 20:
        return "JOGGING"

    # WALKING → moderate horizontal velocity
    if 5 < mean_vx <= 20:
        return "WALKING"

    # AEROBICS → high total body motion
    # total_motion = np.mean(np.std(sequence[:, :, :2], axis=0))
    # if total_motion > 20:
    #     return "AEROBICS"

    return "WALKING"



# ----------------------------
# Main Function
# ----------------------------

def main(input_video, output_video):

    model = YOLO("/home/pguha6/uma/codes/interns/yolov8x-pose-p6.pt")
    device = 0

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        print("Error opening video")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        output_video,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height)
    )

    keypoint_history = defaultdict(lambda: deque(maxlen=30))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.4,
            imgsz=960,
            device=device,
            verbose=False
        )

        # Safe checks
        if (
            not results
            or results[0].boxes is None
            or results[0].boxes.id is None
            or results[0].keypoints is None
        ):
            out.write(frame)
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        keypoints = results[0].keypoints.xy.cpu().numpy()

        min_len = min(len(boxes), len(track_ids), len(keypoints))

        for i in range(min_len):

            x1, y1, x2, y2 = map(int, boxes[i])
            track_id = track_ids[i]
            kpts = keypoints[i]

            if kpts.shape[0] < 17:
                continue

            keypoint_history[track_id].append(kpts)

            activity = classify_activity(keypoint_history[track_id])

            # Color mapping
            color_map = {
                "PUSH-UP": (0, 0, 255),
                "JUMPING": (255, 0, 0),
                "JOGGING": (0, 165, 255),
                "WALKING": (255, 255, 0),
                # "AEROBICS": (0, 255, 255),
                # "STANDING": (0, 255, 0)
            }

            color = color_map.get(activity, (200, 200, 200))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                frame,
                f"ID:{track_id} {activity}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        out.write(frame)

    cap.release()
    out.release()
    print("Saved:", output_video)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()

    main(args.input, args.output)
 

