import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import datetime

# Initialize YOLOv8 model (assuming 'yolov8n.pt' or your custom weights)
model = YOLO('yolov8n.pt')  # change to your weights if needed

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30)

# List of RTSP URLs (start with one)
rtsp_streams = [
    "rtsp://username:password@camera-ip-address:554/stream1"  # Replace with your RTSP URL
]

# Video writers dict to save output video per stream
video_writers = {}

# OpenCV window names per stream
window_names = []

# Function to convert YOLO output to bbox in xyxy format and filter 'bag' class
def yolo_to_bbox(results):
    detections = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            # Assuming 'bag' class id is known - YOLOv8 COCO default class ids do NOT have 'bag'
            # So you may need to retrain or map accordingly.
            # For example, if class id 27 is 'backpack' (closest to bag), filter that:
            if cls == 27:  # example for 'backpack' class from COCO
                xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                conf = box.conf[0].cpu().numpy()
                detections.append(([xyxy[0], xyxy[1], xyxy[2], xyxy[3]], conf, 'bag'))
    return detections

def main():
    caps = []
    for i, stream in enumerate(rtsp_streams):
        cap = cv2.VideoCapture(stream)
        if not cap.isOpened():
            print(f"Failed to open stream {stream}")
            continue
        caps.append(cap)
        window_names.append(f"Camera {i+1}")
        # Setup video writer to save output (mp4, 20 FPS, frame size from cap)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_filename = f"output_camera_{i+1}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        video_writers[i] = cv2.VideoWriter(out_filename, fourcc, 20, (width, height))

    if not caps:
        print("No valid video streams available. Exiting.")
        return

    print("Starting processing. Press 'q' to quit.")

    while True:
        for i, cap in enumerate(caps):
            ret, frame = cap.read()
            if not ret:
                print(f"Stream {i+1} ended or failed.")
                continue

            # YOLO detection
            results = model(frame)[0]  # predict on frame

            # Extract bag detections for tracking
            detections = yolo_to_bbox([results])

            # Format detections for DeepSORT: list of [x1,y1,x2,y2,confidence,class_name]
            dets_for_tracker = []
            for bbox, conf, cls_name in detections:
                dets_for_tracker.append([bbox[0], bbox[1], bbox[2], bbox[3], conf, cls_name])

            # Update tracker
            tracks = tracker.update_tracks(dets_for_tracker, frame=frame)

            # Draw tracked boxes & IDs
            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = track.track_id
                ltrb = track.to_ltrb()  # left, top, right, bottom
                l, t, r, b = map(int, ltrb)
                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                cv2.putText(frame, f"ID {track_id}", (l, t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

            # Show frame
            cv2.imshow(window_names[i], frame)

            # Save output video
            video_writers[i].write(frame)

        # Break on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    for cap in caps:
        cap.release()
    for writer in video_writers.values():
        writer.release()
    cv2.destroyAllWindows()
    print("Processing stopped.")

if __name__ == "__main__":
    main()

