import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
import math

VIDEO_PATH = r"./traffic.mp4"
OUTPUT_MP4 = "traffic_output.mp4"
METERS_PER_PIXEL = 0.05
STOP_SPEED_KMH = 2.0
SPEED_SMOOTH_ALPHA = 0.3
LONG_WINDOW = 5
DY_THRESHOLD = 0.5
DEADZONE_PX = 1.0
MAX_TRACK_AGE = 30  # Remove tracks not seen for 30 frames

class TrafficTracker:
    def __init__(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video: {self.width}x{self.height} @ {self.fps:.1f} FPS")
        print("Loading YOLO model...")
        
        self.model = YOLO("yolov8m.pt")
        self.vehicle_classes = [2, 3, 5, 7]
        
        self.tracks = {}
        self.track_last_seen = {}  # Track when each ID was last seen
        self.next_id = 0
        self.track_history = defaultdict(lambda: deque(maxlen=LONG_WINDOW + 5))
        self.smoothed_speed = defaultdict(float)
        self.passed_ids = set()
        self.total_throughput = 0  # Cumulative throughput counter
        
        self.STOP_LINE_Y = int(self.height * 0.95)
        self.QUEUE_ZONE_Y = self.STOP_LINE_Y - 150
        
        # Define the lane polygon for vehicles coming towards camera (moving downward/southbound)
        # Adjust these coordinates to match your specific lane in the video
        self.LANE_POLYGON = np.array([
            (1069, 753), (991, 674), (946, 616), (900, 562), (885, 521), 
            (867, 479), (856, 453), (845, 427), (845, 405), (829, 400), 
            (825, 393), (821, 321), (820, 224), (812, 115), (814, 20), (813, 1)
        ], dtype=np.int32)
        
        # Minimum vertical movement to consider vehicle as moving towards camera
        self.MIN_TOWARD_CAMERA_DY = 0.5  # pixels per frame (positive = moving down/toward camera)
        
        self.STOP_LINES = [
            np.array([(1070, 751), (1187, 751), (1309, 754), (1403, 754), (1554, 760), (1554, 760), (1554, 760)], dtype=np.int32)
        ]
        
    def detect(self, frame):
        """Run YOLOv8 detection."""
        results = self.model(frame, verbose=False, conf=0.15)
        detections = []
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls in zip(boxes, confs, classes):
                if cls in self.vehicle_classes and conf > 0.15:
                    x1, y1, x2, y2 = map(int, box)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    w, h = x2 - x1, y2 - y1
                    detections.append({
                        "bbox": (x1, y1, x2, y2),
                        "center": (cx, cy),
                        "conf": float(conf),
                        "area": w * h
                    })
        
        return detections
    
    def match_detections(self, detections, frame_count):
        """Simple centroid-based matching with track cleanup."""
        matched_detections = {}
        used_dets = set()
        
        # Match existing tracks
        for track_id, track_data in list(self.tracks.items()):
            best_dist = float('inf')
            best_idx = -1
            
            last_pos = self.track_history[track_id][-1] if self.track_history[track_id] else None
            if last_pos is None:
                continue
            
            for i, det in enumerate(detections):
                if i in used_dets:
                    continue
                dist = math.hypot(det["center"][0] - last_pos[0], det["center"][1] - last_pos[1])
                if dist < best_dist and dist < 100:
                    best_dist = dist
                    best_idx = i
            
            if best_idx >= 0:
                matched_detections[track_id] = detections[best_idx]
                used_dets.add(best_idx)
                self.track_last_seen[track_id] = frame_count
        
        # Create new tracks for unmatched detections
        for i, det in enumerate(detections):
            if i not in used_dets:
                track_id = self.next_id
                self.next_id += 1
                matched_detections[track_id] = det
                self.track_last_seen[track_id] = frame_count
        
        # Clean up old tracks
        tracks_to_remove = []
        for track_id in list(self.tracks.keys()):
            if track_id not in matched_detections:
                if frame_count - self.track_last_seen.get(track_id, frame_count) > MAX_TRACK_AGE:
                    tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
            if track_id in self.track_history:
                del self.track_history[track_id]
            if track_id in self.smoothed_speed:
                del self.smoothed_speed[track_id]
            if track_id in self.track_last_seen:
                del self.track_last_seen[track_id]
        
        return matched_detections
    
    def compute_speed(self, track_id):
        """Compute speed in km/h with smoothing."""
        history = list(self.track_history[track_id])
        if len(history) < 2:
            return 0.0
        
        window = history[-LONG_WINDOW:] if len(history) >= LONG_WINDOW else history
        
        distances = []
        for i in range(1, len(window)):
            dx = window[i][0] - window[i-1][0]
            dy = window[i][1] - window[i-1][1]
            dist = math.hypot(dx, dy)
            distances.append(dist)
        
        if not distances:
            return 0.0
        
        avg_dist = np.mean(distances)
        if avg_dist < DEADZONE_PX:
            avg_dist = 0.0
        
        speed = avg_dist * self.fps * METERS_PER_PIXEL * 3.6
        
        old_speed = self.smoothed_speed.get(track_id, speed)
        new_speed = old_speed * (1 - SPEED_SMOOTH_ALPHA) + speed * SPEED_SMOOTH_ALPHA
        self.smoothed_speed[track_id] = new_speed
        
        return new_speed
    
    def is_moving_toward_camera(self, track_id):
        """Check if vehicle is moving towards camera (downward in frame)."""
        history = list(self.track_history[track_id])
        if len(history) < 2:  # Only need 2 points minimum
            return True  # Allow new tracks through
        
        # Calculate average vertical movement over last few frames
        dy_values = []
        for i in range(max(1, len(history) - 5), len(history)):
            dy = history[i][1] - history[i-1][1]
            dy_values.append(dy)
        
        avg_dy = np.mean(dy_values) if dy_values else 0
        
        # More lenient: allow slight upward motion (negative dy) due to tracking jitter
        # Positive dy means moving down (toward camera)
        return avg_dy > -2.0  # Allow up to 2 pixels upward motion per frame
    
    def is_in_lane(self, point):
        """Check if point is inside lane polygon."""
        return cv2.pointPolygonTest(self.LANE_POLYGON, point, False) >= 0
    
    def process(self, save_mp4=True, visualize=True):
        """Main processing loop."""
        writer = None
        if save_mp4:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(OUTPUT_MP4, fourcc, self.fps, (self.width, self.height))
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect and match
                detections = self.detect(frame)
                matched = self.match_detections(detections, frame_count)
                
                # Update tracks
                for track_id, det in matched.items():
                    self.track_history[track_id].append(det["center"])
                    self.tracks[track_id] = det
                
                # Filter for vehicles in the specific lane AND moving towards camera
                lane_tracks = {}
                debug_info = {"in_lane": 0, "moving_correct": 0, "both": 0}
                
                for track_id, det in matched.items():
                    cx, cy = det["center"]
                    
                    # Check if vehicle is in the defined lane polygon
                    in_lane = self.is_in_lane((cx, cy))
                    if in_lane:
                        debug_info["in_lane"] += 1
                    
                    # Check if vehicle is moving towards camera (downward)
                    moving_toward = self.is_moving_toward_camera(track_id)
                    if moving_toward:
                        debug_info["moving_correct"] += 1
                    
                    if in_lane and moving_toward:
                        lane_tracks[track_id] = det
                        debug_info["both"] += 1
                
                # Use lane_tracks instead of all matched tracks
                southbound_tracks = lane_tracks
                
                # Debug: Print filtering info with detailed breakdown
                if frame_count % 30 == 0:
                    print(f"Frame {frame_count}: Detected={len(detections)}, Matched={len(matched)}, "
                          f"InLane={debug_info['in_lane']}, MovingToward={debug_info['moving_correct']}, "
                          f"Both={len(southbound_tracks)}, Throughput={self.total_throughput}")
                
                # Calculate metrics
                speeds = []
                queue_count = 0
                stopped_count = 0
                current_frame_throughput = 0
                
                # Draw reference lines - make them more visible
                cv2.line(frame, (0, self.STOP_LINE_Y), (self.width, self.STOP_LINE_Y), (0, 0, 255), 3)
                cv2.rectangle(frame, (0, self.QUEUE_ZONE_Y), (self.width, self.STOP_LINE_Y), (0, 255, 255), 2)
                
                # Draw lane polygon to visualize the tracked area
                cv2.polylines(frame, [self.LANE_POLYGON], False, (0, 200, 255), 3)
                
                # Draw all detections with light color (for reference)
                for track_id, det in matched.items():
                    if track_id not in southbound_tracks:
                        x1, y1, x2, y2 = det["bbox"]
                        cx, cy = det["center"]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)
                        
                        # Show why vehicle is not tracked
                        in_lane = self.is_in_lane((cx, cy))
                        moving_toward = self.is_moving_toward_camera(track_id)
                        
                        if not in_lane:
                            cv2.putText(frame, "OUT", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100,100,100), 1)
                        elif not moving_toward:
                            cv2.putText(frame, "AWAY", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100,100,100), 1)
                
                for i, stop_line in enumerate(self.STOP_LINES):
                    cv2.polylines(frame, [stop_line], False, (0, 0, 255), 4)
                    mid_point = stop_line[len(stop_line)//2]
                    cv2.putText(frame, f"Stop Line {i+1}", (mid_point[0]-50, mid_point[1]-15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Process each track
                for track_id, det in southbound_tracks.items():
                    x1, y1, x2, y2 = det["bbox"]
                    cx, cy = det["center"]
                    
                    # Compute speed only if we have enough history
                    if len(self.track_history[track_id]) >= 2:
                        speed = self.compute_speed(track_id)
                        speeds.append(speed)
                    else:
                        speed = 0.0
                    
                    # Draw bounding box and info
                    color = (255, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"ID:{track_id} {speed:.1f}km/h", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Draw trajectory
                    history = list(self.track_history[track_id])
                    for i in range(1, len(history)):
                        cv2.line(frame, history[i-1], history[i], (0, 255, 0), 2)
                    
                    # Count stopped vehicles
                    if speed < STOP_SPEED_KMH and len(self.track_history[track_id]) >= 3:
                        stopped_count += 1
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 3)
                        cv2.putText(frame, "STOPPED", (x1, y2 + 15),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                    
                    # Count vehicles in queue zone
                    if self.QUEUE_ZONE_Y <= cy <= self.STOP_LINE_Y:
                        queue_count += 1
                        cv2.putText(frame, "QUEUE", (x1, y2 + 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                    
                    # Check if vehicle crossed stop line (throughput)
                    if cy > self.STOP_LINE_Y and track_id not in self.passed_ids:
                        self.passed_ids.add(track_id)
                        self.total_throughput += 1
                        current_frame_throughput += 1
                        print(f"Frame {frame_count}: Vehicle ID {track_id} crossed stop line! Total throughput: {self.total_throughput}")
                        cv2.circle(frame, (cx, cy), 15, (0, 255, 0), 3)
                
                # Calculate average speed
                avg_speed = np.mean(speeds) if speeds else 0.0
                
                # Display metrics
                text_lines = [
                    f"Frame: {frame_count}",
                    f"Total Detected: {len(detections)}",
                    f"All Tracked: {len(matched)}",
                    f"In Lane (Toward Camera): {len(southbound_tracks)}",
                    f"Avg Speed: {avg_speed:.1f} km/h",
                    f"Stopped: {stopped_count}",
                    f"Queue: {queue_count}",
                    f"Throughput: {self.total_throughput}"
                ]
                
                y_offset = 30
                for line in text_lines:
                    cv2.putText(frame, line, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (255, 255, 255), 2)
                    y_offset += 28
                
                if visualize:
                    cv2.imshow("Traffic Tracker", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                if writer:
                    writer.write(frame)
                
                if frame_count % 100 == 0:
                    print(f"Frame {frame_count}: detected {len(detections)} objects, {len(southbound_tracks)} in lane, throughput: {self.total_throughput}")
        
        finally:
            self.cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            print(f"Done! Saved to {OUTPUT_MP4}")
            print(f"Final Statistics:")
            print(f"  Total Throughput: {self.total_throughput}")
            print(f"  Total Tracks Created: {self.next_id}")

if __name__ == "__main__":
    tracker = TrafficTracker(VIDEO_PATH)
    tracker.process(save_mp4=True, visualize=True)