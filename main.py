import cv2
import numpy as np
import os


# Class to represent a single tracked vehicle/blob

class TrackedObject:
    def __init__(self, object_id, centroid):
        self.id = object_id              # Unique ID for the object
        self.centroid = centroid        # Current (x, y) position
        self.counted = False            # Has this vehicle already been counted?
        self.frames_since_seen = 0      # How many frames since last detection
        self.bbox = None                # Current bounding box (x, y, w, h)
        self.trail = [centroid]         # History of centroid positions
        self.zone_hits = 0              # Number of frames spent in counting region


# Main Solution Class (Hackathon Interface)

class Solution:
    def __init__(self):
        # Background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, detectShadows=False
        )

        # Morphological kernel for noise removal
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        # Dictionary of currently tracked objects: {id: TrackedObject}
        self.tracked_objects = {}

        # ID counter for new objects
        self.next_object_id = 0

        # (y_min, y_max) of the counting region
        self.count_zone = None

        # Total vehicle count
        self.vehicle_count = 0

        # Video writer for annotated output
        self.writer = None

        # Frame height (used for adaptive filtering)
        self.frame_height = 480


    
    # Preprocess frame: grayscale + blur to reduce noise
    
    def preprocess(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        return blur


    
    # Foreground detection using background subtraction
    
    def detect_foreground(self, frame):
        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame)

        # Binary threshold to remove weak shadows/noise
        _, thresh = cv2.threshold(fg_mask, 165, 255, cv2.THRESH_BINARY)

        # Morphological operations to clean mask:
        # Close -> Fill gaps inside blobs
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        # Open -> Remove small noise
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, self.kernel, iterations=2)

        return opened


    
    # Extract and filter contours (candidate vehicles)
   
    def find_contours(self, mask, height):
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        filtered = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)

            # Adaptive minimum area:
            # Allow smaller blobs for distant vehicles near top of frame
            y_center = y + h // 2
            min_area = 300 if y_center < height * 0.3 else 700

            # Area filtering (removes noise and very large shadows)
            if area < min_area or area > 15000:
                continue

            # Aspect ratio filtering (remove thin pedestrians/shadows)
            aspect_ratio = w / float(h)
            if aspect_ratio < 0.3 or aspect_ratio > 3.8 or w < 20:
                continue

            filtered.append(cnt)

        return filtered


  
    # Compute centroid of a contour
    
    def get_centroid(self, cnt):
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            return None
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return (cx, cy)



    # Check if a point lies inside the counting region
    
    def in_region(self, y):
        return self.count_zone[0] <= y <= self.count_zone[1]


    # ============================================================
    # Update tracking: match detections to existing objects
    # ============================================================
    def update_tracks(self, centroids_bboxes):
        updated_ids = set()

        # Try to match each detected centroid to an existing object
        for centroid, bbox in centroids_bboxes:
            matched_id = None

            for obj_id, obj in self.tracked_objects.items():
                dist = np.linalg.norm(np.array(obj.centroid) - np.array(centroid))
                if dist < 40:  # Distance threshold for matching
                    matched_id = obj_id
                    break

            if matched_id is not None:
                # Existing object matched
                obj = self.tracked_objects[matched_id]
                obj.trail.append(centroid)

                # Smooth centroid using last 3 positions
                if len(obj.trail) >= 3:
                    pts = np.array(obj.trail[-3:])
                    smoothed = np.mean(pts, axis=0).astype(int)
                    obj.centroid = tuple(smoothed)
                else:
                    obj.centroid = centroid

                obj.bbox = bbox
                obj.frames_since_seen = 0
                updated_ids.add(matched_id)

                # Check whether this object should be counted
                self.check_region_passage(obj)

            else:
                # New object detected
                obj = TrackedObject(self.next_object_id, centroid)
                obj.bbox = bbox
                self.tracked_objects[self.next_object_id] = obj
                self.next_object_id += 1

        # Remove objects that have disappeared for too long
        for obj_id in list(self.tracked_objects.keys()):
            if obj_id not in updated_ids:
                self.tracked_objects[obj_id].frames_since_seen += 1
                if self.tracked_objects[obj_id].frames_since_seen > 20:
                    del self.tracked_objects[obj_id]


    # ============================================================
    # Region-based counting logic
    # ============================================================
    def check_region_passage(self, obj):
        """
        A vehicle is counted when:
        1. It appears inside the counting region for multiple frames
        2. It shows strong upward motion
        3. It has not already been counted
        """
        if obj.counted or len(obj.trail) < 3:
            return

        # Count how many frames the object stays inside the region
        if self.in_region(obj.centroid[1]):
            obj.zone_hits += 1

        # Only count if the object persisted inside the region
        if obj.zone_hits >= 3:
            # Compute net vertical movement
            dy = obj.trail[0][1] - obj.trail[-1][1]

            # Must move upward significantly to be considered a vehicle
            if dy > 20:
                obj.counted = True
                self.vehicle_count += 1


    # ============================================================
    # Main entry function required by hackathon
    # ============================================================
    def forward(self, video_path: str) -> int:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0

        # Create output directory
        os.makedirs("output", exist_ok=True)
        out_filename = os.path.basename(video_path).rsplit(".", 1)[0] + "_annotated.avi"
        out_path = os.path.join("output", out_filename)

        # Video writer setup
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_height = height

        self.writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        # Define counting region: 10% to 40% of frame height
        self.count_zone = (int(height * 0.10), int(height * 0.40))

        # ========================================================
        # Frame-by-frame processing
        # ========================================================
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Preprocessing
            processed = self.preprocess(frame)

            # Foreground extraction
            mask = self.detect_foreground(processed)

            # Contour detection and filtering
            contours = self.find_contours(mask, height)

            # Collect centroids and bounding boxes
            centroids_bboxes = []
            for cnt in contours:
                centroid = self.get_centroid(cnt)
                if centroid is not None:
                    x, y, w, h = cv2.boundingRect(cnt)
                    centroids_bboxes.append((centroid, (x, y, w, h)))

            # Update object tracking
            self.update_tracks(centroids_bboxes)

            # ====================================================
            # Visualization: bounding boxes, trails, count
            # ====================================================
            for obj in self.tracked_objects.values():
                if obj.bbox:
                    x, y, w, h = obj.bbox
                    color = (0, 255, 0) if not obj.counted else (0, 0, 255)

                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, f"ID {obj.id}", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    # Draw trajectory
                    for i in range(1, len(obj.trail)):
                        if obj.trail[i - 1] and obj.trail[i]:
                            cv2.line(frame, obj.trail[i - 1], obj.trail[i], color, 1)

            # Draw counting region
            cv2.rectangle(frame,
                          (0, self.count_zone[0]),
                          (width, self.count_zone[1]),
                          (255, 0, 0), 2)

            # Draw vehicle count
            cv2.putText(frame, f"Count: {self.vehicle_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Save annotated frame
            self.writer.write(frame)

        # ========================================================
        # Cleanup
        # ========================================================
        cap.release()
        self.writer.release()
        return self.vehicle_count

if __name__ == "__main__":
    import os

    video_dir = "test_videos"
    if not os.path.exists(video_dir):
        print(f"Folder '{video_dir}' not found.")
    else:
        for file in os.listdir(video_dir):
            if file.endswith(".avi") or file.endswith(".mp4"):
                video_path = os.path.join(video_dir, file)
                sol = Solution()
                count = sol.forward(video_path)
                print(f"{file}: {count} vehicles")


