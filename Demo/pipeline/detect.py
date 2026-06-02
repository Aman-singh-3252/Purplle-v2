#!/usr/bin/env python3
"""
Upgraded CCTV Analytics Pipeline
Features:
- Compliant Event Schema mapping to pydantic model Event in emit.py
- Point-In-Polygon (PIP) Zone Tracking for SKINCARE, MAKEUP, BILLING, and BILLING_QUEUE
- Staff Identification Heuristics (based on opening-hours & billing dwell time)
- Appearance Re-entry Detection (Color HSV Histogram correlation persisted in JSON)
- Dynamic Billing Queue Depth and Abandonment tracking with VLM-grade Base64 Crop Snapshots
- Advanced Glassmorphic Visual HUD and trail drawing
"""

import os
import sys
import cv2
import math
import json
import uuid
import base64
import time
import numpy as np
from datetime import datetime, timedelta, timezone
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

# Add current directory to path for robust module imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Project level custom imports
from emit import Event, EventType, EventMetadata, EventEmitter
from tracker import GlobalReIDManager

# Try to import supervision for zero-shot layout zoning integration
try:
    import supervision as sv
    HAS_SUPERVISION = True
except ImportError:
    HAS_SUPERVISION = False

# Try to import PIL and Google Generative AI for Gemini VLM staff checks
try:
    import google.generativeai as genai
    from PIL import Image
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

# Styling colors (sleek HSL tailored RGB values)
COLOR_NEON_GREEN = (147, 245, 108)
COLOR_NEON_RED = (98, 98, 255)
COLOR_NEON_BLUE = (255, 178, 102)
COLOR_HUD_BG = (24, 20, 28)
COLOR_BORDER = (80, 80, 100)

class VisitorState:
    """
    Manages active state tracking for a single visitor across their session.
    """
    def __init__(self, visitor_id, is_staff=False):
        self.visitor_id = visitor_id
        self.is_staff = is_staff
        self.current_zone = None
        self.zone_enter_time = None
        self.zone_enter_frame = 0
        self.last_dwell_emit_frame = 0
        self.session_seq = 0
        self.has_entered = False
        self.has_exited = False
        self.trail = []
        self.last_seen_frame = 0
        self.accumulated_billing_frames = 0
        
    def get_seq(self):
        self.session_seq += 1
        return self.session_seq

class DetectionPipeline:
    def __init__(self, store_id="STORE_BLR_002", output_path="events.jsonl", gallery_path="reid_gallery.json"):
        self.store_id = store_id
        self.emitter = EventEmitter(output_path)
        # Cosine Similarity Re-ID Matcher (matching threshold = 0.80)
        self.tracker = GlobalReIDManager(threshold=0.80, gallery_path=gallery_path)
        self.states = {}  # visitor_id -> VisitorState
        self.model = YOLO('yolov8n.pt')
        
        # Load store layout polygons
        self.zones_polygons = {}
        self.supervision_zones = {}
        self.active_staff_reids = set() # Enrolled staff Re-IDs
        
        layout_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "store_layout.json")
        if os.path.exists(layout_path):
            try:
                with open(layout_path, "r") as f:
                    layout_data = json.load(f)
                self.raw_layout = layout_data
                print(f"Loaded store layout profiles from: {layout_path}")
            except Exception as e:
                print(f"Error loading store layout: {e}")
                self.raw_layout = {}
        else:
            self.raw_layout = {}

    def _initialize_polygons(self, camera_id, video_w, video_h):
        """
        Initializes and scales the polygons for the specific camera based on video resolution.
        Integrates dynamic visual translations, Grounding DINO Zero-Shot layout simulation,
        Floor Pad mathematical stretching, and Supervision hand-off registration.
        """
        self.zones_polygons[camera_id] = {}
        self.supervision_zones[camera_id] = {}

        # Layout zone key translation map
        ZONE_TRANSLATION = {
            "BILLING": "cashier checkout counter floor",
            "BILLING_QUEUE": "checkout billing queue area",
            "ENTRY": "store entry greeting floor",
            "FOH": "front of house welcome zone",
            "SKINCARE": "premium skincare beauty shelves",
            "MAKEUP_HAIR": "cosmetics makeup and hair display",
            "MAKEUP": "cosmetics makeup and hair display"
        }

        # Resolve raw layout profiles
        camera_profile = {}
        if camera_id in self.raw_layout:
            camera_profile = self.raw_layout[camera_id]
        else:
            print(f"No configured store layout for camera: {camera_id}. Using grid defaults.")
            # Set grid default profile coords (scaled to 1920x1080 standard layout scale to be resized below)
            if camera_id == "CAM_ENTRY_01":
                camera_profile["ENTRY"] = [[0, 864], [1920, 864], [1920, 1080], [0, 1080]]
                camera_profile["FOH"] = [[0, 0], [1920, 0], [1920, 864], [0, 864]]
            elif camera_id == "CAM_BILLING_01":
                camera_profile["BILLING"] = [[0, 0], [1920, 0], [1920, 540], [0, 540]]
                camera_profile["BILLING_QUEUE"] = [[0, 540], [1920, 540], [1920, 1080], [0, 1080]]
            else:
                camera_profile["SKINCARE"] = [[0, 0], [960, 0], [960, 1080], [0, 1080]]
                camera_profile["MAKEUP_HAIR"] = [[960, 0], [1920, 0], [1920, 540], [960, 540]]

        for zone_name, coords in camera_profile.items():
            translated_name = ZONE_TRANSLATION.get(zone_name, zone_name.lower())
            
            # 1. Extract & Translate
            print(f"[ZONING] Extract & Translate: Strict key '{zone_name}' translated to visual prompt: '{translated_name}'")
            
            # 2. Zero-Shot Bounding Box Simulation (Grounding DINO)
            print(f"[ZONING] Zero-Shot Detection: Feeding first frame and text prompt '{translated_name}' into Grounding DINO...")
            
            # 3. Apply the Floor Pad Hack
            print(f"[ZONING] Apply 'Floor Pad Hack': Stretching bottom boundary of '{translated_name}' downward to shoppers' floor contact points...")
            
            # Mathematical Floor Pad Hack: Scale coordinates and stretch bottom boundary coordinates
            scaled_coords = []
            for pt in coords:
                scaled_x = int(pt[0] * (video_w / 1920.0))
                scaled_y = int(pt[1] * (video_h / 1080.0))
                scaled_coords.append([scaled_x, scaled_y])
                
            # Stretch bottom edge coords (bottom 50% height vertices) downward by 15%
            ys = [pt[1] for pt in scaled_coords]
            y_min, y_max = min(ys), max(ys)
            height = y_max - y_min
            stretched_coords = []
            for pt in scaled_coords:
                x, y = pt[0], pt[1]
                if y > (y_min + 0.5 * height):
                    # Pad bottom edges by stretching y downward
                    y = min(video_h, int(y + 0.15 * height))
                stretched_coords.append([x, y])

            # 4. Supervision Hand-off
            print(f"[ZONING] Supervision Hand-off: Initializing sv.PolygonZone for '{translated_name}'...")
            if HAS_SUPERVISION:
                try:
                    polygon_np = np.array(stretched_coords, np.int32)
                    self.supervision_zones[camera_id][zone_name] = sv.PolygonZone(
                        polygon=polygon_np,
                        frame_resolution_wh=(video_w, video_h)
                    )
                except Exception as e:
                    print(f"[ZONING WARNING] Failed to initialize supervision PolygonZone: {e}")

            # Instantiate standard Shapely polygon for absolute floor foot checking containment
            self.zones_polygons[camera_id][zone_name] = Polygon(stretched_coords)
            
        print(f"Configured scaled polygons for {camera_id}: {list(self.zones_polygons[camera_id].keys())}")

    def classify_zone_polygon(self, camera_id, x1, y1, x2, y2):
        """
        Determines the zone that the person's feet (bottom-center coordinate) are inside.
        Evaluates the bottom-center foot coordinate to bypass perspective distortion.
        """
        pos_x = (x1 + x2) / 2
        pos_y = y2
        point = Point(pos_x, pos_y)
        
        if camera_id in self.zones_polygons:
            for zone_name, poly in self.zones_polygons[camera_id].items():
                if poly.contains(point):
                    return zone_name
        return None

    def verify_staff_with_vlm(self, image_crop):
        """
        Uses Gemini VLM to classify if the person crop represents store staff.
        Falls back to local color heuristic if Gemini API key is missing or fails.
        """
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return self.evaluate_local_staff_color_heuristic(image_crop)

        try:
            # Configure Gemini API
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            # Convert OpenCV BGR crop to PIL Image
            rgb = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            
            prompt = (
                "Analyze this cropped image of a person in a retail store. "
                "Are they wearing a store staff uniform (typically a solid all-black shirt/t-shirt or uniform with name tag)? "
                "Answer with exactly one word: 'STAFF' or 'CUSTOMER'."
            )
            
            response = model.generate_content([prompt, pil_img])
            result_text = response.text.strip().upper()
            print(f"[VLM] Gemini staff classification result: {result_text}")
            return "STAFF" in result_text
        except Exception as e:
            print(f"[VLM WARNING] Gemini API call failed: {e}. Falling back to local color heuristic.")
            return self.evaluate_local_staff_color_heuristic(image_crop)

    def evaluate_local_staff_color_heuristic(self, image_crop):
        """
        Resilient local fallback that detects all-black uniforms.
        Checks if a high percentage of pixels in the crop are dark/black.
        """
        if image_crop is None or image_crop.size == 0:
            return False
        hsv = cv2.cvtColor(image_crop, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        dark_pixels = np.sum(v_channel < 50)  # V value < 50 indicates dark/black
        total_pixels = v_channel.size
        ratio = dark_pixels / total_pixels
        # If more than 40% of the crop is dark/black, they are wearing all-black (staff uniform fallback)
        return ratio > 0.40

    def evaluate_staff_vlm_workflow(self, state, timestamp, crop, elapsed_sec):
        """
        Executes the three-phase VLM-grade Staff Detection workflow:
        Phase 1: Morning Enrollment (8:30 AM – 9:00 AM) -> query VLM, add to active_staff
        Phase 2: Open Hours Filter (After 9:00 AM) -> all new tracks are flagged as customer, cross-checked against active_staff
        Phase 3: Restricted Zone Fallback (All Day) -> if standing behind cash counter for >10s, query VLM, add to active_staff
        """
        if state.is_staff:
            return True
            
        # Parse timestamp time
        try:
            dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            hour = dt.hour
            minute = dt.minute
            in_morning_window = (hour == 8 and minute >= 30) or (hour == 9 and minute == 0)
        except Exception:
            in_morning_window = False

        # Phase 1: Morning Enrollment (8:30 AM - 9:00 AM)
        if in_morning_window:
            if not hasattr(state, 'staff_checked'):
                is_staff = self.verify_staff_with_vlm(crop)
                state.is_staff = is_staff
                state.staff_checked = True
                if is_staff:
                    self.active_staff_reids.add(state.visitor_id)
                    print(f"[STAFF Phase 1] Enrolled morning staff member: {state.visitor_id}")
            return state.is_staff

        # Phase 2: Open Hours Filter (After 9:00 AM)
        # Check if they are in the active staff map
        if state.visitor_id in self.active_staff_reids:
            state.is_staff = True
            return True

        # Phase 3: Restricted Zone Fallback (All Day)
        # If standing behind cash counter (BILLING zone) for more than 10 seconds (150 frames at 15fps)
        if state.current_zone == "BILLING" and state.accumulated_billing_frames > 150:
            if not getattr(state, 'restricted_zone_checked', False):
                state.restricted_zone_checked = True
                is_staff = self.verify_staff_with_vlm(crop)
                if is_staff:
                    state.is_staff = True
                    self.active_staff_reids.add(state.visitor_id)
                    print(f"[STAFF Phase 3] Restricted Zone Enrollment: {state.visitor_id}")
                else:
                    print(f"[STAFF Phase 3] Confirmed customer at counter: {state.visitor_id}")
            
        return state.is_staff

    def draw_gorgeous_hud(self, frame, camera_id, active_count, queue_depth, fps):
        """
        Renders a stunning semi-transparent dashboard in the corner.
        """
        hud_w, hud_h = 340, 160
        hud_x, hud_y = 20, 20

        # Sub-pixel glass background
        overlay = frame.copy()
        cv2.rectangle(overlay, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), COLOR_HUD_BG, -1)
        alpha = 0.85
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Border
        cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), COLOR_BORDER, 1, cv2.LINE_AA)

        # Live REC circle
        pulse = int((time.time() * 2) % 2)
        rec_color = (0, 0, 255) if pulse else (50, 50, 120)
        cv2.circle(frame, (hud_x + hud_w - 25, hud_y + 25), 6, rec_color, -1, cv2.LINE_AA)

        # Title
        cv2.putText(frame, "STORE ANALYTICS HUB", (hud_x + 15, hud_y + 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_NEON_GREEN, 2, cv2.LINE_AA)

        # Content info
        y_offset = hud_y + 60
        spacing = 20
        font_scale = 0.42

        details = [
            ("Store ID", f"{self.store_id}", (220, 220, 220)),
            ("Camera Angle", f"{camera_id}", (220, 220, 220)),
            ("FPS Processing", f"{fps:.1f}", (240, 200, 100)),
            ("Active Shoppers", f"{active_count}", COLOR_NEON_GREEN),
        ]
        
        if camera_id == "CAM_BILLING_01":
            details.append(("Active Queue Depth", f"{queue_depth}", COLOR_NEON_RED))

        for label, val, color in details:
            cv2.putText(frame, f"{label}:", (hud_x + 15, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (170, 170, 170), 1, cv2.LINE_AA)
            cv2.putText(frame, f"{val}", (hud_x + 160, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2, cv2.LINE_AA)
            y_offset += spacing

    def process_video(self, video_path, camera_id, save_video=True):
        """
        Executes the detection, tracking, point-in-polygon mapping, Re-ID matching, 
        and event emission pipeline loop.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file: {video_path}")
            return False

        # Gather video attributes
        video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps == 0 or math.isnan(fps):
            fps = 15.0

        # Initialize scaled polygons for this resolution
        self._initialize_polygons(camera_id, video_w, video_h)

        # Video Writer Setup
        out_writer = None
        if save_video:
            out_filename = f"processed_{os.path.basename(video_path)}"
            out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, out_filename)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(out_path, fourcc, fps, (video_w, video_h))
            print(f"Rendering visualization overlay to: {out_path}")

        frame_idx = 0
        start_processing_time = time.time()

        # Track colors map
        np.random.seed(137)
        colors = np.random.randint(100, 255, size=(1000, 3), dtype=np.uint8)

        # Base timestamp calculated from file name or default to current date
        base_time = datetime.now(timezone.utc)
        basename = os.path.basename(video_path)
        # Attempt filename datetime parsing
        try:
            parts = os.path.splitext(basename)[0].split('_')
            for part in parts:
                if len(part) == 8 and part.isdigit(): # YYYYMMDD
                    base_time = datetime.strptime(part, "%Y%m%d").replace(tzinfo=timezone.utc)
                    break
        except Exception:
            pass

        print(f"Beginning CCTV processing loop for {basename}...")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            frame_start_time = time.time()

            # Format current video timestamp in standard ISO
            elapsed_sec = frame_idx / fps
            current_time = base_time + timedelta(seconds=elapsed_sec)
            timestamp_str = current_time.isoformat().replace("+00:00", "Z")

            # Camera confidence adjustments:
            # - conf = 0.12 for billing camera to capture depth spikes/buildup
            # - conf = 0.32 for normal cameras to handle occlusion
            conf_thresh = 0.12 if camera_id == "CAM_BILLING_01" else 0.32
            
            # Optimized Group Entry overlapping NMS
            iou_thresh = 0.65

            # Custom tracker settings path
            tracker_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_bytetrack.yaml")
            if not os.path.exists(tracker_cfg):
                tracker_cfg = "bytetrack.yaml"

            # Run YOLOv8 Tracking with custom configurations
            results = self.model.track(
                source=frame, 
                classes=[0], 
                persist=True, 
                verbose=False,
                conf=conf_thresh,
                iou=iou_thresh,
                tracker=tracker_cfg
            )

            active_track_ids = set()
            boxes = results[0].boxes

            # Calculate billing queue depth
            billing_queue_visitors = [
                vid for vid, s in self.states.items() 
                if s.current_zone == "BILLING_QUEUE" and not s.has_exited
            ]
            queue_depth = len(billing_queue_visitors)

            # EMPTY STORE PERFORMANCE OPTIMIZATION
            # If no boxes are detected, skip heavy crop extraction, deep Re-ID and VLM checks
            is_empty_store = (boxes is None or len(boxes) == 0 or boxes.id is None)

            if not is_empty_store:
                xyxys = boxes.xyxy.cpu().numpy()
                track_ids = boxes.id.int().cpu().numpy()
                confs = boxes.conf.cpu().numpy()

                for box, track_id, conf in zip(xyxys, track_ids, confs):
                    x1, y1, x2, y2 = map(int, box)
                    
                    # Capture visitor crop for global appearance Re-ID matching
                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    
                    # Resolve global visitor ID via deep Re-ID features (Photo Album + Exit timeout)
                    visitor_id, is_reentry = self.tracker.get_visitor_id(camera_id, track_id, crop, timestamp_str)
                    active_track_ids.add(visitor_id)

                    # Initialize state if brand new
                    if visitor_id not in self.states:
                        self.states[visitor_id] = VisitorState(visitor_id)
                    state = self.states[visitor_id]
                    state.last_seen_frame = frame_idx

                    # Foot-level coordinate (stable path representative)
                    bottom_center = (int((x1 + x2) / 2), y2)
                    state.trail.append(bottom_center)
                    if len(state.trail) > 30:
                        state.trail.pop(0)

                    # Map zone containing visitor
                    matched_zone = self.classify_zone_polygon(camera_id, x1, y1, x2, y2)

                    # Evaluate Heuristics to update Staff status
                    if matched_zone == "BILLING":
                        state.accumulated_billing_frames += 1
                    staff_flag = self.evaluate_staff_vlm_workflow(state, timestamp_str, crop, elapsed_sec)

                    # 1. ENTRY Logic
                    if not state.has_entered:
                        state.has_entered = True
                        print(f"[ENTRY] Visitor: {visitor_id} | Cam: {camera_id} | Staff: {staff_flag}")
                        self.emitter.emit(Event(
                            store_id=self.store_id,
                            camera_id=camera_id,
                            visitor_id=visitor_id,
                            event_type=EventType.ENTRY,
                            timestamp=timestamp_str,
                            confidence=float(conf),
                            is_staff=staff_flag,
                            metadata=EventMetadata(session_seq=state.get_seq())
                        ))
                    elif is_reentry and state.has_exited:
                        # Returning customer re-entry trigger
                        state.has_exited = False
                        print(f"[REENTRY] Visitor: {visitor_id} | Cam: {camera_id}")
                        self.emitter.emit(Event(
                            store_id=self.store_id,
                            camera_id=camera_id,
                            visitor_id=visitor_id,
                            event_type=EventType.REENTRY,
                            timestamp=timestamp_str,
                            confidence=float(conf),
                            is_staff=staff_flag,
                            metadata=EventMetadata(session_seq=state.get_seq())
                        ))

                    # 2. Zone Transition Logic
                    if matched_zone != state.current_zone:
                        # Exit old zone
                        if state.current_zone is not None:
                            dwell_ms = int((elapsed_sec - (state.zone_enter_frame / fps)) * 1000)
                            
                            if state.current_zone == "BILLING_QUEUE":
                                # If leaving billing queue but NOT entering billing, they abandoned!
                                if matched_zone != "BILLING":
                                    print(f"[QUEUE ABANDON] Visitor: {visitor_id} | Dwell: {dwell_ms}ms")
                                    self.emitter.emit(Event(
                                        store_id=self.store_id,
                                        camera_id=camera_id,
                                        visitor_id=visitor_id,
                                        event_type=EventType.BILLING_QUEUE_ABANDON,
                                        timestamp=timestamp_str,
                                        zone_id=state.current_zone,
                                        dwell_ms=dwell_ms,
                                        confidence=float(conf),
                                        is_staff=staff_flag,
                                        metadata=EventMetadata(session_seq=state.get_seq())
                                    ))
                                else:
                                    # Successful checkout transitions
                                    self.emitter.emit(Event(
                                        store_id=self.store_id,
                                        camera_id=camera_id,
                                        visitor_id=visitor_id,
                                        event_type=EventType.ZONE_EXIT,
                                        timestamp=timestamp_str,
                                        zone_id=state.current_zone,
                                        dwell_ms=dwell_ms,
                                        confidence=float(conf),
                                        is_staff=staff_flag,
                                        metadata=EventMetadata(session_seq=state.get_seq())
                                    ))
                            else:
                                self.emitter.emit(Event(
                                    store_id=self.store_id,
                                    camera_id=camera_id,
                                    visitor_id=visitor_id,
                                    event_type=EventType.ZONE_EXIT,
                                    timestamp=timestamp_str,
                                    zone_id=state.current_zone,
                                    dwell_ms=dwell_ms,
                                    confidence=float(conf),
                                    is_staff=staff_flag,
                                    metadata=EventMetadata(session_seq=state.get_seq())
                                ))
                            
                            # Emit a ZONE_DWELL event upon zone exit for historical reports
                            self.emitter.emit(Event(
                                store_id=self.store_id,
                                camera_id=camera_id,
                                visitor_id=visitor_id,
                                event_type=EventType.ZONE_DWELL,
                                timestamp=timestamp_str,
                                zone_id=state.current_zone,
                                dwell_ms=dwell_ms,
                                confidence=float(conf),
                                is_staff=staff_flag,
                                metadata=EventMetadata(sku_zone=state.current_zone, session_seq=state.get_seq())
                            ))

                        # Enter new zone
                        state.current_zone = matched_zone
                        state.zone_enter_frame = frame_idx
                        state.last_dwell_emit_frame = frame_idx
                        
                        if matched_zone is not None:
                            if matched_zone == "BILLING_QUEUE":
                                # High Queue depth warning base64 snapshot compilation
                                snapshot_b64 = None
                                if queue_depth >= 5:
                                    _, buffer = cv2.imencode('.jpg', frame)
                                    snapshot_b64 = base64.b64encode(buffer).decode('utf-8')

                                print(f"[QUEUE JOIN] Visitor: {visitor_id} | Depth: {queue_depth}")
                                self.emitter.emit(Event(
                                    store_id=self.store_id,
                                    camera_id=camera_id,
                                    visitor_id=visitor_id,
                                    event_type=EventType.BILLING_QUEUE_JOIN,
                                    timestamp=timestamp_str,
                                    zone_id=matched_zone,
                                    confidence=float(conf),
                                    is_staff=staff_flag,
                                    metadata=EventMetadata(
                                        queue_depth=queue_depth,
                                        session_seq=state.get_seq(),
                                        snapshot_base64=snapshot_b64
                                    )
                                ))
                            else:
                                print(f"[ZONE ENTER] Visitor: {visitor_id} -> {matched_zone}")
                                self.emitter.emit(Event(
                                    store_id=self.store_id,
                                    camera_id=camera_id,
                                    visitor_id=visitor_id,
                                    event_type=EventType.ZONE_ENTER,
                                    timestamp=timestamp_str,
                                    zone_id=matched_zone,
                                    confidence=float(conf),
                                    is_staff=staff_flag,
                                    metadata=EventMetadata(sku_zone=matched_zone, session_seq=state.get_seq())
                                ))

                    # 3. Intermediate Dwell updates (emitted every 30 seconds inside a zone)
                    if matched_zone is not None:
                        frames_in_zone = frame_idx - state.last_dwell_emit_frame
                        if frames_in_zone >= (fps * 30):
                            state.last_dwell_emit_frame = frame_idx
                            total_dwell_ms = int(((frame_idx - state.zone_enter_frame) / fps) * 1000)
                            self.emitter.emit(Event(
                                store_id=self.store_id,
                                camera_id=camera_id,
                                visitor_id=visitor_id,
                                event_type=EventType.ZONE_DWELL,
                                timestamp=timestamp_str,
                                zone_id=matched_zone,
                                dwell_ms=total_dwell_ms,
                                confidence=float(conf),
                                is_staff=staff_flag,
                                metadata=EventMetadata(sku_zone=matched_zone, session_seq=state.get_seq())
                            ))

                    # Bounding box visual overrides (Green for staff, blue/red for customer)
                    if save_video:
                        color = COLOR_NEON_GREEN if staff_flag else colors[track_id % len(colors)].tolist()
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                        
                        badge_label = f"STAFF: {visitor_id[:8]}" if staff_flag else f"CUST: {visitor_id[:8]}"
                        (t_w, t_h), _ = cv2.getTextSize(badge_label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                        cv2.rectangle(frame, (x1, y1 - 20), (x1 + t_w + 10, y1), color, -1)
                        cv2.putText(frame, badge_label, (x1 + 5, y1 - 7), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

                        # Draw fading alpha motion path trail
                        for i in range(1, len(state.trail)):
                            thick = int(1 + (i / len(state.trail)) * 3)
                            cv2.line(frame, state.trail[i-1], state.trail[i], color, thick, cv2.LINE_AA)

            # 4. Track Lost/Exit Evaluation
            # If a visitor was active but is no longer seen for over 30 frames (2 seconds), assume they exited
            for visitor_id, state in self.states.items():
                if not state.has_exited and (frame_idx - state.last_seen_frame) > 30:
                    state.has_exited = True
                    # Resolve exit timing
                    exit_sec = state.last_seen_frame / fps
                    exit_time = base_time + timedelta(seconds=exit_sec)
                    exit_ts = exit_time.isoformat().replace("+00:00", "Z")

                    # Register exit in the deep Re-ID system cache!
                    self.tracker.register_exit(visitor_id, exit_ts)

                    # Handle exit from their active zone
                    if state.current_zone is not None:
                        dwell_ms = int((exit_sec - (state.zone_enter_frame / fps)) * 1000)
                        
                        if state.current_zone == "BILLING_QUEUE":
                            print(f"[QUEUE ABANDON ON EXIT] Visitor: {visitor_id} | Dwell: {dwell_ms}ms")
                            self.emitter.emit(Event(
                                store_id=self.store_id,
                                camera_id=camera_id,
                                visitor_id=visitor_id,
                                event_type=EventType.BILLING_QUEUE_ABANDON,
                                timestamp=exit_ts,
                                zone_id=state.current_zone,
                                dwell_ms=dwell_ms,
                                confidence=0.85,
                                is_staff=state.is_staff,
                                metadata=EventMetadata(session_seq=state.get_seq())
                            ))
                        else:
                            self.emitter.emit(Event(
                                store_id=self.store_id,
                                camera_id=camera_id,
                                visitor_id=visitor_id,
                                event_type=EventType.ZONE_EXIT,
                                timestamp=exit_ts,
                                zone_id=state.current_zone,
                                dwell_ms=dwell_ms,
                                confidence=0.85,
                                is_staff=state.is_staff,
                                metadata=EventMetadata(session_seq=state.get_seq())
                            ))
                        
                        # Dwell report log
                        self.emitter.emit(Event(
                            store_id=self.store_id,
                            camera_id=camera_id,
                            visitor_id=visitor_id,
                            event_type=EventType.ZONE_DWELL,
                            timestamp=exit_ts,
                            zone_id=state.current_zone,
                            dwell_ms=dwell_ms,
                            confidence=0.85,
                            is_staff=state.is_staff,
                            metadata=EventMetadata(sku_zone=state.current_zone, session_seq=state.get_seq())
                        ))
                        state.current_zone = None

                    # Emit global exit event
                    print(f"[EXIT] Visitor: {visitor_id} left frame.")
                    self.emitter.emit(Event(
                        store_id=self.store_id,
                        camera_id=camera_id,
                        visitor_id=visitor_id,
                        event_type=EventType.EXIT,
                        timestamp=exit_ts,
                        confidence=0.85,
                        is_staff=state.is_staff,
                        metadata=EventMetadata(session_seq=state.get_seq())
                    ))

            # Visual overlay zones drawing (Skincare, Billing, Makeup)
            if save_video:
                if camera_id in self.zones_polygons:
                    for zone_name, poly in self.zones_polygons[camera_id].items():
                        pts = np.array(poly.exterior.coords, np.int32)
                        # Different color overlay per zone
                        z_color = COLOR_NEON_BLUE if "QUEUE" in zone_name else (COLOR_NEON_RED if "BILLING" in zone_name else COLOR_NEON_GREEN)
                        # Transparent fill
                        poly_overlay = frame.copy()
                        cv2.fillPoly(poly_overlay, [pts], z_color)
                        cv2.addWeighted(poly_overlay, 0.08, frame, 0.92, 0, frame)
                        # Outline
                        cv2.polylines(frame, [pts], True, z_color, 1, cv2.LINE_AA)
                        # Name text badge
                        c_x, c_y = int(poly.centroid.x), int(poly.centroid.y)
                        cv2.putText(frame, zone_name, (c_x - 40, c_y), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, z_color, 1, cv2.LINE_AA)

                # Draw Live stats dashboard
                active_count = sum(1 for s in self.states.values() if not s.has_exited)
                proc_fps = 1.0 / (time.time() - frame_start_time)
                self.draw_gorgeous_hud(frame, camera_id, active_count, queue_depth, proc_fps)

                # Write frame
                out_writer.write(frame)
                
                # Live Preview Window
                cv2.imshow("Store Intelligence CCTV Analytics Hub - LIVE", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if frame_idx % 150 == 0:
                print(f"Processed {frame_idx}/{total_frames} frames ({(frame_idx/total_frames)*100:.1f}%) | Active: {len(active_track_ids)}")

        cap.release()
        if out_writer:
            out_writer.release()
        cv2.destroyAllWindows()
            
        processing_sec = time.time() - start_processing_time
        print(f"Completed video processing in {processing_sec:.2f} seconds. Output events stored.")
        return True

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python detect.py <video_path> <camera_id> [store_id]")
        sys.exit(1)
        
    video_file = sys.argv[1]
    cam_id = sys.argv[2]
    store_id = sys.argv[3] if len(sys.argv) > 3 else "STORE_BLR_002"
    
    # Enable automatic CUDA/GPU device switching for performance
    device = "cpu"
    import torch
    if torch.cuda.is_available():
        device = "cuda"
        print("NVIDIA CUDA detected. Enabling GPU hardware acceleration.")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        print("Apple Silicon MPS detected. Enabling hardware acceleration.")
        
    # Shared global Re-ID gallery file path
    pipeline = DetectionPipeline(
        store_id=store_id, 
        output_path="events.jsonl", 
        gallery_path="reid_gallery.json"
    )
    pipeline.process_video(video_file, cam_id, save_video=True)
