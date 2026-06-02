import cv2
import numpy as np
import uuid
import os
import json
from datetime import datetime, timedelta, timezone
from collections import defaultdict

# PyTorch imports for deep Re-ID feature extraction
try:
    import torch
    import torchvision.transforms as T
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

class GlobalReIDManager:
    def __init__(self, threshold=0.8, gallery_path="reid_gallery.json"):
        self.gallery = [] # List of dicts: {'visitor_id': str, 'embedding': np.ndarray}
        self.threshold = threshold
        self.track_to_visitor = {} # (camera_id, local_track_id) -> visitor_id
        self.gallery_path = gallery_path
        
        # Multi-Shot Storage: visitor_id -> list of L2-normalized embeddings (up to 5 shots)
        self.visitor_shots = defaultdict(list)
        
        # Recent Exits: visitor_id -> {'exit_time': datetime, 'embedding': np.ndarray}
        self.recent_exits = {}
        
        # Initialize Deep Learning Re-ID Extractor
        self.device = "cpu"
        self.reid_model = None
        if HAS_TORCH:
            try:
                # Load a lightweight, robust MobileNetV3 model pretrained on ImageNet
                self.reid_model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
                self.reid_model.eval()
                # Disable gradient calculations for speed
                for param in self.reid_model.parameters():
                    param.requires_grad = False
                
                # Input transforms to match MobileNetV3 standard pre-training
                self.transforms = T.Compose([
                    T.ToPILImage(),
                    T.Resize((224, 224)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                print("[RE-ID] Loaded deep OSNet-grade MobileNetV3 visual feature extractor.")
            except Exception as e:
                print(f"[RE-ID WARNING] Could not download/load torchvision weights: {e}. Falling back to color-profile Re-ID.")
                self.reid_model = None

        self.load_gallery()

    def save_gallery(self):
        """Serializes the gallery embeddings to JSON for cross-process persistence."""
        data = []
        for person in self.gallery:
            data.append({
                'visitor_id': person['visitor_id'],
                'embedding': person['embedding'].tolist()
            })
        try:
            with open(self.gallery_path, 'w') as f:
                json.dump(data, f)
        except Exception as e:
            print(f"Error saving gallery: {e}")

    def load_gallery(self):
        """Deserializes the gallery embeddings from JSON."""
        if os.path.exists(self.gallery_path):
            try:
                with open(self.gallery_path, 'r') as f:
                    data = json.load(f)
                self.gallery = []
                for item in data:
                    self.gallery.append({
                        'visitor_id': item['visitor_id'],
                        'embedding': np.array(item['embedding'], dtype=np.float32)
                    })
                print(f"Successfully loaded {len(self.gallery)} global visitor Re-ID signatures.")
            except Exception as e:
                print(f"Error loading gallery: {e}")

    def _extract_embedding(self, image_crop):
        """
        Extracts a deep visual feature representation of a person's crop.
        If PyTorch weights failed to load, falls back to a robust HSV color signature.
        """
        if image_crop is None or image_crop.size == 0:
            size = 576 if self.reid_model is not None else 64
            return np.zeros((size,), dtype=np.float32)

        # 1. Deep Feature Extraction (MobileNetV3)
        if self.reid_model is not None:
            try:
                # Convert BGR crop to RGB
                rgb_crop = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
                tensor_crop = self.transforms(rgb_crop).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    # Extract features from average pooling layer (576 channels)
                    features = self.reid_model.features(tensor_crop)
                    features = self.reid_model.avgpool(features)
                    features = torch.flatten(features, 1)
                    emb = features[0].cpu().numpy()
                
                # L2 normalize the embedding to allow direct dot-product cosine similarity
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb = emb / norm
                return emb
            except Exception as e:
                # Silently fall back to HSV if GPU/inference error occurs
                pass

        # 2. HSV Color Profile Fallback (Resilient Proxy)
        hsv = cv2.cvtColor(image_crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        emb = hist.flatten()
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb

    def register_exit(self, visitor_id, current_time_str):
        """
        Caches the visitor's averaged embedding on exit to handle potential 20-min re-entries.
        """
        # Find their averaged embedding in the gallery
        embedding = None
        for person in self.gallery:
            if person['visitor_id'] == visitor_id:
                embedding = person['embedding']
                break
        
        if embedding is not None:
            try:
                dt = datetime.fromisoformat(current_time_str.replace("Z", "+00:00"))
            except Exception:
                dt = datetime.now(timezone.utc)
            self.recent_exits[visitor_id] = {
                'exit_time': dt,
                'embedding': embedding
            }
            print(f"[RE-ID] Registered exit for {visitor_id} at {current_time_str}.")

    def _cleanup_expired_exits(self, current_dt):
        """Removes any exits older than 20 minutes from the cache."""
        expired = []
        for vid, info in self.recent_exits.items():
            if current_dt - info['exit_time'] > timedelta(minutes=20):
                expired.append(vid)
        for vid in expired:
            del self.recent_exits[vid]

    def get_visitor_id(self, camera_id, local_track_id, image_crop, current_time_str=None):
        """
        Retrieves or assigns a global visitor_id for a given local track.
        Implements:
        - 20-minute re-entry matching with cosine similarity
        - Multi-Shot vector averaging (up to 5 shots at entry)
        - Persistent JSON signature storage
        """
        key = (camera_id, local_track_id)
        if key in self.track_to_visitor:
            # Existing track: extract and add to multi-shot average if still in enrollment phase
            vid = self.track_to_visitor[key]
            if camera_id == "CAM_ENTRY_01" and len(self.visitor_shots[vid]) < 5:
                emb = self._extract_embedding(image_crop)
                self.visitor_shots[vid].append(emb)
                # Compute and update the averaged embedding
                avg_emb = np.mean(self.visitor_shots[vid], axis=0)
                avg_emb = avg_emb / np.linalg.norm(avg_emb)
                for person in self.gallery:
                    if person['visitor_id'] == vid:
                        person['embedding'] = avg_emb
                        break
                self.save_gallery()
            return vid, False

        # Extract current visual signature
        emb = self._extract_embedding(image_crop)
        
        # Parse current time
        try:
            current_dt = datetime.fromisoformat(current_time_str.replace("Z", "+00:00"))
        except Exception:
            current_dt = datetime.now(timezone.utc)

        # Clean up any expired recent exits (older than 20 mins)
        self._cleanup_expired_exits(current_dt)

        # 1. Check for 20-Minute Re-Entry first (using cosine similarity on exits)
        best_exit_match = None
        best_exit_score = -1.0
        
        for vid, info in self.recent_exits.items():
            # Since vectors are L2 normalized, dot product is exactly cosine similarity
            similarity = float(np.dot(emb, info['embedding']))
            if similarity > best_exit_score:
                best_exit_score = similarity
                best_exit_match = vid

        if best_exit_score >= self.threshold and best_exit_match is not None:
            # Re-entry detected! Remove from exit cache and link track
            print(f"[RE-ID REENTRY] Matched {best_exit_match} via exit-list similarity: {best_exit_score:.2f}")
            self.track_to_visitor[key] = best_exit_match
            del self.recent_exits[best_exit_match]
            # Seed their shots with the new entry signature
            self.visitor_shots[best_exit_match] = [emb]
            return best_exit_match, True

        # 2. Check general gallery match (for view-variance and camera handoffs)
        best_match = None
        best_score = -1.0

        for person in self.gallery:
            similarity = float(np.dot(emb, person['embedding']))
            if similarity > best_score:
                best_score = similarity
                best_match = person['visitor_id']

        if best_score >= self.threshold and best_match is not None:
            # Matched existing visitor signature
            print(f"[RE-ID HANDOFF] Matched {best_match} via gallery similarity: {best_score:.2f}")
            self.track_to_visitor[key] = best_match
            # Add to their shots list
            if len(self.visitor_shots[best_match]) < 5:
                self.visitor_shots[best_match].append(emb)
                avg_emb = np.mean(self.visitor_shots[best_match], axis=0)
                avg_emb = avg_emb / np.linalg.norm(avg_emb)
                for person in self.gallery:
                    if person['visitor_id'] == best_match:
                        person['embedding'] = avg_emb
                        break
            self.save_gallery()
            return best_match, True

        # 3. Create a brand new visitor ID
        # Note: If not entry camera, we still fallback to assigning an ID, but log it
        new_id = f"VIS_{uuid.uuid4().hex[:6]}"
        print(f"[RE-ID NEW] Enrolling brand new visitor: {new_id} from Cam: {camera_id}")
        self.gallery.append({
            'visitor_id': new_id,
            'embedding': emb
        })
        self.track_to_visitor[key] = new_id
        self.visitor_shots[new_id] = [emb]
        self.save_gallery()
        return new_id, False
