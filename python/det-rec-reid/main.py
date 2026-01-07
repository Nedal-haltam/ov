# import cv2
# import numpy as np
# import openvino as ov
# import argparse
# import sys
# import math

# # ==========================================
# # 1. HELPER CLASS: Person Tracker (ReID)
# # ==========================================
# class PersonTracker:
#     def __init__(self, threshold=0.6, max_missed_frames=30):
#         self.threshold = threshold
#         self.max_missed_frames = max_missed_frames
#         self.next_id = 0
#         self.tracks = []  # List of {'id': int, 'vector': np.array, 'missed': int}

#     def get_id(self, new_vector):
#         """
#         Compares the new vector against all known tracks using Cosine Similarity.
#         Returns: Existing ID if matched, or New ID.
#         """
#         # Normalize the new vector
#         norm_new = np.linalg.norm(new_vector)
#         if norm_new > 0:
#             new_vector = new_vector / norm_new

#         best_match_id = -1
#         min_dist = float('inf')
#         best_track_idx = -1

#         for i, track in enumerate(self.tracks):
#             # Calculate Cosine Distance: 1 - (A . B)
#             # Vectors are already normalized, so just 1 - dot_product
#             dist = 1.0 - np.dot(track['vector'], new_vector)
            
#             if dist < min_dist:
#                 min_dist = dist
#                 best_match_id = track['id']
#                 best_track_idx = i

#         # Check if the best match is close enough
#         if min_dist < self.threshold:
#             # Match found! Update the vector (running average for stability) and reset missed counter
#             alpha = 0.9
#             self.tracks[best_track_idx]['vector'] = (alpha * self.tracks[best_track_idx]['vector']) + ((1-alpha) * new_vector)
#             # Re-normalize
#             self.tracks[best_track_idx]['vector'] /= np.linalg.norm(self.tracks[best_track_idx]['vector'])
#             self.tracks[best_track_idx]['missed'] = 0
#             return best_match_id, min_dist
#         else:
#             # No match found, create new ID
#             new_id = self.next_id
#             self.next_id += 1
#             self.tracks.append({'id': new_id, 'vector': new_vector, 'missed': 0})
#             return new_id, 0.0

#     def cleanup(self):
#         """Remove tracks that haven't been seen for a while"""
#         self.tracks = [t for t in self.tracks if t['missed'] < self.max_missed_frames]
#         for t in self.tracks:
#             t['missed'] += 1

# # ==========================================
# # 2. HELPER FUNCTIONS
# # ==========================================
# def get_layout_dims(shape):
#     """
#     Returns (layout_name, N, C, H, W)
#     Heuristic: If index 1 is 3 (and dims=4), it's NCHW. Else NHWC.
#     """
#     if len(shape) != 4:
#         return "UNKNOWN", shape[0], 0, shape[1], shape[2] # Fallback
        
#     if shape[1] == 3:
#         return "NCHW", shape[0], shape[1], shape[2], shape[3]
#     else:
#         return "NHWC", shape[0], shape[3], shape[1], shape[2]

# def preprocess(image, height, width, layout):
#     """Resize and reshape image for model input"""
#     resized = cv2.resize(image, (width, height))
#     if layout == "NCHW":
#         # HWC -> NCHW
#         return np.expand_dims(resized.transpose(2, 0, 1), 0)
#     else:
#         # HWC -> NHWC
#         return np.expand_dims(resized, 0)

# # ==========================================
# # 3. MAIN APPLICATION
# # ==========================================
# def parse_args():
#     parser = argparse.ArgumentParser(description='OpenVINO Full Pipeline Demo')
#     parser.add_argument('-i', '--input', required=True, help='Input: Camera ID (0) or file path')
#     parser.add_argument('-m', '--model', required=True, help='Detection Model (.xml)')
#     parser.add_argument('-m_pa', '--model_pa', help='Attribute Model (.xml)')
#     parser.add_argument('-m_reid', '--model_reid', help='ReID Model (.xml)')
#     parser.add_argument('-d', '--device', default='CPU', help='Device (CPU, GPU)')
#     parser.add_argument('-t', '--threshold', type=float, default=0.3, help='Detection Threshold')
#     return parser.parse_args()

# def main():
#     args = parse_args()
#     core = ov.Core()
#     tracker = PersonTracker(threshold=0.45) # 0.45 is a good baseline for Cosine Distance

#     # --- 1. Load Detection Model ---
#     print(f"[INFO] Loading Detector: {args.model}")
#     det_model = core.read_model(model=args.model)
#     det_compiled = core.compile_model(model=det_model, device_name=args.device)
#     det_out = det_compiled.output(0)
    
#     # Detect Layout
#     layout_det, N, C, H, W = get_layout_dims(det_compiled.input(0).shape)
#     print(f"[INFO] Detector Layout: {layout_det} ({H}x{W})")

#     # --- 2. Load Attribute Model ---
#     pa_compiled = None
#     if args.model_pa:
#         print(f"[INFO] Loading Attributes: {args.model_pa}")
#         pa_model = core.read_model(model=args.model_pa)
#         pa_compiled = core.compile_model(model=pa_model, device_name="CPU")
#         layout_pa, _, _, H_pa, W_pa = get_layout_dims(pa_compiled.input(0).shape)

#     # --- 3. Load ReID Model ---
#     reid_compiled = None
#     if args.model_reid:
#         print(f"[INFO] Loading ReID: {args.model_reid}")
#         reid_model = core.read_model(model=args.model_reid)
#         reid_compiled = core.compile_model(model=reid_model, device_name="CPU")
#         layout_reid, _, _, H_reid, W_reid = get_layout_dims(reid_compiled.input(0).shape)

#     # --- 4. Open Input ---
#     source = args.input
#     try: source = int(source)
#     except ValueError: pass
    
#     cap = cv2.VideoCapture(source)
#     if not cap.isOpened():
#         print(f"[ERROR] Cannot open input: {source}")
#         sys.exit(1)

#     print("[INFO] Starting Inference... Press 'q' to exit.")

#     while True:
#         ret, frame = cap.read()
#         if not ret: break

#         # Tracker Cleanup (remove old IDs)
#         # tracker.cleanup()

#         # --- A. Run Detection ---
#         input_data = preprocess(frame, H, W, layout_det)
#         results = det_compiled([input_data])[det_out]
        
#         # Reshape to Standard SSD Output: [1, 1, N, 7]
#         # [image_id, label, conf, x_min, y_min, x_max, y_max]
#         detections = results.reshape(-1, 7)

#         h_orig, w_orig = frame.shape[:2]

#         for det in detections:
#             confidence = det[2]
#             label = int(det[1]) # 1=Person, 2=Vehicle, 3=Bike (usually)
            
#             if confidence > args.threshold:
#                 # Get Coords
#                 xmin = int(det[3] * w_orig)
#                 ymin = int(det[4] * h_orig)
#                 xmax = int(det[5] * w_orig)
#                 ymax = int(det[6] * h_orig)

#                 # Clamp
#                 xmin, ymin = max(0, xmin), max(0, ymin)
#                 xmax, ymax = min(w_orig, xmax), min(h_orig, ymax)
                
#                 # Check valid box
#                 if (xmax - xmin) <= 0 or (ymax - ymin) <= 0: continue

#                 # Draw Base Box
#                 color = (0, 255, 0) # Green for Person
                
#                 # Info Text String
#                 info_text = ""

#                 # =========================================================
#                 # LOGIC FOR PERSON (Label 1) -> Attributes & ReID
#                 # =========================================================
#                 if label == 1:
#                     cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
#                     person_crop = frame[ymin:ymax, xmin:xmax]
#                     # --- B. Attributes ---
#                     if pa_compiled:
#                         pa_in = preprocess(person_crop, H_pa, W_pa, layout_pa)
#                         pa_res = pa_compiled([pa_in])
                        
#                         # Parsing Logic for 'person-attributes-recognition-crossroad-0238'
#                         # It usually returns one tensor of shape [1, 7, 1, 1]
#                         # 0: is_male, 1: has_bag, 2: has_hat, 3: long_sleeves, 
#                         # 4: long_pants, 5: long_hair, 6: coat_jacket
                        
#                         # We take the first output layer
#                         attr_data = list(pa_res.values())[0].flatten()
                        
#                         if len(attr_data) >= 7:
#                             is_male = attr_data[0] > 0.5
#                             has_bag = attr_data[1] > 0.5
                            
#                             gender = "M" if is_male else "F"
#                             info_text += f"[{gender}] "

#                     # --- C. Re-Identification ---
#                     if reid_compiled:
#                         reid_in = preprocess(person_crop, H_reid, W_reid, layout_reid)
#                         reid_res = reid_compiled([reid_in])
                        
#                         # Get the embedding vector (256-d floats)
#                         embedding = list(reid_res.values())[0].flatten()
                        
#                         # Ask Tracker for ID
#                         p_id, dist = tracker.get_id(embedding)
                        
#                         # Add ID to text
#                         info_text += f"ID:{p_id} "

#                 # Draw the Info Text
#                 cv2.putText(frame, info_text, (xmin, ymin - 10), 
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

#         cv2.imshow("OpenVINO Tracker", frame)
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break

#     cap.release()
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()


import cv2
import numpy as np
import openvino as ov
import argparse
import sys

# ==========================================
# 1. TRACKER CLASS (Same as before)
# ==========================================
class PersonTracker:
    def __init__(self, threshold=0.6, max_missed=30):
        self.threshold = threshold
        self.max_missed = max_missed
        self.next_id = 0
        self.tracks = [] 

    def get_id(self, new_vector):
        norm_new = np.linalg.norm(new_vector)
        if norm_new > 0: new_vector /= norm_new

        best_id, min_dist, best_idx = -1, float('inf'), -1

        for i, track in enumerate(self.tracks):
            dist = 1.0 - np.dot(track['vector'], new_vector)
            if dist < min_dist:
                min_dist = dist
                best_id = track['id']
                best_idx = i

        if min_dist < self.threshold:
            # Update track
            alpha = 0.9
            self.tracks[best_idx]['vector'] = (alpha * self.tracks[best_idx]['vector']) + ((1-alpha) * new_vector)
            self.tracks[best_idx]['vector'] /= np.linalg.norm(self.tracks[best_idx]['vector'])
            self.tracks[best_idx]['missed'] = 0
            return best_id
        else:
            # New ID
            new_id = self.next_id
            self.next_id += 1
            self.tracks.append({'id': new_id, 'vector': new_vector, 'missed': 0})
            return new_id

    def cleanup(self):
        self.tracks = [t for t in self.tracks if t['missed'] < self.max_missed]
        for t in self.tracks: t['missed'] += 1

# ==========================================
# 2. YOLO SPECIFIC FUNCTIONS
# ==========================================
def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize image to new_shape while keeping aspect ratio (adds padding)"""
    shape = img.shape[:2] # current shape [height, width]
    
    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    
    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, (r, (dw, dh))

def postprocess_yolo(result, frame_shape, conf_thres=0.25, iou_thres=0.45):
    """
    YOLOv8 Output is [1, 84, 8400]. 
    84 rows: 4 coords (cx,cy,w,h) + 80 class probs.
    """
    # 1. Transpose to [8400, 84] to make it easier to process
    outputs = np.array([cv2.transpose(result[0])]) 
    rows = outputs.shape[1]

    boxes = []
    scores = []
    class_ids = []

    # 2. Iterate through 8400 candidates
    for i in range(rows):
        classes_scores = outputs[0][i][4:]
        (minScore, maxScore, minClassLoc, (x, maxClassIndex)) = cv2.minMaxLoc(classes_scores)
        
        if maxScore >= conf_thres:
            box = [
                outputs[0][i][0] - (0.5 * outputs[0][i][2]), # x - w/2
                outputs[0][i][1] - (0.5 * outputs[0][i][3]), # y - h/2
                outputs[0][i][2], # w
                outputs[0][i][3]  # h
            ]
            boxes.append(box)
            scores.append(maxScore)
            class_ids.append(maxClassIndex)

    # 3. Apply NMS (Non-Maximum Suppression)
    result_boxes = cv2.dnn.NMSBoxes(boxes, scores, conf_thres, iou_thres, 0.5)

    final_detections = []
    if len(result_boxes) > 0:
        for i in range(len(result_boxes)):
            index = result_boxes[i]
            box = boxes[index]
            final_detections.append({
                "class_id": class_ids[index],
                "score": scores[index],
                "box": box # [x, y, w, h] in scaled coords
            })
    return final_detections

# ==========================================
# 3. MAIN
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', required=True)
    parser.add_argument('-m', '--model', required=True, help='YOLOv8 OpenVINO xml')
    parser.add_argument('-m_pa', '--model_pa', help='Attribute Model')
    parser.add_argument('-m_reid', '--model_reid', help='ReID Model')
    args = parser.parse_args()

    core = ov.Core()
    tracker = PersonTracker()

    # --- Load YOLO ---
    det_model = core.read_model(args.model)
    det_compiled = core.compile_model(det_model, "CPU")
    det_output = det_compiled.output(0)

    # --- Load Helpers ---
    pa_compiled = core.compile_model(args.model_pa, "CPU") if args.model_pa else None
    reid_compiled = core.compile_model(args.model_reid, "CPU") if args.model_reid else None

    # --- Input ---
    try: source = int(args.input)
    except: source = args.input
    cap = cv2.VideoCapture(source)

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # 1. Preprocess for YOLO (Letterbox)
        # YOLOv8n standard size is 640x640
        img, (ratio, (dw, dh)) = letterbox(frame, new_shape=(640, 640))
        
        # HWC -> NCHW
        input_data = np.expand_dims(img.transpose(2, 0, 1), 0).astype(np.float32) / 255.0

        # 2. Inference
        results = det_compiled([input_data])[det_output]

        # 3. Postprocess (NMS)
        detections = postprocess_yolo(results, frame.shape)
        # tracker.cleanup()

        for det in detections:
            # Scale coords back to original frame
            box = det['box']
            x = (box[0] - dw) / ratio
            y = (box[1] - dh) / ratio
            w = box[2] / ratio
            h = box[3] / ratio
            
            xmin, ymin = int(x), int(y)
            xmax, ymax = int(x + w), int(y + h)

            # Clamp
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(frame.shape[1], xmax), min(frame.shape[0], ymax)

            if det['class_id'] == 0: # 0 is Person in YOLO (COCO dataset)
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                
                # --- Attributes & ReID ---
                person_crop = frame[ymin:ymax, xmin:xmax]
                if person_crop.size == 0: continue
                
                info_text = "Person "

                # ReID
                if reid_compiled:
                    # Resize to 128x256 (common for Intel ReID)
                    reid_in = cv2.resize(person_crop, (128, 256)) 
                    # NCHW
                    reid_in = np.expand_dims(reid_in.transpose(2,0,1), 0)
                    reid_vec = reid_compiled([reid_in])[reid_compiled.output(0)].flatten()
                    pid = tracker.get_id(reid_vec)
                    info_text += f"ID:{pid} "

                # Attributes
                if pa_compiled:
                     # Resize to 160x80 (common for Intel PA)
                    pa_in = cv2.resize(person_crop, (80, 160))
                    pa_in = np.expand_dims(pa_in.transpose(2,0,1), 0)
                    pa_res = list(pa_compiled([pa_in]).values())[0].flatten()
                    if pa_res[0] > 0.5: info_text += "[M] "
                    else: info_text += "[F] "
                
                cv2.putText(frame, info_text, (xmin, ymin-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        cv2.imshow("YOLOv8 OpenVINO", frame)
        if cv2.waitKey(1) == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()