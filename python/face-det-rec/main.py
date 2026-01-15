import cv2
import numpy as np
import openvino as ov
from scipy.spatial.distance import cosine
import argparse
import sys
import pickle
import os

DETECTION_MODEL_PATH = "" 
RECOGNITION_MODEL_PATH = "" 
EMBEDDINGS_FILE = "embeddings.pkl"

DEVICE = "CPU"
COSINE_THRESHOLD = 0.35

def preprocess(image, input_layer):
    n, c, h, w = input_layer.shape
    
    if h == 112 and w == 112:
        img_h, img_w = image.shape[:2]
        crop_size = min(img_h, img_w)
        cy, cx = img_h // 2, img_w // 2
        y1 = max(0, cy - crop_size // 2)
        x1 = max(0, cx - crop_size // 2)
        y2 = y1 + crop_size
        x2 = x1 + crop_size
        image = image[y1:y2, x1:x2]

    resized_image = cv2.resize(image, (w, h))
    input_image = np.expand_dims(resized_image.transpose(2, 0, 1), 0)
    return input_image

def main():
    core = ov.Core()

    known_faces = {}
    if os.path.exists(EMBEDDINGS_FILE):
        try:
            with open(EMBEDDINGS_FILE, 'rb') as f:
                known_faces = pickle.load(f)
            print(f"Loaded {len(known_faces)} faces from {EMBEDDINGS_FILE}")
        except Exception as e:
            print(f"Error loading embeddings: {e}")

    if not DETECTION_MODEL_PATH or not RECOGNITION_MODEL_PATH:
        if len(sys.argv) == 1: 
            print("WARNING: Model paths are empty.")

    print(f"Loading Detection Model: {DETECTION_MODEL_PATH}")
    det_model = core.read_model(model=DETECTION_MODEL_PATH)
    det_compiled = core.compile_model(model=det_model, device_name=DEVICE)
    det_input_layer = det_compiled.input(0)
    det_output_layer = det_compiled.output(0)
    
    model_type = "SSD"
    if len(det_compiled.outputs) > 1 or det_compiled.output(0).partial_shape[-1] == 5:
        model_type = "ATSS"

    print(f"Loading Recognition Model: {RECOGNITION_MODEL_PATH}")
    rec_model = core.read_model(model=RECOGNITION_MODEL_PATH)
    rec_compiled = core.compile_model(model=rec_model, device_name=DEVICE)
    rec_input_layer = rec_compiled.input(0)
    rec_output_layer = rec_compiled.output(0)

    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Press 'r' to register. Press 's' to save. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        h_orig, w_orig = frame.shape[:2]

        input_image = preprocess(frame, det_input_layer)
        results = det_compiled([input_image])

        found_faces = []

        if model_type == "SSD":
            detections = results[det_output_layer][0][0]
            for detection in detections:
                if detection[2] > 0.6:
                    xmin = int(detection[3] * w_orig)
                    ymin = int(detection[4] * h_orig)
                    xmax = int(detection[5] * w_orig)
                    ymax = int(detection[6] * h_orig)
                    found_faces.append((xmin, ymin, xmax, ymax))

        elif model_type == "ATSS":
            boxes_layer = None
            for out in results.values():
                if out.shape[-1] == 5:
                    boxes_layer = out
                    break
            
            if boxes_layer is not None:
                _, _, h_model, w_model = input_image.shape
                scale_x = w_orig / w_model
                scale_y = h_orig / h_model

                for box in boxes_layer:
                    if box[4] > 0.4:
                        xmin = int(box[0] * scale_x)
                        ymin = int(box[1] * scale_y)
                        xmax = int(box[2] * scale_x)
                        ymax = int(box[3] * scale_y)
                        found_faces.append((xmin, ymin, xmax, ymax))

        # at this point we have faces (boxe coordinates) detected in `found_faces`
        processed_faces = [] 
        for (xmin, ymin, xmax, ymax) in found_faces: # we iterate throuhg every face detected
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(w_orig, xmax), min(h_orig, ymax)

            if (xmax - xmin) < 20 or (ymax - ymin) < 20:
                continue

            face_roi = frame[ymin:ymax, xmin:xmax] # this is the face as an image from the original frame
            rec_input = preprocess(face_roi, rec_input_layer)
            
            embedding = rec_compiled([rec_input])[rec_output_layer].flatten()
            
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            processed_faces.append((xmin, ymin, xmax, ymax, embedding))
            # `processed_faces` consists of face coordinates and the embedding vector

            label = "Unknown"
            best_score = 1.0

            # we take each detected face, and iterate through each saved embedding (face), 
            # we take the name of the saved face that has the lowest score (i.e. the lowest difference between it and the detected face)
            # and we put that name on the corner of the detected face
            # if the calculated score throughout all the saved embeddings exceeds the threshold we label the detected face as `Unknow`
            for name, saved_embedding in known_faces.items():
                score = cosine(embedding, saved_embedding)
                if score < best_score:
                    best_score = score
                    if score < COSINE_THRESHOLD:
                        label = f"{name} ({score:.2f})"

            color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
            cv2.putText(frame, label, (xmin, ymin - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("ArcFace Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            try:
                with open(EMBEDDINGS_FILE, 'wb') as f:
                    pickle.dump(known_faces, f)
                print(f"Saved {len(known_faces)} faces to '{EMBEDDINGS_FILE}'")
            except Exception as e:
                print(f"Error saving file: {e}")
                
        elif key == ord('r'):
            if processed_faces:
                processed_faces.sort(key=lambda x: (x[2]-x[0]) * (x[3]-x[1]), reverse=True)
                _, _, _, _, emb = processed_faces[0]
                
                print("\n[PAUSED] Face captured. Check your terminal.")
                new_name = input("Enter name for this person: ").strip()
                if new_name:
                    known_faces[new_name] = emb
                    print(f"Registered: {new_name}")
                else:
                    print("Registration cancelled.")
            else:
                print("No face detected.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-det_model', type=str, help='Path to the face detection model XML file.')
    parser.add_argument('-rec_model', type=str, help='Path to the face recognition model XML file.')
    args = parser.parse_args()
    
    if args.det_model: DETECTION_MODEL_PATH = args.det_model
    if args.rec_model: RECOGNITION_MODEL_PATH = args.rec_model
    
    main()