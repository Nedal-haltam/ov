# import platform
# import time
# import requests
# from pathlib import Path
# import openvino as ov

# if not Path("notebook_utils.py").exists():
#     r = requests.get(url="https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/latest/utils/notebook_utils.py",)
#     open("notebook_utils.py", "w").write(r.text)
# from notebook_utils import download_file, device_widget

# core = ov.Core()
# print('OpenVINO version:', ov.__version__)

# print('Available devices:')
# devices = core.available_devices
# for device in devices:
#     device_name = core.get_property(device, ov.properties.device.full_name)
#     print(f"{device}: {device_name}")


# # selected_device = input("Enter the device you want to use: ")
# # if selected_device not in devices:
# #     print(f"Device {selected_device} is not available. Using CPU instead.")
# #     selected_device = "CPU"
# # print(f'Selected device: {selected_device}')
# selected_device = 'CPU'

# xml_path = 'yolo11n.xml'
# onnx_path = 'yolo11n.onnx'
# cache_path = Path("./model_cache")
# cache_path.mkdir(exist_ok=True)
# config_dict = {
#     "CACHE_DIR": str(cache_path),
# }

# if Path(xml_path).exists():
#     model : ov.Model = core.read_model(xml_path, selected_device)
# else:
#     model : ov.Model = core.read_model(onnx_path, selected_device)
# if not Path(xml_path).exists():
#     ov.save_model(model, output_model=xml_path)

# start_time = time.perf_counter()
# compiled_model : ov.CompiledModel = core.compile_model(model, selected_device, config=config_dict)
# end_time = time.perf_counter()
# print(f"Loading the network to the {device.value} device took {end_time-start_time:.2f} seconds.")

# print(f'model inputs shape: {model.inputs}') # model inputs shape: [<Output: names[images] shape[1,3,640,640] type: f32>]
# print(f'model outputs shape: {model.outputs}') # model outputs shape: [<Output: names[output0] shape[1,84,8400] type: f32>]

import cv2
import numpy as np
import openvino as ov

core = ov.Core()
model_path = "yolo11n.xml" if cv2.os.path.exists("yolo11n.xml") else "yolo11n.onnx"
compiled_model = core.compile_model(model_path, "AUTO")
output_layer = compiled_model.output(0)

CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck',
    8: 'boat', 9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
    14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
    22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase',
    29: 'frisbee', 30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat',
    35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana',
    47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza',
    54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table',
    61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone',
    68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock',
    75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)

    input_data = cv2.dnn.blobFromImage(frame, 1/255.0, (640, 640), swapRB=True, crop=False)
    
    results = compiled_model([input_data])[output_layer]
    
    preds = np.squeeze(results).T
    th = 0.5
    nmsth = 0.4
    # Filter by confidence (0.5 threshold)
    scores = np.max(preds[:, 4:], axis=1)
    mask = scores > th
    preds = preds[mask]
    scores = scores[mask]
    class_ids = np.argmax(preds[:, 4:], axis=1)

    # Scaling factors (Model 640x640 -> Frame WxH)
    scale_x, scale_y = frame.shape[1] / 640, frame.shape[0] / 640
    
    # Convert cx,cy,w,h to x,y,w,h
    boxes = []
    for (cx, cy, w, h) in preds[:, :4]:
        boxes.append([
            int((cx - w/2) * scale_x), int((cy - h/2) * scale_y),
            int(w * scale_x), int(h * scale_y)
        ])

    # NMS (Non-Maximum Suppression)
    indices = cv2.dnn.NMSBoxes(boxes, scores.tolist(), th, nmsth)
    
    # Draw
    for i in indices:
        idx = i if isinstance(i, (int, np.integer)) else i[0]
        x, y, w, h = boxes[idx]
        label = f"{CLASSES.get(class_ids[idx], 'Unknown')} {scores[idx]:.2f}"
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("YOLO11 Inference", frame)
    if cv2.waitKey(1) == 27: break # ESC to exit

cap.release()
cv2.destroyAllWindows()