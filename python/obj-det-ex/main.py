import sys
import subprocess
import gc
from pathlib import Path
import cv2
import numpy as np
import requests
import openvino as ov
from ultralytics import YOLO

if not Path("notebook_utils.py").exists():
    r = requests.get(
        url="https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/latest/utils/notebook_utils.py",
    )
    open("notebook_utils.py", "w").write(r.text)

import notebook_utils as utils
parent_path = Path(__file__).resolve().parent
# model_name = "yolov8n"
model_name = "yolov11n"
det_model_path = parent_path / Path(f"{model_name}_openvino_model/{model_name}.xml")

if not det_model_path.exists():
    print(f'{det_model_path} not found.')
    pt_model = YOLO(f"{model_name}.pt")
    pt_model.export(format="openvino", dynamic=True, half=True)
    del pt_model
    gc.collect()

core = ov.Core()
for device in core.available_devices:
    device_name = core.get_property(device, ov.properties.device.full_name)
    print(f"{device}: {device_name}")
device = "AUTO"

def compile_model(det_model_path, device):
    det_ov_model = core.read_model(det_model_path)
    ov_config = {}
    if device != "CPU":
        det_ov_model.reshape({0: [1, 3, 640, 640]})
    if "GPU" in device or ("AUTO" in device and "GPU" in core.available_devices):
        ov_config = {
            "GPU_DISABLE_WINOGRAD_CONVOLUTION": "YES",
            }
    det_compiled_model = core.compile_model(det_ov_model, device, ov_config)
    return det_compiled_model

def load_model(det_model_path, device):
    compiled_model = compile_model(det_model_path, device)
    det_model = YOLO(det_model_path.parent, task="detect")
    
    if det_model.predictor is None:
        custom = {"conf": 0.25, "batch": 1, "save": False, "mode": "predict"}
        args = {**det_model.overrides, **custom}
        det_model.predictor = det_model._smart_load("predictor")(overrides=args, _callbacks=det_model.callbacks)
        det_model.predictor.setup_model(model=det_model.model)
    
    det_model.predictor.model.ov_compiled_model = compiled_model
    return det_model

det_model = load_model(det_model_path, device)

def run_object_detection(source=0, flip=False, skip_first_frames=0):
    player = None
    try:
        player = utils.VideoPlayer(source=source, flip=flip, fps=30, skip_first_frames=skip_first_frames)
        player.start()
        
        title = "YOLOv8 OpenVINO Live (Press ESC to Exit)"
        cv2.namedWindow(winname=title, flags=cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_AUTOSIZE)

        while True:
            frame = player.next()
            if frame is None:
                print("Source ended")
                break
            
            scale = 1280 / max(frame.shape)
            if scale < 1:
                frame = cv2.resize(
                    src=frame,
                    dsize=None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )
            
            input_image = np.array(frame)
            detections = det_model(input_image, verbose=False, imgsz=640, rect=False)
            frame = detections[0].plot()
            
            cv2.imshow(winname=title, mat=frame)
            key = cv2.waitKey(1)
            
            if key == 27:
                break
                
    except KeyboardInterrupt:
        print("Interrupted")
    except RuntimeError as e:
        print(e)
    finally:
        if player is not None:
            player.stop()
        cv2.destroyAllWindows()

cam_id = 0
run_object_detection(source=cam_id, flip=isinstance(cam_id, int))