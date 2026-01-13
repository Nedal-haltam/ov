.PHONY: run

DET_MODEL_PATH   := "../../ovms/models/face-detection-0200/face-detection-0200.xml"

RECOG_MODEL_PATH := "../../ovms/models/face-reidentification-retail-0095/face-reidentification-retail-0095.xml"
# RECOG_MODEL_PATH := "../../ovms/models/arcfaceresnet100-8_openvino/arcfaceresnet100-8_openvino.xml"

run:
	python3.13.exe main.py -det_model $(DET_MODEL_PATH) -rec_model $(RECOG_MODEL_PATH)
