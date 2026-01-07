.PHONY: run

# detmod := person-vehicle-bike-detection-crossroad-0078
# detmod := person-vehicle-bike-detection-crossroad-1016
# detmod := person-vehicle-bike-detection-crossroad-yolov3-1020
# detmod := person-detection-0106
detmod := yolov8n_openvino_model


# recmod := person-attributes-recognition-crossroad-0230
recmod := person-attributes-recognition-crossroad-0234
# recmod := person-attributes-recognition-crossroad-0238

ridmod := person-reidentification-retail-0277
# ridmod := person-reidentification-retail-0286
# ridmod := person-reidentification-retail-0287
# ridmod := person-reidentification-retail-0288

run:
	python3.13.exe main.py -i 0 -m ../../ovms/models/$(detmod)/$(detmod).xml -m_pa ../../ovms/models/$(recmod)/$(recmod).xml -m_reid ../../ovms/models/$(ridmod)/$(ridmod).xml
