.PHONY: build run

LIBS := $(shell pkg-config --cflags --libs opencv4) \
	-L./runtime/lib/intel64 -L./runtime/3rdparty/tbb/lib \
	-lopenvino -lgflags -ltbb \
	-Wl,-rpath,./runtime/lib/intel64 -Wl,-rpath,./runtime/3rdparty/tbb/lib

build:
	g++ ./src/main.cpp \
	./common/cpp/monitors/src/presenter.cpp \
	./common/cpp/monitors/src/cpu_monitor.cpp \
	./common/cpp/monitors/src/memory_monitor.cpp \
	./common/cpp/utils/src/images_capture.cpp \
	./common/cpp/utils/src/performance_metrics.cpp \
	./common/cpp/utils/src/args_helper.cpp \
	-o ./build/main \
	-I./common/cpp/monitors/include -I./common/cpp/models/include -I./common/cpp/pipelines/include -I./common/cpp/utils/include -I./runtime/include \
	$(LIBS)
# -O3 -march=native

detmod := person-vehicle-bike-detection-crossroad-0078
# detmod := person-vehicle-bike-detection-crossroad-1016
detmod := person-vehicle-bike-detection-crossroad-yolov3-1020
# detmod := person-detection-0106

# recmod := person-attributes-recognition-crossroad-0230
recmod := person-attributes-recognition-crossroad-0234
# recmod := person-attributes-recognition-crossroad-0238

ridmod := person-reidentification-retail-0277
# ridmod := person-reidentification-retail-0286
# ridmod := person-reidentification-retail-0287
# ridmod := person-reidentification-retail-0288

run:
	./build/main -i ./test-vid.mp4 -loop \
	-m ../ovms/models/$(detmod)/$(detmod).xml \
	-person_label 0
	-m_pa ../ovms/models/$(recmod)/$(recmod).xml \
	-m_reid ../ovms/models/$(ridmod)/$(ridmod).xml \
	-d CPU \
	-d_pa CPU \
	-d_reid CPU \
	-auto_resize
