import openvino as ov
import sys


if __name__ == "__main__":
    core = ov.Core()
    selected_device = 'ANY'
    onnx_path = sys.argv[1]
    model : ov.Model = core.read_model(onnx_path, selected_device)
    ov.save_model(model, output_model=onnx_path.replace('.onnx', '_openvino.xml'))
