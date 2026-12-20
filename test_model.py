import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("iris_model.onnx")

input_name = session.get_inputs()[0].name

sample = np.array([[5.1, 3.5, 1.4, 0.2]], dtype=np.float32)

prediction = session.run(None, {input_name: sample})

print(prediction)