import numpy as np
import cv2
from pathlib import Path
from tflite_runtime.interpreter import Interpreter

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.tflite"

CLASS_NAMES = ["BrownSpot", "Healthy", "Hispa", "LeafBlast"]

interpreter = Interpreter(model_path=str(MODEL_PATH))
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

INPUT_SIZE = input_details[0]['shape'][1]


def preprocess(frame):
    img = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img


def predict_from_array(frame):

    img = preprocess(frame)

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])[0]

    idx = int(np.argmax(output))
    conf = float(output[idx])

    return CLASS_NAMES[idx], conf
