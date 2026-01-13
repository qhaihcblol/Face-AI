import cv2
import numpy as np
import onnxruntime as ort
from PIL.Image import Resampling, Image
from PIL import Image
import io
class AGRInference:
    """
    ONNX Inference wrapper for AdvancedAGRModel (Age, Gender, Race)
    """

    def __init__(self, onnx_path: str,label_mapping_pth: str, device: str = "cpu"):
        providers = ["CPUExecutionProvider"]
        if device.lower() in ["cuda", "gpu", "cuda:0"]:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def get_image(self, image_bytes: bytes) -> Image.Image:
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")

    def preprocess_image(self, img: Image.Image) -> np.ndarray:
        # Resize
        img = img.resize((112, 112), resample=Resampling.BILINEAR)
        # To np.ndarray float32
        img_array = np.asarray(img, dtype=np.float32) / 255.0
        # Normalize
        img_array = (img_array - 0.5) / 0.5
        # HWC -> CHW
        img_array = np.transpose(img_array, (2, 0, 1))
        # Add batch
        img_array = np.expand_dims(img_array, axis=0)
        return img_array

    def postprocess(self, logits: np.ndarray) -> np.ndarray:
        """
        Apply softmax to logits
        """
        exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exps / np.sum(exps, axis=1, keepdims=True)


    def predict(self, image_bytes: bytes) -> dict:
        # Preprocess
        img = self.get_image(image_bytes)
        input_tensor = self.preprocess_image(img)

        ort_inputs = {self.input_name: input_tensor}
        outputs = self.session.run(None, ort_inputs)

        # === Output mapping theo ONNX export ===
        age_logits = np.asarray(outputs[0])
        gender_logits = np.asarray(outputs[1])
        race_logits = np.asarray(outputs[2])

        # Softmax
        age_probs = self.postprocess(age_logits)
        gender_probs = self.postprocess(gender_logits)
        race_probs = self.postprocess(race_logits)

        # Argmax
        age_pred = int(np.argmax(age_probs, axis=1)[0])
        gender_pred = int(np.argmax(gender_probs, axis=1)[0])
        race_pred = int(np.argmax(race_probs, axis=1)[0])

        results = {
            "age": {
                "class_id": age_pred,
                "confidence": float(age_probs[0, age_pred]),
                "probs": age_probs[0].tolist(),
            },
            "gender": {
                "class_id": gender_pred,
                "confidence": float(gender_probs[0, gender_pred]),
                "probs": gender_probs[0].tolist(),
            },
            "race": {
                "class_id": race_pred,
                "confidence": float(race_probs[0, race_pred]),
                "probs": race_probs[0].tolist(),
            },
        }

        return results
