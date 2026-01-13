from app.models.agr_infer import AGRInference
import os
from typing import Dict


class FaceService:
    """Service để xử lý các tác vụ liên quan đến phân tích khuôn mặt"""

    def __init__(self):
        # Đường dẫn đến model ONNX
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        onnx_path = os.path.join(base_dir, "onnx", "phase3_best.onnx")

        # Khởi tạo model inference
        self.model = AGRInference(
            onnx_path=onnx_path,
            label_mapping_pth="",  # Không cần nếu không dùng
            device="cpu",
        )

        # Label mappings
        self.age_labels = [
            "0-2",
            "3-9",
            "10-19",
            "20-29",
            "30-39",
            "40-49",
            "50-59",
            "60-69",
            "70+",
        ]
        self.gender_labels = ["Male", "Female"]
        self.race_labels = [
            "East Asian",
            "Indian",
            "Black",
            "White",
            "Middle Eastern",
            "Latino_Hispanic",
            "Southeast Asian",
        ]

    def predict(self, image_bytes: bytes) -> Dict:
        """Dự đoán tuổi, giới tính và chủng tộc từ ảnh khuôn mặt"""
        try:
            # Gọi model inference
            raw_results = self.model.predict(image_bytes)

            # Format kết quả với label names
            formatted_results = {
                "age": {
                    "class_id": raw_results["age"]["class_id"],
                    "label": self.age_labels[raw_results["age"]["class_id"]],
                    "confidence": raw_results["age"]["confidence"],
                    "probabilities": raw_results["age"]["probs"],
                },
                "gender": {
                    "class_id": raw_results["gender"]["class_id"],
                    "label": self.gender_labels[raw_results["gender"]["class_id"]],
                    "confidence": raw_results["gender"]["confidence"],
                    "probabilities": raw_results["gender"]["probs"],
                },
                "race": {
                    "class_id": raw_results["race"]["class_id"],
                    "label": self.race_labels[raw_results["race"]["class_id"]],
                    "confidence": raw_results["race"]["confidence"],
                    "probabilities": raw_results["race"]["probs"],
                },
            }

            return {"success": True, "data": formatted_results}

        except Exception as e:
            return {"success": False, "error": str(e)}


# Singleton instance
face_service = FaceService()
