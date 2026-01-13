from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from app.service.face_service import face_service
import logging
from fastapi.concurrency import run_in_threadpool

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/predict")
async def predict_face_attributes(image: UploadFile = File(...)):
    """
    API endpoint để dự đoán tuổi, giới tính và chủng tộc từ ảnh khuôn mặt

    Args:
        file: File ảnh upload (jpg, png, jpeg)

    Returns:
        JSON với kết quả dự đoán
    """
    # Kiểm tra file type
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image")

    try:
        # Đọc file bytes
        image_bytes = await image.read()

        # Gọi service để predict

        result = await run_in_threadpool(
            face_service.predict,
            image_bytes=image_bytes,
        )

        if result["success"]:
            return JSONResponse(
                status_code=200,
                content={
                    "status": "success",
                    "message": "Dự đoán thành công",
                    "data": result["data"],
                },
            )
        else:
            raise HTTPException(
                status_code=500, detail=f"Lỗi khi dự đoán: {result['error']}"
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in predict endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Lỗi server: {str(e)}")


@router.get("/health")
async def health_check():
    """Kiểm tra health của API"""
    return {"status": "healthy", "message": "Face prediction API is running"}
