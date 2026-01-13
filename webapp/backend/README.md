# Face Attributes Prediction API

Backend API đơn giản để dự đoán tuổi, giới tính và chủng tộc từ ảnh khuôn mặt sử dụng FastAPI và ONNX.

## Cài đặt

### 1. Tạo môi trường ảo (khuyến nghị)

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

## Chạy server

### Development mode (với auto-reload)

```bash
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Hoặc:

```bash
cd backend
python app/main.py
```

Server sẽ chạy tại: `http://localhost:8000`

## API Endpoints

### 1. Root endpoint

- **URL**: `GET /`
- **Mô tả**: Thông tin API cơ bản

### 2. Health check

- **URL**: `GET /health`
- **Mô tả**: Kiểm tra trạng thái API

### 3. Predict (Dự đoán)

- **URL**: `POST /api/v1/predict`
- **Mô tả**: Dự đoán tuổi, giới tính và chủng tộc từ ảnh
- **Content-Type**: `multipart/form-data`
- **Parameters**:
  - `file`: File ảnh (jpg, png, jpeg)

#### Ví dụ response thành công:

```json
{
  "status": "success",
  "message": "Dự đoán thành công",
  "data": {
    "age": {
      "class_id": 3,
      "label": "20-29",
      "confidence": 0.89,
      "probabilities": [0.01, 0.02, 0.05, 0.89, 0.02, 0.01, 0.0, 0.0, 0.0]
    },
    "gender": {
      "class_id": 0,
      "label": "Male",
      "confidence": 0.95,
      "probabilities": [0.95, 0.05]
    },
    "race": {
      "class_id": 2,
      "label": "Asian",
      "confidence": 0.87,
      "probabilities": [0.05, 0.03, 0.87, 0.03, 0.02]
    }
  }
}
```

### 4. API Documentation

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## Sử dụng API

### Với cURL:

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@path/to/your/image.jpg"
```

### Với Python (requests):

```python
import requests

url = "http://localhost:8000/api/v1/predict"
files = {'file': open('image.jpg', 'rb')}
response = requests.post(url, files=files)
print(response.json())
```

### Với JavaScript (fetch):

```javascript
const formData = new FormData();
formData.append("file", fileInput.files[0]);

fetch("http://localhost:8000/api/v1/predict", {
  method: "POST",
  body: formData,
})
  .then((response) => response.json())
  .then((data) => console.log(data));
```

## Cấu trúc thư mục

```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py              # Entry point của FastAPI
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py        # API endpoints
│   ├── models/
│   │   ├── __init__.py
│   │   └── agr_infer.py     # ONNX inference class
│   └── service/
│       ├── __init__.py
│       └── face_service.py  # Business logic
├── onnx/
│   └── phase3_best.onnx     # ONNX model file
├── requirements.txt
└── README.md
```

## Labels Mapping

### Age (Tuổi):

- 0: "0-2"
- 1: "3-9"
- 2: "10-19"
- 3: "20-29"
- 4: "30-39"
- 5: "40-49"
- 6: "50-59"
- 7: "60-69"
- 8: "70+"

### Gender (Giới tính):

- 0: "Male"
- 1: "Female"

### Race (Chủng tộc):

- 0: "White"
- 1: "Black"
- 2: "Asian"
- 3: "Indian"
- 4: "Others"

## Lưu ý

- API chấp nhận file ảnh định dạng: JPG, PNG, JPEG
- Ảnh sẽ được resize về 112x112 pixels để inference
- Model sử dụng ONNX Runtime cho tốc độ xử lý nhanh
- CORS đã được cấu hình cho phép tất cả origins (nên giới hạn trong production)
