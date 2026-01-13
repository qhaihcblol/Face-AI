"use client"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Brain, Camera, Play, RotateCcw, Square, Upload } from "lucide-react"
import type React from "react"
import { useCallback, useRef, useState } from "react"

interface FaceAnalysis {
  age: string
  gender: string
  race: string
  confidence: {
    age: number
    gender: number
    race: number
  }
}

export default function HomePage() {
  const [activeTab, setActiveTab] = useState("image")
  const [analysis, setAnalysis] = useState<FaceAnalysis | null>(null)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [uploadedImage, setUploadedImage] = useState<string | null>(null)
  const [isCameraActive, setIsCameraActive] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const analyzeImageWithAPI = useCallback(async (imageData: string) => {
    setIsAnalyzing(true)
    try {
      // Convert base64 to blob
      const base64Response = await fetch(imageData)
      const blob = await base64Response.blob()

      // Create FormData for file upload
      const formData = new FormData()
      // Backend expects form field name `image`
      formData.append("image", blob, "image.jpg")

      // Gọi đúng endpoint backend FastAPI thực tế
      const response = await fetch("http://localhost:8000/api/v1/predict", {
        method: "POST",
        body: formData,
      })

      if (!response.ok) {
        throw new Error("Analysis failed")
      }

      const result = await response.json()
      // Kết quả backend trả về dạng:
      // {
      //   status: "success",
      //   message: "Dự đoán thành công",
      //   data: {
      //     age: { class_id, label, confidence, probabilities },
      //     gender: { class_id, label, confidence, probabilities },
      //     race: { class_id, label, confidence, probabilities }
      //   }
      // }

      if (result.status === "success" && result.data) {
        // Use age label directly from backend (e.g. "20-29", "70+")
        setAnalysis({
          age: result.data.age.label,
          gender: result.data.gender.label === "Male" ? "Male" : "Female",
          race: result.data.race.label,
          confidence: {
            age: Math.round((result.data.age.confidence || 0) * 100),
            gender: Math.round((result.data.gender.confidence || 0) * 100),
            race: Math.round((result.data.race.confidence || 0) * 100),
          },
        })
      } else {
        throw new Error(result.message || "Không nhận được kết quả hợp lệ từ API")
      }
    } catch (error) {
      console.error("Error analyzing image:", error)
      setAnalysis(null)
      alert("Phân tích thất bại. Vui lòng thử lại hoặc kiểm tra backend.")
    } finally {
      setIsAnalyzing(false)
    }
  }, [])

  const handleImageUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (file) {
      const reader = new FileReader()
      reader.onload = (e) => {
        setUploadedImage(e.target?.result as string)
        setAnalysis(null)
      }
      reader.readAsDataURL(file)
    }
  }

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true })
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        setIsCameraActive(true)
      }
    } catch (error) {
      console.error("Error accessing camera:", error)
      alert("Không thể truy cập camera. Vui lòng kiểm tra quyền truy cập.")
    }
  }

  const stopCamera = () => {
    if (videoRef.current?.srcObject) {
      const tracks = (videoRef.current.srcObject as MediaStream).getTracks()
      tracks.forEach((track) => track.stop())
      videoRef.current.srcObject = null
    }
    setIsCameraActive(false)
  }

const captureImage = () => {
    if (videoRef.current && canvasRef.current) {
      const canvas = canvasRef.current
      const video = videoRef.current
      
      // 1. Xác định kích thước hình vuông (lấy cạnh nhỏ hơn của video làm chuẩn)
      const size = Math.min(video.videoWidth, video.videoHeight)
      
      // 2. Tính toán vị trí bắt đầu cắt để lấy chính giữa (Center Crop)
      const startX = (video.videoWidth - size) / 2
      const startY = (video.videoHeight - size) / 2

      // 3. Đặt kích thước canvas thành hình vuông
      canvas.width = size
      canvas.height = size

      const ctx = canvas.getContext("2d")
      if (ctx) {
        // 4. Vẽ ảnh đã cắt lên canvas
        // Cú pháp: drawImage(source, sx, sy, sWidth, sHeight, dx, dy, dWidth, dHeight)
        ctx.drawImage(
          video, 
          startX, startY, // Điểm bắt đầu cắt trên video gốc
          size, size,     // Kích thước vùng cắt trên video gốc
          0, 0,           // Điểm bắt đầu vẽ trên canvas
          size, size      // Kích thước vẽ trên canvas
        )

        // 5. Xuất ảnh ra base64 (lúc này đã là hình vuông)
        const imageData = canvas.toDataURL("image/jpeg")
        
        setUploadedImage(imageData)
        setAnalysis(null)
        stopCamera()
        setActiveTab("image")
      }
    }
  }
  const resetAnalysis = () => {
    setAnalysis(null)
    setUploadedImage(null)
    if (fileInputRef.current) {
      fileInputRef.current.value = ""
    }
  }

  return (
    <div className="min-h-screen bg-background">
      <header className="border-b bg-card/50 backdrop-blur supports-[backdrop-filter]:bg-card/50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <div className="flex items-center justify-center">
            <Brain className="h-8 w-8 text-primary mr-2" />
            <h1 className="font-montserrat font-black text-2xl">FaceAI Analysis</h1>
          </div>
        </div>
      </header>

      <div className="p-4 py-8">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-8">
            <h2 className="font-montserrat font-bold text-3xl lg:text-4xl text-foreground mb-2">
              Phân tích khuôn mặt bằng AI
            </h2>
            <p className="text-muted-foreground text-lg">
              Nhận diện độ tuổi, giới tính và chủng tộc với độ chính xác cao
            </p>
          </div>

          {/* Main Content */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Left Side - Image/Camera */}
            <div className="lg:col-span-2">
              <Card className="h-full">
                <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full h-full flex flex-col">
                  <CardHeader>
                    <TabsList className="grid w-full grid-cols-2">
                      <TabsTrigger value="image" className="flex items-center gap-2">
                        <Upload className="w-4 h-4" />
                        Tải ảnh lên
                      </TabsTrigger>
                      <TabsTrigger value="camera" className="flex items-center gap-2">
                        <Camera className="w-4 h-4" />
                        Camera trực tiếp
                      </TabsTrigger>
                    </TabsList>
                  </CardHeader>
                  <CardContent className="flex-1">
                    <TabsContent value="image" className="mt-0 h-full">
                      <div className="space-y-4">
                        {!uploadedImage ? (
                          <div className="border-2 border-dashed border-border rounded-lg p-12 text-center">
                            <Upload className="w-12 h-12 text-muted-foreground mx-auto mb-4" />
                            <p className="text-muted-foreground mb-4">
                              Tải lên ảnh để phân tích các thuộc tính khuôn mặt
                            </p>
                            <Button onClick={() => fileInputRef.current?.click()}>Chọn ảnh</Button>
                            <input
                              ref={fileInputRef}
                              type="file"
                              accept="image/*"
                              onChange={handleImageUpload}
                              className="hidden"
                            />
                          </div>
                        ) : (
                          <div className="space-y-4">
                            <div className="relative">
                              <img
                                src={uploadedImage || "/placeholder.svg"}
                                alt="Uploaded"
                                className="w-full h-96 object-contain rounded-lg border"
                              />
                            </div>
                            <div className="flex gap-2">
                              <Button
                                onClick={() => analyzeImageWithAPI(uploadedImage)}
                                disabled={isAnalyzing}
                                className="flex-1"
                              >
                                {isAnalyzing ? "Đang phân tích..." : "Phân tích khuôn mặt"}
                              </Button>
                              <Button variant="outline" onClick={resetAnalysis}>
                                <RotateCcw className="w-4 h-4 mr-2" />
                                Đặt lại
                              </Button>
                            </div>
                          </div>
                        )}
                      </div>
                    </TabsContent>

                    <TabsContent value="camera" className="mt-0 h-full">
                      <div className="space-y-4">
                        {/* Thay đổi ở đây: Thêm max-w-sm, aspect-square và mx-auto vào thẻ bao ngoài */}
                        <div className="relative w-full max-w-sm aspect-square mx-auto">
                          <video
                            ref={videoRef}
                            autoPlay
                            playsInline
                            // Thay đổi ở đây: w-full h-full để theo kích thước thẻ cha, giữ object-cover
                            className="w-full h-full object-cover rounded-lg border bg-muted"
                          />
                          <canvas ref={canvasRef} className="hidden" />
                          {!isCameraActive && (
                            <div className="absolute inset-0 flex items-center justify-center bg-muted rounded-lg">
                              <div className="text-center p-4"> {/* Thêm padding để text không sát lề quá */}
                                <Camera className="w-12 h-12 text-muted-foreground mx-auto mb-4" />
                                <p className="text-muted-foreground mb-4">
                                  Bật camera để chụp và phân tích
                                </p>
                              </div>
                            </div>
                          )}
                        </div>

                        {/* Phần nút bấm giữ nguyên, có thể thêm mx-auto max-w-sm nếu muốn nút bằng chiều rộng camera */}
                        <div className="flex gap-2 max-w-sm mx-auto w-full">
                          {!isCameraActive ? (
                            <Button onClick={startCamera} className="flex-1">
                              <Play className="w-4 h-4 mr-2" />
                              Bật camera
                            </Button>
                          ) : (
                            <>
                              <Button onClick={captureImage} className="flex-1">
                                Chụp & Phân tích
                              </Button>
                              <Button variant="outline" onClick={stopCamera}>
                                <Square className="w-4 h-4 mr-2" />
                                Dừng
                              </Button>
                            </>
                          )}
                        </div>
                      </div>
                    </TabsContent>
                  </CardContent>
                </Tabs>
              </Card>
            </div>

            {/* Right Side - Analysis Results */}
            <div className="lg:col-span-1">
              <Card className="h-full">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2">Kết quả phân tích</CardTitle>
                </CardHeader>
                <CardContent>
                  {!analysis && !isAnalyzing && (
                    <div className="text-center py-12">
                      <div className="w-16 h-16 bg-muted rounded-full flex items-center justify-center mx-auto mb-4">
                        <Camera className="w-8 h-8 text-muted-foreground" />
                      </div>
                      <p className="text-muted-foreground">Tải ảnh lên hoặc sử dụng camera để xem kết quả phân tích</p>
                    </div>
                  )}

                  {isAnalyzing && (
                    <div className="text-center py-12">
                      <div className="animate-spin w-8 h-8 border-2 border-primary border-t-transparent rounded-full mx-auto mb-4"></div>
                      <p className="text-muted-foreground">Đang phân tích các thuộc tính khuôn mặt...</p>
                    </div>
                  )}

                  {analysis && (
                    <div className="space-y-6">
                      {/* Age */}
                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <h3 className="font-semibold">Độ tuổi</h3>
                          <Badge variant="secondary">{analysis.confidence.age}% tin cậy</Badge>
                        </div>
                        <div className="text-2xl font-bold text-primary">{analysis.age} tuổi</div>
                      </div>

                      {/* Gender */}
                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <h3 className="font-semibold">Giới tính</h3>
                          <Badge variant="secondary">{analysis.confidence.gender}% tin cậy</Badge>
                        </div>
                        <div className="text-2xl font-bold text-primary">
                          {analysis.gender === "Male" ? "Nam" : "Nữ"}
                        </div>
                      </div>

                      {/* Race/Ethnicity */}
                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <h3 className="font-semibold">Chủng tộc</h3>
                          <Badge variant="secondary">{analysis.confidence.race}% tin cậy</Badge>
                        </div>
                        <div className="text-2xl font-bold text-primary">{analysis.race}</div>
                      </div>

                      {/* Overall Confidence */}
                      <div className="pt-4 border-t">
                        <h3 className="font-semibold mb-2">Độ tin cậy tổng thể</h3>
                        <div className="text-lg">
                          {Math.round(
                            (analysis.confidence.age + analysis.confidence.gender + analysis.confidence.race) / 3,
                          )}
                          %
                        </div>
                      </div>
                    </div>
                  )}
                </CardContent>
              </Card>
            </div>
          </div>
        </div>
      </div>

      <footer className="border-t bg-card/50 mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <div className="text-center text-sm text-muted-foreground">
            <p>&copy; 2025 FaceAI. Hệ thống phân tích khuôn mặt bằng AI</p>
          </div>
        </div>
      </footer>
    </div>
  )
}
