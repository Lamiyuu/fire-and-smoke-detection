import cv2
from ultralytics import YOLO

# 1. Khởi tạo mô hình YOLO26 (Phiên bản Nano siêu nhẹ, hệ thống sẽ tự tải về trong lần đầu chạy)
model = YOLO("yolo26n.pt")

# 2. Đường dẫn tới bức ảnh của bạn
image_path = "test.jpg"

# 3. Chạy nhận diện vật thể (Inference)
print("Đang quét ảnh, vui lòng đợi giây lát...")
results = model(image_path)

# 4. Hiển thị kết quả trực tiếp lên màn hình
# Lấy kết quả đầu tiên từ danh sách
annotated_image = results[0].plot()  # Hàm này tự vẽ khung và nhãn lên ảnh

# Dùng OpenCV hiển thị cửa sổ ảnh
cv2.imshow("Ket qua nhan dien YOLO26", annotated_image)

print("Nhấn một phím bất kỳ trên bàn phím (khi đang chọn cửa sổ ảnh) để đóng chương trình.")
cv2.waitKey(0)  # Đợi người dùng nhấn phím để tắt cửa sổ
cv2.destroyAllWindows()