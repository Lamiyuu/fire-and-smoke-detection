import os
import random
import matplotlib.pyplot as plt
from ultralytics import YOLO

# 1. Nạp mô hình bạn vừa train xong (Trọng số tốt nhất)
model_path = r"runs\detect\train\weights\best.pt"
model = YOLO(model_path)

# 2. Đường dẫn tới thư mục ảnh Validation mà bạn đã chia từ trước
image_dir = r"dataset\images\val"

# Lấy danh sách toàn bộ file ảnh .jpg trong thư mục đó
all_images = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]

if len(all_images) == 0:
    print(f"❌ Không tìm thấy ảnh nào trong thư mục {image_dir}. Bạn hãy kiểm tra lại đường dẫn!")
    exit()

# 3. Chọn NGẪU NHIÊN 4 bức ảnh để test (Thay đổi số 4 nếu muốn test nhiều hoặc ít hơn)
num_samples = min(4, len(all_images))
selected_images = random.sample(all_images, num_samples)
image_paths = [os.path.join(image_dir, img) for img in selected_images]

print(f"📸 Đang tiến hành quét ngẫu nhiên {num_samples} ảnh bằng CPU...")

# 4. Chạy nhận diện (Inference)
# - conf=0.45: Chỉ giữ lại các dự đoán có độ tự tin từ 45% trở lên
# - save=True: Tự động lưu ảnh đã vẽ khung vào ổ cứng
results = model(image_paths, conf=0.35, save=True, project="runs/detect", name="predict_images")

print("\n📊 QUÁ TRÌNH NHẬN DIỆN HOÀN TẤT!")
print(f"💾 Ảnh kết quả đã được lưu tại thư mục: runs\\detect\\predict_images\\")

# 5. Hiển thị trực tiếp 4 ảnh kết quả lên màn hình bằng Matplotlib theo dạng lưới (Grid)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel() # Phẳng hóa mảng 2D thành 1D để dễ dùng vòng lặp

for i, result in enumerate(results):
    # Lấy ảnh đã được YOLO vẽ sẵn khung (Bounding Box)
    annotated_img = result.plot()
    
    # Hiển thị lên từng ô của lưới
    axes[i].imshow(annotated_img)
    axes[i].axis('off')
    axes[i].set_title(f"Ảnh test thứ {i+1}", fontsize=10)

# Ẩn các ô thừa nếu số lượng ảnh lấy ra nhỏ hơn 4
for j in range(i + 1, 4):
    fig.delaxes(axes[j])

plt.tight_layout()
print("🖥️ Đang bật cửa sổ hiển thị kết quả trực quan...")
plt.show()