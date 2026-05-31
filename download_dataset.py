import os
import random
from datasets import load_dataset
from tqdm import tqdm

random.seed(42)

# 1. Tạo cấu trúc thư mục YOLO
base_dir = "dataset"
splits = ["train", "val"]
for split in splits:
    os.makedirs(os.path.join(base_dir, "images", split), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "labels", split), exist_ok=True)

print("Đang kết nối và tải tập dữ liệu train duy nhất từ Hugging Face...")
hf_dataset = load_dataset("hiennguyen9874/Robotoflow-FireAndSmokeDataset")

full_data = hf_dataset["train"]
total_items = len(full_data)

indices = list(range(total_items))
random.shuffle(indices)

split_index = int(total_items * 0.8)
train_indices = indices[:split_index]
val_indices = indices[split_index:]

# BẢNG ÁNH XẠ: Chuyển chữ thành số ID theo chuẩn cấu hình YAML
class_mapping = {
    "fire": 0,
    "smoke": 1
}

# 3. Hàm xử lý chuyển đổi và lưu ảnh + nhãn sạch
def process_and_save(target_indices, yolo_split_name):
    print(f"\nĐang xử lý và lưu dữ liệu cho tập: [{yolo_split_name.upper()}]...")
    
    for idx, data_idx in enumerate(tqdm(target_indices)):
        item = full_data[int(data_idx)]
        file_name = f"img_{yolo_split_name}_{idx}"
        
        # A. Lưu hình ảnh
        img = item["image"]
        img_path = os.path.join(base_dir, "images", yolo_split_name, f"{file_name}.jpg")
        img.convert("RGB").save(img_path)
        
        width, height = img.size
        
        # B. Xử lý nhãn (Bounding Boxes) chuẩn YOLO
        label_path = os.path.join(base_dir, "labels", yolo_split_name, f"{file_name}.txt")
        objects = item.get("objects", {})
        
        bboxes = objects.get("bbox", [])
        categories = objects.get("category", [])
        
        with open(label_path, "w") as f:
            for bbox, cat in zip(bboxes, categories):
                # Ép kiểu tên danh mục về dạng chữ thường và xóa khoảng trắng thừa
                cat_str = str(cat).strip().lower()
                
                # Tìm ID số tương ứng, nếu không nằm trong danh mục thì mặc định gán lớp 0 (fire)
                cat_id = class_mapping.get(cat_str, 0)
                
                # Tính toán đưa về tỉ lệ 0 -> 1 theo chuẩn YOLO [x_center, y_center, width, height]
                x_min, y_min, w, h = bbox
                x_center = (x_min + w / 2) / width
                y_center = (y_min + h / 2) / height
                yolo_w = w / width
                yolo_h = h / height
                
                # Giới hạn giá trị trong khoảng từ 0.0 đến 1.0
                x_center = min(max(x_center, 0.0), 1.0)
                y_center = min(max(y_center, 0.0), 1.0)
                yolo_w = min(max(yolo_w, 0.0), 1.0)
                yolo_h = min(max(yolo_h, 0.0), 1.0)
                
                # Ghi số ID lớp thay vì ghi chuỗi chữ văn bản
                f.write(f"{cat_id} {x_center:.6f} {y_center:.6f} {yolo_w:.6f} {yolo_h:.6f}\n")

# 4. Thực thi chia tách dữ liệu sạch
process_and_save(train_indices, "train")
process_and_save(val_indices, "val")

print("\n SỬA LỖI FORMAT NHÃN THÀNH CÔNG!")
print("Bây giờ bạn hãy chạy lại lệnh: python train_cpu.py")