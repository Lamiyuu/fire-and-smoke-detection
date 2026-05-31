from ultralytics import YOLO

def main():
    # 1. Khởi tạo mô hình YOLO26 cấu trúc Nano (siêu nhẹ, hợp với CPU)
    model = YOLO("yolo26n.pt")

    # 2. Tiến hành huấn luyện khống chế chạy bằng CPU
    print("--- BẮT ĐẦU HUẤN LUYỆN TRÊN CPU ---")
    model.train(
        data="fire_smoke.yaml", # File cấu hình đã tạo ở Bước 2
        epochs=10,              # Số lượt học (chạy CPU nên để ít tầm 10-20 để thử nghiệm)
        imgsz=416,              # Giảm kích thước ảnh xuống 416x416 giúp CPU chạy nhanh hơn
        batch=4,                # Batch size nhỏ (4 hoặc 8) để tránh tràn RAM CPU
        device="cpu",           # ÉP BUỘC CHẠY BẰNG CPU
        workers=1               # Số luồng CPU xử lý dữ liệu (tùy cấu hình máy bạn)
    )
    print("--- HUẤN LUYỆN HOÀN TẤT ---")

if __name__ == "__main__":
    main()