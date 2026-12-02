# Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao

Đồ án cơ sở trong Khoa học dữ liệu, lớp **UD24KDL1**, Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh.

- **Giảng viên hướng dẫn:** GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
- **Sinh viên:** Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
- **Liên hệ:** bang.le18@hcmut.edu.vn

YOLO11-seg nhận dạng `car`, `truck`, `bus`, `motorcycle`; từ mặt nạ mỗi xe, chương trình dựng bao lồi trực giao bằng thuật toán Graham (mặc định, nhanh hơn) hoặc QuickHull (`--algorithm quickhull`).

## Cài đặt

Cần Python 3.11 (Windows hoặc macOS).

```bash
git clone https://github.com/levienbang/yolo11.git
cd yolo11

# macOS
python3.11 -m venv .venv
source .venv/bin/activate

# Windows (Command Prompt)
py -3.11 -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

Trọng số YOLO11 tự tải về ở lần chạy đầu.

## Chạy

```bash
# Ảnh: mặc định chạy 5 ảnh trong bộ dữ liệu có sẵn, kết quả ở outputs/demo-images/
python demo_image.py
python demo_image.py --input duong/dan/anh.jpg

# Video
python run_yolo11l_seg.py --input duong/dan/video.mp4 --algorithm ograham --output-dir outputs/video-1
# Góc khác: 135 cho cạnh "\", 60 cho cạnh nghiêng 60°
python run_yolo11l_seg.py --input duong/dan/video.mp4 --algorithm obeta --beta 135 --output-dir outputs/video-2

# Bao π/2 và bao β song song (ra 2 video + IoU giữa hai bao trong CSV)
python run_yolo11l_seg.py --input duong/dan/video.mp4 --algorithm ograham-obeta --beta 45 --output-dir outputs/video-3

# Thêm GPU và cửa sổ xem trực tiếp
python run_yolo11l_seg.py --input duong/dan/video.mp4 --algorithm obeta --beta 45 --device 0 --show --output-dir outputs/video-4
# Đánh giá trên 100 ảnh Việt Nam có nhãn
python evaluate_yolo11l_seg.py

# Thí nghiệm chính: tách/gộp khi hộp của hai xe đè nhau (hộp so với bao)
python scripts/split_merge_experiment.py
```

Dữ liệu: `datasets/vietnam-seg-review-100/` gồm 100 ảnh với 540 xe có nhãn polygon, lấy từ Roboflow, giấy phép CC BY 4.0.

## Thư viện chính và giấy phép

| Thư viện | Giấy phép |
|---|---|
| Ultralytics 8.4.37 (YOLO11, ByteTrack) | AGPL-3.0 |
| PyTorch 2.10, torchvision 0.25 | BSD-3-Clause |
| OpenCV 4.13 | Apache-2.0 |
| NumPy 2.4 | BSD-3-Clause |
| Matplotlib 3.10 | PSF (kiểu BSD) |
| PyYAML 6.0, lap 0.5 | MIT, BSD-2-Clause |

Mã nguồn phát hành theo **GNU AGPL-3.0-or-later** (xem [`LICENSE`](LICENSE)), vì chương trình dùng Ultralytics vốn theo AGPL-3.0. Đầu mỗi tệp mã nguồn đều ghi `SPDX-License-Identifier: AGPL-3.0-or-later`.
