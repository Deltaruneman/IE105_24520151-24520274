# IE105 — Phát hiện bất thường trong giao dịch tài chính

Ứng dụng FastAPI và dashboard phân tích giao dịch PaySim, so sánh 8 mô hình và lưu hàng đợi rà soát bằng SQLite.

Ba nhóm kết quả: ứng viên báo cáo theo ngưỡng, dấu hiệu cần rà soát AML và điểm bất thường từ mô hình. PaySim là dữ liệu mô phỏng; kết quả không kết luận hành vi rửa tiền. Trường thiếu dữ liệu được giữ `NA`.

## Cấu trúc

| Thành phần | Nội dung |
| --- | --- |
| `core/` | Đặc trưng, quy tắc, huấn luyện và dự đoán |
| `app/` | REST API, schema và SQLite |
| `frontend/` | Dashboard, giao dịch đơn, CSV và hàng đợi |
| `tests/` | Kiểm thử nghiệp vụ, API và gói model |
| `train.py`, `run_server.py` | Huấn luyện và chạy local |
| `render_deploy.py`, `render.yaml` | Xuất model và deploy Render |
| `IE105_WebApp_Colab.ipynb` | Train trên Colab, xuất model lên Drive |
| `IE105_Phat_Hien_Rui_Ro_Giao_Dich_VN_Optimized.ipynb` | Notebook nghiên cứu |

## Chạy local

Dùng Python 3.12, chạy tại thư mục chứa `requirements.txt`:

```bash
pip install -r requirements-train.txt
python train.py --max-step 48
python run_server.py
```

Mở [dashboard](http://127.0.0.1:8000) hoặc [tài liệu API](http://127.0.0.1:8000/docs).
Dùng `python train.py --demo-synthetic` để thử nhanh bằng dữ liệu giả lập; dùng `--csv <duong-dan>` để train từ CSV PaySim có sẵn.

## Deploy Render Free

1. Mở `IE105_WebApp_Colab.ipynb`, điền đường dẫn dự án trên Drive và chạy các cell.
2. Lấy link chia sẻ **Viewer / Anyone with the link** của `ie105-render-bundle.zip` trên Drive.
3. Đẩy mã nguồn lên GitHub. Trên [Render](https://dashboard.render.com), chọn **New → Blueprint** và kết nối repository chứa `render.yaml`.
4. Điền `PYTHON_VERSION` theo kết quả export và `IE105_DRIVE_BUNDLE_URL` bằng link ZIP. Giữ gói **Free**.
5. Sau deploy, mở `/api/health`, kiểm tra `model_ready: true`, rồi mở `/` để dùng dashboard.

Render tải model khi build, không cần giữ Colab chạy. Khi đổi model, chọn **Manual Deploy → Clear build cache & deploy**.
Gói ZIP chỉ chứa model, metrics và phiên bản môi trường; chỉ nạp model do bạn tạo. Nếu Render không hỗ trợ môi trường train, cần train và export lại bằng phiên bản được hỗ trợ.

**Giới hạn demo:** Render Free ngủ sau 15 phút không có truy cập. SQLite, hàng đợi và file CSV trên ổ tạm có thể mất khi restart; lịch sử dùng cho đặc trưng 24h cũng bắt đầu lại. Bộ nhớ cần đủ cho 8 model. API chưa có đăng nhập, chỉ dùng dữ liệu demo. [Chi tiết Render Free](https://render.com/docs/free).

## Kiểm thử

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```
