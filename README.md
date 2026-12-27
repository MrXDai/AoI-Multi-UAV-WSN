# AoI-Multi-UAV Data Collection

Bản triển khai lại **không chính thức** bằng Python cho quy trình thu thập dữ liệu đa UAV gồm **SCADC + CUKK-Means + AOTPACO**, dựa trên bài báo IEEE TWC 2023 của Gao, Zhu và Zhai.

> Đây là mã nguồn do chủ repository tự triển khai cho mục đích học tập và nghiên cứu; không liên kết hoặc được xác nhận bởi nhóm tác giả bài báo. Kết quả không được đảm bảo trùng khớp hoàn toàn với bài báo vì một số tham số và chi tiết triển khai phải được lựa chọn khi tái lập.

## Phạm vi

- Mã chạy hiện tại thực hiện SCADC để tìm các điểm CP, CUKK-Means để phân cụm cho UAV và AOTPACO để tối ưu quỹ đạo.
- Các thuật toán đối chứng trong bài báo và kịch bản truyền trực tiếp BS chưa được tích hợp vào luồng chạy `run.py`.
- Hai cấu hình mẫu là `configs/config.json` (kịch bản cảm biến phân bố theo cụm, tham số kênh không đồng nhất) và `configs/paper_original.json` (cấu hình gần với thông số bài báo hơn).
- Một số giả định triển khai ảnh hưởng đến kết quả, bao gồm cách đặt `beta_db`, hệ số giảm chấn SCADC và cách ổn định hàm đánh giá Pareto. Vì vậy, `paper_original.json` là cấu hình tái lập gần đúng, không phải đảm bảo tái tạo chính xác kết quả bài báo.

## Yêu cầu

- Python **3.10 trở lên**.
- Các thư viện được liệt kê trong [`requirements.txt`](requirements.txt): NumPy, pandas, Matplotlib và SciPy.
- Không bắt buộc dùng VS Code. Có thể chạy từ PowerShell, Command Prompt, Windows Terminal, Terminal trên macOS/Linux hoặc môi trường Python khác.

## Cài đặt

Mở terminal tại thư mục dự án (thư mục có `run.py`, `analyze.py` và `requirements.txt`), rồi tạo môi trường ảo và cài dependencies.

**Windows PowerShell:**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows Command Prompt (cmd.exe):**

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu máy Windows không có lệnh `py`, dùng `python -m venv .venv` thay cho dòng đầu; cần chắc chắn `python` trỏ đến Python 3.10 trở lên.

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Sau khi kích hoạt môi trường ảo, lệnh `python` trong các hướng dẫn bên dưới sẽ dùng Python và các thư viện vừa cài. Nếu không dùng môi trường ảo, hãy cài dependencies bằng đúng Python interpreter sẽ chạy mô phỏng.

## Chạy mô phỏng và phân tích

Chạy các lệnh từ thư mục gốc của dự án:

```bash
# Chạy cấu hình mặc định (configs/config.json)
python run.py

# Hoặc chỉ định một cấu hình rõ ràng
python run.py --config configs/config.json

# Chạy cấu hình gần với bài báo
python run.py --config configs/paper_original.json
```

Khi mô phỏng hoàn tất, phân tích dữ liệu và tạo bảng thống kê/biểu đồ cho cùng cấu hình:

```bash
python analyze.py --config configs/config.json
# hoặc
python analyze.py --config configs/paper_original.json
```

`analyze.py` cần CSV đã được tạo bởi `run.py`; chạy phân tích trước khi có dữ liệu sẽ báo không tìm thấy kết quả. Có thể phân tích trực tiếp thư mục kết quả đã có:

```bash
python analyze.py --dir results/clustered_heterogeneous_v1
```

Các đường dẫn tương đối trong lệnh được tính từ thư mục dự án, không phụ thuộc terminal đang mở ở đâu. Tuy vậy, nên chạy từ thư mục gốc như ví dụ để dễ theo dõi.

### Chạy bằng VS Code (tùy chọn)

Có thể chạy các tác vụ đã khai báo trong [tasks.json](.vscode/tasks.json) mà không cần dùng debugger:

1. Mở thư mục gốc của dự án trong VS Code.
2. Cài/bật extension Python của VS Code và chọn interpreter đã cài dependencies (Python: Select Interpreter). Extension chỉ cần cho cách chạy task này.
3. Nhấn **Ctrl+Shift+B**, chọn một task `Run`, `Analyze` hoặc `Run + Analyze` cho cấu hình mong muốn.

Task `Run + Analyze` chạy mô phỏng trước rồi mới phân tích kết quả. Cấu hình `paper_original.json` có thể chạy lâu; xem phần lưu ý bên dưới trước khi chọn task này. VS Code chỉ là cách chạy tùy chọn; các lệnh terminal ở trên vẫn dùng độc lập.

## Lưu ý khi chạy

- Cả hai cấu hình mẫu đều có 5 số lượng UAV và 30 seed, tương đương **150 lượt thực nghiệm cho mỗi cấu hình**. Cấu hình `paper_original.json` hiện dùng 30 seed; hãy kiểm tra `experiment.num_seeds` trong file cấu hình trước khi chạy nếu bạn đã thay đổi giá trị này. Thử cấu hình nhỏ trước khi chạy toàn bộ.
- Mô phỏng sử dụng nhiều tiến trình song song (`max_workers` hiện là 10 trong cả hai cấu hình mẫu). Nếu máy thiếu bộ nhớ, quá nóng hoặc hệ thống chậm, hãy giảm `experiment.max_workers` trong file cấu hình.
- Kết quả được ghi vào `output_dir/scenario_name` (mặc định `results/<scenario_name>`). Chạy lại cùng `scenario_name` sẽ ghi lại các CSV; chạy phân tích sẽ cập nhật các bảng/biểu đồ cùng tên. Đổi `scenario_name` nếu muốn giữ riêng các lần chạy.
- `run.py` sao chép cấu hình được dùng thành `used_config.json` trong thư mục kết quả để lưu dấu cấu hình chạy.
- Để thử nhanh, giảm `experiment.num_seeds` và/hoặc `experiment.uav_counts`; kết quả ít seed không tương đương độ tin cậy thống kê của lần chạy đầy đủ.
- Một lần chạy có thể không tạo được dữ liệu hội tụ; khi đó `convergence_results.csv` và biểu đồ hội tụ sẽ không có. Các biểu đồ và bảng thống kê khác vẫn được tạo nếu có CSV mô phỏng.
- Nếu chỉ đổi cách hiển thị/phân tích, không cần chạy lại mô phỏng: dùng `analyze.py` với `--config` hoặc `--dir`. Những thay đổi ảnh hưởng đến mô hình, thuật toán hay dữ liệu đầu vào cần chạy lại `run.py`.

## Kết quả

Khi chạy mô phỏng, thư mục `results/<scenario_name>/` được tạo trên máy của bạn và thường chứa:

- `simulation_results.csv`: kết quả từng lượt chạy.
- `convergence_results.csv`: dữ liệu hội tụ, nếu được tạo.
- `statistical_summary.csv`: thống kê được xuất khi chạy `analyze.py`.
- `figures/`: các biểu đồ được tạo khi phân tích và sơ đồ topology nếu được bật trong cấu hình.
- `used_config.json`: bản cấu hình được sử dụng cho mô phỏng.

Thư mục `results/` và các kết quả mô phỏng được tạo ra không được đưa lên GitHub (được loại trừ trong `.gitignore`). Vì vậy repository hiện không cung cấp sẵn kết quả baseline original hay kết quả của các lần chạy trước. Hãy chạy `run.py` để tạo dữ liệu cho cấu hình mong muốn rồi dùng `analyze.py` để phân tích; không giả định rằng các file kết quả có sẵn trong một bản checkout.

## Tùy chỉnh cấu hình và xử lý sự cố

[`note.txt`](note.txt) là hướng dẫn chi tiết cho các tùy chọn trong JSON, tạo kịch bản mới, cấu hình phân bố cảm biến/kênh truyền, phân tích kết quả và các tình huống thường gặp. Ưu tiên chỉnh file JSON thay vì sửa mã trong `src/`.

Một số kiểm tra nhanh:

- Windows báo `UnicodeEncodeError` khi in tiếng Việt: bật UTF-8 cho phiên terminal trước khi chạy. Trong PowerShell dùng `$env:PYTHONUTF8 = "1"`; trong Command Prompt dùng `set PYTHONUTF8=1`.
- Cách xử lý lỗi cài thư viện, đường dẫn cấu hình, CSV thiếu hoặc kết quả cũ được ghi chi tiết trong [`note.txt`](note.txt).

## Trích dẫn bài báo

Xingxia Gao, Xiumin Zhu, and Linbo Zhai, *“AoI-Sensitive Data Collection in Multi-UAV-Assisted Wireless Sensor Networks,”* *IEEE Transactions on Wireless Communications*, vol. 22, no. 8, pp. 5185–5197, Aug. 2023. DOI: [10.1109/TWC.2022.3232366](https://doi.org/10.1109/TWC.2022.3232366).

```bibtex
@article{gao2023aoi,
  author  = {Gao, Xingxia and Zhu, Xiumin and Zhai, Linbo},
  title   = {AoI-Sensitive Data Collection in Multi-UAV-Assisted Wireless Sensor Networks},
  journal = {IEEE Transactions on Wireless Communications},
  volume  = {22},
  number  = {8},
  pages   = {5185--5197},
  month   = aug,
  year    = {2023},
  doi     = {10.1109/TWC.2022.3232366}
}
```
