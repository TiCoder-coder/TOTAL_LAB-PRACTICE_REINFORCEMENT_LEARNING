# reports/ — Báo cáo HTML tự chứa của Lab 1

- **Motivation/Background**: Notebook là môi trường thí nghiệm nhưng không thuận tiện để chia sẻ hoặc in. Cần một báo cáo HTML độc lập, tự chứa mọi hình, để reviewer đọc kết quả mà không phải chạy lại notebook.
- **Purpose**: Lưu báo cáo HTML tổng hợp kết quả Lab 1 và thư mục hình asset đi kèm.
- **Overview Pipeline**: `html_report.generate_lab1_html_report` / `build_html_report_from_notebook` → `lab1_report.html` + `assets/`.
- **Detailed Plan**: Nội dung thư mục; nguồn sinh; tính chất tự chứa; cập nhật.
- **References**: [`lab1_report.html`](lab1_report.html), [`assets/`](assets/), [`../src/visualization/html_report.py`](../src/visualization/html_report.py), [`../notebook/`](../notebook/).
- **Created**: 2026-12-23T08:51:00+07:00
- **Last Updated**: 2026-12-23T08:51:00+07:00

---

## 1. Nội dung thư mục

| Vị trí | Vai trò |
|---|---|
| [`lab1_report.html`](lab1_report.html) | Báo cáo HTML tự chứa (khoảng 3.6 MB) nhúng hình dạng base64 |
| [`assets/`](assets/) | 20 file PNG là các hình đã xuất của báo cáo |

## 2. Nguồn sinh

Báo cáo được tạo bởi pipeline trong [`../src/visualization/html_report.py`](../src/visualization/html_report.py):

- `generate_lab1_html_report(output_dir, ...)`: chạy lại thí nghiệm Lab 1 và lưu asset + HTML.
- `build_html_report_from_notebook(...)`: dựng HTML từ notebook đã chạy.
- `inject_notebook_sections_into_html(...)`: chèn section notebook vào HTML.

## 3. Tính chất tự chứa

`lab1_report.html` nhúng hình trực tiếp bằng data-URI base64 (`_save_figure`), nên không phụ thuộc file ngoài khi mở. `assets/` giữ bản PNG rời để tái sử dụng và kiểm tra.

## 4. Cập nhật

Khi source hoặc notebook thay đổi, tái sinh báo cáo bằng pipeline trên thay vì sửa tay HTML hay PNG. Đây là artifact sinh tự động, không phải source code.
