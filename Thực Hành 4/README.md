# Thực hành 4

Dịch Anh–Việt trên small-PhoMT. Encoder và decoder dùng LSTM 3 lớp, hidden size 256. Bài 2 dùng encoder hai chiều (256 mỗi chiều), additive attention và maxout. Bài 3 dùng Luong global attention với điểm general. Huấn luyện 5 epoch bằng Adam.

| Bài | Mô hình | ROUGE-L test |
|---|---|---:|
| 1 | LSTM | 0.1708 |
| 2 | BiLSTM encoder + Bahdanau attention | 0.3011 |
| 3 | LSTM + Luong attention | 0.2208 |

[Notebook bài làm](assignments.ipynb) có kết quả và đồ thị của cả ba bài.

Code chia thành `data_utils/` cho dữ liệu và từ điển, `models/` cho mô hình dịch, `training/` cho huấn luyện và ROUGE-L, `utils/` cho đồ thị. Chọn bài chạy bằng `main.py`.

Tải [small-PhoMT](https://drive.google.com/drive/folders/186OAOuSEYEDVcry7WP5UBdqECXo26QAb) và đặt `small-train.json`, `small-dev.json`, `small-test.json` trong `data/small-PhoMT/`. Chạy các lệnh sau trong thư mục `Thực Hành 4` bằng môi trường PyTorch có CUDA.

```bash
pip install -r requirements.txt
python main.py --assignment 1
python main.py --assignment 2
python main.py --assignment 3
```
