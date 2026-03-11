# 🏥 MedGemma Fine-tuning — Colorectal Cancer Tissue Classification

Project thực hiện Fine-tuning **MedGemma-1.5-4B-IT** bằng kỹ thuật **LoRA (SFT)** để phân loại mô bệnh học đại trực tràng (CRC) trên bộ dữ liệu **NCT-CRC-HE-100K**.

🔗 **Model Checkpoint**: [hoangnguyen311111/medgemma-1.5-4b-it-merged-lora-crc100k](https://huggingface.co/hoangnguyen311111/medgemma-1.5-4b-it-merged-lora-crc100k)

---

## 📈 Kết quả đánh giá (CRC-VAL-HE-7K)

Sau khi thực hiện đánh giá trên tập dữ liệu **CRC-VAL-HE-7K** (7,180 ảnh), mô hình sau khi Fine-tuning đạt được sự cải thiện vượt bậc:

| Mô hình | Accuracy | F1 Score (Weighted) |
| :--- | :---: | :---: |
| **MedGemma Baseline** | 43.0% | 0.352 |
| **MedGemma Fine-tuned** | **94.2%** | **0.939** |

---

## 📁 Cấu trúc project

```
Medgemma/
├── src/
│   ├── config.py            # Cấu hình model, dataset, hyperparameters
│   ├── dataset.py           # Load và xử lý dữ liệu
│   ├── model.py             # Load model & cấu hình LoRA/QLoRA
│   ├── train.py             # Script huấn luyện (SFTTrainer)
│   ├── merge_model.py       # Hợp nhất trọng số LoRA vào model gốc
│   ├── run_evaluation.py    # Script đánh giá ( Accuracy, F1)
│   └── push_model.py        # Đẩy model lên Hugging Face Hub
├── requirements.txt         # Các thư viện cần cài đặt
└── README.md
```

---

## 🔬 Báo cáo kỹ thuật Fine-tuning

### 1. Quantization
Vì MedGemma là mô hình lớn, project sử dụng kỹ thuật **QLoRA** để giảm dung lượng bộ nhớ VRAM:
- **4-bit NormalFloat**: Mô hình gốc được load ở chế độ 4-bit thông qua **BitsAndBytesConfig**.
- **Double Quantization**: Sử dụng `bnb_4bit_use_double_quant=True` để tối ưu hóa bộ nhớ.
- **Compute Dtype**: Sử dụng **bfloat16** cho quá trình huấn luyện.

### 2. Low-Rank Adaptation (LoRA)
- **Rank**: Sử dụng `r=16` để cân bằng giữa khả năng học và chi phí tài nguyên.
- **Alpha**: Thiết lập là 16.
- **Target Modules**: Áp dụng cho **all-linear layers** để mô hình thích nghi tốt nhất với hình ảnh y khoa.
- **Modules to Save**: Các lớp **lm_head** và **embed_tokens** được huấn luyện trực tiếp để học từ vựng y khoa chuyên sâu.

### 3. Hyperparameters
- **Learning Rate**: `2e-4`.
- **Effective Batch Size**: 16 (Batch size 4 x Gradient Accumulation 4).
- **Epoch**: 1 vòng trên 100,000 ảnh (NCT-CRC-HE-100K).

### 4. Supervised Fine-Tuning (SFT)
- Sử dụng thư viện **trl** và class **SFTTrainer**.
- **Gradient Checkpointing**: Kích hoạt để tiết kiệm VRAM.
- **Chat Template**: Định dạng dữ liệu theo đúng chuẩn hội thoại của Google MedGemma.

---

## 🔖 Các lớp mô phân loại (9 classes)

| Ký hiệu | Tên lớp |
|----------|---------|
| A | Adipose (mô mỡ) |
| B | Background (nền) |
| C | Debris (mảnh vụn) |
| D | Lymphocytes (bạch cầu lympho) |
| E | Mucus (chất nhầy) |
| F | Smooth muscle (cơ trơn) |
| G | Normal colon mucosa (niêm mạc đại tràng bình thường) |
| H | Cancer-associated stroma (mô đệm liên quan ung thư) |
| I | Colorectal adenocarcinoma epithelium (biểu mô ung thư tuyến) |

---

## 🚀 Hướng dẫn sử dụng

### 1. Cài đặt môi trường
```bash
conda create -n medgemma python=3.11 -y
conda activate medgemma
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Đánh giá (Evaluation)
```bash
# Tải model đã merge
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='hoangnguyen311111/medgemma-1.5-4b-it-merged-lora-crc100k', local_dir='./checkpoints/medgemma-1.5-4b-it-merged')"

# Chạy script eval
python src/run_evaluation.py
```

### 3. Huấn luyện (Training)
```bash
# Sửa đường dẫn dataset trong src/config.py
python src/train.py
```

---

## 📚 Tài liệu tham khảo
- **MedGemma:** [google/medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it)
- **Dataset (NCT-CRC-HE-100K & CRC-VAL-HE-7K):** [Zenodo - DOI 10.5281/zenodo.1214456](https://zenodo.org/records/1214456)
