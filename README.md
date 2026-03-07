# 🏥 MedGemma Fine-tuning — Colorectal Cancer Tissue Classification

Fine-tuning **MedGemma-1.5-4B-IT** bằng **LoRA (SFT)** để phân loại mô học bệnh lý đại trực tràng (CRC) trên bộ dữ liệu **NCT-CRC-HE-100K**.

---

## 📁 Cấu trúc dự án

```
Medgemma/
├── src/
│   ├── config.py            # Cấu hình model, dataset, hyperparameters
│   ├── dataset.py           # Load và xử lý dữ liệu
│   ├── model.py             # Load model & cấu hình LoRA/QLoRA
│   ├── train.py             # Script huấn luyện (SFTTrainer)
│   ├── run_evaluation.py    # Script đánh giá (Accuracy, F1)
│   └── push_model.py        # Đẩy model lên Hugging Face Hub
├── requirements.txt         # Các thư viện cần cài đặt
└── README.md
```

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

# 📊 Phần 1: Evaluation (Đánh giá model đã fine-tune)

## Bước 1: Tạo môi trường ảo

```bash
conda create -n medgemma python=3.11 -y
conda activate medgemma
```

## Bước 2: Cài đặt thư viện

```bash
cd /home/hoangnv/AICD_HA/Medgemma
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Bước 3: Đăng nhập Hugging Face

Bạn cần token Hugging Face để tải model. Đăng nhập bằng lệnh:

```bash
huggingface-cli login
```

> Nhập token của bạn khi được hỏi. Lấy token tại: https://huggingface.co/settings/tokens

## Bước 4: Tải model đã fine-tune

Model đã fine-tune được lưu trên Hugging Face Hub:

🔗 **Model:** [hoangnguyen311111/finetune-medgemma-1.5-4b-it-sft-lora-crc100k](https://huggingface.co/hoangnguyen311111/finetune-medgemma-1.5-4b-it-sft-lora-crc100k)

Tải model về thư mục `checkpoints/`:

```bash
# Cài đặt huggingface_hub nếu chưa có
pip install huggingface_hub

# Tải model
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='hoangnguyen311111/finetune-medgemma-1.5-4b-it-sft-lora-crc100k',
    local_dir='./checkpoints/medgemma-1.5-4b-it-sft-lora-crc100k'
)
print('✅ Tải model thành công!')
"
```

## Bước 5: Tải dataset đánh giá (CRC-VAL-HE-7K)

🔗 **Dataset 7K (test):** [https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip](https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip)

```bash
# Tải và giải nén dataset 7K
wget https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip
unzip CRC-VAL-HE-7K.zip -d ./CRC-VAL-HE-7K
rm CRC-VAL-HE-7K.zip
```

> Dataset sẽ được giải nén vào thư mục `./CRC-VAL-HE-7K` chứa **7,180 ảnh** mô bệnh học.

## Bước 6: Chạy evaluation

```bash
cd src
python run_evaluation.py
```

Script sẽ đánh giá cả **baseline model** (MedGemma gốc) và **fine-tuned model**, in ra kết quả:

```
Evaluating Baseline Model...
Baseline metrics: {'accuracy': ..., 'f1': ...}

Evaluating Fine-tuned Model...
Fine-tuned metrics: {'accuracy': ..., 'f1': ...}
```

---

# 🚀 Phần 2: Training (Huấn luyện lại model từ đầu)

Nếu bạn muốn **train lại model** từ đầu, làm theo các bước sau:

## Bước 1: Tải model gốc MedGemma

🔗 **Model gốc:** [google/medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it)

> Model sẽ được tự động tải từ Hugging Face khi chạy script train. Bạn chỉ cần đảm bảo đã đăng nhập Hugging Face (xem Bước 3 ở Phần 1).

## Bước 2: Tải dataset huấn luyện (NCT-CRC-HE-100K)

🔗 **Dataset 100K (train):** [https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip](https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip)

```bash
# Tải và giải nén dataset 100K
wget https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip
unzip NCT-CRC-HE-100K.zip -d ./NCT-CRC-HE-100K
rm NCT-CRC-HE-100K.zip
```

> Dataset sẽ được giải nén vào thư mục `./NCT-CRC-HE-100K` chứa **100,000 ảnh** mô bệnh học.

## Bước 3: Cấu hình đường dẫn

Mở file `src/config.py` và sửa các đường dẫn cho phù hợp:

```python
# ---- SỬA CÁC ĐƯỜNG DẪN SAU ----

# Đường dẫn tới dataset 100K (train)
DATASET_PATH = "/đường/dẫn/của/bạn/NCT-CRC-HE-100K"

# Đường dẫn tới dataset 7K (test)
TEST_DATASET_PATH = "/đường/dẫn/của/bạn/CRC-VAL-HE-7K"

# Thư mục lưu model sau khi train
OUTPUT_DIR = "/đường/dẫn/của/bạn/checkpoints/medgemma-1.5-4b-it-sft-lora-crc100k"
```

**Ví dụ** (nếu clone project về `/home/user/Medgemma`):

```python
DATASET_PATH = "/home/user/Medgemma/NCT-CRC-HE-100K"
TEST_DATASET_PATH = "/home/user/Medgemma/CRC-VAL-HE-7K"
OUTPUT_DIR = "/home/user/Medgemma/checkpoints/medgemma-1.5-4b-it-sft-lora-crc100k"
```

## Bước 4: (Tùy chọn) Điều chỉnh hyperparameters

Trong file `src/config.py`, bạn có thể thay đổi các tham số huấn luyện:

```python
NUM_TRAIN_EPOCHS = 1                   # Số epoch
LEARNING_RATE = 2e-4                   # Tốc độ học
PER_DEVICE_TRAIN_BATCH_SIZE = 4        # Batch size train
PER_DEVICE_EVAL_BATCH_SIZE = 4         # Batch size eval
GRADIENT_ACCUMULATION_STEPS = 4        # Gradient accumulation
MAX_GRAD_NORM = 0.3                    # Max gradient norm
WARMUP_RATIO = 0.03                    # Warmup ratio
TRAIN_SIZE = 9000                      # Số lượng mẫu train
VALIDATION_SIZE = 1000                 # Số lượng mẫu validation
```

## Bước 5: Chạy training

```bash
cd src
python train.py
```

> ⚠️ **Yêu cầu phần cứng:** GPU có ít nhất **24GB VRAM** (ví dụ: RTX 3090, RTX 4090, A100). Model sử dụng **QLoRA 4-bit quantization** để giảm bộ nhớ.

Quá trình training sẽ:
- Load dataset 100K, chia train/validation
- Load MedGemma với 4-bit quantization + LoRA adapters
- Train với SFTTrainer
- Lưu model vào `OUTPUT_DIR`
- Log metrics lên TensorBoard



## 📋 Tóm tắt các lệnh

### Evaluation nhanh

```bash
conda create -n medgemma python=3.11 -y
conda activate medgemma
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
huggingface-cli login

# Tải model fine-tuned
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='hoangnguyen311111/finetune-medgemma-1.5-4b-it-sft-lora-crc100k', local_dir='./checkpoints/medgemma-1.5-4b-it-sft-lora-crc100k')"

# Tải dataset 7K
wget https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip && unzip CRC-VAL-HE-7K.zip -d ./CRC-VAL-HE-7K && rm CRC-VAL-HE-7K.zip

# Chạy eval
cd src && python run_evaluation.py
```

### Training từ đầu

```bash
# Tải dataset 100K
wget https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip && unzip NCT-CRC-HE-100K.zip -d ./NCT-CRC-HE-100K && rm NCT-CRC-HE-100K.zip

# Sửa đường dẫn trong src/config.py rồi chạy
cd src && python train.py
```

---

## 📚 Tài liệu tham khảo

- **MedGemma:** [google/medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it)
- **Model fine-tuned:** [hoangnguyen311111/finetune-medgemma-1.5-4b-it-sft-lora-crc100k](https://huggingface.co/hoangnguyen311111/finetune-medgemma-1.5-4b-it-sft-lora-crc100k)
- **Dataset (NCT-CRC-HE-100K & CRC-VAL-HE-7K):** [Zenodo - DOI 10.5281/zenodo.1214456](https://zenodo.org/records/1214456)
- **Hướng dẫn Fine-tune với Hugging Face:** [https://colab.research.google.com/github/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb](https://colab.research.google.com/github/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb)

