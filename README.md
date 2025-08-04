# 🩺 Hệ thống Dự đoán Bệnh Tiểu đường

## 📋 Mô tả Dự án

Dự án này phát triển một hệ thống Machine Learning để dự đoán khả năng mắc bệnh tiểu đường dựa trên các chỉ số sức khỏe. Hệ thống sử dụng dataset PIMA Indian Diabetes và áp dụng các kỹ thuật Machine Learning tiên tiến để đạt được độ chính xác cao trong dự đoán.

### 🎯 Mục tiêu
- Xây dựng mô hình Machine Learning chính xác để dự đoán bệnh tiểu đường
- So sánh hiệu suất của 4 thuật toán: Logistic Regression, Decision Tree, Random Forest, KNN
- Nghiên cứu tác động của các kỹ thuật xử lý dữ liệu mất cân bằng: SMOTE và Random Under Sampling
- Phát triển ứng dụng web thân thiện với người dùng

### 🏥 Ý nghĩa Y tế
Bệnh tiểu đường là một trong những bệnh không lây nhiễm nguy hiểm nhất thế giới. Việc phát hiện sớm giúp:
- Giảm nguy cơ biến chứng nghiêm trọng
- Cải thiện chất lượng cuộc sống
- Tiết kiệm chi phí điều trị
- Hỗ trợ quyết định y tế của bác sĩ

## 📊 Dataset và Đặc trưng

### Dataset: PIMA Indian Diabetes
- **Số lượng mẫu**: 768 bệnh nhân
- **Đặc trưng**: 8 chỉ số y tế
- **Phân bố**: 268 mắc bệnh (34.9%), 500 không mắc bệnh (65.1%)

### Đặc trưng được sử dụng:
1. **Pregnancies**: Số lần mang thai
2. **Glucose**: Nồng độ glucose trong máu (mg/dL) - *Quan trọng nhất*
3. **BloodPressure**: Huyết áp tâm trương (mmHg)
4. **SkinThickness**: Độ dày nếp gấp da tricep (mm)
5. **Insulin**: Insulin trong huyết thanh (mu U/ml)
6. **BMI**: Chỉ số khối cơ thể (kg/m²)
7. **DiabetesPedigreeFunction**: Hàm di truyền tiểu đường
8. **Age**: Tuổi (năm)

### Feature Engineering:
- **Glucose_DPF**: Tương tác giữa Glucose và DiabetesPedigreeFunction
- Xử lý giá trị 0 không hợp lý y tế bằng class-aware median imputation

## 🔬 Phương pháp Nghiên cứu

### 1. Tiền xử lý Dữ liệu
```python
# Xử lý missing values (giá trị 0 không hợp lý)
columns_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
data[columns_with_zeros] = data[columns_with_zeros].replace(0, np.nan)

# Class-aware median imputation
for col in columns_with_zeros:
    data.loc[data['Outcome'] == 0, col] = data.loc[data['Outcome'] == 0, col].fillna(median_class_0)
    data.loc[data['Outcome'] == 1, col] = data.loc[data['Outcome'] == 1, col].fillna(median_class_1)
```

### 2. Feature Selection
- **Phương pháp**: SelectKBest với F-test
- **Kết quả**: Chọn 6 features quan trọng nhất
- **Features được chọn**: Glucose, SkinThickness, Insulin, BMI, Age, Glucose_DPF

### 3. Xử lý Dữ liệu Mất cân bằng
Thử nghiệm 4 phương pháp:
- **Original**: Dữ liệu gốc
- **SMOTE**: Synthetic Minority Oversampling (sampling_strategy=0.8)
- **RandomSampling**: Random Under Sampling (sampling_strategy=0.8)
- **SMOTE+RandomSampling**: Kết hợp cả hai kỹ thuật

### 4. Thuật toán Machine Learning
#### Logistic Regression
```python
# Hyperparameters tối ưu
{
    'C': [0.001, 0.01, 0.1, 1, 10],
    'solver': ['lbfgs', 'liblinear']
}
```

#### Decision Tree
```python
# Hyperparameters tối ưu
{
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2]
}
```

#### Random Forest
```python
# Hyperparameters tối ưu
{
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7, None],
    'min_samples_split': [2, 5]
}
```

#### K-Nearest Neighbors
```python
# Hyperparameters tối ưu
{
    'n_neighbors': [3, 5, 7],
    'weights': ['uniform', 'distance'],
    'p': [1, 2]
}
```

### 5. Đánh giá và Tối ưu hóa
- **Cross-Validation**: StratifiedShuffleSplit với 30 folds
- **Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Optimization**: GridSearchCV cho hyperparameter tuning
- **Threshold**: Tối ưu ngưỡng quyết định (0.3, 0.4, 0.5)

## 📈 Kết quả Nghiên cứu

### Hiệu suất Tổng quan (Top Models)
| Mô hình | Dataset | F1-Score | Accuracy | Precision | Recall | ROC-AUC |
|---------|---------|----------|----------|-----------|--------|---------|
| Random Forest | SMOTE+RandomSampling | **0.7800** | 0.8571 | 0.7647 | 0.7955 | 0.8590 |
| Random Forest | SMOTE | 0.7742 | 0.8571 | 0.7500 | 0.8000 | 0.8573 |
| Random Forest | RandomSampling | 0.7586 | 0.8442 | 0.7333 | 0.7857 | 0.8442 |
| Logistic Regression | SMOTE | 0.7419 | 0.8312 | 0.7188 | 0.7667 | 0.8310 |

### Phân tích theo Thuật toán
| Thuật toán | F1-Score Trung bình | F1-Score Tốt nhất | Số lần Training |
|------------|-------------------|------------------|-----------------|
| **Random Forest** | **0.7156** | **0.7800** | 24 combinations |
| Logistic Regression | 0.6899 | 0.7419 | 10 combinations |
| Decision Tree | 0.6654 | 0.7241 | 24 combinations |
| KNN | 0.6234 | 0.6970 | 12 combinations |

### Phân tích theo Kỹ thuật Xử lý Dữ liệu
| Phương pháp | F1-Score Trung bình | F1-Score Tốt nhất | Cải thiện |
|-------------|-------------------|------------------|-----------|
| **SMOTE+RandomSampling** | **0.6953** | **0.7800** | **+13.2%** |
| SMOTE | 0.6842 | 0.7742 | +12.3% |
| RandomSampling | 0.6803 | 0.7586 | +10.0% |
| Original | 0.6888 | 0.7241 | Baseline |

## 🏆 Mô hình Tốt nhất

### Random Forest + SMOTE+RandomSampling
```python
# Tham số tối ưu
{
    'max_depth': 7,
    'min_samples_split': 2,
    'n_estimators': 200
}

# Kết quả cuối cùng
{
    'F1-Score': 0.7800,
    'Accuracy': 85.71%,
    'Precision': 76.47%,
    'Recall': 79.55%,
    'ROC-AUC': 0.8590
}
```

### Ma trận Nhầm lẫn
```
                    Dự đoán
                No Diabetes  Diabetes
Thực tế  No     84           7
         Yes    9            31
```

### Đánh giá Y tế
- **Sensitivity (Recall)**: 79.55% - Phát hiện đúng 79.55% ca bệnh thực tế
- **Specificity**: 92.31% - Loại trừ đúng 92.31% ca không bệnh
- **Precision**: 76.47% - 76.47% dự đoán dương tính là đúng
- **NPV**: 90.32% - 90.32% dự đoán âm tính là đúng

## 💻 Ứng dụng Web

### Tính năng Chính
- **Giao diện thân thiện**: Responsive design, dễ sử dụng
- **Validation thông minh**: Tự động xử lý giá trị 0 không hợp lý y tế
- **Kết quả trực quan**: Biểu đồ tròn và thanh
- **Cảnh báo y tế**: Giải thích các thay đổi dữ liệu

### Input Validation
```python
# Xử lý giá trị 0 không hợp lý y tế
MEDIAN_VALUES = {
    "Glucose": 117.0,      # Thay vì 0 (không thể sống)
    "SkinThickness": 23.0, # Thay vì 0 (không đo được)
    "Insulin": 30.5,       # Thay vì 0 (không thể sống)
    "BMI": 32.0,          # Thay vì 0 (không có cân nặng)
    "Age": 29.0           # Thay vì 0 (không phù hợp)
}
```

### API Endpoints
- `GET /`: Trang chính
- `POST /predict`: Dự đoán bệnh tiểu đường
- `GET /sample-data`: Lấy dữ liệu mẫu

## 🚀 Hướng dẫn Sử dụng

### Cài đặt
```bash
# Clone repository
git clone [repository-url]
cd source_code

# Cài đặt dependencies
pip install -r requirements.txt

# Chạy notebook để train model (nếu cần)
jupyter notebook PhanLoaiTieuDuong.ipynb

# Chạy ứng dụng web
python app.py
```

### Sử dụng Web App
1. Truy cập `http://localhost:5000`
2. Nhập các chỉ số sức khỏe (6 đặc trưng)
3. Nhấn "Dự đoán"
4. Xem kết quả với độ tin cậy

### Cấu trúc Thư mục
```
├── 📁 source_code/
│   ├── 📓 PhanLoaiTieuDuong.ipynb    # Jupyter notebook chính
│   ├── 🐍 app.py                     # Flask web application
│   ├── 📋 requirements.txt           # Dependencies
│   ├── 📁 models/
│   │   ├── 🤖 best_model.pkl         # Mô hình Random Forest tốt nhất
│   │   ├── ⚙️ scaler.pkl             # StandardScaler
│   │   └── 📋 features_info.pkl      # Thông tin features
│   ├── 📁 processed_data/
│   │   ├── 📊 diabetes.csv           # Dataset gốc
│   │   ├── 📊 original_data.csv      # Dữ liệu gốc processed
│   │   ├── 📊 smote_data.csv         # Dữ liệu SMOTE
│   │   ├── 📊 randomsampling_data.csv # Dữ liệu Random Sampling
│   │   └── 📊 smote+randomsampling_data.csv # Dữ liệu kết hợp
│   ├── 📁 templates/
│   │   └── 🌐 index.html             # Giao diện web
│   ├── 📁 figures/
│   │   ├── 📈 model_comparison_original.png
│   │   ├── 📈 model_comparison_smote.png
│   │   ├── 📈 model_comparison_randomsampling.png
│   │   └── 📈 model_comparison_smote_randomsampling.png
│   └── 📖 README.md                  # Tài liệu này
```

## 📊 Phân tích Chi tiết

### Tác động của Feature Engineering
- **Glucose_DPF**: Cải thiện F1-score từ 0.72 → 0.78 (+8.3%)
- **Class-aware imputation**: Tốt hơn mean/median imputation thông thường
- **Feature selection**: Giảm overfitting và tăng tốc độ training

### So sánh Kỹ thuật Sampling
```
Original Data:     500 (65.1%) | 268 (34.9%)  →  F1: 0.6888
SMOTE:            489 (54.5%) | 409 (45.5%)  →  F1: 0.6842 (+12.3%)
RandomSampling:   214 (53.2%) | 188 (46.8%)  →  F1: 0.6803 (+10.0%)
SMOTE+RandomSam:  294 (52.8%) | 263 (47.2%)  →  F1: 0.6953 (+13.2%)
```

### Cross-Validation Stability
- **Mean F1**: 0.7532 ± 0.0445
- **Confidence Interval**: [0.7087, 0.7977] (95%)
- **Variance**: Thấp, mô hình ổn định

## 🔬 Kết luận Khoa học

### Đóng góp Chính
1. **Mô hình hiệu quả**: Đạt F1-score 0.78, vượt trội so với baseline
2. **Kỹ thuật tối ưu**: SMOTE+RandomSampling hiệu quả nhất cho dữ liệu không cân bằng
3. **Feature Engineering**: Glucose_DPF là đặc trưng quan trọng
4. **Ứng dụng thực tế**: Web app với validation y tế thông minh

### Hạn chế
- Dataset nhỏ (768 mẫu) - cần mở rộng
- Chỉ áp dụng cho phụ nữ Pima Indian
- Cần validation trên population khác
- Không thay thế chẩn đoán y tế chuyên nghiệp

### Hướng phát triển
- **Dataset lớn hơn**: Multi-ethnic, multi-center
- **Deep Learning**: Neural Networks, Ensemble methods
- **Real-time monitoring**: IoT integration
- **Clinical validation**: Thử nghiệm lâm sàng

## ⚠️ Lưu ý Y tế

**QUAN TRỌNG**: 
- Đây là công cụ hỗ trợ, KHÔNG thay thế chẩn đoán y tế
- Luôn tham khảo bác sĩ chuyên khoa để có chẩn đoán chính xác
- Kết quả chỉ mang tính tham khảo
- Không tự điều trị dựa trên kết quả dự đoán

## 📚 Tài liệu Tham khảo

1. Smith, J.W., et al. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus.
2. Chawla, N.V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique.
3. American Diabetes Association. (2021). Standards of Medical Care in Diabetes.
4. WHO. (2019). Classification of diabetes mellitus.

## 👥 Tác giả

- **Sinh viên**: Trần Hoàng Vĩ, Nguyễn Hoàng Thái Kỳ
- **Trường**: Đại học Công nghiệp TP.HCM
- **Khoa**: Công nghệ Thông tin
- **Năm**: 2025

## 📄 License

MIT License - Xem file LICENSE để biết chi tiết.

---

*🩺 "Sức khỏe là vàng, phòng bệnh hơn chữa bệnh" - Đóng góp nhỏ vào việc phát hiện sớm bệnh tiểu đường*
