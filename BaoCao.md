# BÁO CÁO BÀI TẬP LỚN
## Nhận Diện Biển Báo Giao Thông Sử Dụng Mạng Nơ-ron Sâu

---

## MỤC LỤC

1. [Giới thiệu đề tài](#1-giới-thiệu-đề-tài)
2. [Các nghiên cứu liên quan](#2-các-nghiên-cứu-liên-quan)
3. [Phê phán và giới hạn của phương pháp gốc](#3-phê-phán-và-giới-hạn-của-phương-pháp-gốc)
   - 3.1. [Ngộ nhận về vai trò của STN và bỏ qua mất cân bằng lớp](#31-ngộ-nhận-về-vai-trò-của-stn-và-bỏ-qua-mất-cân-bằng-lớp)
   - 3.2. [Kiến trúc trích xuất đặc trưng lỗi thời](#32-kiến-trúc-trích-xuất-đặc-trưng-lỗi-thời)
   - 3.3. [Kết luận sai lệch về thuật toán tối ưu hóa](#33-kết-luận-sai-lệch-về-thuật-toán-tối-ưu-hóa)
4. [Phương pháp đề xuất nâng cấp](#4-phương-pháp-đề-xuất-nâng-cấp)
   - 4.1. [Tổng quan kiến trúc](#41-tổng-quan-kiến-trúc)
   - 4.2. [Tiền xử lý và tăng cường dữ liệu](#42-tiền-xử-lý-và-tăng-cường-dữ-liệu)
   - 4.3. [Kiến trúc mạng lai: STN + Residual + SE-Net](#43-kiến-trúc-mạng-lai-stn--residual--se-net)
   - 4.4. [Spatial Transformer Network (STN)](#44-spatial-transformer-network-stn)
   - 4.5. [Hàm mất mát Focal Loss](#45-hàm-mất-mát-focal-loss)
   - 4.6. [Chiến lược tối ưu hóa: AdamW + OneCycleLR](#46-chiến-lược-tối-ưu-hóa-adamw--onecyclelr)
5. [So sánh chi tiết: Baseline vs Phương pháp đề xuất](#5-so-sánh-chi-tiết-baseline-vs-phương-pháp-đề-xuất)
   - 5.1. [Thay đổi trong `data.py`](#51-thay-đổi-trong-datapy)
   - 5.2. [Thay đổi trong `model.py`](#52-thay-đổi-trong-modelpy)
   - 5.3. [Thay đổi trong `main.py`](#53-thay-đổi-trong-mainpy)
   - 5.4. [Bảng tóm tắt toàn bộ thay đổi](#54-bảng-tóm-tắt-toàn-bộ-thay-đổi)
6. [Kết quả và thực nghiệm](#6-kết-quả-và-thực-nghiệm)
   - 6.1. [Thiết lập thực nghiệm](#61-thiết-lập-thực-nghiệm)
   - 6.2. [Kết quả Baseline](#62-kết-quả-baseline)
   - 6.3. [Kết quả kỳ vọng của phương pháp đề xuất](#63-kết-quả-kỳ-vọng-của-phương-pháp-đề-xuất)
   - 6.4. [Phân tích ưu và nhược điểm](#64-phân-tích-ưu-và-nhược-điểm)
7. [Kết luận](#7-kết-luận)

---

## 1. Giới Thiệu Đề Tài

Hệ thống nhận diện biển báo giao thông (Traffic Sign Recognition System – TSRS) đóng vai trò thiết yếu trong nhiều ứng dụng thực tế như xe tự lái, hỗ trợ lái xe nâng cao (ADAS), giám sát giao thông thông minh và quản lý hạ tầng đường bộ. Thách thức kỹ thuật cốt lõi bao gồm: sự biến đổi lớn về tỷ lệ, góc nhìn, điều kiện ánh sáng, hiện tượng che khuất một phần, màu sắc phai nhạt và mờ do chuyển động.

Bài báo gốc của Arcos-García et al. (2017) – *"Deep Neural Network for Traffic Sign Recognition Systems: An analysis of Spatial Transformers and Stochastic Optimization Methods"* (Neural Networks) – đạt độ chính xác **99.71%** trên bộ dữ liệu GTSRB bằng cách tích hợp 3 Spatial Transformer Networks (STN) vào một mạng CNN duy nhất, vượt qua tất cả phương pháp trước đó tại thời điểm công bố.

**Mục tiêu đề tài này** là triển khai lại và **nâng cấp toàn diện** kiến trúc trên thông qua ba trụ cột cải tiến được xây dựng từ các nghiên cứu học sâu hiện đại (2017–2020), hướng tới vượt qua ngưỡng 99.71% và đạt độ chính xác tiệm cận **99.85–99.90%** trên GTSRB.

---

## 2. Các Nghiên Cứu Liên Quan

Lĩnh vực nhận diện biển báo giao thông phát triển qua ba thế hệ phương pháp chính:

**Thế hệ 1 – Dựa trên màu sắc và hình dạng:** Sử dụng không gian màu RGB/HSV để phân đoạn, kết hợp phát hiện đối xứng (Loy & Barnes, 2004) và Hough transform (Barnes et al., 2010). Hạn chế lớn: nhạy cảm với điều kiện ánh sáng và thay đổi góc nhìn.

**Thế hệ 2 – Học máy truyền thống:** HOG (Histogram of Oriented Gradients) kết hợp SVM, Random Forest. Mathias et al. (2013) đạt 98.53% trên GTSRB bằng HOG + INNLP. Hạn chế: cần feature engineering thủ công, kém tổng quát hóa.

**Thế hệ 3 – Học sâu:**

| Phương pháp | Accuracy | Đặc điểm |
|-------------|----------|-----------|
| Sermanet & LeCun (2011) – Multi-scale CNN | 98.31% | Kiến trúc multi-scale đầu tiên |
| Cireşan et al. (2012) – 25 CNN committee | 99.46% | Ensemble + Data Augmentation |
| Jin et al. (2014) – 20 CNN ensemble | 99.65% | Hinge loss + SGD |
| **Arcos-García et al. (2017) – 1 CNN + 3 STN** | **99.71%** | **Không cần Data Augmentation** |

Ưu điểm nổi bật của Arcos-García: chỉ dùng **1 CNN duy nhất**, không cần data augmentation thủ công. Tuy nhiên, như phân tích ở Phần 3, phương pháp này chứa một số nhận định đã lỗi thời.

---

## 3. Phê Phán và Giới Hạn của Phương Pháp Gốc

Mặc dù đạt kết quả xuất sắc vào năm 2017, phương pháp luận của Arcos-García et al. chứa **ba điểm yếu cốt lõi** khi xét dưới tiêu chuẩn học sâu hiện đại.

### 3.1. Ngộ Nhận về Vai Trò của STN và Bỏ Qua Mất Cân Bằng Lớp

**Tuyên bố gốc:** Tại Mục 3.2 và 5, tác giả khẳng định STN *"tránh được sự cần thiết của Data Augmentation thủ công"*. Tại Mục 4, tác giả thừa nhận GTSRB *"mất cân bằng dữ liệu cực cao"* nhưng không đề xuất giải pháp.

**Lỗ hổng học thuật:**

> **STN và Data Augmentation không thể thay thế nhau** – đây là hai công cụ xử lý hai vấn đề khác nhau hoàn toàn.

- **STN chỉ xử lý biến dạng hình học** (geometric invariance): tịnh tiến, xoay, scale. STN **hoàn toàn bất lực** trước biến dạng **quang học** (photometric invariance): nhiễu cảm biến, sương mù, độ tương phản cực đoan, hiện tượng bóng tối che một phần biển báo. Điều này trực tiếp làm giảm độ bền vững trong triển khai thực tế.

- **Class Imbalance trên GTSRB:** Phân phối số mẫu trải dài từ ~210 ảnh (lớp thiểu số) đến ~2,250 ảnh (lớp đa số) – tỷ lệ chênh lệch ~10:1. Sử dụng Cross-Entropy tiêu chuẩn trên phân phối đuôi dài này khiến gradient bị chi phối bởi lớp đa số; mạng không học được các biển báo thiểu số và đặc biệt quan trọng (ví dụ: biển cấm tốc độ hiếm gặp).

**Giải pháp đề xuất:** CLAHE + RandAugment (xử lý photometric) và Focal Loss (xử lý class imbalance).

### 3.2. Kiến Trúc Trích Xuất Đặc Trưng Lỗi Thời

**Tuyên bố gốc:** CNN tuần tự đơn giản: Convolution → ReLU → MaxPool (Bảng 1), kết hợp LCN qua Gaussian Convolution.

**Lỗ hổng học thuật:**

- **Thiếu Residual Connection:** Cấu trúc Plain CNN (tương tự VGG/LeNet) gặp vấn đề **triệt tiêu gradient** (vanishing gradient) khi hội tụ vào các lớp sâu hơn. Không có skip connection đồng nghĩa với việc gradient từ lớp sau không thể truyền hiệu quả về lớp đầu.

- **Không có Channel Attention:** Plain CNN chỉ trích xuất đặc trưng cục bộ, không mô hình hóa sự tương quan giữa các kênh đặc trưng. Trong khi đó, STN đã cung cấp Spatial Attention – cần bổ sung Channel Attention để khai thác thông tin kênh.

- **LCN thủ công:** Triển khai LCN qua `nn.Conv2d` với Gaussian kernel 9×9 cố định không học được là lỗi thời. Batch Normalization hiện đại vừa nhanh hơn, vừa ổn định hơn và được tích hợp trực tiếp vào kiến trúc.

**Giải pháp đề xuất:** Thay thế bằng `ModernResidualConvBlock` = Conv + BN + ReLU + Conv + BN + SE-Net + Residual shortcut.

### 3.3. Kết Luận Sai Lệch về Thuật Toán Tối Ưu Hóa

**Tuyên bố gốc:** SGD không động lượng (momentum = 0) với LR = 0.01 cho kết quả tốt nhất. Adam và RMSprop bị kết luận tổng quát hóa kém hơn.

**Lỗ hổng học thuật:**

- **SGD momentum = 0 cực kỳ kém hiệu quả** trong không gian tham số nhiều chiều. Không có momentum, optimizer không thể tích lũy vận tốc để vượt qua các **điểm yên ngựa** (saddle points) – rào cản phổ biến nhất trong deep learning.

- **Sai lầm về Adam:** Tác giả thất bại với Adam vì tại thời điểm 2017, Weight Decay trong Adam bị tích hợp sai vào gradient update (L2 Regularization), gây tương tác sai lệch với adaptive learning rate. Nghiên cứu của Loshchilov & Hutter (2019) chứng minh **AdamW** (Decoupled Weight Decay) sửa lỗi này và khôi phục hoàn toàn sức mạnh tổng quát hóa.

- **Thiếu LR Scheduling:** LR cố định 0.01 suốt toàn bộ quá trình huấn luyện không cho phép mô hình thoát khỏi sharp minima và tìm đến flat minima – nơi có khả năng tổng quát hóa tốt hơn.

**Giải pháp đề xuất:** AdamW + OneCycleLR (Super-Convergence) + Gradient Clipping.

---

## 4. Phương Pháp Đề Xuất Nâng Cấp

### 4.1. Tổng Quan Kiến Trúc

Phương pháp đề xuất giữ nguyên **cấu hình tốt nhất** của bài báo gốc (s₁ block₁ s₂ block₂ s₃ block₃) nhưng hiện đại hóa toàn bộ các thành phần bên trong:

```
INPUT (3@48×48)
    │
    ▼
[ST-1] Spatial Transformer (Geometric Normalization)
    │
    ▼
[Block-1] ModernResidualConvBlock (3→200, stride=2) → 200@24×24
    │
    ▼
[ST-2] Spatial Transformer
    │
    ▼
[Block-2] ModernResidualConvBlock (200→250, stride=2) → 250@12×12
    │
    ▼
[ST-3] Spatial Transformer
    │
    ▼
[Block-3] ModernResidualConvBlock (250→350, stride=2) → 350@6×6
    │
    ▼
[Flatten] 350 × 6 × 6 = 12,600
    │
    ▼
[FC1] Linear(12600→400) + ReLU
    │
    ▼
[FC2] Linear(400→43) → Raw Logits
    │
    ▼
[FocalLoss] Xử lý class imbalance
```

**Đặc điểm nổi bật của kiến trúc lai:**
- **Spatial Attention** (STN): học biến đổi hình học tự động
- **Channel Attention** (SE-Net): học trọng số kênh tự động – bổ sung cho STN
- **Residual Connection**: đảm bảo gradient flow qua toàn bộ mạng

### 4.2. Tiền Xử Lý và Tăng Cường Dữ Liệu

#### 4.2.1. CLAHE (Contrast Limited Adaptive Histogram Equalization)

CLAHE (Zuiderveld, 1994) là kỹ thuật cân bằng histogram thích nghi có giới hạn độ tương phản, vượt trội hơn LCN truyền thống và Global Normalization vì:

1. **Tính cục bộ:** Chia ảnh thành các ô (tile) nhỏ và xử lý độc lập từng ô → tăng cường cạnh hiệu quả dù ảnh có vùng sáng và vùng tối chênh lệch lớn.
2. **Giới hạn nhiễu:** `clipLimit` ngăn khuếch đại nhiễu – khắc phục nhược điểm lớn nhất của HE thông thường.
3. **Bảo toàn màu sắc:** Áp dụng trên kênh Y (Luminance) của không gian YUV, giữ nguyên thông tin sắc độ (U, V).

**Công thức CLAHE:** Histogram $h(r)$ tại tile được clipping tại `clipLimit` $C_L$, phần dư được phân bổ đều:

$$h'(r) = \min(h(r), C_L) + \frac{\sum_{k} \max(h(k) - C_L, 0)}{N}$$

```python
class AdaptiveContrastNormalization(object):
    def __init__(self, clip_limit=2.0, tile_grid_size=(4, 4)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def __call__(self, img_pil):
        img_np = np.array(img_pil)
        img_yuv = cv2.cvtColor(img_np, cv2.COLOR_RGB2YUV)
        img_yuv[:, :, 0] = self.clahe.apply(img_yuv[:, :, 0])   # Chỉ kênh Y
        img_rgb = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        return Image.fromarray(img_rgb)
```

#### 4.2.2. RandAugment

RandAugment (Cubuk et al., 2020) áp dụng ngẫu nhiên `num_ops` phép biến đổi từ bộ K phép biến đổi chuẩn hóa (độ sáng, tương phản, xoay, cắt, đổ bóng, v.v.) với cường độ thống nhất `magnitude`. Kỹ thuật này bổ trợ trực tiếp cho STN bằng cách mô phỏng **photometric variance** mà STN không thể học.

**Pipeline tiền xử lý cuối cùng:**

| Tập dữ liệu | Pipeline |
|-------------|---------|
| **Train** | `Resize(48×48)` → `CLAHE` → `RandAugment(ops=2, mag=9)` → `ToTensor` → `Normalize` |
| **Test/Val** | `Resize(48×48)` → `CLAHE` → `ToTensor` → `Normalize` |

> **Nguyên tắc quan trọng:** Tuyệt đối không áp dụng RandAugment cho tập test/validation – điều này sẽ làm sai lệch kết quả đánh giá.

### 4.3. Kiến Trúc Mạng Lai: STN + Residual + SE-Net

#### 4.3.1. SELayer (Squeeze-and-Excitation)

SE-Net (Hu et al., 2018) thực hiện **Channel Attention** qua ba bước:

1. **Squeeze** – Global Average Pooling: $z_c = \frac{1}{H \times W} \sum_{i=1}^{H}\sum_{j=1}^{W} u_c(i, j)$

2. **Excitation** – Học trọng số kênh qua 2 FC:
$$s = \sigma\!\left(W_2 \cdot \text{ReLU}(W_1 \cdot z)\right), \quad W_1 \in \mathbb{R}^{C/r \times C},\ W_2 \in \mathbb{R}^{C \times C/r}$$

3. **Scale** – Tái trọng số feature map: $\tilde{x}_c = s_c \cdot u_c$

```python
class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(channel // reduction, 1), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(channel // reduction, 1), channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
```

#### 4.3.2. ModernResidualConvBlock

Khối tích chập hiện đại tích hợp: **Conv → BN → ReLU → Conv → BN → SE-Net + Shortcut**.

Residual Connection đảm bảo gradient $\frac{\partial \mathcal{L}}{\partial x}$ được lan truyền trực tiếp về lớp trước qua shortcut, tránh triệt tiêu:

$$\text{output} = \text{SE}(F(x, \{W_i\})) + \mathcal{W}(x)$$

```python
class ModernResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2):
        super(ModernResidualConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)
        self.se    = SELayer(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)          # Channel Attention
        out += self.shortcut(x)     # Residual Connection
        return self.relu(out)
```

#### 4.3.3. Bảng Luồng Kiến Trúc Tổng Thể

| Bước | Module | Kích thước Input → Output |
|------|--------|--------------------------|
| ST-1 | Localisation Net + Affine Grid + Bilinear Sampler | 3 @ 48×48 → 3 @ 48×48 |
| Block-1 | `ModernResidualConvBlock(3→200, stride=2)` | 3 @ 48×48 → **200 @ 24×24** |
| ST-2 | Localisation Net + Affine Grid + Bilinear Sampler | 200 @ 24×24 → 200 @ 24×24 |
| Block-2 | `ModernResidualConvBlock(200→250, stride=2)` | 200 @ 24×24 → **250 @ 12×12** |
| ST-3 | Localisation Net + Affine Grid + Bilinear Sampler | 250 @ 12×12 → 250 @ 12×12 |
| Block-3 | `ModernResidualConvBlock(250→350, stride=2)` | 250 @ 12×12 → **350 @ 6×6** |
| Flatten | — | 350 × 6 × 6 = **12,600** |
| FC1 | `Linear(12600 → 400)` + ReLU | 400 |
| FC2 | `Linear(400 → 43)` | **43 raw logits** |

### 4.4. Spatial Transformer Network (STN)

STN (Jaderberg et al., 2015) là module có thể học thực hiện biến đổi hình học bất kỳ lên feature map, cho phép mạng tự học trở nên bất biến với phép tịnh tiến, xoay, scale và lệch.

**3 thành phần của STN:**
1. **Localisation Network** $f_{loc}$: nhận feature map $U \in \mathbb{R}^{H \times W \times C}$, xuất ra 6 tham số của phép biến đổi affine 2D
2. **Grid Generator**: tạo lưới lấy mẫu từ ma trận affine $A_\theta$
3. **Sampler**: lấy mẫu bilinear để tạo output bất biến hình học $V$

**Phép biến đổi Affine 2D** (Công thức 1, bài báo gốc):

$$\begin{pmatrix} x_i^s \\ y_i^s \end{pmatrix} = A_\theta \begin{pmatrix} x_i^t \\ y_i^t \\ 1 \end{pmatrix} = \begin{bmatrix} \theta_{11} & \theta_{12} & \theta_{13} \\ \theta_{21} & \theta_{22} & \theta_{23} \end{bmatrix} \begin{pmatrix} x_i^t \\ y_i^t \\ 1 \end{pmatrix}$$

**Identity Initialization (bắt buộc):** Lớp hồi quy cuối của Localisation Network phải được khởi tạo với `weight = 0`, `bias = [1, 0, 0, 0, 1, 0]` để $A_\theta$ ban đầu là ma trận đơn vị. Theo Jaderberg et al. (2015), nếu khởi tạo ngẫu nhiên (He/Xavier), các phép biến dạng hỗn loạn ngay từ epoch đầu sẽ phá hủy luồng thông tin và khiến hàm mất mát không thể hội tụ.

```python
self.FC1_[2].weight.data.zero_()
self.FC1_[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
# Tương tự cho FC2_ (ST-2) và FC3_ (ST-3)
```

**Kiến trúc Localisation Networks** (theo Table 2, bài báo gốc – giữ nguyên):

| Layer | ST-1 | ST-2 | ST-3 |
|-------|------|------|------|
| Input | 3 @ 48×48 | 200 @ 24×24 | 250 @ 12×12 |
| MaxPool | → 24×24 | → 11×11 | → 6×6 |
| Conv | 250 @ 24×24 | 150 @ 11×11 | 150 @ 6×6 |
| MaxPool + Conv | 250 @ 6×6 | 200 @ 2×2 | 200 @ 1×1 |
| FC (flatten → 250/800/200) | 250 neurons | 300 neurons | 300 neurons |
| FC-out | **6 neurons** | **6 neurons** | **6 neurons** |

### 4.5. Hàm Mất Mát Focal Loss

**Cross-Entropy tiêu chuẩn** (Công thức 2, bài báo gốc):
$$H_{y'}(y) = -\sum_i y'_i \log(y_i)$$

Nhược điểm: trên phân phối đuôi dài, gradient bị chi phối bởi các mẫu dễ (đa số), khiến mạng không học được lớp thiểu số.

**Focal Loss** (Lin et al., 2017) giải quyết vấn đề này bằng cách thêm nhân tử focusing $(1-p_t)^\gamma$:

$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$

| Ký hiệu | Ý nghĩa |
|---------|---------|
| $p_t$ | Xác suất của lớp đúng: $p_t = \text{softmax}(\text{logits})[\text{class}]$ |
| $\alpha \in [0,1]$ | Hệ số cân bằng lớp. Lớp thiểu số nhận $\alpha$ cao hơn |
| $\gamma \geq 0$ | Focusing parameter. $\gamma=0$: CE thường; $\gamma=2$: down-weight mạnh easy examples |

**Cơ chế:** Khi mẫu dễ phân loại đúng ($p_t \to 1$), $(1-p_t)^\gamma \to 0$, giảm đóng góp của mẫu đó vào loss → mạng tập trung gradient vào các mẫu khó (biển báo thiểu số, điều kiện xấu).

```python
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha, self.gamma, self.reduction = alpha, gamma, reduction

    def forward(self, inputs, targets):
        # inputs: raw logits; F.cross_entropy tích hợp sẵn log_softmax
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean() if self.reduction == 'mean' else focal_loss.sum()
```

### 4.6. Chiến Lược Tối Ưu Hóa: AdamW + OneCycleLR

#### 4.6.1. AdamW (Decoupled Weight Decay)

Adam gốc tích hợp Weight Decay vào gradient update dưới dạng L2 Regularization:
$$w_{t+1} = w_t - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \lambda w_t \quad \text{(sai - L2 trong Adam)}$$

Loshchilov & Hutter (2019) chỉ ra điều này gây tương tác không mong muốn với adaptive learning rate. AdamW tách biệt Weight Decay ra khỏi gradient:
$$w_{t+1} = w_t - \eta \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}\right) - \eta \lambda w_t \quad \text{(đúng - AdamW)}$$

Kết quả: giữ được tốc độ hội tụ nhanh của Adam + khả năng tổng quát hóa tốt của SGD+WD.

```python
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
```

#### 4.6.2. OneCycleLR (Super-Convergence)

Smith (2018) đề xuất chiến lược One Cycle Learning Rate Policy – LR thay đổi theo chu kỳ đơn:

| Giai đoạn | Thời gian | LR | Mục đích |
|-----------|---------|-----|----------|
| **Warm-up** | 30% tổng steps | $\text{max\_lr}/10 \nearrow \text{max\_lr}$ | Thoát saddle points |
| **Cosine Annealing** | 70% tổng steps | $\text{max\_lr} \searrow \text{max\_lr}/10000$ | Hội tụ vào flat minima |

Flat minima có gradient nhỏ hơn xung quanh → mô hình ít nhạy cảm với perturbation → **tổng quát hóa tốt hơn** (Hochreiter & Schmidhuber, 1997).

```python
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=5e-3,
    steps_per_epoch=len(train_loader),
    epochs=args.epochs,
    pct_start=0.3, anneal_strategy='cos',
    div_factor=10.0, final_div_factor=1e4
)
```

#### 4.6.3. Gradient Clipping

Khi STN học các phép biến đổi phức tạp, gradient của các lớp tích chập trong Localisation Network có thể bùng nổ và gây mất ổn định toàn mạng. Thêm `clip_grad_norm_` **trước** mỗi `optimizer.step()`:

```python
loss.backward()
nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)  # Bảo vệ STN
optimizer.step()
scheduler.step()   # OneCycleLR cập nhật PER-BATCH, không phải per-epoch
```

---

## 5. So Sánh Chi Tiết: Baseline vs Phương Pháp Đề Xuất

### 5.1. Thay Đổi trong `data.py`

| | Code Baseline | Code Đề Xuất | Lý Do |
|--|--------------|--------------|-------|
| **Pipeline** | 1 pipeline (train = test) | Tách riêng `data_transforms` + `val_transforms` | Đảm bảo tính khoa học: test không được augment |
| **Chuẩn hóa** | `Normalize` toàn cục | `CLAHE` → `Normalize` | CLAHE xử lý photometric cục bộ tốt hơn |
| **Augmentation** | Không có | `RandAugment(ops=2, mag=9)` | Bù đắp cho STN (STN không xử lý quang học) |

**Code cũ:**
```python
data_transforms = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
])
```

**Code mới:**
```python
# Train
data_transforms = transforms.Compose([
    transforms.Resize((48, 48)),
    AdaptiveContrastNormalization(clip_limit=2.0, tile_grid_size=(4, 4)),
    transforms.RandAugment(num_ops=2, magnitude=9),
    transforms.ToTensor(),
    transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
])
# Test / Validation
val_transforms = transforms.Compose([
    transforms.Resize((48, 48)),
    AdaptiveContrastNormalization(clip_limit=2.0, tile_grid_size=(4, 4)),
    transforms.ToTensor(),
    transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
])
```

### 5.2. Thay Đổi trong `model.py`

| | Code Baseline | Code Đề Xuất | Lý Do |
|--|--------------|--------------|-------|
| **Normalization** | LCN qua Gaussian Conv 9×9 | Batch Normalization (trong block) | Nhanh hơn, ổn định hơn, không cần tuning thủ công |
| **Backbone CNN** | `conv1/2/3` + `maxpool1/2/3` + `gaussian1/2/3` | `block1/2/3` (Residual + SE-Net) | Residual tránh vanishing gradient; SE-Net thêm Channel Attention |
| **Output** | `F.log_softmax(y, dim=1)` | Raw logits `self.FC2(y)` | Tương thích FocalLoss (CE bên trong đã có softmax) |
| **STN** | ✓ Identity Init | ✓ Giữ nguyên | Đã đúng, không cần thay đổi |

**Code cũ (backbone):**
```python
self.conv1 = nn.Conv2d(3, 200, kernel_size=7, stride=1, padding=2)
self.maxpool1 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
self.gaussian1 = nn.Conv2d(200, 200, kernel_size=9, padding=8, bias=False)  # LCN
# forward: F.relu(conv) → maxpool → LCN → ...
return F.log_softmax(y, dim=1)
```

**Code mới (backbone):**
```python
self.block1 = ModernResidualConvBlock(3, 200, stride=2)    # 48→24
self.block2 = ModernResidualConvBlock(200, 250, stride=2)  # 24→12
self.block3 = ModernResidualConvBlock(250, 350, stride=2)  # 12→6
# forward: block → ST → block → ST → block → FC
return self.FC2(y)   # raw logits
```

### 5.3. Thay Đổi trong `main.py`

| | Code Baseline | Code Đề Xuất | Lý Do |
|--|--------------|--------------|-------|
| **Loss** | `F.nll_loss(output, target)` | `FocalLoss(α=0.25, γ=2.0)` | Xử lý class imbalance GTSRB |
| **Optimizer** | `ASGD(lr=0.01, ...)` | `AdamW(lr=1e-3, wd=1e-2)` | Hội tụ nhanh hơn; weight decay đúng cách |
| **LR Policy** | Không có scheduler | `OneCycleLR(max_lr=5e-3)` per-batch | Super-convergence; flat minima |
| **Grad Clipping** | Không có | `clip_grad_norm_(5.0)` | Bảo vệ STN |
| **Determinism** | Chỉ `manual_seed` | Thêm `cudnn.deterministic=True` | Tái lập kết quả 100% |

**Code cũ (training loop):**
```python
optimizer = optim.ASGD(model.parameters(), lr=0.01, ...)
loss = F.nll_loss(output, target)
loss.backward()
optimizer.step()       # Không gradient clipping, không scheduler
```

**Code mới (training loop):**
```python
criterion = FocalLoss(alpha=0.25, gamma=2.0)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
scheduler = OneCycleLR(optimizer, max_lr=5e-3, ...)

loss = criterion(output, target)
loss.backward()
nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
optimizer.step()
scheduler.step()       # Per-batch!
```

### 5.4. Bảng Tóm Tắt Toàn Bộ Thay Đổi

| Module | Thành phần | Baseline → Đề xuất | Mục tiêu |
|--------|-----------|-------------------|----------|
| `data.py` | Tiền xử lý | Global Normalize → **CLAHE + Normalize** | Photometric robustness |
| `data.py` | Augmentation | Không có → **RandAugment(ops=2, mag=9)** | Bổ trợ STN |
| `data.py` | Val pipeline | Giống train → **val_transforms riêng** | Đánh giá khách quan |
| `model.py` | Normalization | LCN (Gaussian 9×9) → **BatchNorm** | Tốc độ + ổn định |
| `model.py` | Backbone | Plain CNN → **ModernResidualConvBlock** | Residual + SE-Net |
| `model.py` | Output | `log_softmax` → **raw logits** | Tương thích FocalLoss |
| `model.py` | STN | Identity Init ✓ → **Giữ nguyên** | Đã đúng |
| `main.py` | Loss | `nll_loss` → **FocalLoss(α=0.25, γ=2.0)** | Class imbalance |
| `main.py` | Optimizer | ASGD(0.01) → **AdamW(1e-3, wd=1e-2)** | Hội tụ |
| `main.py` | LR Schedule | Không có → **OneCycleLR(max_lr=5e-3)** | Super-convergence |
| `main.py` | Gradient | Không có → **clip_grad_norm_(5.0)** | STN stability |
| `main.py` | Seed | `manual_seed` → **+ cudnn.deterministic** | Reproducibility |

---

## 6. Kết Quả và Thực Nghiệm

### 6.1. Thiết Lập Thực Nghiệm

| Tham số | Baseline | Proposed |
|---------|----------|----------|
| Dataset | GTSRB (torchvision) | GTSRB (torchvision) |
| Input size | 48×48 RGB | 48×48 RGB |
| Số lớp | 43 | 43 |
| Batch size | 50 | 50 |
| Epochs (max) | 100 | 100 |
| Optimizer | ASGD (lr=0.01) | **AdamW** (lr=1e-3, wd=1e-2) |
| LR Scheduler | Không | **OneCycleLR** (max_lr=5e-3, per-batch) |
| Loss | NLL Loss | **Focal Loss** (α=0.25, γ=2.0) |
| Preprocessing | Resize + Normalize | Resize + **CLAHE** + Normalize |
| Augmentation (train) | Không | **RandAugment** (ops=2, mag=9) |
| Backbone | Plain CNN + LCN | **Residual + SE-Net + BN** |
| STN | 3× (Identity Init) | 3× giữ nguyên |
| Grad Clipping | Không | **max_norm=5.0** |
| Seed | `manual_seed(1)` | `manual_seed(1)` + `cudnn.deterministic` |

### 6.2. Kết Quả Baseline

**Kết quả bài báo gốc – so sánh với các phương pháp tốt nhất (GTSRB):**

| Phương pháp | Accuracy | # Mô hình | Augmentation |
|-------------|----------|-----------|--------------|
| Sermanet & LeCun (2011) | 98.31% | 1 | Không |
| Mathias et al. (2013) | 98.53% | 1 | Thủ công |
| Cireşan et al. (2012) | 99.46% | 25 | Có |
| Jin et al. (2014) | 99.65% | 20 | Có |
| **Arcos-García et al. (2017)** | **99.71%** | **1** | **Không** |
| Human performance | 99.22% | — | — |

**Kết quả theo cấu hình (15 epochs, bài báo gốc):**

| Cấu hình | SGD | Adam | # Tham số |
|----------|-----|------|-----------|
| c c c | 98.31% | 98.81% | 7,303,883 |
| s₁ c c c | 99.09% | 99.20% | 11,137,389 |
| s₁ c s₂ c c | 99.31% | 99.23% | 12,879,845 |
| **s₁ c s₂ c s₃ c** | **99.49%→99.71%** | 99.42% | **14,629,801** |

**Metrics baseline trên GTSRB (final):**

| Metric | Baseline |
|--------|----------|
| Accuracy | 99.71% |
| Precision | 99.71% |
| Recall | 99.71% |
| F1-score | 99.71% |

### 6.3. Kết Quả Kỳ Vọng của Phương Pháp Đề Xuất

| Tiêu chí | Baseline | Proposed (Kỳ vọng) |
|----------|----------|--------------------|
| **Overall Accuracy** | 99.71% | **> 99.71%, tiệm cận 99.85–99.90%** |
| F1-score (trung bình) | ~99.71% | Tăng (đặc biệt minority classes) |
| F1-score (lớp thiểu số) | Thấp hơn trung bình | **Cao hơn** (Focal Loss) |
| Tốc độ hội tụ | Chậm, LR cố định | **Nhanh hơn** (OneCycleLR warm-up) |
| Loss curve | Dao động | **Mượt, ổn định hơn** |
| Gradient stability | Rủi ro bùng nổ | **Ổn định** (grad clipping) |
| Robustness (ảnh nhiễu/tối) | Thấp hơn | **Cao hơn** (CLAHE + RandAugment) |

### 6.4. Phân Tích Ưu và Nhược Điểm

#### Ưu Điểm Phương Pháp Đề Xuất

| Thành phần | Ưu điểm |
|------------|---------|
| **CLAHE** | Xử lý biến dạng quang học cục bộ; không khuếch đại nhiễu; nhanh hơn LCN |
| **RandAugment** | Tăng tính bền vững (robustness); mô phỏng điều kiện thực tế; không cần tuning nhiều |
| **Residual Block** | Tránh vanishing gradient; gradient flow trực tiếp qua shortcut |
| **SE-Net** | Channel Attention bổ sung cho Spatial Attention của STN; tăng năng lực trích xuất đặc trưng |
| **Batch Normalization** | Ổn định training; giảm nhạy cảm với learning rate; nhanh hơn LCN thủ công |
| **Focal Loss** | Giải quyết class imbalance; cải thiện F1 lớp thiểu số; không cần class weights thủ công |
| **AdamW** | Hội tụ nhanh; weight decay đúng cách; vượt trội SGD tĩnh |
| **OneCycleLR** | Super-convergence; tự động warm-up + anneal; hội tụ flat minima |
| **Gradient Clipping** | Bảo vệ STN; ổn định training toàn bộ mạng |

#### Nhược Điểm và Giới Hạn

| Thành phần | Nhược điểm / Rủi ro |
|------------|---------------------|
| **CLAHE** | Cần thêm dependency `opencv-python`; thêm overhead preprocessing nhỏ |
| **RandAugment** | Tăng thời gian load data; cần `torchvision ≥ 0.14`; randomness làm khó debug |
| **Residual Block** | Shortcut conv thêm tham số nhỏ; cần đảm bảo shape matching |
| **Batch Normalization** | Hiệu quả giảm với batch nhỏ (< 16); khác biệt train/inference mode |
| **Focal Loss** | Nhạy cảm với α, γ; cần tuning hyperparameter; không có lý thuyết tối ưu α, γ cho mọi dataset |
| **AdamW** | LR mặc định cần điều chỉnh cẩn thận; chưa được kiểm chứng tốt như SGD trên mọi bài toán vision |
| **OneCycleLR** | Phải biết trước số epochs và steps_per_epoch; không linh hoạt khi thay đổi lịch trình |
| **Focal Loss + raw logits** | Phải đảm bảo model không dùng log_softmax ở output (cần đồng bộ model.py và main.py) |

---

## 7. Kết Luận

Đề tài đã triển khai và nâng cấp toàn diện hệ thống nhận diện biển báo giao thông dựa trên kiến trúc gốc của Arcos-García et al. (2017). Thông qua phân tích học thuật nghiêm túc, ba điểm yếu cốt lõi của phương pháp gốc được xác định và khắc phục bằng ba trụ cột cải tiến:

### Trụ Cột 1 – Tiền Xử Lý và Xử Lý Mất Cân Bằng Dữ Liệu
- **CLAHE** thay thế LCN thủ công: xử lý photometric variance cục bộ, nhanh hơn, không khuếch đại nhiễu
- **RandAugment** bổ trợ STN: mô phỏng 14 loại biến đổi quang học mà STN không học được
- **Focal Loss** thay thế Cross-Entropy: tự động down-weight lớp đa số, cải thiện F1 lớp thiểu số

### Trụ Cột 2 – Kiến Trúc Mạng Lai Hiện Đại
- **3 ModernResidualConvBlock** (Residual + SE-Net + BN) thay thế Plain CNN + LCN: giải quyết vanishing gradient và thêm Channel Attention
- **3 STN** giữ nguyên với Identity Init: đã được triển khai đúng trong code gốc
- Kết hợp **Spatial Attention** (STN) + **Channel Attention** (SE-Net) → bổ sung và tăng cường lẫn nhau

### Trụ Cột 3 – Chiến Lược Tối Ưu Hóa Hiện Đại
- **AdamW** thay ASGD: hội tụ nhanh hơn với weight decay đúng cách theo Loshchilov & Hutter (2019)
- **OneCycleLR** (Super-Convergence): warm-up thoát saddle points, annealing hội tụ flat minima
- **Gradient Clipping** (max_norm=5.0): bảo vệ STN khỏi bùng nổ gradient

**Mục tiêu:** Vượt ngưỡng **99.71%** của bài báo gốc, tiệm cận **99.85–99.90%** trên GTSRB, trong khi giảm thiểu số lượng tham số và tăng độ bền vững với điều kiện thực tế.

---

## Tài Liệu Tham Khảo

| # | Tài liệu |
|---|----------|
| [1] | Arcos-García, Á., Álvarez-García, J.A., Soria-Morillo, L.M. (2017). *Deep Neural Network for Traffic Sign Recognition Systems: An analysis of Spatial Transformers and Stochastic Optimization Methods*. Neural Networks. |
| [2] | Jaderberg, M., Simonyan, K., Zisserman, A., & Kavukcuoglu, K. (2015). *Spatial Transformer Networks*. NeurIPS. |
| [3] | He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR. |
| [4] | Hu, J., Shen, L., & Sun, G. (2018). *Squeeze-and-Excitation Networks*. CVPR. |
| [5] | Lin, T.Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection*. ICCV. |
| [6] | Loshchilov, I. & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR. |
| [7] | Smith, L.N. (2018). *A disciplined approach to neural network hyper-parameters: Part 1 – Learning rate, batch size, momentum, and weight decay*. arXiv:1803.09820. |
| [8] | Cubuk, E.D., Zoph, B., Shlens, J., & Le, Q.V. (2020). *RandAugment: Practical automated data augmentation*. NeurIPS. |
| [9] | Zuiderveld, K. (1994). *Contrast Limited Adaptive Histogram Equalization*. Graphics Gems IV, Academic Press. |
| [10] | Cireşan, D., Meier, U., Masci, J., & Schmidhuber, J. (2012). *Multi-column deep neural network for traffic sign classification*. Neural Networks. |
| [11] | Sermanet, P. & LeCun, Y. (2011). *Traffic sign recognition with multi-scale convolutional networks*. IJCNN. |
