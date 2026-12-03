# Deep Learning from Scratch — California Housing Dataset, House Price & MNIST (ภาษาไทย)

สื่อการสอน Deep Learning ภาษาไทย เริ่มจากทำความรู้จัก**ชุดข้อมูล California Housing** (ความหมายของแต่ละ feature และการสรุปข้อมูลระดับพื้นที่) ต่อด้วยโจทย์ทำนาย**ราคาบ้าน** (ผลของการ standardize ข้อมูล) แล้วต่อด้วยโจทย์จำแนกตัวเลขลายมือ **MNIST** ไล่จาก MLP พื้นฐาน → CNN ด้วย Keras → เขียน CNN เองทั้ง forward และ backpropagation ด้วย NumPy → ระบบวาดตัวเลขแล้วทำนายผล

ทุกบทมี **Jupyter Notebook** คู่กับ **สไลด์ (PDF)** และมีหน้า **HTML แบบ interactive** สำหรับทดลองในเบราว์เซอร์

## ลำดับการเรียน

### ส่วนที่ 1 — California Housing Dataset

ทำความรู้จักชุดข้อมูลก่อนเริ่มสร้างโมเดล: แต่ละ feature หมายถึงอะไร มีหน่วยอะไร และถูกสรุประดับพื้นที่อย่างไร

- สไลด์ (PDF) อยู่ใน `House/PDF/`

| บท | Notebook | Colab | สไลด์ | เนื้อหา |
|---|---|---|---|---|
| Dataset | — | — | [📄 PDF](House/PDF/california_housing_features_thai.pdf) | ทำความรู้จัก California Housing (20,640 พื้นที่, 8 features + 1 target): ความหมาย/หน่วยของแต่ละ feature, Mean vs Median, ค่าสรุประดับพื้นที่ (median, ratio, total) และพิกัดภูมิศาสตร์ |

### ส่วนที่ 2 — House Price Prediction (Raw vs Standardization)

เปรียบเทียบการทำนายราคาบ้านด้วยข้อมูลดิบกับข้อมูลที่ผ่านการ standardize เพื่อให้เห็นว่าการปรับสเกลข้อมูลช่วยให้โมเดลเรียนรู้ได้ดีขึ้น

- Notebook และไฟล์ผลลัพธ์ `house_price_results.csv` อยู่ใน `House/Code/`
- สไลด์ (PDF) อยู่ใน `House/PDF/`

| บท | Notebook | Colab | สไลด์ | เนื้อหา |
|---|---|---|---|---|
| House | `house_price_standardization_thai_comments.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/House/Code/house_price_standardization_thai_comments.ipynb) | [📄 PDF](House/PDF/House%20Price%20Prediction%20Raw%20vs%20Standardization.pdf) | ทำนายราคาบ้าน (California Housing) เทียบข้อมูลดิบกับ standardize → บันทึกผล MAE / RMSE / R² ลง `house_price_results.csv` |

### ส่วนที่ 3 — MNIST: MLP (Multi-Layer Perceptron)

| ไฟล์ | เนื้อหา |
|---|---|
| [📄 Level 2 - MNIST from Scratch (MLP 784→32→16→10).pdf](MNIST/Level%202%20-%20MNIST%20from%20Scratch%20%28MLP%20784%E2%86%9232%E2%86%9216%E2%86%9210%29.pdf) | สร้าง MLP 784→32→16→10 ด้วยตัวเอง |
| [📄 Level 3 - Inside the Neural Network (MNIST + NumPy).pdf](MNIST/Level%203%20-%20Inside%20the%20Neural%20Network%20%28MNIST%20%2B%20NumPy%29.pdf) | เจาะการทำงานภายในโครงข่ายด้วย NumPy |

### ส่วนที่ 4 — MNIST: CNN

- Notebook และโมเดล `mnist_cnn.keras` อยู่ใน `MNIST/CNN/Code/`
- สไลด์ (PDF) อยู่ใน `MNIST/CNN/PDF/`

| บท | Notebook | Colab | สไลด์ | เนื้อหา |
|---|---|---|---|---|
| 01 | `01_MNIST_Explorer_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/01_MNIST_Explorer_TH.ipynb) | [📄 PDF](MNIST/CNN/PDF/01%20-%20MNIST%20Explorer%20%E0%B8%AA%E0%B8%B3%E0%B8%A3%E0%B8%A7%E0%B8%88%E0%B8%A0%E0%B8%B2%E0%B8%9E%20%E0%B8%95%E0%B8%B1%E0%B8%A7%E0%B9%80%E0%B8%A5%E0%B8%82%20%E0%B9%81%E0%B8%A5%E0%B8%B0%20pixel%20%E0%B8%81%E0%B9%88%E0%B8%AD%E0%B8%99%E0%B8%AA%E0%B8%A3%E0%B9%89%E0%B8%B2%E0%B8%87%20CNN.pdf) | สำรวจภาพ ตัวเลข และค่า pixel |
| 02 | `02_CNN_Baseline_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/02_CNN_Baseline_TH.ipynb) | [📄 PDF](MNIST/CNN/PDF/02%20-%20CNN%20Baseline%20%E0%B8%AA%E0%B8%A3%E0%B9%89%E0%B8%B2%E0%B8%87%20CNN%20%E0%B8%88%E0%B8%B3%E0%B9%81%E0%B8%99%E0%B8%81%20MNIST%20%E0%B8%94%E0%B9%89%E0%B8%A7%E0%B8%A2%20Keras%20TensorFlow.pdf) | สร้าง CNN ด้วย Keras/TensorFlow → บันทึก `mnist_cnn.keras` |
| 02b | `02b_CNN_Baseline_PyTorch_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/02b_CNN_Baseline_PyTorch_TH.ipynb) | [📄 PDF](MNIST/CNN/PDF/02b%20-%20Keras%20vs%20PyTorch%20%E0%B9%80%E0%B8%9B%E0%B8%A3%E0%B8%B5%E0%B8%A2%E0%B8%9A%E0%B9%80%E0%B8%97%E0%B8%B5%E0%B8%A2%E0%B8%9A%20CNN%20Baseline%20%E0%B8%84%E0%B8%A7%E0%B8%B2%E0%B8%A1%E0%B9%80%E0%B8%AB%E0%B8%A1%E0%B8%B7%E0%B8%AD%E0%B8%99%E0%B9%81%E0%B8%A5%E0%B8%B0%E0%B8%84%E0%B8%A7%E0%B8%B2%E0%B8%A1%E0%B8%95%E0%B9%88%E0%B8%B2%E0%B8%87.pdf) | CNN เดียวกับบท 02 แต่เขียนด้วย PyTorch พร้อม training loop เขียนเอง → บันทึก `mnist_cnn_pytorch.pt` |
| 03 | `03_CNN_Visualization_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/03_CNN_Visualization_TH.ipynb) | [📄 PDF](MNIST/CNN/PDF/03%20-%20CNN%20Visualization%20kernels%2C%20feature%20maps%20%E0%B9%81%E0%B8%A5%E0%B8%B0%20Grad-CAM%20%E0%B8%9A%E0%B8%99%20MNIST.pdf) | แสดง kernels, feature maps และ Grad-CAM |
| 04 | `04_CNN_From_Scratch_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/04_CNN_From_Scratch_TH.ipynb) | [📄 PDF](MNIST/CNN/PDF/04%20-%20CNN%20From%20Scratch%20Forward%20Propagation%20%E0%B8%94%E0%B9%89%E0%B8%A7%E0%B8%A2%20NumPy.pdf) | Forward propagation ด้วย NumPy (Conv, ReLU, MaxPool, Dense, Softmax) |
| 05 | `05_CNN_Backpropagation_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/05_CNN_Backpropagation_TH.ipynb) | [📄 PDF](MNIST/CNN/PDF/05%20-%20CNN%20Backpropagation%20%E0%B8%94%E0%B9%89%E0%B8%A7%E0%B8%A2%20NumPy%20gradient%20check%20%E0%B9%81%E0%B8%A5%E0%B8%B0%20SGD.pdf) | Backpropagation, gradient check และฝึกด้วย SGD → บันทึก `mnist_cnn_numpy.npz` |
| 06 | `06_Interactive_CNN_Animation_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/06_Interactive_CNN_Animation_TH.ipynb) | [📄 PDF](MNIST/CNN/PDF/06%20-%20Interactive%20CNN%20Animation%20Forward%2C%20Backward%20%E0%B9%81%E0%B8%A5%E0%B8%B0%20SGD%20%E0%B8%97%E0%B8%B5%E0%B8%A5%E0%B8%B0%E0%B8%82%E0%B8%B1%E0%B9%89%E0%B8%99.pdf) | Dashboard ดู forward / backward / SGD ทีละขั้น |
| 07 | `07_Handwritten_Digit_Recognition_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/07_Handwritten_Digit_Recognition_TH.ipynb) | [📄 PDF](MNIST/CNN/PDF/07%20-%20Handwritten%20Digit%20Recognition%20Canvas%2C%20Preprocessing%20%E0%B9%81%E0%B8%A5%E0%B8%B0%20CNN%20NumPy.pdf) | วาดตัวเลขบน canvas → preprocessing → ทำนายด้วย CNN NumPy |

กดลิงก์ **📄 PDF** เพื่อเปิดสไลด์ของแต่ละบท (ไฟล์อยู่ใน `MNIST/CNN/PDF/`)

> **หมายเหตุ:** บท 03–04 ใช้ `mnist_cnn.keras` (มีใน repo แล้ว) ส่วนบท 06–07 ใช้ weights `mnist_cnn_numpy.npz` ที่ได้จาก **การรันบท 05 ให้จบก่อน**

### ส่วนที่ 5 — MNIST: หน้า HTML แบบ interactive

กดลิงก์เพื่อเปิดใช้งานออนไลน์ได้ทันที ไม่ต้องติดตั้งอะไร (หรือดาวน์โหลดไฟล์แล้วเปิดในเบราว์เซอร์)

| หน้า | เนื้อหา |
|---|---|
| [MNIST Interactive Lab](https://kanokwatt.github.io/Deep-Learning/MNIST/MNIST_Interactive_Lab.html) | MNIST Lab ทดลองในเบราว์เซอร์ |
| [Flowchart: ภาพรวมทั้งหมด](https://kanokwatt.github.io/Deep-Learning/MNIST/flowchart-mnist-full.html) | ภาพรวมการทำงานทั้งหมดในแผนภาพเดียว |
| [Flowchart: Level 3](https://kanokwatt.github.io/Deep-Learning/MNIST/flowchart-mnist-level3.html) | ภายในโครงข่ายประสาทเทียม |
| [Flowchart: Level 4.1 — Python](https://kanokwatt.github.io/Deep-Learning/MNIST/flowchart-mnist-level4-1-python.html) | ฝึก ตรวจ และ export โมเดลเป็น HTML |
| [Flowchart: Level 4.2 — Browser](https://kanokwatt.github.io/Deep-Learning/MNIST/flowchart-mnist-level4-2-browser.html) | Drawing Lab — จากภาพวาดสู่ผลทำนาย |

## การติดตั้ง

ต้องใช้ Python 3.10 ขึ้นไป

```bash
pip install numpy pandas scikit-learn matplotlib tensorflow ipywidgets ipycanvas pillow jupyter
```

- ส่วน Dataset (California Housing) เป็นสไลด์ PDF เปิดอ่านได้ทันที ไม่ต้องติดตั้งอะไรเพิ่ม (ถ้าต้องการโหลดข้อมูลมาดูเอง ใช้ `sklearn.datasets.fetch_california_housing()` จาก `scikit-learn` ซึ่งดาวน์โหลดข้อมูลอัตโนมัติ)
- บท House Price ใช้ `tensorflow` / `keras`, `scikit-learn` และ `pandas` (ข้อมูล California Housing ดาวน์โหลดอัตโนมัติ)
- บท 01–04 ใช้ `tensorflow` / `keras`
- บท 02b ใช้ `torch` และ `torchvision` (`pip install torch torchvision`)
- บท 05–07 ใช้แค่ NumPy (ดาวน์โหลด `mnist.npz` อัตโนมัติ)
- บท 07 ใช้ `ipycanvas` สำหรับกระดานวาด (รองรับ Google Colab)

จากนั้นเปิด Jupyter:

```bash
jupyter lab
```
