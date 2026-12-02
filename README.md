# Deep Learning from Scratch — MNIST (ภาษาไทย)

สื่อการสอน Deep Learning ภาษาไทย ใช้โจทย์จำแนกตัวเลขลายมือ **MNIST** ไล่จาก MLP พื้นฐาน → CNN ด้วย Keras → เขียน CNN เองทั้ง forward และ backpropagation ด้วย NumPy → ระบบวาดตัวเลขแล้วทำนายผล

ทุกบทมี **Jupyter Notebook** คู่กับ **สไลด์ PowerPoint** และมีหน้า **HTML แบบ interactive** สำหรับทดลองในเบราว์เซอร์

## ลำดับการเรียน

### ส่วนที่ 1 — MLP (Multi-Layer Perceptron)

| ไฟล์ | เนื้อหา |
|---|---|
| `MNIST/Level 2 - MNIST from Scratch (MLP 784→32→16→10).pptx` | สร้าง MLP 784→32→16→10 ด้วยตัวเอง |
| `MNIST/Level 3 - Inside the Neural Network (MNIST + NumPy).pptx` | เจาะการทำงานภายในโครงข่ายด้วย NumPy |

### ส่วนที่ 2 — CNN

- Notebook และโมเดล `mnist_cnn.keras` อยู่ใน `MNIST/CNN/Code/`
- สไลด์อยู่ใน `MNIST/CNN/PPT/`

| บท | Notebook | Colab | เนื้อหา |
|---|---|---|---|
| 01 | `01_MNIST_Explorer_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/01_MNIST_Explorer_TH.ipynb) | สำรวจภาพ ตัวเลข และค่า pixel |
| 02 | `02_CNN_Baseline_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/02_CNN_Baseline_TH.ipynb) | สร้าง CNN ด้วย Keras/TensorFlow → บันทึก `mnist_cnn.keras` |
| 02b | `02b_CNN_Baseline_PyTorch_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/02b_CNN_Baseline_PyTorch_TH.ipynb) | CNN เดียวกับบท 02 แต่เขียนด้วย PyTorch พร้อม training loop เขียนเอง → บันทึก `mnist_cnn_pytorch.pt` |
| 03 | `03_CNN_Visualization_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/03_CNN_Visualization_TH.ipynb) | แสดง kernels, feature maps และ Grad-CAM |
| 04 | `04_CNN_From_Scratch_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/04_CNN_From_Scratch_TH.ipynb) | Forward propagation ด้วย NumPy (Conv, ReLU, MaxPool, Dense, Softmax) |
| 05 | `05_CNN_Backpropagation_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/05_CNN_Backpropagation_TH.ipynb) | Backpropagation, gradient check และฝึกด้วย SGD → บันทึก `mnist_cnn_numpy.npz` |
| 06 | `06_Interactive_CNN_Animation_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/06_Interactive_CNN_Animation_TH.ipynb) | Dashboard ดู forward / backward / SGD ทีละขั้น |
| 07 | `07_Handwritten_Digit_Recognition_TH.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanokwatt/Deep-Learning/blob/main/MNIST/CNN/Code/07_Handwritten_Digit_Recognition_TH.ipynb) | วาดตัวเลขบน canvas → preprocessing → ทำนายด้วย CNN NumPy |

แต่ละบทมีสไลด์ `.pptx` ใน `MNIST/CNN/PPT/` ชื่อขึ้นต้นด้วยเลขบทเดียวกัน

> **หมายเหตุ:** บท 03–04 ใช้ `mnist_cnn.keras` (มีใน repo แล้ว) ส่วนบท 06–07 ใช้ weights `mnist_cnn_numpy.npz` ที่ได้จาก **การรันบท 05 ให้จบก่อน**

### ส่วนที่ 3 — หน้า HTML แบบ interactive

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
pip install numpy matplotlib tensorflow ipywidgets ipycanvas pillow jupyter
```

- บท 01–04 ใช้ `tensorflow` / `keras`
- บท 02b ใช้ `torch` และ `torchvision` (`pip install torch torchvision`)
- บท 05–07 ใช้แค่ NumPy (ดาวน์โหลด `mnist.npz` อัตโนมัติ)
- บท 07 ใช้ `ipycanvas` สำหรับกระดานวาด (รองรับ Google Colab)

จากนั้นเปิด Jupyter:

```bash
jupyter lab
```
