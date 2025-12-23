

# 👁️ VisionMaster: Comprehensive Computer Vision Roadmap

**VisionMaster**, dijital görüntülerin matematiksel temellerinden başlayarak, modern bilgisayarlı görü (computer vision) tekniklerine kadar uzanan uçtan uca bir eğitim deposudur. Sadece "kod kopyala-yapıştır" değil, algoritmaların arkasındaki teorik altyapıyı da öğretmeyi hedefler.

---

## 📖 İçerik Detayları ve Yol Haritası

Eğitim süreci 5 ana modüle ayrılmıştır. Her modül kendi içinde teorik anlatım (Notebook), uygulama kodları (Scripts) ve test verilerini barındırır.

### Modül 1: Dijital Görüntü Temelleri & Ön İşleme

Görüntü işlemenin mutfağına giriş yapıyoruz.

* **Sinyal İşleme ve Görüntü:** Görüntülerin matris formunda temsili.
* **Renk Uzayları Teorisi:** RGB'den neden HSV'ye veya Lab renk uzayına geçeriz?
* **Histogram Analizi:** Histogram eşitleme (HE) ve Kontrast Sınırlı Adaptif Histogram Eşitleme (CLAHE).
* **Interpolasyon Teknikleri:** Görüntü boyutlandırırken kullanılan Nearest-Neighbor, Bilinear ve Bicubic yöntemlerin farkları.

### Modül 2: Uzamsal Filtreleme ve Frekans Alanı

Pikseller arasındaki ilişkileri ve Fourier dönüşümünü keşfedin.

* **Konvolüsyon Operasyonu:** Kernel nedir? Padding ve Stride kavramları.
* **Yumuşatma (Smoothing):** Box Filter, Gaussian Blur ve kenar koruyan Bilateral Filter.
* **Keskinleştirme (Sharpening):** Unsharp masking ve High-pass filtering.
* **Frekans Etki Alanı:** DFT (Discrete Fourier Transform) ile düşük ve yüksek frekanslı bileşenlerin analizi.

### Modül 3: Öznitelik Mühendisliği (Feature Engineering)

Görüntüden anlamlı veriler çıkarma aşaması.

* **Kenar ve Köşe Tespiti:** Canny, Sobel, Scharr operatörleri ve Harris Corner Detection.
* **Öznitelik Tanımlayıcılar:** SIFT, SURF ve ORB algoritmaları ile anahtar nokta (keypoint) eşleştirme.
* **Hough Transform:** Karmaşık sahnelerde geometrik şekillerin (doğru, daire, elips) matematiksel olarak izole edilmesi.

### Modül 4: Morfolojik ve Segmentasyon Teknikleri

Görüntüyü parçalarına ayırma ve temizleme.

* **Binary Morfoloji:** Dilation, Erosion, Opening, Closing ve Hit-or-Miss dönüşümü.
* **Segmentasyon:** Watershed algoritması, GrabCut ile arka plan çıkarma.
* **Eşikleme:** Global vs. Local thresholding (Otsu ve Niblack yöntemleri).

### Modül 5: Uygulamalı Bilgisayarlı Görü (AI Integration)

Geleneksel yöntemlerin yapay zeka ile buluşması.

* **Haar Cascades:** Yüz, göz ve gülümseme algılama.
* **HOG (Histogram of Oriented Gradients):** İnsan algılama sistemleri.
* **Deep Learning Entegrasyonu:** OpenCV `dnn` modülü ile YOLO ve MobileNet modellerini çalıştırma.

---

## 📊 Matematiksel Temeller

Görüntü işleme, yoğun matematik içerir. Bu repoda aşağıdaki formüllerin kod karşılıklarını bulacaksınız:

* **2D Konvolüsyon Formülü:**


* **Gaussian Kernel:**



---

## 📁 Dosya Yapısı

```text
VisionMaster/
├── data/                   # Örnek resimler ve videolar
├── notebooks/              # Adım adım açıklamalı Jupyter Notebooklar
│   ├── 01_fundamentals/
│   ├── 02_filters/
│   └── ...
├── src/                    # Modüler Python scriptleri
│   ├── preprocessing.py
│   ├── detection.py
│   └── utils.py
├── projects/               # Uçtan uca mini projeler
│   ├── document_scanner/
│   ├── motion_detector/
│   └── virtual_painter/
├── requirements.txt        # Gerekli kütüphaneler
└── README.md

```

---

## 🔧 Kurulum ve Çalıştırma

Sanal bir ortam (virtual environment) kullanmanız önerilir:

```bash
# Sanal ortam oluşturma
python -m venv venv

# Aktifleştirme (Windows)
.\venv\Scripts\activate

# Aktifleştirme (Linux/Mac)
source venv/bin/activate

# Kurulum
pip install -r requirements.txt

```

---

## 🎯 Hedeflenen Projeler

Bu eğitimi tamamladığınızda yapabileceğiniz örnek projeler:

1. **Sudoku Çözücü:** Görüntüden tabloyu çıkarma, hücreleri ayıklama ve OCR.
2. **Sanal Mouse:** Parmak uçlarını takip ederek ekran kontrolü sağlama.
3. **Şerit Takip Sistemi:** Otonom araçlar için temel yol şeridi algılama.
4. **Duygu Analizi:** Yüz ifadelerinden duygu tahmini (Real-time).

---

## 📜 Lisans

Bu proje **MIT Lisansı** altında lisanslanmıştır. Eğitim amaçlı her türlü kullanım ve dağıtım serbesttir.

---
