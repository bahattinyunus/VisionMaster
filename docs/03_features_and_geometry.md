# 03 — Öznitelik Çıkarımı ve Geometrik İlkeller: Kenarlardan Hough Dönüşümüne

> **Modül 02 Köprüsü:** [`02 — Uzamsal ve Frekans Alanı Filtreleme`](02_filters_and_frequency.md) modülünde yüksek frekanslı rastgele sensör gürültüsünü Gauss veya Bilateral filtrelerle bastırıp sinyal yapısını temizlemeyi öğrendik. Görüntü türevleri gürültüye karşı yüksek geçiren bir yükseltici gibi davrandığından, bu modüldeki tüm kenar, köşe, anahtar nokta ve geometrik şekil dedektörleri doğrudan önceki modülün gürültüden arındırılmış çıktısı üzerine inşa edilir.

Bu doküman, **VisionMaster** müfredatının üçüncü modülüdür. Tüm teorik kavramların çalışan Python/OpenCV karşılıkları [`src/detection.py`](../src/detection.py) modülünde yer almaktadır.

---

## İçindekiler

1. [Görüntü Gradyanları: Sobel, Scharr ve Canny Kenar Tespiti](#1-görüntü-gradyanları-sobel-scharr-ve-canny-kenar-tespiti)
2. [Köşe Tespiti (Harris) ve Kontur Analizi](#2-köşe-tespiti-harris-ve-kontur-analizi)
3. [Ölçek ve Dönme Değişmez Öznitelikler: ORB vs SIFT ve Eşleme](#3-ölçek-ve-dönme-değişmez-öznitelikler-orb-vs-sift-ve-eşleme)
4. [Geometrik Şekil Tespiti: Hough Doğru ve Çember Dönüşümü](#4-geometrik-şekil-tespiti-hough-doğru-ve-çember-dönüşümü)
5. [Mühendislik Tuzakları & En İyi Uygulamalar](#5-mühendislik-tuzakları--en-i̇yi-uygulamalar)
6. [Uygulamalı Notebooklar ve Modül Referansı](#6-uygulamalı-notebooklar-ve-modül-referansı)

---

## 1. Görüntü Gradyanları: Sobel, Scharr ve Canny Kenar Tespiti

Bir kenar, görüntü yoğunluğu $I(x, y)$'nin yerel olarak keskin değiştiği noktadır. Bu değişim yönlü birinci türev vektörü olan **gradyan** ile ölçülür:

$$\nabla I = \begin{bmatrix} G_x \\ G_y \end{bmatrix} = \begin{bmatrix} \dfrac{\partial I}{\partial x} \\ \dfrac{\partial I}{\partial y} \end{bmatrix}, \qquad |\nabla I| = \sqrt{G_x^2 + G_y^2}, \qquad \theta = \operatorname{atan2}(G_y, G_x)$$

### 1.1 Sobel ve Scharr Operatörleri (`sobel_gradients`, `scharr_gradients`)
Ayrık ızgarada sonlu farklar gürültüye duyarlı olduğu için Sobel, türev alma yönüne dik eksende $(1, 2, 1)$ Gauss benzeri düzleştirme uygular:

$$K_x^{\text{Sobel}} = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \qquad K_x^{\text{Scharr}} = \begin{bmatrix} -3 & 0 & 3 \\ -10 & 0 & 10 \\ -3 & 0 & 3 \end{bmatrix}$$

**Scharr** çekirdeği, $3 \times 3$ boyutunda dönme simetrisi (rotational symmetry) hatasını en aza indirecek şekilde optimize edilmiş ağırlıklara sahiptir. Her iki fonksiyon da taşmayı önlemek için `cv2.CV_64F` (`float64`) hassasiyetinde $G_x, G_y$ ve normalize `uint8` genlik döndürür.

### 1.2 Canny Kenar Dedektörü (`detect_edges_canny`)
John Canny (1986) kenar tespitini dört aşamalı optimal bir boru hattı olarak formüle etmiştir:
1. **Gauss Düzleştirme:** Gürültü kaynaklı sahte kenarları azaltır.
2. **Gradyan Genliği ve Yönü:** $G_x, G_y$ ile $|\nabla I|$ ve $\theta$ hesaplanır.
3. **Maksimum Olmayan Bastırma (Non-Maximum Suppression — NMS):** Gradyan yönündeki iki komşusundan büyük olmayan pikselleri sıfırlayarak kenarları **1 piksel kalınlığa** inceltir.
4. **Histerezis Eşikleme (`low_threshold`, `high_threshold`):**
   - $|\nabla I| \ge T_{\text{high}}$ ise **kesin kenar**.
   - $|\nabla I| < T_{\text{low}}$ ise **elenir**.
   - $T_{\text{low}} \le |\nabla I| < T_{\text{high}}$ ise yalnızca bir kesin kenara bağlıysa korunur.

| Yöntem | Çıktı Tipi | İnceltme & Bağlılık | Dönme Simetrisi | Tipik Kullanım |
| :--- | :--- | :--- | :--- | :--- |
| **Sobel** | Sürekli imzalı gradyan ($G_x, G_y$) | Yok (kalın sırtlar) | Orta ($3 \times 3$) | Yönlü türev, HOG/Harris ön adımı |
| **Scharr** | Sürekli imzalı gradyan ($G_x, G_y$) | Yok (kalın sırtlar) | Çok Yüksek ($3 \times 3$) | Hassas açı ve optik akış kestirimi |
| **Canny** | İkili kenar haritası (`0` / `255`) | Var (NMS + Histerezis) | Yüksek | Belge tarama, Hough doğru girişi |

```mermaid
flowchart LR
    M2["Modül 02 Gürültüsü Azaltılmış Görüntü"] --> GRAD["Sobel / Scharr / Canny\nGradyan ve Kenar Haritası"]
    M2 --> CORNER["Harris / ORB / SIFT\nKöşe ve Yerel Betimleyici"]
    GRAD --> CONT["find_contours()\nDış Sınır Çokgenleri"]
    GRAD --> HOUGH["detect_lines_hough() / detect_circles_hough()\nParametrik Şekil Çıkarımı"]
    CORNER --> MATCH["match_features()\nBFMatcher + Lowe Oran Testi"]
    CONT --> M4["Modül 04 Morfoloji & Bölütleme"]
```

---

## 2. Köşe Tespiti (Harris) ve Kontur Analizi

### 2.1 Harris Köşe Dedektörü (`detect_corners_harris`)
Bir $W$ penceresi $(u, v)$ kadar kaydırıldığında oluşan yoğunluk değişimi $E(u, v)$, ikinci mertebeden yapı tensörü (structure tensor) $M$ ile yakınsanır:

$$E(u, v) \approx \begin{bmatrix} u & v \end{bmatrix} M \begin{bmatrix} u \\ v \end{bmatrix}, \qquad M = \sum_{(x,y) \in W} w(x,y) \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}$$

Özdeğerleri $\lambda_1, \lambda_2$ doğrudan hesaplamak yerine iz ($\operatorname{trace}$) ve determinant üzerinden **Harris Köşe Yanıtı ($R$)** hesaplanır:

$$R = \det(M) - k \cdot (\operatorname{trace}(M))^2 = \lambda_1 \lambda_2 - k(\lambda_1 + \lambda_2)^2, \qquad k \in [0.04, 0.06]$$

- $|R|$ küçük $\implies$ düz bölge; $R < 0$ $\implies$ kenar; **$R \gg 0$ $\implies$ köşe**.
- `detect_corners_harris(image, block_size=2, ksize=3, k=0.04)` yanıt matrisini genişleterek (`cv2.dilate`) belirginleştirir ve `dst > 0.01 * max(dst)` koşulunu sağlayan köşe piksellerini BGR kopya üzerinde kırmızı `[0, 0, 255]` olarak işaretler.

### 2.2 Kontur Çıkarımı (`find_contours`)
`find_contours()` hem ikili (`{0, 255}` veya `{0, 1}`) hem de gri/renkli görüntüleri kabul eder. Girdi ikili değilse otomatik olarak **Otsu eşiklemesi** uygular; ardından `cv2.RETR_EXTERNAL` modu ve `cv2.CHAIN_APPROX_SIMPLE` sıkıştırması ile yalnızca dış nesne sınırlarını en az köşe noktasıyla çıkararak `list[np.ndarray]` döndürür.

---

## 3. Ölçek ve Dönme Değişmez Öznitelikler: ORB vs SIFT ve Eşleme

Harris köşe dedektörü dönmeye karşı değişmezdir, ancak **ölçek değiştiğinde** (kamera yaklaşıp uzaklaştığında) bir köşe kenara dönüşebilir.
- **SIFT (`detect_and_describe_sift`):** Fark-of-Gaussians (DoG) ölçek piramidinde ekstremum arar, yönelim atar ve $128$-boyutlu `float32` gradyan histogramı betimleyicisi üretir.
- **ORB (`detect_and_describe_orb`):** FAST köşe dedektörü ile yönlendirilmiş BRIEF (`rBRIEF`) ikili betimleyicisini ($256$-bit = $32$ bayt `uint8`) birleştirir; lisanssız ve SIFT'ten katbekat hızlıdır.

### Lowe Oran Testi ile Eşleme (`match_features`)
`BFMatcher.knnMatch(desc1, desc2, k=2)` her öznitelik için en yakın ($m$) ve ikinci en yakın ($n$) eşleşmeyi bulur. Belirsiz tekrarlayan dokuları elemek için **Lowe'un Oran Testi** uygulanır:

$$d(m) < \tau \cdot d(n), \qquad \tau = 0.75$$

| Özellik | ORB (`detect_and_describe_orb`) | SIFT (`detect_and_describe_sift`) |
| :--- | :--- | :--- |
| **Dedektör / Betimleyici** | oFAST + rBRIEF | DoG Ölçek Uzayı + 128-D Gradyan Histogramı |
| **Vektör Tipi & Boyut** | `uint8` ikili (32 bayt) | `float32` sürekli (128 eleman = 512 bayt) |
| **Uzaklık Metriği (`match_features`)** | `norm_type="hamming"` (`POPCNT`) | `norm_type="l2"` (Öklid normu) |
| **Ölçek Değişmezliği** | Piramit tabanlı (sınırlı) | Yüksek (sürekli DoG ölçek uzayı) |
| **Hız & Kullanım** | Çok hızlı; gerçek zamanlı SLAM/AR | Orta; yüksek hassasiyetli panoramik/3B eşleme |

---

## 4. Geometrik Şekil Tespiti: Hough Doğru ve Çember Dönüşümü

### 4.1 Olasılıksal Hough Doğru Dönüşümü (`detect_lines_hough`)
Kartezyen $y = mx + b$ gösterimi dikey doğrularda $m \to \infty$ tekilliğine yol açtığı için doğrular kutupsal normal formda parametrize edilir:

$$\rho = x \cos\theta + y \sin\theta$$

Kenar haritasındaki her $(x, y)$ pikseli, $(\rho, \theta)$ akümülatör uzayında bir sinüzoid çizer ve eşik değerini (`threshold`) aşan kesişimler doğru segmentleri `(x1, y1, x2, y2)` olarak döndürülür.

### 4.2 Hough Gradyan Çember Dönüşümü (`detect_circles_hough`)
Bir çember $(x - a)^2 + (y - b)^2 = r^2$ üç parametre ($a, b, r$) gerektirir. 3B akümülatör maliyetinden kaçınmak için OpenCV `HOUGH_GRADIENT` önce kenar piksellerinin gradyan normalleri boyunca oy kullanarak çember merkezlerini $(a, b)$ belirler, ardından her merkez için $r \in [r_{\min}, r_{\max}]$ histogramı üzerinden yarıçapı seçer.

```python
from src.preprocessing import load_image
from src.detection import (
    detect_and_describe_orb,
    detect_and_describe_sift,
    detect_circles_hough,
    detect_corners_harris,
    detect_edges_canny,
    detect_lines_hough,
    find_contours,
    match_features,
    scharr_gradients,
    sobel_gradients,
)

img1 = load_image("data/samples/shapes_scene.png")
gx_s, gy_s, mag_s = sobel_gradients(img1, ksize=3)
gx, gy, mag = scharr_gradients(img1)
edges = detect_edges_canny(img1, low_threshold=50, high_threshold=150)
harris_vis = detect_corners_harris(img1, block_size=2, ksize=3, k=0.04)
contours = find_contours(edges)

lines = detect_lines_hough(edges, threshold=50, min_line_length=30, max_line_gap=10)
circles = detect_circles_hough(img1, dp=1.2, min_dist=20, param1=100, param2=30)

kp1, desc1 = detect_and_describe_orb(img1, n_features=500)
kp2, desc2 = detect_and_describe_orb(img1, n_features=500)
good_orb = match_features(desc1, desc2, norm_type="hamming", ratio_thresh=0.75)

kp_s1, desc_s1 = detect_and_describe_sift(img1, n_features=300)
kp_s2, desc_s2 = detect_and_describe_sift(img1, n_features=300)
good_sift = match_features(desc_s1, desc_s2, norm_type="l2", ratio_thresh=0.75)
```

---

## 5. Mühendislik Tuzakları & En İyi Uygulamalar

1. **Sobel'de `uint8` Negatif Gradyan Kırpması:** Doğrudan `cv2.Sobel(gray, cv2.CV_8U, ...)` çağrısı siyah-beyaz veya beyaz-siyah geçişlerin yarısını (negatif türevleri) $0$'a kırparak siler! Gradyanları her zaman `cv2.CV_64F` ile hesaplayıp mutlak değer/hipotenüs alın (`sobel_gradients`, `scharr_gradients` bunu otomatik yapar).
2. **Yanlış Mesafe Normu ile Eşleme:** İkili ORB betimleyicilerini `cv2.NORM_L2` ile veya sürekli `float32` SIFT betimleyicilerini `cv2.NORM_HAMMING` ile eşlemeye çalışmak OpenCV'de tip hatası veya anlamsız sonuç üretir. ORB için `norm_type="hamming"`, SIFT için `norm_type="l2"` kullanın.
3. **Eşleme Öncesi `None` veya Az Anahtar Nokta Kontrolü:** Düz/doksuz görüntülerde `detectAndCompute` boş liste ve `descriptors=None` döndürebilir; `knnMatch(k=2)` ayrıca en az 2 betimleyici gerektirir. `match_features()` bu sınır koşullarını güvenli biçimde ele alır.
4. **Hough Çemberlerde Ön Bulanıklaştırma ve `param2`:** Gürültülü görüntülerde `HoughCircles` sayısız sahte çember üretir (`detect_circles_hough` bu nedenle önce $(5, 5)$ Gauss uygular). `param2` eşiği çok düşükse yanlış pozitifler artar, çok yüksekse eksik çemberler kaçar.
5. **Canny Eşik Oranı:** Sağlam genel kural olarak `high_threshold` değerini `low_threshold` değerinin $2$ veya $3$ katı seçin ($1:2$ – $1:3$ oranı).

---

## 6. Uygulamalı Notebooklar ve Modül Referansı

Bu dokümandaki tüm teoriyi adım adım deneyimlemek için aşağıdaki interaktif notebookları sırayla çalıştırın:

1. [`01_edges_and_corners.ipynb`](../notebooks/03_features/01_edges_and_corners.ipynb) — Sobel vs Scharr türev hassasiyeti, Canny histerezis eşikleme, Harris yapı tensörü köşeleri ve dış kontur çıkarımı.
2. [`02_keypoints_and_hough.ipynb`](../notebooks/03_features/02_keypoints_and_hough.ipynb) — ORB vs SIFT betimleyicileri, BFMatcher + Lowe oran testi ve Hough doğru/çember tespiti.

Çekirdek API: [`src/detection.py`](../src/detection.py)
