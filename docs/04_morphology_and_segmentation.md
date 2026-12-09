# 04 — Morfoloji ve Bölütleme: İkili Kümelerden Watershed ve GrabCut'a

> **Modül 03 Köprüsü:** [`03 — Öznitelik Çıkarımı ve Geometrik İlkeller`](03_features_and_geometry.md) modülünde Canny, Sobel ve konturlarla nesne sınırlarını yakaladık; ancak gerçek sahnelerde kenar haritaları sıklıkla kopuktur, küçük gürültü benekleri içerir ve birbirine değen nesneleri tek bir kontur gibi birleştirir. Bu modül, **Matematiksel Morfoloji** ile ikili şekillerin topolojisini temizlemeyi ve **Eşikleme / Bölge Bölütleme** algoritmalarıyla pikselleri anlamlı ön-plan (foreground) ve arka-plan (background) maskelerine ayırmayı öğretir.

Bu doküman, **VisionMaster** müfredatının dördüncü modülüdür. Tüm teorik kavramların çalışan Python/OpenCV karşılıkları [`src/segmentation.py`](../src/segmentation.py) modülünde yer almaktadır.

---

## İçindekiler

1. [Matematiksel Morfoloji ve Yapısal Elemanlar](#1-matematiksel-morfoloji-ve-yapısal-elemanlar)
2. [Bileşik Morfolojik Operatörler ve Hit-or-Miss Dönüşümü](#2-bileşik-morfolojik-operatörler-ve-hit-or-miss-dönüşümü)
3. [Küresel ve Yerel Eşikleme: Otsu, Adaptif ve Niblack](#3-küresel-ve-yerel-eşikleme-otsu-adaptif-ve-niblack)
4. [İleri Bölge Bölütleme: Watershed ve GrabCut](#4-ileri-bölge-bölütleme-watershed-ve-grabcut)
5. [Mühendislik Tuzakları & En İyi Uygulamalar](#5-mühendislik-tuzakları--en-i̇yi-uygulamalar)
6. [Uygulamalı Notebooklar ve Modül Referansı](#6-uygulamalı-notebooklar-ve-modül-referansı)

---

## 1. Matematiksel Morfoloji ve Yapısal Elemanlar

İkili morfoloji, bir $A \subseteq \mathbb{Z}^2$ ikili nesne kümesini (beyaz pikseller `255`), $B \subseteq \mathbb{Z}^2$ **yapısal eleman (structuring element — SE)** ile geometrik olarak sorgular (`make_kernel` ile `"rect"`, `"ellipse"` veya `"cross"`).

### 1.1 Aşındırma (Erosion — `erode`)
$B$ yapısal elemanının $\mathbf{z}$ noktasına ötelendiğinde tamamen $A$ içinde kaldığı noktaların kümesidir; nesneleri inceltir ve küçük beyaz gürültüleri siler:

$$A \ominus B = \{ \mathbf{z} \mid (B)_{\mathbf{z}} \subseteq A \}$$

### 1.2 Genişletme (Dilation — `dilate`)
Yansıması alınmış $\hat{B}$ yapısal elemanının $\mathbf{z}$ noktasına ötelendiğinde $A$ ile en az bir noktada kesiştiği konumların kümesidir; nesneleri büyütür ve kopuk kenarları birleştirir:

$$A \oplus B = \{ \mathbf{z} \mid (\hat{B})_{\mathbf{z}} \cap A \neq \emptyset \}$$

*(Gri tonlamalı görüntülerde aşındırma yerel minimum, genişletme ise yerel maksimum filtresi olarak davranır.)*

---

## 2. Bileşik Morfolojik Operatörler ve Hit-or-Miss Dönüşümü

Temel iki operatörün ardışık bileşimi güçlü geometrik süzgeçler oluşturur:

- **Açma (`morph_open`):** Önce aşındırma, sonra genişletme. Ana nesne boyutunu koruyarak izole beyaz benekleri ve ince çıkıntıları temizler:
  $$A \circ B = (A \ominus B) \oplus B$$
- **Kapama (`morph_close`):** Önce genişletme, sonra aşındırma. Nesne içindeki küçük siyah delikleri ve dar yarıkları kapatır:
  $$A \bullet B = (A \oplus B) \ominus B$$
- **Morfolojik Gradyan (`morph_gradient`):** Genişletme ile aşındırmanın farkı, nesne sınırlarını çıkarır:
  $$\nabla_{\text{morph}}(A) = (A \oplus B) - (A \ominus B)$$
- **Hit-or-Miss Dönüşümü (`hit_or_miss`):** Ön-plan ($B_1 = 1$) ve arka-plan ($B_2 = -1$) şablonlarını aynı anda eşleştirerek tam geometrik örüntüleri (köşe, uç nokta, izole piksel) bulur (`0` = önemsiz):
  $$A \circledast (B_1, B_2) = (A \ominus B_1) \cap (A^c \ominus B_2)$$

| Operatör | Matematiksel Tanım | Görsel Etki | Tipik Kullanım |
| :--- | :--- | :--- | :--- |
| `erode` | $A \ominus B$ | Nesne büzülür, köprüler kopar | Temas eden parçaları ayırma |
| `dilate` | $A \oplus B$ | Nesne büyür, boşluklar dolar | Kopuk kenar ve karakter birleştirme |
| `morph_open` | $(A \ominus B) \oplus B$ | Dış beyaz gürültü silinir | Toz/benek temizliği, Watershed ön adımı |
| `morph_close` | $(A \oplus B) \ominus B$ | İç siyah delikler kapanır | Maske bütünlüğü sağlama |
| `morph_gradient` | $(A \oplus B) - (A \ominus B)$ | İçi boş sınır halkası üretir | Morfolojik kenar çıkarımı |
| `hit_or_miss` | $(A \ominus B_1) \cap (A^c \ominus B_2)$ | Kesin piksel örüntüsü tespiti | İskelet uç noktası, şekil arama |

```mermaid
flowchart LR
    M3["Modül 03 Görüntü / Kenar"] --> TH["Eşikleme\nOtsu / Adaptive / Niblack"]
    TH --> MORPH["Morfoloji\nOpen / Close / Distance Transform"]
    MORPH --> WS["segment_watershed()\nBirleşik Nesneleri Ayırma"]
    M3 --> GC["segment_grabcut()\nKutu Tabanlı Ön-Plan Çıkarımı"]
    WS --> M5["Modül 05 Nesne Tespiti & AI\n(ROI / Maske Beslemesi)"]
    GC --> M5
```

---

## 3. Küresel ve Yerel Eşikleme: Otsu, Adaptif ve Niblack

### 3.1 Otsu Yöntemi (`threshold_otsu`)
Görüntü histogramının çift tepeli (bimodal) olduğu varsayımıyla, sınıflar içi varyansı ($\sigma_W^2$) minimize eden (veya eşdeğer olarak sınıflar arası varyansı $\sigma_B^2$ maksimize eden) küresel $t^*$ eşiğini otomatik bulur:

$$\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,\big[\mu_0(t) - \mu_1(t)\big]^2, \qquad t^* = \arg\max_{0 \le t < 255} \sigma_B^2(t)$$

### 3.2 Adaptif Eşikleme (`threshold_adaptive`)
Düzensiz aydınlatma ve gölgelerde tek bir küresel eşik başarısız olur. Adaptif yöntem her $(y, x)$ pikseli için `block_size` $\times$ `block_size` penceresindeki eşit ağırlıklı ortalama (`method="mean"`) veya Gauss ağırlıklı ortalamadan (`method="gaussian"`) sabit $C$ çıkararak yerel eşik belirler:

$$T(y, x) = \mu_{\text{local}}(y, x) - C$$

Belge tarama ve barkod okuma senaryolarında `method="gaussian"` genellikle daha yumuşak kenar geçişi sağlar; $C > 0$ seçimi düz arka plandaki istenmeyen noktaları bastırır.

### 3.3 Niblack Yerel Eşikleme (`threshold_niblack`)
Düşük kontrastlı belge veya tıbbi görüntülerde yerel ortalamanın yanı sıra yerel standart sapmayı da hesaba katar (`cv2.boxFilter` üzerinden $E[X]$ ve $E[X^2]$ ile $\sigma = \sqrt{\max(0, E[X^2] - E[X]^2)}$):

$$T_{\text{Niblack}}(y, x) = \mu(y, x) + k \cdot \sigma(y, x), \qquad k < 0 \text{ (tipik } k = -0.2\text{)}$$

| Eşikleme Yöntemi | Eşik Kapsamı | İstatistik | Avantaj | Zayıf Nokta |
| :--- | :--- | :--- | :--- | :--- |
| **Otsu** | Küresel tek $t^*$ | Histogram varyansı ($\sigma_B^2$) | Parametresiz, hızlı | Gölge ve gradyan aydınlatmada başarısız |
| **Adaptive** | Yerel pencere | $\mu_{\text{mean/gaussian}} - C$ | Gölge altında belge/metin okuma | $C$ ve `block_size` ayarı gerektirir |
| **Niblack** | Yerel pencere | $\mu + k\sigma$ | Düşük kontrastlı ince çizgilerde güçlü | Düz arka planda tuz-biber gürültüsü üretebilir |

---

## 4. İleri Bölge Bölütleme: Watershed ve GrabCut

### 4.1 İşaretçi Kontrollü Watershed (`segment_watershed`)
Birbirine temas eden nesneleri (ör. madeni paralar, hücreler) ayırmak için görüntüyü topografik bir yükseklik haritası olarak yorumlar:
1. Otsu ikilileştirme + `morph_open` ile gürültü temizlenir.
2. `dilate` ile **kesin arka plan (`sure_bg`)**, `cv2.distanceTransform` + eşikleme ile nesne çekirdeklerinden **kesin ön plan (`sure_fg`)** çıkarılır.
3. Fark bölgesi `unknown = sure_bg - sure_fg` olarak işaretlenir.
4. `markers` matrisinde `0` = bilinmeyen bölge, `1` = arka plan, $\ge 2$ = ayrı nesne çekirdekleri atanır ve `cv2.watershed()` havza sınırlarını `-1` ile çizer.

### 4.2 GrabCut Çizge Kesimi (`segment_grabcut`)
Kullanıcının verdiği `(x, y, w, h)` dikdörtgeni dışındaki pikselleri kesin arka plan kabul eder; ön plan ve arka plan renk dağılımlarını **Gauss Karışım Modelleri (GMM)** ile modeller ve **Min-Cut / Max-Flow** enerji minimizasyonunu iteratif EM adımlarıyla çözerek piksel hassasiyetinde ön plan çıkarır.

```python
import numpy as np
from src.preprocessing import load_image
from src.segmentation import (
    dilate,
    erode,
    hit_or_miss,
    make_kernel,
    morph_close,
    morph_gradient,
    morph_open,
    segment_grabcut,
    segment_watershed,
    threshold_adaptive,
    threshold_niblack,
    threshold_otsu,
)

img = load_image("data/samples/coins_touching.png")
t_val, binary = threshold_otsu(img)
adaptive_mask = threshold_adaptive(img, block_size=11, c=2, method="gaussian")
niblack_mask = threshold_niblack(img, window_size=15, k=-0.2)

se_ellipse = make_kernel(shape="ellipse", ksize=5)  # Yapısal eleman doğrulama
eroded = erode(binary, ksize=3, iterations=1, shape="rect")
dilated = dilate(binary, ksize=3, iterations=1, shape="cross")
clean_mask = morph_close(morph_open(binary, ksize=3, shape="rect"), ksize=5)
outline = morph_gradient(clean_mask, ksize=3)

# İzole beyaz piksel arayan 3x3 Hit-or-Miss deseni (1: ön plan, -1: arka plan)
isolated_pattern = np.array([[-1, -1, -1], [-1, 1, -1], [-1, -1, -1]], dtype=np.int32)
hits = hit_or_miss(clean_mask, isolated_pattern)

markers, ws_vis = segment_watershed(img)
gc_mask, fg_bgr = segment_grabcut(img, rect=(40, 30, 200, 180), iter_count=3)
```

---

## 5. Mühendislik Tuzakları & En İyi Uygulamalar

1. **İkili Maske Polaritesi ve `{0, 1}` vs `{0, 255}` Ölçeklemesi:** OpenCV morfoloji ve eşikleme işlevleri beyazı (`255`) ön plan, siyahı (`0`) arka plan kabul eder. Boolean (`True/False`) veya `{0, 1}` maskeler görselleştirmede simsiyah görünür ve `findContours`/`hit_or_miss` davranışını bozabilir (`src/segmentation.py` bu dönüşümü dahili olarak normalize eder).
2. **`threshold_adaptive` Tek Sayı Kısıtı:** `block_size` mutlaka $\ge 3$ ve **tek tamsayı** olmalıdır; çift sayı verildiğinde OpenCV hata fırlatır.
3. **Niblack Varyansında Kayan Nokta Negatifi:** $E[X^2] - (E[X])^2$ hesabı sabit bölgelerde kayan nokta yuvarlaması yüzünden $-10^{-12}$ gibi değerler alabilir; `np.sqrt` öncesinde mutlaka `np.maximum(0.0, ...)` ile kırpılmalıdır (`threshold_niblack` `float64` ve `maximum` ile koruma sağlar).
4. **Watershed İşaretçi Sözleşmesi:** `cv2.watershed` girişinde `0` etiketini "bilinmeyen / taşma bekleyen alan" olarak kullanır. `connectedComponents` çıktısına `+1` eklemezseniz arka plan bilinmeyen bölgeyle karışır! Çıkışta `-1` yalnızca 1 piksel genişliğindeki havza sınırlarıdır.
5. **GrabCut `rect` Sınırları:** Başlangıç dikdörtgeni `(x, y, w, h)` görüntü sınırları içinde ve ön planı kapsayacak şekilde verilmelidir; sıfır veya negatif boyutlar `cv2.grabCut` içinde istisna üretir.

---

## 6. Uygulamalı Notebooklar ve Modül Referansı

Bu dokümandaki tüm teoriyi adım adım deneyimlemek için aşağıdaki interaktif notebookları sırayla çalıştırın:

1. [`01_binary_morphology.ipynb`](../notebooks/04_morphology/01_binary_morphology.ipynb) — Yapısal eleman geometrileri (`rect`/`ellipse`/`cross`), aşındırma/genişletme, açma/kapama, morfolojik gradyan ve Hit-or-Miss örüntü tespiti.
2. [`02_thresholding_and_segmentation.ipynb`](../notebooks/04_morphology/02_thresholding_and_segmentation.ipynb) — Otsu vs Adaptif vs Niblack eşikleme karşılaştırması, mesafe dönüşümü ile Watershed nesne ayırma ve GrabCut ön plan çıkarımı.

Çekirdek API: [`src/segmentation.py`](../src/segmentation.py)
