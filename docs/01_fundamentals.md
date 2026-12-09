# 01 — Görüntü İşleme Temelleri: Tensörlerden Renk Uzaylarına ve Kontrast Geometrisine

> **Modül 00 Köprüsü:** [`00 — Kamera Teknolojisi`](00_camera_technology.md) modülünde bir fotonun optik mercekten geçip CMOS/CCD sensörde elektrona dönüştüğünü ve `run_isp_pipeline()` boru hattıyla (siyah seviyesi çıkarma, Bayer demosaicing, beyaz dengesi, gama kodlama ve gürültü bastırma) kalibre edilmiş **8-bit `uint8` BGR** dijital görüntü matrisine nasıl dönüştüğünü inceledik. Bu modül, ISP çıkışından devraldığı sayısal matrisi bellek düzeni, renk uzayı temsilleri, yeniden örnekleme (interpolation) çekirdekleri ve doğrusal olmayan ton/kontrast operatörleriyle sonraki filtreleme ve öznitelik çıkarım aşamalarına hazırlar.

Bu doküman, **VisionMaster** müfredatının birinci modülüdür. Tüm teorik kavramların çalışan Python/OpenCV karşılıkları [`src/preprocessing.py`](../src/preprocessing.py) modülünde yer almaktadır.

---

## İçindekiler

1. [Dijital Görüntü Tensörü ve Bellek Mimarisi](#1-dijital-görüntü-tensörü-ve-bellek-mimarisi)
2. [Renk Uzayları ve Algısal Dönüşümler](#2-renk-uzayları-ve-algısal-dönüşümler)
3. [Uzamsal Yeniden Örnekleme ve İnterpolasyon Çekirdekleri](#3-uzamsal-yeniden-örnekleme-ve-interpolasyon-çekirdekleri)
4. [Nokta Operatörleri: Gama Düzeltme, Histogram Eşitleme ve CLAHE](#4-nokta-operatörleri-gama-düzeltme-histogram-eşitleme-ve-clahe)
5. [Mühendislik Tuzakları & En İyi Uygulamalar](#5-mühendislik-tuzakları--en-iyi-uygulamalar)
6. [Uygulamalı Notebooklar ve Modül Referansı](#6-uygulamalı-notebooklar-ve-modül-referansı)

---

## 1. Dijital Görüntü Tensörü ve Bellek Mimarisi

ISP boru hattından çıkan renkli bir görüntü, bilgisayar belleğinde 3 boyutlu bir NumPy tensörü olarak tutulur:

$$I \in \{0, 1, \dots, 255\}^{H \times W \times C}, \qquad I(y, x, c) \in \mathbb{Z}_{\ge 0}$$

- **$H$ (Satır / Yükseklik) ve $W$ (Sütun / Genişlik):** NumPy dizinlemesinde ilk eksen dikey ($y \in [0, H-1]$), ikinci eksen yatay ($x \in [0, W-1]$) koordinattır.
- **$C$ (Kanal Sayısı):** Gri tonlamalı görüntülerde 2B `(H, W)`, OpenCV renkli görüntülerinde 3B `(H, W, 3)` **BGR** sırasıyla saklanır.
- **Unicode-Güvenli Disk Okuma:** Windows üzerinde OpenCV'nin C++ `cv2.imread()` işlevi ASCII dışı karakterler (`ğ`, `ü`, `ş`, `ı`, `ö`, `ç`) içeren dosya yollarında hata fırlatmak yerine sessizce `None` döndürür. [`src/preprocessing.py`](../src/preprocessing.py) içindeki `load_image()`, dosyayı önce `np.fromfile()` ile bayt tamponuna alır, ardından `cv2.imdecode()` ile çözer.

```mermaid
flowchart LR
    ISP["Modül 00 ISP Çıkışı\n(H, W, 3) uint8 BGR"] --> IO["load_image()\nUnicode-Güvenli I/O"]
    IO --> GEO["resize_image()\nOran Korumalı İnterpolasyon"]
    IO --> CS["convert_color_space()\nBGR -> HSV / LAB / YCrCb / GRAY"]
    CS --> TONE["adjust_gamma() / apply_clahe_color()\nKontrast ve Ton Dengeleme"]
    TONE --> M2["Modül 02 Filtreleme\n(Uzamsal & Frekans)"]
```

---

## 2. Renk Uzayları ve Algısal Dönüşümler

Doğru renk uzayı seçimi, aydınlatma değişimlerine dayanıklı (illumination-invariant) algoritmalar tasarlamanın temelidir.

### 2.1 Gri Tonlama (Luminance) Dönüşümü
İnsan gözü yeşil dalga boylarına kırmızı ve maviden daha duyarlıdır. ITU-R BT.601 standardına göre doğrusal ağırlıklı parlaklık dönüşümü (`to_grayscale`):

$$Y = 0.299 R + 0.587 G + 0.114 B$$

### 2.2 Algısal ve Kromatik Uzaylar (`convert_color_space`)
- **HSV (Hue, Saturation, Value):** Renk özünü ($H$, kromatik açı) parlaklıktan ($V$) ayırır. Renk tabanlı maskeleme ve nesne takibi için idealdir. OpenCV `uint8` formatında $H \in [0, 179]$ ($0^\circ–358^\circ$ arası $2^\circ$ adımlarla), $S, V \in [0, 255]$ aralığındadır.
- **CIELAB ($L^*a^*b^*$):** Algısal olarak tekdüze (perceptually uniform) bir uzaydır. İki renk arasındaki Öklid mesafesi ($\Delta E = \sqrt{\Delta L^2 + \Delta a^2 + \Delta b^2}$) insan görsel fark algısıyla orantılıdır. Kontrast iyileştirmede yalnızca $L$ kanalına müdahale etmek renk kaymasını önler.
- **YCrCb:** Parlaklığı ($Y$) mavi-fark ($C_b$) ve kırmızı-fark ($C_r$) bileşenlerinden ayırır; JPEG/MPEG sıkıştırma ve cilt tonu analizinde yaygın kullanılır.

| Renk Uzayı | Kanal Yapısı | OpenCV `uint8` Aralığı | Güçlü Yönü | Tipik Kullanım Alanı |
| :--- | :--- | :--- | :--- | :--- |
| **BGR / RGB** | Mavi, Yeşil, Kırmızı | $[0, 255]^3$ | Donanım ve ekran yerel temsili | Görüntüleme, DNN giriş tensörü (RGB) |
| **GRAY** | Tek kanal parlaklık ($Y$) | $[0, 255]$ | 3× bellek ve işlem tasarrufu | Kenar/köşe tespiti, morfoloji, eşikleme |
| **HSV** | Renk Özü, Doygunluk, Değer | $H \in [0, 179]$, $S,V \in [0, 255]$ | Işık şiddetinden kısmen bağımsız renk | Renk segmentasyonu, sanal çizim |
| **CIELAB** | Parlaklık ($L^*$), $a^*$ (Yeşil-Kırmızı), $b^*$ (Mavi-Sarı) | $L, a, b \in [0, 255]$ (ofsetli) | Algısal doğrusallık, renksiz kontrast | `apply_clahe_color()`, renk farkı ölçümü |
| **YCrCb** | Luma ($Y$) + Chroma ($C_r, C_b$) | $Y, C_r, C_b \in [0, 255]$ | Hızlı doğrusal matris dönüşümü | Video kodlama, düşük bant genişliği |

---

## 3. Uzamsal Yeniden Örnekleme ve İnterpolasyon Çekirdekleri

Görüntü ölçekleme, sürekli bir $f(x, y)$ sinyalinin yeni bir koordinat ızgarasında yeniden örneklenmesidir. Tamsayı olmayan $(x, y)$ konumlarındaki piksel değerleri bir interpolasyon çekirdeği $k(\cdot)$ ile kestirilir:

$$\hat{I}(x, y) = \sum_{i} \sum_{j} I(i, j) \, k(x - i) \, k(y - j)$$

- **En Yakın Komşu (`cv2.INTER_NEAREST`):** En yakın tamsayı koordinatının değerini kopyalar; kesirli piksel üretmez (segmentasyon maskeleri için zorunludur), ancak fotoğraflarda bloklu/merdiven (aliasing) görünümü oluşturur.
- **Bilineer (`cv2.INTER_LINEAR`):** $2 \times 2$ komşulukta doğrusal ağırlıklı ortalama alır:
  $$f(x, y) \approx (1 - \alpha)(1 - \beta) I_{00} + \alpha(1 - \beta) I_{10} + (1 - \alpha)\beta I_{01} + \alpha\beta I_{11}$$
  burada $\alpha = x - \lfloor x \rfloor$ ve $\beta = y - \lfloor y \rfloor$ şeklindedir.
- **Bikübik (`cv2.INTER_CUBIC`):** $4 \times 4$ komşulukta kübik Keys polinomları kullanır; daha keskin kenar geçişleri sağlar.
- **Lanczos-4 (`cv2.INTER_LANCZOS4`):** $8 \times 8$ pencere üzerinde sinc fonksiyonunun Lanczos penceresiyle çarpımını ($L(t) = \operatorname{sinc}(t)\operatorname{sinc}(t/a)$, $a=4$) uygular; yüksek büyütmelerde ayrıntıyı en iyi koruyan yöntemdir.
- **Piksel Alanı İlişkisi (`cv2.INTER_AREA`):** Görüntü **küçültülürken** (downsampling) moiré ve aliasing bozulmalarını engellemek için kaynak piksellerin ortalamasını alır (`resize_image` varsayılanı).

| İnterpolasyon | Komşuluk Penceresi | Hesaplama Maliyeti | Önerilen Senaryo | Dikkat Edilmesi Gereken Etki |
| :--- | :--- | :--- | :--- | :--- |
| `nearest` | $1 \times 1$ | Çok düşük | İkili/sınıf maskeleri (`markers`) | Şiddetli bloklanma (aliasing) |
| `bilinear` | $2 \times 2$ | Düşük | Gerçek zamanlı büyütme, DNN letterbox | Hafif bulanıklaşma |
| `bicubic` | $4 \times 4$ | Orta | Fotoğraf büyütme, baskı hazırlığı | Çok hafif overshoot (halo) |
| `lanczos` | $8 \times 8$ | Yüksek | Yüksek kaliteli detay büyütme | Keskin kenarlarda ringing riski |
| `INTER_AREA` | Değişken blok | Orta | Görüntü küçültme (downsampling) | Büyütmede nearest gibi davranır |

---

## 4. Nokta Operatörleri: Gama Düzeltme, Histogram Eşitleme ve CLAHE

Nokta operatörleri her pikseli yalnızca kendi yoğunluk değerine bakarak dönüştürür: $I_{\text{out}}(y, x) = T(I_{\text{in}}(y, x))$.

### 4.1 Look-Up Table (LUT) Tabanlı Gama Düzeltme (`adjust_gamma`)
Doğrusal olmayan güç yasası dönüşümü, tüm piksel değerleri için tekrar üs almak yerine $256$ elemanlı bir LUT tablosu üzerinden $\mathcal{O}(1)$ piksel maliyetle uygulanır:

$$T_{\gamma}(r) = \operatorname{clip}\left(\operatorname{round}\left(255 \cdot \left(\frac{r}{255}\right)^{1/\gamma}\right), \, 0, \, 255\right), \qquad r \in \{0, \dots, 255\}$$

- $\gamma > 1.0$: Karanlık ve orta tonları aydınlatır (eğri yukarı bükülür).
- $0 < \gamma < 1.0$: Parlak bölgelerdeki ayrıntıyı koruyarak orta tonları koyulaştırır.

### 4.2 Küresel Histogram Eşitleme (`equalize_histogram`)
Yoğunluk olasılık dağılımı $p_r(k) = n_k / (HW)$ olmak üzere kümülatif dağılım fonksiyonu (CDF) üzerinden yoğunluklar $[0, 255]$ aralığına yayılır:

$$s_k = \operatorname{round}\left(255 \sum_{j=0}^{k} p_r(j)\right)$$

Küresel eşitleme, arka planı aşırı parlatırken veya karanlık köşelerdeki gürültüyü büyütürken yerel kontrastı bozabilir. [`src/preprocessing.py`](../src/preprocessing.py) içindeki `equalize_histogram()`, 2B gri tonlamalı görüntülere doğrudan `cv2.equalizeHist` uygularken, 3 kanallı BGR görüntülerde renk bozulmasını önlemek için işlemi CIELAB $L$ kanalı üzerinde gerçekleştirir.

### 4.3 CLAHE (`apply_clahe` ve `apply_clahe_color`)
**Contrast Limited Adaptive Histogram Equalization (CLAHE)**, görüntüyü $M \times N$ boyutlu yerel karolara (`tile_grid_size=(8, 8)`) böler ve her karoda histogram tepelerini `clip_limit` eşiğinde kırpar:
- Kırpılan fazla piksel sayıları tüm histogram kutularına eşit dağıtılır; böylece düz bölgelerdeki sensör gürültüsünün abartılması önlenir.
- Karo sınırlarındaki süreksizlikler komşu karoların CDF'leri arasında **bilineer interpolasyon** yapılarak giderilir.
- `apply_clahe()` gri tonlamalı `uint8` çıktı üretirken, renkli görüntülerde `apply_clahe_color()` BGR matrisini doğrudan eşitlemek yerine görüntüyü **CIELAB** uzayına taşır, yalnızca $L$ kanalına CLAHE uygular ve $(a, b)$ kanallarına dokunmadan BGR'ye döner.

```python
from src.preprocessing import (
    adjust_gamma,
    apply_clahe,
    apply_clahe_color,
    compare_interpolations,
    convert_color_space,
    equalize_histogram,
    load_image,
    resize_image,
    to_grayscale,
)

img = load_image("data/samples/low_contrast_scene.png")  # Unicode-güvenli yükleme (BGR)
resized = resize_image(img, width=640)             # Oran korumalı küçültme (INTER_AREA)
gray = to_grayscale(resized)                       # 2B gri tonlama matrisi
clahe_gray = apply_clahe(gray, clip_limit=2.0, tile_grid_size=(8, 8))

gamma_fixed = adjust_gamma(resized, gamma=1.4)     # LUT ile hızlı gama iyileştirme
eq_bgr = equalize_histogram(gamma_fixed)           # LAB L-kanalı küresel eşitleme
enhanced_bgr = apply_clahe_color(gamma_fixed, clip_limit=2.0, tile_grid_size=(8, 8))

hsv = convert_color_space(enhanced_bgr, target="HSV")
interp_dict = compare_interpolations(resized, scale=2.0)  # nearest/bilinear/bicubic/lanczos
```

---

## 5. Mühendislik Tuzakları & En İyi Uygulamalar

1. **Windows OpenCV Unicode Yol Hatası:** `cv2.imread("C:/Örnek/görüntü.jpg")` Windows üzerinde `None` döner ve sonraki satırlarda `AttributeError: 'NoneType' object has no attribute 'shape'` hatasına yol açar. Her zaman `load_image()` (`np.fromfile` + `cv2.imdecode`) kullanın.
2. **BGR vs RGB Kanal Karışıklığı:** OpenCV görüntüleri **BGR**, Matplotlib ve PIL ise **RGB** düzeninde bekler. Matplotlib ile görselleştirmeden önce `convert_color_space(img, "RGB")` veya `src.utils.bgr_to_rgb()` çağırın; aksi halde mavi ve kırmızı kanallar yer değiştirir.
3. **`uint8` Taşma ve Doyum (Overflow / Wrap-around):** `img + 50` gibi doğrudan NumPy `uint8` aritmetiğinde $230 + 50 = 280 \equiv 24 \pmod{256}$ şeklinde modüler sarma oluşur ve parlak bölgeler siyaha döner. Matematiksel işlemlerde önce `float32`/`float64` tipine geçin veya `cv2.add` / `adjust_gamma` gibi doygun (saturating) işlevler kullanın.
4. **Renkli Görüntüde Doğrudan Kanal Eşitleme:** R, G, B kanallarına ayrı ayrı histogram eşitleme uygulamak renk dengesini bozar ve yapay renk kaymaları üretir. Renk sadakati için yalnızca **CIELAB $L$** (veya HSV $V$) kanalını iyileştiren `apply_clahe_color()` tercih edin.
5. **OpenCV HSV Hue Aralığı:** Ders kitaplarında Hue $[0^\circ, 360^\circ)$ olarak tanımlanır; ancak 8-bit `uint8` sığması için OpenCV $H$'yi ikiye bölerek $[0, 179]$ aralığında saklar. Renk eşiklemesinde alt/üst sınırları buna göre ölçekleyin.

---

## 6. Uygulamalı Notebooklar ve Modül Referansı

Bu dokümandaki tüm teoriyi adım adım deneyimlemek için aşağıdaki interaktif notebookları sırayla çalıştırın:

1. [`01_image_basics.ipynb`](../notebooks/01_fundamentals/01_image_basics.ipynb) — Unicode-güvenli yükleme, tensör boyutları, oran korumalı yeniden boyutlandırma ve dört interpolasyon çekirdeğinin görsel/sayısal karşılaştırması.
2. [`02_color_spaces_and_histograms.ipynb`](../notebooks/01_fundamentals/02_color_spaces_and_histograms.ipynb) — BGR/RGB/HSV/LAB/YCrCb dönüşümleri, LUT gama düzeltme, küresel histogram eşitleme ve CIELAB tabanlı CLAHE analizi.

Çekirdek API: [`src/preprocessing.py`](../src/preprocessing.py) | Yardımcı görselleştirme: [`src/utils.py`](../src/utils.py)
