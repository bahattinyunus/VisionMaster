# 02 — Uzamsal ve Frekans Alanı Filtreleme: Konvolüsyondan 2B Fourier Spektrumuna

> **Modül 01 Köprüsü:** [`01 — Görüntü İşleme Temelleri`](01_fundamentals.md) modülünde elde ettiğimiz renk uzayı dönüşümleri ve kontrast dengeli `uint8` matrisler hâlâ sensör gürültüsü, yüksek frekanslı artefaktlar veya bulanıklık barındırabilir. Sonraki modüldeki kenar ve köşe dedektörleri (`Modül 03`) türev temelli çalıştığından en küçük piksel gürültüsünü bile şiddetle büyütür. Bu nedenle bu modül, görüntüyü hem **uzamsal alanda** (2B konvolüsyon, doğrusal/doğrusal-olmayan çekirdekler) hem de **frekans alanında** (2B Ayrık Fourier Dönüşümü — DFT) şekillendirerek gürültüden arındırır veya detayları keskinleştirir.

Bu doküman, **VisionMaster** müfredatının ikinci modülüdür. Tüm teorik kavramların çalışan Python/NumPy/OpenCV karşılıkları [`src/filters.py`](../src/filters.py) modülünde yer almaktadır.

---

## İçindekiler

1. [2B Konvolüsyon, Çapraz Korelasyon ve Sınır Koşulları](#1-2b-konvolüsyon-çapraz-korelasyon-ve-sınır-koşulları)
2. [Doğrusal ve Doğrusal-Olmayan Uzamsal Filtreler](#2-doğrusal-ve-doğrusal-olmayan-uzamsal-filtreler)
3. [Yüksek Frekans Vurgusu: Unsharp Masking](#3-yüksek-frekans-vurgusu-unsharp-masking)
4. [Frekans Alanı Analizi: 2B DFT ve Spektral Filtreleme](#4-frekans-alanı-analizi-2b-dft-ve-spektral-filtreleme)
5. [Mühendislik Tuzakları & En İyi Uygulamalar](#5-mühendislik-tuzakları--en-i̇yi-uygulamalar)
6. [Uygulamalı Notebooklar ve Modül Referansı](#6-uygulamalı-notebooklar-ve-modül-referansı)

---

## 1. 2B Konvolüsyon, Çapraz Korelasyon ve Sınır Koşulları

Bir $I$ görüntüsü üzerine $K \in \mathbb{R}^{(2a+1)\times(2b+1)}$ boyutlu bir çekirdek (kernel) uygulanırken matematiksel **konvolüsyon ($*$)** ile **çapraz korelasyon ($\star$)** arasında kritik bir işaret farkı vardır:

$$(I * K)(y, x) = \sum_{m=-a}^{a} \sum_{n=-b}^{b} I(y - m, x - n) \, K(m, n)$$

$$(I \star K)(y, x) = \sum_{m=-a}^{a} \sum_{n=-b}^{b} I(y + m, x + n) \, K(m, n)$$

- **Çekirdek Çevirme:** Konvolüsyon işleminde çekirdek her iki eksende $180^\circ$ çevrilir (`kernel[::-1, ::-1]`). Çekirdek simetrikse (ör. Gauss veya Kutu filtresi) iki işlem aynı sonucu verir; ancak türev çekirdeklerinde (Sobel/Prewitt) işaret yönü değişir. [`src/filters.py`](../src/filters.py) içindeki `convolve2d_manual()` gerçek matematiksel konvolüsyon uygular.
- **Sınır (Padding) Politikaları:** Çekirdek görüntü kenarına taştığında eksik komşular farklı yöntemlerle doldurulur:
  - `"reflect"`: Kenar piksellerini aynalar (doğal parlaklık sürekliliğini korur, varsayılan).
  - `"zero"` / `"constant"`: Dış bölgeyi $0$ ile doldurur (kenarlarda yapay koyu çerçeve oluşturabilir).
  - `"edge"`: En dıştaki piksel değerini kopyalayarak uzatır.

```mermaid
flowchart LR
    M1["Modül 01 Ön İşlemeli Görüntü"] --> SPATIAL["Uzamsal Alan\nconvolve2d_manual / Gauss / Median / Bilateral"]
    M1 --> FREQ["Frekans Alanı\nfft2 -> fftshift"]
    FREQ --> MASK["H(u, v) Transfer Maskesi\nlowpass / highpass / bandpass"]
    MASK --> IFFT["ifftshift -> ifft2\nUzamsal Geri Çatım"]
    SPATIAL --> M3["Modül 03 Öznitelik Çıkarımı\n(Sobel, Canny, Harris)"]
    IFFT --> M3
```

---

## 2. Doğrusal ve Doğrusal-Olmayan Uzamsal Filtreler

### 2.1 Kutu ve Gauss Bulanıklaştırma (`apply_box_blur`, `gaussian_kernel_2d`, `apply_gaussian_blur`)
- **Kutu (Mean) Filtresi:** $k \times k$ penceredeki tüm piksellere eşit $1/k^2$ ağırlığı verir. Frekans yanıtında $\operatorname{sinc}$ salınımları nedeniyle dikdörtgenimsi artefaktlara yol açabilir.
- **2B İzotropik Gauss Çekirdeği:** Merkez piksele en yüksek ağırlığı verip uzaklaştıkça üstel olarak azalan, dönme değişmez (isotropic) bir alçak geçiren filtredir:
  $$G(x, y) = \frac{1}{Z} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right), \qquad Z = \sum_{x,y} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$$
  Gauss çekirdeği iki 1B vektörün dış çarpımı olarak ifade edilebildiğinden ($G(x, y) = g(x)\,g(y)$) **ayrıştırılabilir (separable)** özelliktedir; 2B $k \times k$ konvolüsyon yerine art arda iki 1B $k$-elemanlı geçişle $\mathcal{O}(k^2)$ yerine $\mathcal{O}(2k)$ maliyetle uygulanabilir. Çekirdek boyutu seçilirken pratik kural olarak toplam Gauss kütlesinin $\%99.7$'sini kapsamak için $k \ge 2\lceil 3\sigma \rceil + 1$ tercih edilir.

### 2.2 Doğrusal-Olmayan Filtreler (`apply_median_blur`, `apply_bilateral_filter`)
Doğrusal filtreler kenarları kaçınılmaz olarak yumuşatır ve dürtü (salt-and-pepper) gürültüsünü etrafa yayar.
- **Medyan Filtre (`apply_median_blur`):** Pencere içindeki piksellerin aritmetik ortalaması yerine **ortanca değerini (median)** seçer. Aşırı uç değerleri (`0` veya `255` gürültü piksellerini) kenarları neredeyse hiç bulandırmadan tamamen yok eder.
- **Bilateral Filtre (`apply_bilateral_filter`):** Hem uzamsal yakınlığı ($\sigma_s$) hem de yoğunluk/renk benzerliğini ($\sigma_c$) çarpımsal olarak ağırlıklandırır:
  $$I_{\text{out}}(\mathbf{p}) = \frac{1}{W_{\mathbf{p}}} \sum_{\mathbf{q} \in \Omega} I(\mathbf{q}) \, \exp\left(-\frac{\|\mathbf{p} - \mathbf{q}\|^2}{2\sigma_s^2}\right) \exp\left(-\frac{|I(\mathbf{p}) - I(\mathbf{q})|^2}{2\sigma_c^2}\right)$$
  Bu sayede düz bölgeler pürüzsüzleşirken yüksek yoğunluk farkına sahip kenarlar keskin kalır (**edge-preserving smoothing**).

| Filtre Tipi | Doğrusallık | En Etkili Gürültü Türü | Kenar Koruma | Karmaşıklık ($k \times k$ pencere) |
| :--- | :--- | :--- | :--- | :--- |
| **Box Blur** | Doğrusal | Düşük düzey termal gürültü | Zayıf | $\mathcal{O}(1)$ (integral görüntü ile) |
| **Gaussian Blur** | Doğrusal | Sensör Read/Gaussian gürültüsü | Orta | $\mathcal{O}(2k)$ (ayrıştırılabilir) |
| **Median Blur** | Doğrusal-olmayan | Tuz-biber (Impulse) gürültüsü | Yüksek | $\mathcal{O}(k^2 \log k)$ veya histogram $\mathcal{O}(k)$ |
| **Bilateral Filter** | Doğrusal-olmayan | Kenar kaybı istenmeyen Gaussian gürültü | Çok Yüksek | $\mathcal{O}(k^2)$ (yavaş, ancak çok temiz) |

---

## 3. Yüksek Frekans Vurgusu: Unsharp Masking

Bir görüntüyü keskinleştirmek, orijinal sinyalden düşük frekanslı (bulanık) bileşeni çıkararak yüksek frekanslı kenar/doku ayrıntılarını ($\text{detail} = I - G_\sigma * I$) elde etmek ve bunları güçlendirerek geri eklemektir (`unsharp_mask`):

$$I_{\text{sharp}} = \operatorname{clip}\Big(I + \alpha \cdot \big(I - G_{k, \sigma} * I\big), \; 0, \; 255\Big)$$

Burada $\alpha \ge 0$ (`amount`) keskinleştirme kazancıdır. Aşırı büyük $\alpha$ değerleri yüksek kontrastlı kenarlarda parlak/koyu hale (**halo overshoot**) ve sensör gürültüsünün yükselmesine yol açar.

---

## 4. Frekans Alanı Analizi: 2B DFT ve Spektral Filtreleme

Uzamsal alandaki konvolüsyon, **Konvolüsyon Teoremi** gereği frekans alanında noktasal çarpıma eşdeğerdir:

$$\mathcal{F}\{I * h\}(u, v) = \mathcal{F}\{I\}(u, v) \cdot H(u, v)$$

### 4.1 2B Ayrık Fourier Dönüşümü (`compute_dft_spectrum`)
$M \times N$ boyutlu $I(y, x)$ görüntüsü için 2B DFT ve ters dönüşüm (IDFT):

$$F(u, v) = \sum_{y=0}^{M-1} \sum_{x=0}^{N-1} I(y, x) \, e^{-j 2\pi \left(\frac{u y}{M} + \frac{v x}{N}\right)}, \qquad I(y, x) = \frac{1}{MN} \sum_{u=0}^{M-1} \sum_{v=0}^{N-1} F(u, v) \, e^{j 2\pi \left(\frac{u y}{M} + \frac{v x}{N}\right)}$$

- **Merkezleme (`fftshift`):** Sıfır frekans bileşenini (DC terimi, ortalama parlaklık) köşeden görüntü merkezi $(M/2, N/2)$ noktasına taşır.
- **Logaritmik Ölçekleme:** DC bileşeni yüksek frekanslardan katbekat büyük olduğu için görselleştirmede $S(u, v) = \ln(1 + |F(u, v)|)$ dönüşümü uygulanır.

### 4.2 Frekans Maskeleri: İdeal vs Gauss (`frequency_filter`)
Merkeze olan frekans uzaklığı $D(u, v) = \sqrt{(u - M/2)^2 + (v - N/2)^2}$ ve kesim yarıçapı $D_0$ (`cutoff`) için:
- **Alçak Geçiren (Low-Pass):** İdeal maskede $H(u,v) = \mathbb{1}[D(u,v) \le D_0]$; Gauss maskesinde $H(u,v) = \exp\!\left(-\frac{D^2(u,v)}{2 D_0^2}\right)$.
- **Yüksek Geçiren (High-Pass):** $H_{\text{HP}}(u, v) = 1 - H_{\text{LP}}(u, v)$.
- **Bant Geçiren (Band-Pass):** $[0.5 D_0, \, 1.5 D_0]$ frekans halkasını geçirir; periyodik doku analizi veya şebeke paraziti ayıklamada kullanılır.

| Özellik | Uzamsal Filtreleme | Frekans Alanı Filtreleme (2B DFT) |
| :--- | :--- | :--- |
| **Temel İşlem** | Küçük çekirdekle kayan çarpım-toplam | Tam görüntü FFT + noktasal maske çarpımı + IFFT |
| **Karmaşıklık** | $\mathcal{O}(M N k^2)$ ($k$ küçükse çok hızlı) | $\mathcal{O}(M N \log(MN))$ (büyük çekirdeklerde avantajlı) |
| **Periyodik Gürültü** | Bastırması çok zordur | Spektrumda noktasal tepe (notch) olarak kolayca silinir |
| **Artefakt Riski** | Sınır dolgu etkileri | Keskin maskede **Gibbs / Ringing** dalgalanmaları |

```python
from src.preprocessing import load_image
from src.filters import (
    apply_bilateral_filter,
    apply_box_blur,
    apply_gaussian_blur,
    apply_median_blur,
    compute_dft_spectrum,
    convolve2d_manual,
    frequency_filter,
    gaussian_kernel_2d,
    unsharp_mask,
)

img = load_image("data/samples/noisy_stripes.png")
kernel = gaussian_kernel_2d(ksize=5, sigma=1.2)
manual_blur = convolve2d_manual(img, kernel, padding="reflect")

box_out = apply_box_blur(img, ksize=5)
gauss_out = apply_gaussian_blur(img, ksize=5, sigma=1.2)
median_out = apply_median_blur(img, ksize=5)     # Tuz-biber gürültüsüne karşı
denoised = apply_bilateral_filter(img, d=9, sigma_color=75, sigma_space=75)
sharpened = unsharp_mask(denoised, ksize=5, sigma=1.0, amount=1.5)

fshift, log_mag_uint8 = compute_dft_spectrum(img)
lowpass_img = frequency_filter(img, filter_type="lowpass", cutoff=35.0, gaussian=True)
highpass_img = frequency_filter(img, filter_type="highpass", cutoff=20.0, gaussian=True)
```

---

## 5. Mühendislik Tuzakları & En İyi Uygulamalar

1. **Çift Sayılı Çekirdek Boyutu Hatası:** Merkez piksel simetrisini korumak için uzamsal çekirdek boyutları (`ksize`) pozitif **tek tamsayı** ($3, 5, 7, \dots$) olmalıdır. `src/filters.py` çift veya sıfır altı değerlerde bilinçli olarak `ValueError` fırlatır.
2. **İmzalı Çekirdeklerde `uint8` Kesme Kaybı:** Kenar/türev çekirdekleri negatif yanıtlar üretir. `convolve2d_manual()` varsayılan olarak `[0, 255]` aralığına `uint8` kırpar; Sobel veya Laplacian gibi imzalı çekirdeklerle çalışırken mutlaka `return_float=True` parametresini kullanın.
3. **İdeal Adım Maskesinde Ringing (Gibbs Fenomeni):** Frekans alanında `gaussian=False` ile keskin bir dairesel kesim ($D \le D_0$) uygulamak, ters Fourier dönüşümünde $\operatorname{sinc}$ benzeri eşmerkezli dalgalanmalara (ringing) yol açar. Gerçek uygulamalarda `gaussian=True` tercih edin.
4. **Unsharp Masking'de `uint8` Aritmetik Taşması:** `img - blurred` çıkarma işlemi `uint8` üzerinde yapılırsa negatif farklar $255$'e sarar! Hesaplama ara aşamasında her zaman `float64` kullanın (`unsharp_mask` bunu otomatik yönetir).
5. **Bilateral Filtrede `sigma_color` Seçimi:** Çok küçük `sigma_color` ($< 10$) filtreyi etkisizleştirir; çok büyük `sigma_color` ($> 150$) kenar koruma özelliğini ortadan kaldırıp standart Gauss bulanıklaştırmasına yakınsar.

---

## 6. Uygulamalı Notebooklar ve Modül Referansı

Bu dokümandaki tüm teoriyi adım adım deneyimlemek için aşağıdaki interaktif notebookları sırayla çalıştırın:

1. [`01_spatial_filtering.ipynb`](../notebooks/02_filters/01_spatial_filtering.ipynb) — Saf NumPy 2B konvolüsyon, sınır modları, Box/Gaussian/Median/Bilateral gürültü azaltma kıyaslaması ve Unsharp Masking.
2. [`02_frequency_domain_dft.ipynb`](../notebooks/02_filters/02_frequency_domain_dft.ipynb) — 2B DFT merkezli log-genlik spektrumu, periyodik gürültü tespiti, Alçak/Yüksek/Bant geçiren filtreler ve İdeal vs Gauss ringing analizi.

Çekirdek API: [`src/filters.py`](../src/filters.py)
