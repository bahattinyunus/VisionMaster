# 00 — Kamera Teknolojisi: Fotonlardan Piksellere

> **"Kamerayı bilmeden görüntü işleme yapmayalım."**  
> Bir görüntü işleme algoritmasının başarısı, piksel matrisinin arkasındaki fiziksel gerçekliği — ışığın mercekten kırılmasını, sensörde elektrona dönüşmesini, ISP boru hattından geçmesini ve geometrik bozulmalarla dijitalleşmesini — ne kadar iyi anladığınıza bağlıdır.

![Camera Pipeline](assets/camera_pipeline.png)

Bu rehber, **VisionMaster** müfredatının sıfırıncı (temel) modülüdür. Görüntü matrisini sadece `uint8` bir dizi olarak görmek yerine, onu üreten optik, elektronik ve algoritmik zincirin tamamını matematiksel temelleriyle ele alır. Tüm teorik kavramların çalışan Python/OpenCV karşılıkları [`src/camera.py`](../src/camera.py) modülünde yer almaktadır.

---

## İçindekiler

1. [Optik Temelleri: İnce Mercek, Diyafram ve Alan Derinliği](#1-optik-temelleri-ince-mercek-diyafram-ve-alan-derinliği)
2. [İğne Deliği (Pinhole) Kamera ve Perspektif İzdüşüm (`K[R|t]`)](#2-iğne-deliği-pinhole-kamera-ve-perspektif-izdüşüm-krt)
3. [Görüntü Sensörleri: CCD vs CMOS, Bayer CFA ve Gürültü](#3-görüntü-sensörleri-ccd-vs-cmos-bayer-cfa-ve-gürültü)
4. [Dinamik Aralık ve Shutter Mekaniği: Global vs Rolling Shutter](#4-dinamik-aralık-ve-shutter-mekaniği-global-vs-rolling-shutter)
5. [ISP (Image Signal Processor) Boru Hattı](#5-isp-image-signal-processor-boru-hattı)
6. [Lens Bozulmaları (Brown-Conrady) ve Zhang Kalibrasyonu](#6-lens-bozulmaları-brown-conrady-ve-zhang-kalibrasyonu)
7. [İleri Kamera Fiziği: HDR, Optik Sapmalar, MTF50 ve Wiener Dekonvolüsyonu](#7-i̇leri-kamera-fiziği-hdr-optik-sapmalar-mtf50-ve-wiener-dekonvolüsyonu)
8. [Uygulamalı Notebooklar ve Modül Referansı](#8-uygulamalı-notebooklar-ve-modül-referansı)

---

## 1. Optik Temelleri: İnce Mercek, Diyafram ve Alan Derinliği

![Optics and Distortion](assets/optics_pinhole.png)

### 1.1 İnce Mercek Denklemi (Thin Lens Equation)
Bir merceğin odak uzaklığı $f$, nesnenin merceğe olan uzaklığı $d_o$ ve görüntünün sensör düzleminde oluştuğu uzaklık $d_i$ olmak üzere Gauss ince mercek denklemi:

$$\frac{1}{f} = \frac{1}{d_o} + \frac{1}{d_i} \implies d_i = \frac{f \cdot d_o}{d_o - f}$$

- Nesne sonsuzdaysa ($d_o \to \infty$), görüntü tam odak düzleminde ($d_i = f$) oluşur.
- Gerçek bir görüntünün sensör üzerine düşebilmesi için $d_o > f$ olmalıdır; $d_o \le f$ durumunda sanal görüntü oluşur.
- Kod karşılığı: `thin_lens_image_distance(focal_length_mm, object_distance_mm)`

### 1.2 Diyafram Açıklığı (Aperture) ve $f$-Stop
Diyafram açıklığının çapı $D$ ve odak uzaklığı $f$ olduğunda **f-sayısı ($N$)**:

$$N = \frac{f}{D}$$

- $N$ küçüldükçe (örneğin $f/1.4$, $f/2.0$) açıklık büyür ve sensöre daha fazla ışık düşer.
- Sensöre ulaşan ışık akısı açıklık alanıyla ($A = \pi (D/2)^2 \propto 1/N^2$) orantılıdır. Bu nedenle $f/2.0$ diyafram, $f/2.8$'e göre tam **2 kat (1 stop)** fazla ışık toplar.

### 1.3 Alan Derinliği (Depth of Field — DoF) ve Karışıklık Dairesi (CoC)
Odak düzleminin biraz önünde veya arkasındaki noktalar, sensör üzerinde nokta yerine küçük bir bulanıklık diski oluşturur. İnsan gözünün veya sensör piksel aralığının hâlâ "keskin" kabul ettiği maksimum disk çapına **Karışıklık Dairesi (Circle of Confusion, $c$)** denir (35 mm Full-Frame için tipik $c \approx 0.03\text{ mm}$).

Odak mesafesi $s$, odak uzaklığı $f$, diyafram $N$ ve $c$ için temel mesafeler ($H_0 = \frac{f^2}{N \cdot c}$):

- **Hiperfokal Mesafe ($H$):** Bu mesafeye odaklanıldığında sonsuza kadar tüm nesneler keskin kalır:
  $$H = \frac{f^2}{N \cdot c} + f$$
- **Yakın Keskinlik Sınırı ($D_{\text{near}}$):**
  $$D_{\text{near}} = \frac{H_0 \cdot s}{H_0 + (s - f)}$$
- **Uzak Keskinlik Sınırı ($D_{\text{far}}$):**
  $$D_{\text{far}} = \begin{cases} \dfrac{H_0 \cdot s}{H_0 - (s - f)}, & s < H \\ \infty, & s \ge H \end{cases}$$
- **Toplam Alan Derinliği:** $\text{DoF} = D_{\text{far}} - D_{\text{near}}$
- Kod karşılığı: `compute_depth_of_field(...)`

### 1.4 Görüş Alanı (Field of View — FOV)
Sensör genişliği $W_{\text{mm}}$ (veya piksel cinsinden $W$ ve $f_x$) bilindiğinde yatay ve dikey görüş açıları:

$$\text{HFOV} = 2 \arctan\left(\frac{W}{2 f_x}\right), \qquad \text{VFOV} = 2 \arctan\left(\frac{H}{2 f_y}\right)$$

Odak uzaklığı arttıkça FOV daralır (**telefoto** etki); azaldıkça FOV genişler (**geniş açı** etki).

---

## 2. İğne Deliği (Pinhole) Kamera ve Perspektif İzdüşüm (`K[R|t]`)

İdeal iğne deliği kamera modeli, mercek kalınlığını ihmal ederek 3 boyutlu dünya noktası $\mathbf{P}_w = [X, Y, Z]^T$'yi 2 boyutlu görüntü pikseli $\mathbf{p} = [u, v]^T$'ye doğrusal homojen dönüşümle eşler:

$$s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \underbrace{\begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}}_{K \text{ (İçsel Matris)}} \underbrace{\begin{bmatrix} r_{11} & r_{12} & r_{13} & t_x \\ r_{21} & r_{22} & r_{23} & t_y \\ r_{31} & r_{32} & r_{33} & t_z \end{bmatrix}}_{[R \mid \mathbf{t}] \text{ (Dışsal Matris)}} \begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix}$$

Burada:
- **$K$ (Camera Intrinsics):**
  - $f_x = f \cdot \frac{W}{W_{\text{mm}}}$ ve $f_y = f \cdot \frac{H}{H_{\text{mm}}}$: Piksel cinsinden odak uzaklıkları.
  - $(c_x, c_y)$: Optik eksenin görüntü düzlemini kestiği ana nokta (principal point, genellikle görüntü merkezi $(W/2, H/2)$ civarı).
- **$[R \mid \mathbf{t}]$ (Camera Extrinsics):** Dünya koordinat sistemini kamera koordinat sistemine taşıyan 3B dönme ($R \in SO(3)$) ve öteleme ($\mathbf{t} \in \mathbb{R}^3$) matrisi.
- Kamera koordinatlarında $\mathbf{P}_c = [X_c, Y_c, Z_c]^T = R\mathbf{P}_w + \mathbf{t}$ için perspektif bölme ($Z_c > 0$):
  $$u = f_x \frac{X_c}{Z_c} + c_x, \qquad v = f_y \frac{Y_c}{Z_c} + c_y$$
- Kod karşılığı: `CameraIntrinsics` ve `project_points_3d(...)`

---

## 3. Görüntü Sensörleri: CCD vs CMOS, Bayer CFA ve Gürültü

### 3.1 Fotonlardan Elektronlara: CCD vs CMOS
Her piksel (fotodiyot), üzerine düşen fotonları fotoelektrik etkiyle elektronlara dönüştürür. **Kuantum Verimliliği (QE)**, gelen fotonların ne kadarının elektrona dönüştüğünü belirtir.

| Özellik | CCD (Charge-Coupled Device) | CMOS (Complementary MOS) |
| :--- | :--- | :--- |
| **Okuma Mimarisi** | Yükler pikselden piksele kaydırılıp tek ADC'de okunur | Her pikselde amplifikatör, sütun/piksel bazlı paralel ADC |
| **Shutter Tipi** | Doğal olarak Global Shutter | Çoğunlukla Rolling Shutter (özel tasarımda Global) |
| **Okuma Hızı** | Yavaş | Çok yüksek (yüksek FPS, yüksek çözünürlük) |
| **Güç Tüketimi & Maliyet** | Yüksek güç, pahalı harici devreler | Düşük güç, SoC entegrasyonu, düşük maliyet |
| **Gürültü** | Çok düşük sabit örüntü gürültüsü (FPN) | Modern BSI-CMOS sensörlerde CCD ile yarışır düzeyde |

### 3.2 Bayer Renk Filtre Dizisi (CFA — Color Filter Array)
Silikon fotodiyotlar renk körüdür; yalnızca foton sayısını (parlaklık/yoğunluk) ölçerler. Renkli görüntü elde etmek için sensör üzerine **Bayer Mozaiği** yerleştirilir. İnsan görsel sistemi yeşil dalga boylarına (luminance) daha duyarlı olduğundan her $2\times 2$ hücrede **2 Yeşil, 1 Kırmızı, 1 Mavi** filtre bulunur:

```text
RGGB:        BGGR:        GRBG:        GBRG:
R  G         B  G         G  R         G  B
G  B         G  R         B  G         R  G
```

> **OpenCV Dikkat Notu:** OpenCV `cv2.COLOR_Bayer*2BGR` sabitlerini sol-üst $(0,0)$ yerine ikinci satır/sütundaki $(1,1)$ pikselinden başlayan $2\times 2$ bloğa göre adlandırır. Örneğin `RGGB` (`R G / G B`) dizilimi OpenCV'de `cv2.COLOR_BayerBG2BGR` koduna karşılık gelir! `src/camera.py` içindeki `demosaic_bayer()` bu eşleşmeyi doğrulayarak doğru renkleri üretir.

### 3.3 Sensör Gürültüsü, ISO ve SNR
Bir görüntü sensöründeki gürültü başlıca iki fiziksel kaynaktan gelir:

1. **Foton Atış Gürültüsü (Photon Shot Noise):** Işığın kuantal doğasından kaynaklanır ve **Poisson dağılımı** izler. Ortalama elektron sayısı $\mu$ ise standart sapma $\sigma_{\text{shot}} = \sqrt{\mu}$ olur. Parlak bölgelerde mutlak gürültü artar ama Sinyal-Gürültü Oranı ($\mu / \sqrt{\mu} = \sqrt{\mu}$) iyileşir.
2. **Okuma Gürültüsü (Read Noise):** Amplifikatör ve ADC devresinin eklediği sinyalden bağımsız termal/elektronik gürültüdür (**Gaussian dağılımı**, $\mathcal{N}(0, \sigma_{\text{read}}^2)$).

**ISO Kazancı:** ISO'yu temel değerden ($\text{ISO}_0 = 100$) yukarı çekmek (ör. ISO 800, $\text{gain} = 8$), sensöre daha az foton düştüğünde dijital değeri yükseltmek için analog/dijital kazanç uygular; bu durum hem shot noise etkisini hem de okuma gürültüsünü belirginleştirir.

**Sinyal-Gürültü Oranı (SNR):**
$$\text{SNR}_{\text{dB}} = 10 \log_{10}\left(\frac{P_{\text{signal}}}{\text{MSE}}\right) = 10 \log_{10}\left(\frac{\frac{1}{N}\sum I_{\text{clean}}^2}{\frac{1}{N}\sum (I_{\text{clean}} - I_{\text{noisy}})^2}\right)$$

---

## 4. Dinamik Aralık ve Shutter Mekaniği: Global vs Rolling Shutter

### 4.1 Dinamik Aralık (Dynamic Range)
Bir pikselin doyuma ulaşmadan tutabileceği maksimum elektron sayısı **Full-Well Capacity (FWC)** ve taban gürültüsü $\sigma_{\text{read}}$ olmak üzere:

$$\text{DR}_{\text{dB}} = 20 \log_{10}\left(\frac{\text{FWC}}{\sigma_{\text{read}}}\right) \quad \text{veya Stop cinsinden: } \log_2\left(\frac{\text{FWC}}{\sigma_{\text{read}}}\right)$$

- Tipik bir akıllı telefon sensörü 10–12 stop, modern tam kare kameralar 14+ stop dinamik aralığa sahiptir.
- 8-bit JPEG (`0..255`) bu geniş doğrusal aralığı sıkıştırmak için gama eğrisi ve ton eşleme kullanır; bilimsel/endüstriyel uygulamalarda 12/14-bit RAW kritik önem taşır.

### 4.2 Global Shutter vs Rolling Shutter
- **Global Shutter:** Sensördeki tüm pikseller aynı anda pozlanır ve dondurulur. Hızlı hareket eden nesnelerde şekil bozulması oluşmaz (endüstriyel denetim, robotik SLAM için idealdir).
- **Rolling Shutter:** CMOS sensörlerin çoğunda satırlar yukarıdan aşağıya sırayla ($y = 0, 1, \dots, H-1$) pozlanıp okunur. Kamera veya nesne yatay hız $v_x$ ile hareket ediyorsa her $y$ satırı $\Delta x(y) = k \cdot y$ kadar kayar:
  - Dikey direkler çapraz eğilir (**skew**),
  - Pervane/tekerlekler bükülür (**jello / wobble**).
- Kod karşılığı: `simulate_rolling_shutter(image, horizontal_shift_per_row)`

---

## 5. ISP (Image Signal Processor) Boru Hattı

Sensörden çıkan ham (RAW) Bayer verisi doğrudan insan gözüne veya klasik görüntü işleme algoritmalarına uygun değildir. **ISP** bu ham veriyi işlenebilir sRGB görüntüye dönüştürür:

1. **Black Level Subtraction (Siyah Seviyesi Çıkarma):** Karanlık akım (dark current) kaynaklı sabit ofset ($B_0$) ham veriden çıkarılır ve tam aralığa ölçeklenir.
2. **Demosaicing (Renk İnterpolasyonu):** Tek kanallı `(H, W)` Bayer mozaiği, komşu piksellerden eksik renk kanalları kestirilerek `(H, W, 3)` BGR görüntüsüne çevrilir (`bilinear` veya kenar-duyarlı `opencv`).
3. **White Balance (Beyaz Dengesi):** Farklı ışık kaynaklarının (tungsten sarı, gölge mavi) renk sapmasını düzeltmek için R, G, B kanallarına kazanç uygulanır:
   - **Gray World:** Sahnenin ortalama rengi nötr gri olmalıdır ($\bar{R} = \bar{G} = \bar{B}$).
   - **White Patch (Max-RGB):** Sahnedeki en parlak bölge beyaz referans ($255, 255, 255$) kabul edilir.
4. **Gamma Encoding (Gama Kodlama):** Sensör ışığı **doğrusal** ölçer; ancak insan gözü parlaklığı logaritmik/üstel algılar (Weber-Fechner yasası) ve monitörler $\gamma \approx 2.2$ yanıtına göre kalibre edilmiştir:
   $$I_{\text{sRGB}} = 255 \cdot \left(\frac{I_{\text{linear}}}{255}\right)^{1/\gamma}$$
5. **Denoising (Gürültü Bastırma):** Non-Local Means veya bilateral filtreleme ile kromatik/parlaklık gürültüsü azaltılır.

- Kod karşılığı: `run_isp_pipeline(...)`

---

## 6. Lens Bozulmaları (Brown-Conrady) ve Zhang Kalibrasyonu

Gerçek mercekler ideal iğne deliği modelinden sapar; özellikle geniş açılı merceklerde kenarlardaki düz çizgiler eğrilir.

### 6.1 Brown-Conrady Bozulma Modeli
Normalize edilmiş ideal (bozulmasız) koordinatlar $x = X_c / Z_c$, $y = Y_c / Z_c$ ve merkeze olan uzaklık $r^2 = x^2 + y^2$ olmak üzere:

- **Radyal Bozulma ($k_1, k_2, k_3$):**
  - $k_1 < 0 \implies$ **Fıçı Bozulması (Barrel Distortion)** (köşeler merkeze çekilir, kenarlar dışa şişer).
  - $k_1 > 0 \implies$ **Yastık Bozulması (Pincushion Distortion)** (köşeler dışa gerilir).
- **Teğetsel Bozulma ($p_1, p_2$):** Mercek elemanları ile sensör düzleminin tam paralel olmamasından kaynaklanır.

Tam denklem:
$$x_{\text{dist}} = x\left(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\right) + 2 p_1 x y + p_2(r^2 + 2 x^2)$$
$$y_{\text{dist}} = y\left(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\right) + p_1(r^2 + 2 y^2) + 2 p_2 x y$$

### 6.2 Zhang'ın Kamera Kalibrasyon Yöntemi
Zhengyou Zhang (2000) tarafından geliştirilen yöntem, bilinen kare boyutuna ($d_{\text{mm}}$) sahip düzlemsel bir satranç tahtasının farklı 3B açılardan çekilmiş en az 3 (pratikte 8–20) görüntüsünü kullanır:

1. Her görüntüde iç köşeler tespit edilir (`cv2.findChessboardCorners`) ve alt-piksel hassasiyetine indirgenir (`cv2.cornerSubPix`).
2. Düzlemsel tahta ($Z_w = 0$) ile her görüntü arasındaki homografi matrislerinden $K$ için kapalı form başlangıç çözümü elde edilir.
3. Levenberg-Marquardt doğrusal olmayan optimizasyonu ile $K$, bozulma katsayıları $\mathbf{d} = [k_1, k_2, p_1, p_2, k_3]$ ve her görünümün $[R_i \mid \mathbf{t}_i]$ pozları **yeniden projeksiyon hatasını (reprojection error)** minimize edecek şekilde güncellenir:
   $$\min_{K, \mathbf{d}, \{R_i, \mathbf{t}_i\}} \sum_{i=1}^{M} \sum_{j=1}^{N} \left\| \mathbf{p}_{ij} - \hat{\mathbf{p}}(K, \mathbf{d}, R_i, \mathbf{t}_i, \mathbf{P}_j) \right\|_2^2$$
4. İyi bir kalibrasyonda ortalama yeniden projeksiyon hatası **$< 0.5\text{ piksel}$** düzeyindedir.

---

## 7. İleri Kamera Fiziği: HDR, Optik Sapmalar, MTF50 ve Wiener Dekonvolüsyonu

![Advanced Camera Lab](assets/hdr_mtf_camera_lab.png)

Gerçek bir kamera-lens sistemi yalnızca iğne deliği geometrisi ve Brown-Conrady bükülmesinden ibaret değildir. Yüksek kontrastlı sahnelerin sıkıştırılması, mercek içi ışık düşüşleri, dalga boyuna bağlı renk sapmaları, sistemin uzamsal keskinlik sınırı ve hareket kaynaklı bulanıklığın geri kazanımı da fiziksel kamera modelinin ayrılmaz parçalarıdır.

### 7.1 HDR Görüntüleme: Mertens Pozlama Birleştirme ve Reinhard Ton Eşleme
Tek bir 8-bit LDR çekim (dinamik aralık $\sim 8$ stop) hem parlak ışık kaynaklarını doyuma uğratmadan hem de derin gölgelerdeki dokuları kaybetmeden yakalayamaz. Bu sınır iki temel yaklaşımla aşılır:

1. **Mertens Pozlama Birleştirme (Exposure Fusion):** Farklı pozlama süreleriyle çekilmiş $K$ adet LDR kareyi ($I_k$) ara bir HDR radyans haritası üretmeden, doğrudan üç kalite ölçütüne göre piksel bazlı ağırlıklandırır: **Kontrast ($C$)**, **Doygunluk ($S$)** ve **İyi Pozlanma ($E$, orta grilik $0.5$'e yakınlık)**:
   $$W_{ij,k} = (C_{ij,k})^{\omega_C} \cdot (S_{ij,k})^{\omega_S} \cdot (E_{ij,k})^{\omega_E}, \qquad \hat{W}_{ij,k} = \frac{W_{ij,k}}{\sum_{m=1}^{K} W_{ij,m}}$$
   Ağırlık haritaları Gauss piramidi, görüntüler ise Laplace piramidi ile çok ölçekli birleştirilerek halo artefaktları önlenir (`fuse_hdr_mertens`).

2. **Reinhard Ton Eşleme (Tone Mapping):** Doğrusal `float32` HDR radyans haritasını ($L_w$) sahnenin log-ortalama parlaklığına ($\bar{L}_w$) göre ölçekleyip yüksek ışıkları yumuşakça sıkıştırır (`tone_map_reinhard`):
   $$\bar{L}_w = \exp\left(\frac{1}{N} \sum_{x,y} \ln\big(\delta + L_w(x,y)\big)\right), \qquad L_d(x,y) = \frac{L(x,y)}{1 + L(x,y)}$$
   Ardından ekran gösterimi için $\gamma$ kodlaması ($L_{\text{out}} = L_d^{1/\gamma}$) uygulanır.

### 7.2 Optik Vinyet ($\cos^4\theta$) ve Düz Alan (Flat-Field) Kalibrasyonu
Merceğin optik ekseninden $\theta$ açısı kadar uzaktaki görüntü düzlemi noktalarına ulaşan ışık akısı, geometrik izdüşüm ve açıklık kısalması nedeniyle **$\cos^4\theta$ yasasına** göre azalır:

$$E(\theta) = E(0) \cos^4\theta = \frac{E(0)}{\left(1 + \tan^2\theta\right)^2}$$

Bu köşe kararması (**vignetting**) ve sensör piksel hassasiyet farklılıkları (PRNU), homojen beyaz bir aydınlatma altında çekilen **Düz Alan (Flat-Field)** referans karesi $F(x, y)$ ile düzeltilir (`simulate_vignetting`, `correct_flat_field`):

$$I_{\text{düzeltilmiş}}(x, y) = \frac{I(x, y)}{F(x, y) / \overline{F} + \epsilon}$$

Burada $\overline{F}$, referans karenin uzamsal (veya kanal bazlı) ortalamasıdır; böylece düzeltme sonrası ortalama pozlama korunurken köşelerdeki aydınlanma düşüşü sıfırlanır.

### 7.3 Yanal Kromatik Sapma (Lateral Chromatic Aberration)
Optik camın kırılma indisi ışığın dalga boyuna bağlıdır ($n(\lambda_{\text{mavi}}) > n(\lambda_{\text{yeşil}}) > n(\lambda_{\text{kırmızı}})$). Bu dispersiyon nedeniyle odak uzaklığı ve büyütme oranı renk kanalına göre farklılık gösterir. Yeşil kanala ($G$) göre Kırmızı ($R$) ve Mavi ($B$) kanalları optik merkez $(c_x, c_y)$ etrafında farklı $s_c$ faktörleriyle ölçeklenir (`simulate_chromatic_aberration`):

$$\begin{bmatrix} x_c \\ y_c \end{bmatrix} = \begin{bmatrix} c_x \\ c_y \end{bmatrix} + s_c \begin{bmatrix} x - c_x \\ y - c_y \end{bmatrix}, \qquad c \in \{R, B\}$$

Merkezde ($x=c_x, y=c_y$) kayma sıfır iken, köşelere yaklaştıkça yüksek kontrastlı kenarlarda karakteristik kırmızı-camgöbeği / mavi-sarı renk saçaklanması (**color fringing**) oluşur.

### 7.4 Eğik Kenar (Slanted-Edge) Yöntemi ile MTF ve MTF50 Analizi
Piksel sayısı tek başına optik keskinliği ifade etmez; mercek + sensör sisteminin ince detayları ne kadar kontrastla aktarabildiği **Modülasyon Transfer Fonksiyonu (MTF)** ile ölçülür. ISO 12233 **Eğik Kenar (Slanted-Edge)** yönteminde (`compute_mtf_slanted_edge`):

1. Hafif eğik ($\sim 5^\circ$) siyah-beyaz bir kenar boyunca her satırın alt-piksel kenar konumu tespit edilip hizalanır; 4x süper örneklemeyle **Edge Spread Function ($\text{ESF}$)** elde edilir.
2. Kenar profilinin türevi alınarak sistemin 1B **Line Spread Function ($\text{LSF}$)** yanıtı bulunur:
   $$\text{LSF}(x) = \frac{d}{dx}\,\text{ESF}(x)$$
3. $\text{LSF}$'nin normalize Fourier genliği uzamsal frekansa ($f \in [0, 0.5]$ cycles/pixel) karşı **MTF** eğrisini verir:
   $$\text{MTF}(f) = \frac{\left|\mathcal{F}\{\text{LSF}\}(f)\right|}{\left|\mathcal{F}\{\text{LSF}\}(0)\right|}$$
4. **MTF50**, $\text{MTF}(f_{50}) = 0.5$ koşulunu sağlayan uzamsal frekanstır. Standart sapması $\sigma$ piksel olan Gauss optik bulanıklığı için teorik sınır $f_{50} = \frac{\sqrt{\ln(2)/2}}{\pi \sigma} \approx \frac{0.1874}{\sigma}$ cycles/pixel değerindedir.

### 7.5 Hareket Bulanıklığı (PSF) ve Fourier Uzayında Wiener Dekonvolüsyonu
Pozlama süresi boyunca kamera veya nesne $\theta$ doğrultusunda doğrusal hareket ettiğinde görüntü, yönlü bir **Point Spread Function (PSF)** çekirdeği $h(x, y)$ ile konvolüsyona uğrar (`simulate_motion_blur`):

$$b(x, y) = (i * h)(x, y) + n(x, y) \xrightarrow{\mathcal{F}} B(u, v) = H(u, v)\,I(u, v) + N(u, v)$$

Doğrudan ters filtreleme ($1 / H$), $H(u,v) \approx 0$ olan frekanslarda gürültüyü aşırı büyütür. **Wiener Dekonvolüsyonu** (`wiener_deconvolution`), PSF çekirdeğini `ifftshift` ile $(0, 0)$ merkezli hale getirip sıfır faz kayması sağladıktan sonra gürültü-sinyal güç oranı $K$ ile düzenlileştirilmiş optimal MMSE kestirimini uygular:

$$\hat{I}(u, v) = \frac{H^*(u, v)}{|H(u, v)|^2 + K} \, B(u, v)$$

---

## 8. Uygulamalı Notebooklar ve Modül Referansı

Bu dokümandaki tüm teoriyi adım adım deneyimlemek için aşağıdaki interaktif notebookları sırayla çalıştırın:

1. [`01_optics_and_pinhole.ipynb`](../notebooks/00_camera_technology/01_optics_and_pinhole.ipynb) — İnce mercek simülasyonu, f-stop / alan derinliği (DoF) eğrileri, FOV ve 3B tel kafes (wireframe) küp projeksiyonu.
2. [`02_sensors_bayer_and_isp.ipynb`](../notebooks/00_camera_technology/02_sensors_bayer_and_isp.ipynb) — Bayer CFA mozaiği, OpenCV vs Bilinear demosaicing, ISO bazlı Shot/Read gürültü ve SNR analizi, Rolling Shutter eğilmesi ve uçtan uca ISP boru hattı.
3. [`03_distortion_and_calibration.ipynb`](../notebooks/00_camera_technology/03_distortion_and_calibration.ipynb) — Barrel vs Pincushion bozulmaları, sentetik 3B satranç tahtası üretimi, Zhang kalibrasyonu, gerçek vs tahmin edilen $K$/$k_1,k_2$ karşılaştırması ve görüntü düzeltme (`undistort`).
4. [`04_hdr_mtf_and_optical_aberrations.ipynb`](../notebooks/00_camera_technology/04_hdr_mtf_and_optical_aberrations.ipynb) — HDR Mertens & Reinhard ton eşleme, $\cos^4\theta$ vinyet ve flat-field kalibrasyonu, yanal kromatik sapma, slanted-edge MTF50 analizi ve Fourier Wiener dekonvolüsyonu.

Çekirdek API: [`src/camera.py`](../src/camera.py)
