# 06 — 3B Bilgisayarla Görü, Projektif Geometri ve Nesne Takibi

> **"Tek bir 2B görüntü derinliği kaybeder; ancak iki bakış açısı, bilinen bir 3B model veya zaman içindeki hareket, kaybolan üçüncü boyutu matematiksel olarak geri kazandırır."**

Bu rehber, **VisionMaster v3.0** müfredatının altıncı modülüdür. Modül 00'daki iğne deliği kamera modeli ($K[R \mid \mathbf{t}]$) ile Modül 03'teki yerel anahtar nokta eşleştirmelerini birleştirerek **projektif geometrinin**, **epipolar kısıtların**, **stereo derinlik üçgenlemesinin**, **6-DoF PnP poz kestiriminin**, **optik akışın** ve **Kalman/IoU tabanlı nesne takibinin** matematiksel ve algoritmik temellerini sunar.

Tüm temel 3B geometri ve poz kestirim algoritmalarının çalışan Python/OpenCV karşılıkları [`src/geometry3d.py`](../src/geometry3d.py) modülünde yer almaktadır.

---

## İçindekiler

1. [Projektif Geometri ve Homojen Koordinatlar](#1-projektif-geometri-ve-homojen-koordinatlar)
2. [Düzlemsel Homografi, RANSAC ve Panorama Birleştirme](#2-düzlemsel-homografi-ransac-ve-panorama-birleştirme)
3. [Epipolar Geometri: Temel Matris ($F$) ve Öz Matris ($E$)](#3-epipolar-geometri-temel-matris-f-ve-öz-matris-e)
4. [Stereo Eşleştirme (BM / SGBM) ve Derinlik Üçgenlemesi](#4-stereo-eşleştirme-bm--sgbm-ve-derinlik-üçgenlemesi)
5. [6-DoF Nesne Poz Kestirimi (PnP — Perspective-n-Point)](#5-6-dof-nesne-poz-kestirimi-pnp--perspective-n-point)
6. [Optik Akış: Lucas-Kanade ve Farneback](#6-optik-akış-lucas-kanade-ve-farneback)
7. [Nesne Takibi: Kalman Filtresi, IoU ve Macar Eşleştirmesi](#7-nesne-takibi-kalman-filtresi-iou-ve-macar-eşleştirmesi)
8. [Uygulamalı Notebooklar ve API Referansı](#8-uygulamalı-notebooklar-ve-api-referansı)

---

## 1. Projektif Geometri ve Homojen Koordinatlar

Öklid uzayında paralel doğrular asla kesişmez; ancak perspektif kamera görüntüsünde paralel raylar ufuk çizgisinde bir **kaçış noktasında (vanishing point)** buluşur. Bu davranışı doğrusal matris cebiriyle ifade edebilmek için **projektif uzay ($\mathbb{P}^2, \mathbb{P}^3$)** ve **homojen koordinatlar** kullanılır.

### 1.1 Homojen Koordinat Gösterimi
Bir 2B Öklid noktası $\mathbf{p} = (x, y)^T \in \mathbb{R}^2$, sıfırdan farklı herhangi bir $w \in \mathbb{R} \setminus \{0\}$ ölçek çarpanı ile $\mathbb{P}^2$ uzayında:

$$\tilde{\mathbf{p}} = \begin{bmatrix} w x \\ w y \\ w \end{bmatrix} \sim \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$

olarak temsil edilir ($\sim$ işareti ölçek bağımsız denkliği ifade eder). $w = 0$ durumundaki $\begin{bmatrix} x & y & 0 \end{bmatrix}^T$ vektörleri ise **sonsuzdaki noktaları (ideal points)** yani paralel doğruların kesişim yönlerini temsil eder.

### 1.2 2B Düzlemsel Dönüşüm Hiyerarşisi

| Dönüşüm | Matris Yapısı | DoF | Korunan Özellikler |
| :--- | :--- | :---: | :--- |
| **Öteleme (Translation)** | $[I \mid \mathbf{t}]$ | 2 | Uzunluk, açı, alan, paralellik |
| **Katı / Öklid (Euclidean)** | $[R \mid \mathbf{t}]$ | 3 | Uzunluk, açı, alan |
| **Benzerlik (Similarity)** | $[sR \mid \mathbf{t}]$ | 4 | Açı, uzunluk oranları, şekil |
| **Afin (Affine)** | $\begin{bmatrix} A_{2\times 2} & \mathbf{t} \\ \mathbf{0}^T & 1 \end{bmatrix}$ | 6 | Paralellik, alan oranları, doğrusal oranlar |
| **Projektif / Homografi** | $H_{3\times 3}$ (ölçek hariç) | 8 | Doğrusallık (collinearity) ve **çapraz oran (cross-ratio)** |

---

## 2. Düzlemsel Homografi, RANSAC ve Panorama Birleştirme

### 2.1 Homografi Matrisi ($H \in \mathbb{R}^{3 \times 3}$)
İki görüntü arasındaki noktalar aşağıdaki iki fiziksel durumda tek bir $3 \times 3$ projektif matrisle eşlenir:
1. Görüntülenen tüm 3B noktalar gerçek dünyada **aynı düzlem ($Z_w = 0$)** üzerinde yer alıyorsa.
2. İki kamera görünümü arasında yalnızca **saf dönme (pure rotation, $\mathbf{t} = \mathbf{0}$)** varsa (optik merkez sabitken kamerayı pan/tilt etmek — panorama çekimi).

Bu durumda $\tilde{\mathbf{p}}' \sim H \tilde{\mathbf{p}}$ olup açık piksel eşlemesi:

$$x' = \frac{h_{11}x + h_{12}y + h_{13}}{h_{31}x + h_{32}y + h_{33}}, \qquad y' = \frac{h_{21}x + h_{22}y + h_{23}}{h_{31}x + h_{32}y + h_{33}}$$

$H$ matrisinin 9 elemanı vardır ancak ölçekten bağımsız olduğundan ($H$ ile $k H$ aynı dönüşümü verir) **8 serbestlik derecesine (DoF)** sahiptir. Her nokta çifti $(x, y) \leftrightarrow (x', y')$ 2 doğrusal denklem verdiğinden en az **4 doğrusal olmayan (non-collinear) nokta çifti** Direct Linear Transform (DLT) ile çözümü belirler.

### 2.2 RANSAC (Random Sample Consensus) ile Aykırı Değer Elenmesi
Anahtar nokta eşleştiricileri (ORB/SIFT + Lowe Oran Testi) her zaman mükemmel değildir; tekrarlayan dokular veya bakış açısı değişimleri hatalı eşleşmeler (**outliers**) üretir. En küçük kareler (least-squares) çözümü tek bir aykırı noktayla bile bozulur. **RANSAC** döngüsü şu adımları izler:

1. Rastgele $s = 4$ nokta çifti seç ve aday $H_k$ matrisini hesapla.
2. Tüm $N$ eşleşme için simetrik veya ileri yeniden projeksiyon hatasını ölç: $e_i = \|\mathbf{p}'_i - \hat{\mathbf{p}}'(H_k, \mathbf{p}_i)\|_2$.
3. $e_i < \tau$ (`ransac_thresh`) koşulunu sağlayan noktaları **iç-değer (inlier)** say.
4. $p$ güven olasılığı (ör. $0.995$) ve gerçek iç-değer oranı $w$ için gerekli yineleme sayısı:
   $$N_{\text{iter}} = \frac{\log(1 - p)}{\log(1 - w^s)}$$
5. En büyük iç-değer kümesiyle tüm inlier noktalar üzerinden Levenberg-Marquardt / DLT ile $H$ rafine edilir.

- Kod karşılığı: `compute_homography(src_pts, dst_pts, ransac_thresh=5.0)`

### 2.3 Panorama Birleştirme Boru Hattı
`warp_and_stitch_pair(left_bgr, right_bgr, detector="orb", ratio_thresh=0.75)` fonksiyonu uçtan uca birleştirme gerçekleştirir:
1. **Öznitelik Çıkarımı & Eşleştirme:** `ORB` (`NORM_HAMMING`) veya `SIFT` (`NORM_L2`) ile anahtar noktalar çıkarılır; $d_1 < r \cdot d_2$ Lowe oran testiyle güçlü eşleşmeler süzülür.
2. **Tuval Sınır Kutusu ve Negatif Ofset Ötelemesi:** Sağ görüntünün dört köşesi $H$ ile dönüştürülerek sol görüntünün köşeleriyle birleştirilir. Çıkan sınır kutusunda $x_{\min} < 0$ veya $y_{\min} < 0$ oluşursa görüntülerin kırpılmaması için $(t_x, t_y) = (-x_{\min}, -y_{\min})$ öteleme matrisi $T$ oluşturulur ve sağ görüntü $T \cdot H$ ile sarılır.
3. **Mesafe Dönüşümlü Yumuşak Harmanlama (Feathering):** Örtüşme maskesi üzerinde her iki görüntünün kenarlarına olan Öklid mesafeleri (`cv2.distanceTransform`) hesaplanarak piksel bazlı ağırlık $\alpha = \frac{d_L}{d_L + d_R}$ ile keskin dikiş izleri (seam) ortadan kaldırılır.

---

## 3. Epipolar Geometri: Temel Matris ($F$) ve Öz Matris ($E$)

![Stereo & Epipolar Geometry](assets/stereo_epipolar_3d.png)

İki farklı konumdan ($\mathbf{C}_1, \mathbf{C}_2$ optik merkezleri, aralarında $\mathbf{t} \neq \mathbf{0}$ taban vektörü) aynı 3B sahneye bakıldığında noktalar artık tek bir homografi ile eşlenemez; derinliğe bağlı **paralaks** ortaya çıkar. İki görünüm arasındaki geometrik ilişki **epipolar geometri** ile tanımlanır.

### 3.1 Epipolar Düzlem, Epipol ve Epipolar Doğru
- **Epipolar Düzlem:** 3B nokta $\mathbf{P}$ ile iki kamera merkezinin ($\mathbf{C}_1, \mathbf{C}_2$) oluşturduğu düzlem.
- **Epipol ($\mathbf{e}, \mathbf{e}'$):** Bir kameranın optik merkezinin diğer kameranın görüntü düzlemindeki izdüşümüdür.
- **Epipolar Doğru ($\mathbf{l}'$):** Birinci görüntüdeki $\tilde{\mathbf{p}}_1$ noktasının 3B uzaydaki ışını, ikinci görüntü düzleminde bir doğru üzerine düşer. Bu nedenle ikinci görüntüdeki karşılık noktası $\tilde{\mathbf{p}}_2$ **mutlaka** $\mathbf{l}'$ doğrusu üzerinde aranmalıdır (2B arama problemi 1B doğru aramasına iner).

### 3.2 Öz Matris ($E$ — Essential Matrix)
Kamera içsel matrisi $K$ biliniyorsa normalize kamera koordinatları $\hat{\mathbf{p}}_1 = K^{-1}\tilde{\mathbf{p}}_1$ ve $\hat{\mathbf{p}}_2 = K^{-1}\tilde{\mathbf{p}}_2$ tanımlanır. İki kamera arasındaki dönme $R$ ve öteleme $\mathbf{t}$ olmak üzere $\hat{\mathbf{p}}_2$, $\mathbf{t}$ ve $R\hat{\mathbf{p}}_1$ vektörleri aynı epipolar düzlemde (eşdüzlemli) olmalıdır:

$$\hat{\mathbf{p}}_2^T \underbrace{([\mathbf{t}]_\times R)}_{E} \hat{\mathbf{p}}_1 = 0, \qquad [\mathbf{t}]_\times = \begin{bmatrix} 0 & -t_z & t_y \\ t_z & 0 & -t_x \\ -t_y & t_x & 0 \end{bmatrix}$$

**$E$ Matrisinin Temel Özellikleri:**
- **5 Serbestlik Derecesi (DoF):** 3 dönme + 3 öteleme - 1 ölçek belirsizliği ($E$ ile $\lambda E$ aynı geometriyi verir; mutlak metre ölçeği tek başına belirlenemez).
- **Rank-2 ve Tekil Değer Kısıtı:** $E = U \Sigma V^T$ ayrışımında tekil değerler $\sigma_1 = \sigma_2 > 0$ ve $\sigma_3 = 0$ biçimindedir (Huang-Faugeras kısıtı).
- Nister'in **5-Nokta Algoritması** (+ RANSAC) ile kestirilir (`estimate_essential_matrix`).

### 3.3 Temel Matris ($F$ — Fundamental Matrix)
Kamera içsel matrisleri ($K_1, K_2$) bilinmediğinde ilişki doğrudan piksel koordinatlarında yazılır:

$$\tilde{\mathbf{p}}_2^T F \tilde{\mathbf{p}}_1 = 0, \qquad F = K_2^{-T} E K_1^{-1}$$

- **7 Serbestlik Derecesi:** $3 \times 3$ homojen (8 DoF) ve $\det(F) = 0$ tekillik kısıtı (-1 DoF).
- İkinci görüntüdeki epipolar doğru $\mathbf{l}' = F \tilde{\mathbf{p}}_1$, birinci görüntüdeki epipolar doğru $\mathbf{l} = F^T \tilde{\mathbf{p}}_2$ ile verilir.
- Hartley normalizasyonlu **8-Nokta Algoritması** + RANSAC ile kestirilir (`estimate_fundamental_matrix`).

---

## 4. Stereo Eşleştirme (BM / SGBM) ve Derinlik Üçgenlemesi

### 4.1 Stereo Rektifikasyon (Rectification)
İki kameranın görüntü düzlemleri ortak bir düzleme paralel hale getirilip satırlar hizalandığında (`cv2.stereoRectify`), tüm epipolar doğrular **yatay tarama çizgilerine (scanlines, $y_L = y_R$)** dönüşür. Böylece eşleştirme yalnızca yatay $x$ eksenindeki kayma (**disparite**) aramasına indirgenir.

### 4.2 Disparite ve Metrik Derinlik Formülü
Odak uzaklığı $f$ (piksel) ve iki optik merkez arası yatay taban mesafesi $B$ (metre) olan paralel bir stereo sistemde, aynı 3B $(X, Y, Z)$ noktasının sol ve sağ görüntülerdeki yatay piksel farkı:

$$d = x_L - x_R = \frac{f \cdot B}{Z} \implies Z = \frac{f \cdot B}{d}$$

**Derinlik Çözünürlüğü ve Belirsizliği:**
Disparite ölçümündeki $\Delta d$ kadar bir piksel hatasının derinliğe etkisi türev alınarak görülür:

$$|\Delta Z| \approx \frac{Z^2}{f \cdot B} |\Delta d|$$

Derinlik hatası mesafenin **karesiyle ($Z^2$)** büyür! Bu nedenle uzak nesnelerde hassas derinlik için ya $f$ odak uzaklığı ya da $B$ taban mesafesi (baseline) artırılmalıdır.

### 4.3 Block Matching (BM) vs Semi-Global Block Matching (SGBM)
- **BM (`StereoBM`):** Her piksel çevresindeki $b \times b$ pencere için Mutlak Farklar Toplamı (SAD) maliyetini yerel olarak minimize eder. Çok hızlıdır ancak dokusuz bölgelerde ve nesne sınırlarında gürültülü/boşluklu sonuç üretir.
- **SGBM (`StereoSGBM`, Hirschmüller 2008):** Piksel eşleştirme maliyetine 8 veya 16 yönden gelen küresel düzgünlük cezası ($P_1$ küçük eğimler için, $P_2 > P_1$ keskin derinlik sıçramaları için) ekleyerek dinamik programlama ile enerjiyi minimize eder:
  $$E(D) = \sum_{\mathbf{p}} C(\mathbf{p}, D_{\mathbf{p}}) + \sum_{\mathbf{q} \in \mathcal{N}_{\mathbf{p}}} P_1 \mathbb{I}[|D_{\mathbf{p}} - D_{\mathbf{q}}| = 1] + \sum_{\mathbf{q} \in \mathcal{N}_{\mathbf{p}}} P_2 \mathbb{I}[|D_{\mathbf{p}} - D_{\mathbf{q}}| > 1]$$
- OpenCV BM/SGBM çıktısı alt-piksel hassasiyeti için **16 ile çarpılmış sabit noktalı (`int16`)** değer döner; `compute_stereo_disparity` bunu `16.0`'a bölerek `float32` üretir, `disparity_to_depth` ise `d >= min_disparity` için metrik derinliğe çevirir.

---

## 5. 6-DoF Nesne Poz Kestirimi (PnP — Perspective-n-Point)

Kamera içsel matrisi $K$ ve bir nesne üzerinde bilinen $N$ adet 3B noktanın $\mathbf{P}_i = [X_i, Y_i, Z_i]^T$ ile görüntüdeki 2B karşılıklarının $\mathbf{p}_i = [u_i, v_i]^T$ verildiği durumda, nesnenin kameraya göre **6 serbestlik dereceli pozunu** (3 dönme + 3 öteleme) bulma problemine **PnP** denir:

$$s_i \begin{bmatrix} u_i \\ v_i \\ 1 \end{bmatrix} = K \left( R(\mathbf{r}_{\text{vec}}) \mathbf{P}_i + \mathbf{t}_{\text{vec}} \right)$$

### 5.1 Rodrigues Dönme Gösterimi
3B dönme matrisi $R \in SO(3)$ 9 elemandan oluşur ancak yalnızca 3 serbestlik derecesine sahiptir. **Rodrigues formülü**, eksen-açı vektörü $\mathbf{r} = \theta \hat{\mathbf{k}} \in \mathbb{R}^3$ ile $R$ arasında birebir dönüşüm sağlar:

$$R = I + \sin(\theta) [\hat{\mathbf{k}}]_\times + (1 - \cos(\theta)) [\hat{\mathbf{k}}]_\times^2$$

### 5.2 Çözüm Yöntemleri ve Eksen Görselleştirme
- **P3P:** 3 nokta ile en fazla 4 geometrik çözüm üretir; 4. nokta tekil çözümü seçer.
- **EPnP:** $N \ge 4$ nokta için $O(N)$ karmaşıklıkta kapalı-form çözüm sağlar.
- **İteratif (`cv2.SOLVEPNP_ITERATIVE`):** DLT / EPnP başlangıcından sonra yeniden projeksiyon hatasını $\sum_i \|\mathbf{p}_i - \pi(K, R, \mathbf{t}, \mathbf{P}_i)\|_2^2$ Levenberg-Marquardt ile en aza indirir.
- Kod karşılığı: `solve_object_pose_pnp(...)` ve X (Kırmızı), Y (Yeşil), Z (Mavi) eksenlerini çizen `draw_pose_axes(...)`.

---

## 6. Optik Akış: Lucas-Kanade ve Farneback

![Optical Flow & Kalman](assets/optical_flow_kalman.png)

**Optik Akış (Optical Flow)**, ardışık iki video karesi ($t$ ve $t + \Delta t$) arasında görüntü parlaklık örüntülerinin görünür 2B hareket hız alanıdır $\mathbf{v}(x, y) = (u, v)$.

### 6.1 Parlaklık Sabitliği Varsayımı (Brightness Constancy)
Bir noktanın kısa $\Delta t$ süresinde parlaklığının değişmediği varsayılırsa:

$$I(x + u\Delta t, y + v\Delta t, t + \Delta t) \approx I(x, y, t)$$

1. derece Taylor açılımı ile **Optik Akış Kısıt Denklemi** elde edilir:

$$I_x u + I_y v + I_t = 0 \quad \Longleftrightarrow \quad \nabla I^T \mathbf{v} + I_t = 0$$

Burada tek denklemde 2 bilinmeyen ($u, v$) vardır; yalnızca gradyan doğrultusundaki bileşen belirlenebilir (**Apertura Problemi**).

### 6.2 Seyrek Lucas-Kanade vs Yoğun Farneback
- **Lucas-Kanade (Seyrek + Piramidal):** Küçük bir $w \times w$ komşuluktaki tüm piksellerin aynı $(u, v)$ akışına sahip olduğu varsayılır; böylece $A^T A \mathbf{v} = -A^T \mathbf{b}$ aşırı belirlenmiş denklem sistemi çözülür. $A^T A$ (Harris yapı tensörü) iyi koşullu olması için Shi-Tomasi / Harris köşeleri seçilir. Büyük hareketleri yakalamak için çok çözünürlüklü **Gaus piramidi** (`calcOpticalFlowPyrLK`) kullanılır.
- **Gunner Farneback (Yoğun Optik Akış):** Her piksel çevresindeki yoğunluk yüzeyini ikinci dereceden çok terimlilerle ($f(\mathbf{x}) \sim \mathbf{x}^T A \mathbf{x} + \mathbf{b}^T \mathbf{x} + c$) yaklaşıklayarak **tüm pikseller** için yoğun $(u(x,y), v(x,y))$ akış alanı üretir (`calcOpticalFlowFarneback`).

---

## 7. Nesne Takibi: Kalman Filtresi, IoU ve Macar Eşleştirmesi

Çoklu nesne takibi (MOT — Multi-Object Tracking) boru hatlarında (ör. **SORT** mimarisi) dedektör çıktıları iki temel bileşenle zaman içinde kararlı izlere (track ID) bağlanır:

### 7.1 Sabit Hızlı (Constant-Velocity) Kalman Filtresi
Durum vektörü $\mathbf{x}_k = [x, y, v_x, v_y]^T$ için doğrusal hareket ve ölçüm modelleri:

$$\mathbf{x}_k = F \mathbf{x}_{k-1} + \mathbf{w}_k, \qquad F = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \qquad \mathbf{z}_k = H \mathbf{x}_k + \mathbf{v}_k$$

Kalman filtresi iki aşamada döner:
1. **Tahmin (Predict):** $\hat{\mathbf{x}}_{k|k-1} = F \hat{\mathbf{x}}_{k-1|k-1}$ ve kovaryans $P_{k|k-1} = F P_{k-1|k-1} F^T + Q$. Dedektör bir karede nesneyi kaçırsa bile (occlusion) sistem fiziksel momentumla konumu öngörür.
2. **Düzeltme (Update / Correct):** Kalman kazancı $K_k = P_{k|k-1} H^T (H P_{k|k-1} H^T + R)^{-1}$ hesaplanarak tahmin, yeni ölçüm $\mathbf{z}_k$ ile harmanlanır.

### 7.2 IoU Maliyet Matrisi ve Macar Algoritması (Hungarian Algorithm)
Mevcut $M$ adet Kalman tahmini kutu ile yeni karedeki $N$ adet tespit kutusu arasında **Intersection over Union (IoU)** hesaplanır:

$$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

$M \times N$ boyutlu maliyet matrisi $C_{ij} = 1 - \text{IoU}(T_i, D_j)$ oluşturulup **Macar Algoritması** (`scipy.optimize.linear_sum_assignment`) ile minimum toplam maliyetli birebir eşleştirme yapılır. $\text{IoU} < \tau_{\text{iou}}$ eşleşmeleri reddedilir; eşleşmeyen tespitler yeni iz başlatır, uzun süre eşleşmeyen izler sonlandırılır.

---

## 8. Uygulamalı Notebooklar ve API Referansı

Bu modüldeki teorik kavramları adım adım sentetik sahneler üzerinde çalıştırarak doğrulamak için aşağıdaki interaktif notebookları inceleyebilirsiniz:

1. [`01_homography_and_panorama.ipynb`](../notebooks/06_3d_vision_and_tracking/01_homography_and_panorama.ipynb) — Düzlemsel homografi, RANSAC aykırı değer temizleme, perspektif düzeltme, ORB vs SIFT panorama birleştirme ve negatif ofsetli tuval harmanlama.
2. [`02_stereo_depth_and_pnp_pose.ipynb`](../notebooks/06_3d_vision_and_tracking/02_stereo_depth_and_pnp_pose.ipynb) — $F$ ve $E$ matrisi kestirimi ile epipolar doğrular, stereo BM vs SGBM disparite & metrik derinlik analizi, 6-DoF PnP poz çözümü + 3B eksen çizimi, Lucas-Kanade optik akış ve Kalman filtresi takibi.

Çekirdek API: [`src/geometry3d.py`](../src/geometry3d.py)
