# 07 — Görüntü Kalitesi, Sıkıştırma ve Değerlendirme Metrikleri

> **"Ölçemediğiniz kaliteyi iyileştiremezsiniz — ancak algısal gerçeklikle örtüşmeyen bir metriği optimize ederseniz, modelinizi yanlış hedefe yönlendirirsiniz."**  
> Bir bilgisayarlı görü sisteminin gerçek dünyadaki başarısı; yalnızca algoritmanın hızına değil, görüntü kalitesini (gürültü, bulanıklık, sıkıştırma kaybı) ve model çıktısını (segmentasyon maskeleri, sınırlayıcı kutular) **doğru matematiksel metriklerle** ölçebilme becerisine bağlıdır.

![CV Quality & Evaluation Metrics](assets/cv_metrics_eval.png)

Bu rehber, **VisionMaster** müfredatının yedinci modülüdür. Görüntü kalitesi ve model değerlendirmesi için hem klasik işaret işleme metriklerini hem de modern derin öğrenme değerlendirme protokollerini matematiksel temelleriyle inceler. Tüm teorik kavramların çalışan Python/OpenCV karşılıkları [`src/metrics.py`](../src/metrics.py) modülünde yer almaktadır.

---

## İçindekiler

1. [MSE ve PSNR: Piksel Bazlı Hata ve Algısal Sınırlar](#1-mse-ve-psnr-piksel-bazlı-hata-ve-algısal-sınırlar)
2. [SSIM (Yapısal Benzerlik İndeksi — Wang vd., 2004)](#2-ssim-yapısal-benzerlik-i̇ndeksi--wang-vd-2004)
3. [Laplacian Varyansı ile Odak ve Bulanıklık (Blur) Skorlama](#3-laplacian-varyansı-ile-odak-ve-bulanıklık-blur-skorlama)
4. [Segmentasyon Metrikleri: IoU, Dice (F1) ve Piksel Doğruluğu Tuzağı](#4-segmentasyon-metrikleri-iou-dice-f1-ve-piksel-doğruluğu-tuzağı)
5. [Nesne Tespiti Değerlendirmesi: Precision–Recall Eğrisi, AP ve mAP](#5-nesne-tespiti-değerlendirmesi-precisionrecall-eğrisi-ap-ve-map)
6. [8×8 Blok DCT (JPEG Benzeri) Sıkıştırma ve Hız–Bozulma Dengesi](#6-88-blok-dct-jpeg-benzeri-sıkıştırma-ve-hızbozulma-dengesi)
7. [Uygulamalı Notebooklar ve Modül Referansı](#7-uygulamalı-notebooklar-ve-modül-referansı)

---

## 1. MSE ve PSNR: Piksel Bazlı Hata ve Algısal Sınırlar

### 1.1 Ortalama Kare Hata (MSE)
$H \times W$ boyutlarında (veya $C$ kanallı) bir referans görüntü $I$ ile bozulmuş/yeniden oluşturulmuş görüntü $\hat{I}$ arasındaki **Ortalama Kare Hata (Mean Squared Error — MSE)**:

$$\text{MSE}(I, \hat{I}) = \frac{1}{N} \sum_{i=1}^{N} \left(I_i - \hat{I}_i\right)^2$$

Burada $N = H \cdot W \cdot C$ toplam piksel-kanal elemanı sayısıdır. Dikkat edilmesi gereken kritik bir uygulama detayı: `uint8` dizilerde doğrudan çıkarma işlemi taşma (underflow/wrap-around) yaratacağından hesaplama mutlaka `float64` duyarlılığında yapılmalıdır.

### 1.2 Tepe Sinyal-Gürültü Oranı (PSNR)
MSE değerini görüntünün dinamik aralığı $L$ (`uint8` için $L = 255$) cinsinden logaritmik desibel (dB) ölçeğine dönüştüren **PSNR (Peak Signal-to-Noise Ratio)**:

$$\text{PSNR}(I, \hat{I}) = 10 \log_{10}\left(\frac{L^2}{\text{MSE}(I, \hat{I})}\right) \quad [\text{dB}]$$

- Görüntüler bire bir aynıysa ($\text{MSE} = 0$), $\text{PSNR} = \infty$ olur.
- Doğal 8-bit görüntülerde kayıplı sıkıştırma için tipik kabul edilebilir kalite aralığı **30–45 dB** civarındadır; 20 dB altı genellikle ağır bozulma işaretidir.

### 1.3 MSE ve PSNR Neden Yetersiz Kalır?
MSE yalnızca piksel bazlı $L_2$ farkının büyüklüğüne bakar; piksellerin **uzamsal korelasyonunu, kenar yapısını ve insan görme sisteminin (HVS) duyarlılığını** tamamen görmezden gelir:
- Sabit bir parlaklık kayması ($+15$), hafif kontrast değişimi, Gauss gürültüsü ve ağır Gauss bulanıklığı **tamamen aynı MSE ve PSNR değerini** üretebilir; ancak insan gözü parlaklık kaymasını neredeyse hatasız algılarken ağır bulanıklığı veya yapı bozan gürültüyü çok düşük kaliteli görür.
- Uzamsal olarak 1–2 piksellik küçük bir kayma, insan gözü için algılanamaz olsa bile keskin kenarlı sahnelerde MSE'yi patlatıp PSNR'ı sert biçimde düşürür.
- Kod karşılığı: `compute_mse(img1, img2)`, `compute_psnr(img1, img2, max_val=255.0)`

---

## 2. SSIM (Yapısal Benzerlik İndeksi — Wang vd., 2004)

İnsan görme sistemi piksellerin mutlak değerlerinden ziyade yerel **yapısal bilgiyi** (parlaklık, kontrast ve doku korelasyonu) çıkarmaya odaklanır. **SSIM (Structural Similarity Index)** bu üç bileşeni yerel bir Gauss penceresi ($11 \times 11$, $\sigma = 1.5$) üzerinde birleştirir:

1. **Parlaklık (Luminance) karşılaştırması:**
   $$l(x, y) = \frac{2\mu_x\mu_y + C_1}{\mu_x^2 + \mu_y^2 + C_1}$$
2. **Kontrast (Contrast) karşılaştırması:**
   $$c(x, y) = \frac{2\sigma_x\sigma_y + C_2}{\sigma_x^2 + \sigma_y^2 + C_2}$$
3. **Yapı (Structure) karşılaştırması:**
   $$s(x, y) = \frac{\sigma_{xy} + C_3}{\sigma_x\sigma_y + C_3}, \qquad C_3 = \frac{C_2}{2}$$

$\alpha = \beta = \gamma = 1$ alındığında birleşik yerel SSIM formülü sadeleşir:

$$\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$

Burada paydanın sıfıra yaklaşmasını önleyen kararlılık sabitleri ($L = 255$):
$$C_1 = (0.01 \cdot 255)^2 = 6.5025, \qquad C_2 = (0.03 \cdot 255)^2 = 58.5225$$

- **Özellikler:**
  - $\text{SSIM} \in [-1, 1]$ aralığındadır; özdeş görüntülerde kesinlikle **`1.0`** değerini alır.
  - Sadece tek bir skaler özet (`mean_ssim`) değil, bozulmanın sahnenin **neresinde** yoğunlaştığını gösteren bir **2B SSIM haritası (`ssim_map_2d`)** üretir.
  - Çok kanallı (BGR) görüntülerde her kanal için 2B SSIM haritası hesaplanıp ortalaması alınır.
- Kod karşılığı: `compute_ssim(img1, img2, ksize=11, sigma=1.5)`

---

## 3. Laplacian Varyansı ile Odak ve Bulanıklık (Blur) Skorlama

Referans bir görüntünün bulunmadığı gerçek zamanlı kamera akışlarında (**no-reference quality assessment**), bir karenin net mi yoksa odak dışı/hareket bulanıklığına mı maruz kaldığını ölçmek için **Laplacian Varyansı** yaygın ve hızlı bir yöntemdir.

Laplacian operatörü, görüntünün ikinci dereceden uzamsal türevlerinin toplamıdır:
$$\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$$

- Keskin kenarlarda ve ince dokularda yoğunluk eğimi hızla değiştiği için $|\nabla^2 I|$ yüksek genlikli pozitif ve negatif tepeler üretir; bu da yüksek varyans demektir.
- Bulanıklaştırma (defocus veya düşük geçiren filtreleme) yüksek uzamsal frekansları bastırarak tüm yanıtları sıfıra yaklaştırır ve varyansı düşürür:
  $$\text{BlurScore}(I) = \operatorname{Var}\!\left(\nabla^2 I_{\text{gray}}\right) = \frac{1}{N}\sum_{i}\left(L_i - \bar{L}\right)^2$$
- **Kullanım alanları:** Otomatik odaklama (autofocus) tepe noktası arama, video akışlarından en net kareyi seçme (lucky imaging / frame selection) ve OCR öncesi belge kalitesi doğrulama.
- **Sınır:** Sahnenin kendisi düz/dokusuz ise (ör. mavi gökyüzü) net bir görüntüde bile Laplacian varyansı düşük çıkabilir; bu yüzden aynı sahne veya benzer içerik sınıfı içinde karşılaştırma yapmak gerekir.
- Kod karşılığı: `compute_blur_score_laplacian(image)`

---

## 4. Segmentasyon Metrikleri: IoU, Dice (F1) ve Piksel Doğruluğu Tuzağı

İkili (binary) segmentasyon maskelerinde tahmin $P = (\hat{M} > 0)$ ve yer gerçeği $G = (M > 0)$ karşılaştırıldığında dört piksel kümesi oluşur:
- **$TP$ (True Positive):** Hem tahminde hem GT'de ön plan olan pikseller ($P \cap G$).
- **$FP$ (False Positive):** Tahminde ön plan, GT'de arka plan olan pikseller ($P \setminus G$).
- **$FN$ (False Negative):** GT'de ön plan, tahminde arka plan olan pikseller ($G \setminus P$).
- **$TN$ (True Negative):** Her ikisinde de arka plan olan pikseller.

### 4.1 Temel Metrikler
$$\text{Pixel Accuracy} = \frac{TP + TN}{TP + FP + FN + TN}$$
$$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}$$
$$\text{IoU (Jaccard)} = \frac{|P \cap G|}{|P \cup G|} = \frac{TP}{TP + FP + FN}$$
$$\text{Dice (F1)} = \frac{2|P \cap G|}{|P| + |G|} = \frac{2TP}{2TP + FP + FN} = \frac{2 \cdot \text{IoU}}{1 + \text{IoU}}$$

### 4.2 Piksel Doğruluğu (Pixel Accuracy) Neden Tehlikelidir?
Tıbbi görüntüleme, yol şeridi tespiti veya küçük kusur segmentasyonu gibi problemlerde ön plan pikselleri görüntünün yalnızca %1–5'ini kaplayabilir. Her piksele "arka plan" (`0`) diyen tamamen işlevsiz bir model bile **%95–99 Pixel Accuracy** elde eder; buna karşılık $\text{IoU} = 0$ ve $\text{Dice} = 0$ olduğu için örtüşme tabanlı metrikler başarısızlığı gizlemez.

### 4.3 Boş Maske Kenar Durumu (Edge Case)
Hem tahmin maskesi hem de GT maskesi tamamen boşsa ($TP + FP + FN = 0$), sıfıra bölme hatası oluşur; standart sözleşme gereği model "hiçbir nesne yokken hiçbir şey tahmin etmediği" için $\text{IoU} = 1.0$, $\text{Dice} = 1.0$, $\text{Precision} = 1.0$ ve $\text{Recall} = 1.0$ döndürülür.
- Kod karşılığı: `compute_mask_iou_and_dice(pred_mask, gt_mask)`

---

## 5. Nesne Tespiti Değerlendirmesi: Precision–Recall Eğrisi, AP ve mAP

Sınırlayıcı kutular `(x, y, w, h)` biçiminde verildiğinde değerlendirme üç aşamada yapılır:

### 5.1 Kutu IoU ve Güven Sıralamasıyla 1'e 1 Eşleme
1. Tüm tahmin kutuları güven skorlarına ($s_i$) göre **azalan sırada** dizilir.
2. Her tahmin kutusu için GT kutularıyla olan $\text{IoU} = \frac{\text{Kesişim Alanı}}{\text{Birleşim Alanı}}$ hesaplanır.
3. En yüksek IoU'ya sahip GT kutusu eşik değerinin üzerindeyse ($\text{IoU} \ge \tau$, örn. $\tau = 0.50$) **ve daha önce yüksek skorlu bir tahminle eşlenmemişse** tahmin **TP**, aksi hâlde **FP** olarak işaretlenir. (Aynı nesneye düşen ikinci/çift tahminler **duplicate FP** sayılır; bu da NMS'in neden kritik olduğunu gösterir.)

### 5.2 Precision–Recall Eğrisi ve Monotonik Zarf ile AP
Sıralı tahminler boyunca kümülatif Precision $P(k)$ ve Recall $R(k)$ hesaplanır:
$$P(k) = \frac{\sum_{i=1}^{k} \text{TP}_i}{k}, \qquad R(k) = \frac{\sum_{i=1}^{k} \text{TP}_i}{|\text{GT}|}$$

PASCAL VOC 2010+ ve MS COCO yaklaşımında eğrideki zikzakları gidermek için her Recall seviyesindeki **monotonik Precision zarfı** ($P_{\text{interp}}(r) = \max_{\tilde{r} \ge r} P(\tilde{r})$) alınır ve bu zarfın altında kalan alan (**AP — Average Precision**) integrallenir:
$$\text{AP} = \sum_{n} \left(R_n - R_{n-1}\right) P_{\text{interp}}(R_n)$$

### 5.3 AP vs mAP@[0.50:0.95]
- **mAP@0.50:** Tüm sınıfların $\tau = 0.50$ eşiğindeki AP ortalamasıdır; kabaca doğru yerelleştirmeyi ödüllendirir.
- **mAP@[0.50:0.95] (COCO):** $\tau \in \{0.50, 0.55, \dots, 0.95\}$ (10 farklı IoU eşiği) üzerinden hesaplanan AP ortalamasıdır; kutu sınırlarını milimetrik oturtabilen dedektörleri ödüllendirir.
- Kod karşılığı: `compute_average_precision(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5)`

---

## 6. 8×8 Blok DCT (JPEG Benzeri) Sıkıştırma ve Hız–Bozulma Dengesi

Kayıplı görüntü sıkıştırmanın temel taşı olan JPEG algoritması, doğal görüntülerin enerjisinin büyük kısmının **düşük uzamsal frekanslarda** toplanması ilkesinden yararlanır:

1. **Seviye Kaydırma (Level Shift):** $I_{\text{shifted}} = I - 128$ ile piksel değerleri $[-128, 127]$ aralığına taşınır (DC bileşeni ortalanır).
2. **8×8 Bloklara Bölme ve 2B DCT:** Görüntü boyutları $8$'in katına tamamlanır (edge padding) ve her $8 \times 8$ blok için:
   $$F(u, v) = \frac{1}{4}\alpha(u)\alpha(v)\sum_{x=0}^{7}\sum_{y=0}^{7} f(x,y) \cos\!\left(\frac{(2x+1)u\pi}{16}\right)\cos\!\left(\frac{(2y+1)v\pi}{16}\right)$$
   Burada $F(0, 0)$ bloğun ortalama parlaklığını taşıyan **DC katsayısı**, diğer $63$ eleman ise kenar ve doku ayrıntılarını taşıyan **AC katsayılarıdır**.
3. **Kuantizasyon (Kayıplı Adım):** İnsan gözü yüksek frekanslı değişimlere düşük frekanslara göre çok daha az duyarlıdır. Standart **ITU-T T.81 (Annex K.1)** parlaklık kuantizasyon matrisi $Q_0$, kalite faktörü $q \in [1, 100]$ ile ölçeklenir:
   $$\text{scale} = \begin{cases} 5000 / q, & q < 50 \\ 200 - 2q, & q \ge 50 \end{cases}, \qquad M_q = \operatorname{clip}\!\left(\left\lfloor \frac{Q_0 \cdot \text{scale} + 50}{100} \right\rfloor, 1, 255\right)$$
   Ardından bölme ve tam sayıya yuvarlama uygulanır:
   $$C_q(u, v) = \operatorname{round}\!\left(\frac{F(u, v)}{M_q(u, v)}\right)$$
   Yüksek frekans bölenleri büyük olduğundan çok sayıda AC katsayısı sıfırlanır; kalan **sıfır-olmayan katsayı oranı (`nonzero_ratio`)** sıkıştırma yoğunluğunu doğrudan belirler.
4. **Yeniden Oluşturma ve Artefaktlar:** $\hat{F} = C_q \cdot M_q$ ve $8 \times 8$ **IDCT** uygulanıp $+128$ eklenerek $[0, 255]$ aralığına kırpılır. Çok düşük $Q$ değerlerinde ($Q \le 15$) komşu $8 \times 8$ bloklar bağımsız kuantize edildiği için blok sınırlarında **blocking (ızgara) artefaktı**, keskin kenarlar çevresinde ise **ringing (Gibbs) dalgalanması** görülür.
- Kod karşılığı: `block_dct_compress(image, quality=50)`

---

## 7. Uygulamalı Notebooklar ve Modül Referansı

Bu dokümandaki tüm teoriyi gerçek görüntüler ve interaktif grafikler üzerinde adım adım deneyimlemek için aşağıdaki notebookları sırayla çalıştırın:

1. [`01_image_quality_psnr_ssim_dct.ipynb`](../notebooks/07_metrics_and_evaluation/01_image_quality_psnr_ssim_dct.ipynb) — Eşit MSE/PSNR altında algısal kalite farkı, 2B SSIM haritaları, odak kaçması (defocus) için Laplacian varyansı eğrisi ve 8×8 Blok DCT ile Hız–Bozulma (Rate–Distortion) analizi.
2. [`02_detection_segmentation_metrics_map.ipynb`](../notebooks/07_metrics_and_evaluation/02_detection_segmentation_metrics_map.ipynb) — Semantik segmentasyonda IoU vs Dice ve Pixel Accuracy tuzağı, TP/FP/FN hata haritaları, nesne tespitinde PR eğrisi, monotonik zarf ile AP ve COCO tarzı `mAP@[0.50:0.95]`.

Çekirdek API: [`src/metrics.py`](../src/metrics.py)
