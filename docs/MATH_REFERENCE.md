# VisionMaster Matematiksel Referans Kılavuzu

Bu doküman, VisionMaster çekirdek modüllerinin (`00 Camera Tech` → `07 Metrics & Evaluation`) arkasındaki temel matematiksel modelleri özetler.

---

## 1. İğne Deliği Kamera Projeksiyonu (Pinhole Projection)

3 boyutlu kamera koordinatlarındaki bir nokta $\mathbf{P}_c = [X, Y, Z]^T$ ($Z > 0$), içsel kamera matrisi $\mathbf{K}$ aracılığıyla 2 boyutlu piksel düzlemine $\mathbf{p} = [u, v, 1]^T$ olarak iz düşürülür:

$$
\mathbf{K} = \begin{bmatrix}
f_x & s & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{bmatrix}
$$

Homojen projeksiyon denklemi (dışsal dönüş $R$ ve öteleme $\mathbf{t}$ ile):

$$
\lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{K} \begin{bmatrix} R & \mathbf{t} \end{bmatrix} \begin{bmatrix} X_w \\ Y_w \\ Z_w \\ 1 \end{bmatrix}, \qquad u = f_x \frac{X}{Z} + c_x, \quad v = f_y \frac{Y}{Z} + c_y
$$

Yatay ve dikey görüş açıları (Field of View, FoV) sensör genişliği $W$ ve yüksekliği $H$ cinsinden:

$$
\mathrm{FoV}_x = 2 \arctan\!\left(\frac{W}{2 f_x}\right), \qquad \mathrm{FoV}_y = 2 \arctan\!\left(\frac{H}{2 f_y}\right)
$$

---

## 2. İnce Mercek Denklemi ve Alan Derinliği (Thin Lens & DoF)

Odak uzaklığı $f$, nesne mesafesi $d_o$ ve görüntü düzlemi mesafesi $d_i$ arasındaki ince mercek ilişkisi:

$$
\frac{1}{f} = \frac{1}{d_o} + \frac{1}{d_i} \implies d_i = \frac{f \, d_o}{d_o - f} \quad (d_o > f)
$$

Diyafram sayısı $N = f / D$ ve kabul edilebilir bulanıklık çemberi çapı (Circle of Confusion) $c$ için hiperfokal mesafe $H$:

$$
H = \frac{f^2}{N \, c} + f
$$

Yakın odak sınırı $D_{\text{near}}$, uzak odak sınırı $D_{\text{far}}$ ve toplam alan derinliği $\mathrm{DoF}$:

$$
D_{\text{near}} = \frac{d_o (H - f)}{H + d_o - 2f}, \qquad D_{\text{far}} = \frac{d_o (H - f)}{H - d_o} \quad (d_o < H), \qquad \mathrm{DoF} = D_{\text{far}} - D_{\text{near}}
$$

---

## 3. Brown–Conrady Lens Distorsiyon Modeli

Normalize edilmiş görüntü düzlemi koordinatları $(x, y) = (X/Z, Y/Z)$ ve radyal uzaklık karesi $r^2 = x^2 + y^2$ için radyal ($k_1, k_2, k_3$) ve teğetsel ($p_1, p_2$) bozulma denklemleri:

$$
x_{\text{dist}} = x \left(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\right) + \left[2 p_1 x y + p_2 (r^2 + 2 x^2)\right]
$$

$$
y_{\text{dist}} = y \left(1 + k_1 r^2 + k_2 r^4 + k_3 r^6\right) + \left[p_1 (r^2 + 2 y^2) + 2 p_2 x y\right]
$$

Piksel koordinatlarına dönüşüm:

$$
u_{\text{dist}} = f_x \, x_{\text{dist}} + c_x, \qquad v_{\text{dist}} = f_y \, y_{\text{dist}} + c_y
$$

---

## 4. 2B Konvolüsyon ve Gauss Çekirdeği

### 4.1 Ayrık 2B Konvolüsyon
$I$ görüntüsü ile $(2a+1) \times (2b+1)$ boyutlu $K$ çekirdeğinin konvolüsyonu:

$$
(I * K)(x, y) = \sum_{i=-a}^{a} \sum_{j=-b}^{b} I(x - i, y - j) \, K(i, j)
$$

*(Not: Çapraz korelasyonda indeksler $I(x+i, y+j)$ biçimindedir; simetrik çekirdeklerde her iki işlem özdeştir.)*

### 4.2 2B Gauss Çekirdeği (Gaussian Kernel)
Standart sapması $\sigma > 0$ olan normalize 2B Gauss çekirdeği:

$$
G_\sigma(x, y) = \frac{1}{Z} \exp\!\left(-\frac{x^2 + y^2}{2 \sigma^2}\right), \qquad Z = \sum_{u=-k}^{k} \sum_{v=-k}^{k} \exp\!\left(-\frac{u^2 + v^2}{2 \sigma^2}\right)
$$

---

## 5. 2B Ayrık Fourier Dönüşümü (2D DFT)

$M \times N$ boyutlu $f(x, y)$ görüntüsünün 2B Ayrık Fourier Dönüşümü ve ters dönüşümü:

$$
F(u, v) = \sum_{x=0}^{M-1} \sum_{y=0}^{N-1} f(x, y) \, e^{-j 2\pi \left(\frac{u x}{M} + \frac{v y}{N}\right)}
$$

$$
f(x, y) = \frac{1}{M N} \sum_{u=0}^{M-1} \sum_{v=0}^{N-1} F(u, v) \, e^{j 2\pi \left(\frac{u x}{M} + \frac{v y}{N}\right)}
$$

Görselleştirme için logaritmik genlik spektrumu (merkezlenmiş $F_{\text{shift}}$ ile):

$$
S(u, v) = \log\!\left(1 + \lvert F_{\text{shift}}(u, v) \rvert\right)
$$

Frekans alanında alçak/yüksek geçiren filtreleme:

$$
g(x, y) = \operatorname{Re}\!\left(\mathcal{F}^{-1}\{H(u, v) \cdot F(u, v)\}\right)
$$

---

## 6. Sobel Gradyanları ve Harris Köşe Tespiti

### 6.1 Sobel Operatörleri
Yatay ve dikey yönsel türev yaklaşımları:

$$
\mathbf{G}_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix} * I, \qquad
\mathbf{G}_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix} * I
$$

Gradyan büyüklüğü ve yönelimi:

$$
\lvert \nabla I \rvert = \sqrt{G_x^2 + G_y^2}, \qquad \theta = \operatorname{atan2}(G_y, G_x)
$$

### 6.2 Harris Köşe Yanıtı
$w(x, y)$ penceresi üzerinden kurulan yapı tensörü (Structure Tensor) $\mathbf{M}$:

$$
\mathbf{M} = \sum_{x, y} w(x, y) \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}
$$

Özdeğerlere ($\lambda_1, \lambda_2$) doğrudan ayrıştırma yapmadan köşe yanıt fonksiyonu ($k \in [0.04, 0.06]$):

$$
R = \det(\mathbf{M}) - k \left(\operatorname{trace}(\mathbf{M})\right)^2 = \lambda_1 \lambda_2 - k (\lambda_1 + \lambda_2)^2
$$

---

## 7. Eşikleme: Otsu ve Niblack

### 7.1 Otsu Yöntemi (Global)
$t$ eşik değeri ile iki sınıfa ($C_0$: $[0, t]$, $C_1$: $[t+1, L-1]$) ayrılan histogramda sınıflar-arası varyansı maksimize eden optimal eşik $t^*$:

$$
\sigma_B^2(t) = \omega_0(t) \, \omega_1(t) \left[\mu_0(t) - \mu_1(t)\right]^2, \qquad t^* = \arg\max_{0 \le t < L} \sigma_B^2(t)
$$

### 7.2 Niblack Yöntemi (Yerel Adaptif)
Her $(x, y)$ pikseli etrafındaki $w \times w$ komşuluktaki yerel ortalama $\mu(x, y)$ ve yerel standart sapma $\sigma(x, y)$ ile:

$$
T_{\text{Niblack}}(x, y) = \mu(x, y) + k \cdot \sigma(x, y)
$$

*(Tipik olarak $k < 0$, örneğin $k = -0.2$ seçilir.)*

---

## 8. Nesne Tespiti: IoU ve Non-Maximum Suppression (NMS)

### 8.1 Intersection over Union (IoU)
İki sınırlayıcı kutu $B_1$ ve $B_2$ arasındaki örtüşme oranı:

$$
\operatorname{IoU}(B_1, B_2) = \frac{\operatorname{Area}(B_1 \cap B_2)}{\operatorname{Area}(B_1 \cup B_2)} = \frac{\operatorname{Area}(B_1 \cap B_2)}{\operatorname{Area}(B_1) + \operatorname{Area}(B_2) - \operatorname{Area}(B_1 \cap B_2)}
$$

### 8.2 Non-Maximum Suppression (NMS)
Kutular güven skorlarına göre azalan sırada dizilir. En yüksek skorlu kutu $B^*$ seçilir ve aşağıdaki koşulu sağlayan tüm aday kutular $B_i$ elenir:

$$
\operatorname{IoU}(B^*, B_i) > \tau_{\text{NMS}}
$$

İşlem aday kümesi boşalana kadar yinelenir.

---

## 9. Optik Vinyetleme ($\cos^4 \theta$ Yasası) ve Düz Alan Kalibrasyonu

İdeal ince mercek sistemlerinde optik eksenden $\theta$ açısıyla gelen ışınların görüntü düzlemindeki göreli aydınlatma düşüşü (Natural Vignetting), **$\cos^4 \theta$ yasası** ile modellenir:

$$
I(r) = I_0 \cdot \cos^4 \theta, \qquad \theta = \arctan\!\left(\frac{r}{f}\right)
$$

Burada $r = \sqrt{(u - c_x)^2 + (v - c_y)^2}$ görüntü merkezinden piksel uzaklığı, $f$ ise odak uzaklığıdır. Düz alan düzeltmesi (Flat-Field Correction), karanlık akım $D$ ve referans düz alan görüntüsü $F$ kullanılarak pikselleri normalize eder:

$$
I_{\text{corr}}(x, y) = \frac{I_{\text{raw}}(x, y) - D(x, y)}{F(x, y) - D(x, y)} \cdot \overline{(F - D)}
$$

---

## 10. Hareket Bulanıklığı ve Wiener Dekonvolüsyonu

Doğrusal hareket bulanıklığı, temiz görüntü $f(x, y)$ ile nokta yayılma fonksiyonunun (PSF) $h(x, y)$ konvolüsyonu ve eklemeli gürültü $n(x, y)$ ile oluşur:

$$
g(x, y) = (h * f)(x, y) + n(x, y) \iff G(u, v) = H(u, v) F(u, v) + N(u, v)
$$

Basit ters filtreleme ($G / H$) sıfıra yakın frekanslarda gürültüyü patlatır. **Wiener dekonvolüsyonu**, ortalama karesel hatayı (MSE) en aza indiren düzenlileştirilmiş frekans alanı kestiricisidir:

$$
\hat{F}(u, v) = \left[ \frac{H^*(u, v)}{\lvert H(u, v) \rvert^2 + K} \right] G(u, v), \qquad K \approx \frac{S_n(u, v)}{S_f(u, v)}
$$

Burada $H^*$ karmaşık eşleniği, $K$ ise gürültü-sinyal güç oranı parametresini (NSR) temsil eder.

---

## 11. Eğik Kenar MTF ve MTF50 Keskinlik Ölçütü

Modülasyon Transfer Fonksiyonu (MTF), bir optik sistemin uzamsal frekans $f_s$ (cycles/pixel) bazında kontrastı ne ölçüde koruduğunu ölçer. Eğik kenar (Slanted-Edge) yönteminde:

1. Kenara dik örneklemeden **Kenar Yayılma Fonksiyonu** $\mathrm{ESF}(x)$ elde edilir.
2. Türev alınarak **Çizgi Yayılma Fonksiyonu** $\mathrm{LSF}(x) = \frac{d}{dx}\mathrm{ESF}(x)$ hesaplanır.
3. $\mathrm{LSF}$'nin normalize Fourier genliği MTF eğrisini verir:

$$
\mathrm{MTF}(f_s) = \frac{\lvert \mathcal{F}\{\mathrm{LSF}(x)\} \rvert}{\lvert \mathcal{F}\{\mathrm{LSF}(x)\} \rvert_{f_s = 0}}
$$

**$\mathrm{MTF50}$**, modülasyon kontrastının $\%50$'ye ($\mathrm{MTF}(f_{50}) = 0.5$) düştüğü uzamsal frekanstır ve lens/sensör keskinliğinin standart nicel ölçütüdür.

---

## 12. Homografi ve Epipolar Geometri

### 12.1 2B Projektif Homografi
Aynı düzlem üzerindeki veya saf kamera dönüşü altındaki iki görünümün homojen piksel noktaları $\mathbf{x} = [u, v, 1]^T$ ve $\mathbf{x}' = [u', v', 1]^T$, $3 \times 3$ boyutlu bir $\mathbf{H}$ homografi matrisi ile ilişkilidir (8 serbestlik derecesi, en az 4 nokta çifti):

$$
\lambda \, \mathbf{x}' = \mathbf{H} \mathbf{x}, \qquad \mathbf{H} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix}
$$

### 12.2 Epipolar Kısıt: Temel ($\mathbf{F}$) ve Özsel ($\mathbf{E}$) Matrisler
İki kamera görünümü arasındaki eşleşen piksel noktaları $\mathbf{x}, \mathbf{x}'$ ile kalibre edilmiş normalize ışınlar $\hat{\mathbf{x}} = \mathbf{K}^{-1}\mathbf{x}$ aşağıdaki epipolar kısıtları sağlar:

$$
{\mathbf{x}'}^T \mathbf{F} \mathbf{x} = 0, \qquad {\hat{\mathbf{x}}'}{}^T \mathbf{E} \hat{\mathbf{x}} = 0
$$

Özsel matris $\mathbf{E}$, kameralar arası bağıl dönüş $\mathbf{R}$ ve öteleme $\mathbf{t}$ (çarpım matrisi $[\mathbf{t}]_\times$) cinsinden ifade edilir ve içsel matrislerle $\mathbf{F}$'ye bağlanır:

$$
\mathbf{E} = [\mathbf{t}]_\times \mathbf{R}, \qquad \mathbf{F} = {\mathbf{K}'}^{-T} \mathbf{E} \mathbf{K}^{-1}
$$

---

## 13. Stereo Üçgenleme (Stereo Triangulation)

Paralel optik eksenlere (rektifiye edilmiş) sahip, odak uzaklığı $f$ (piksel) ve kameralar arası taban mesafesi (baseline) $B$ olan bir stereo çiftte, sol ve sağ görüntülerdeki yatay kayma (**disparite**) $d = x_L - x_R > 0$ olmak üzere sahne derinliği $Z$:

$$
Z = \frac{f \cdot B}{d}
$$

Bu ilişki benzer üçgenlerden türetilir; yakın nesneler büyük dispariteye sahipken uzak nesnelerde $d \to 0$ olur ve derinlik çözünürlüğü $\lvert \Delta Z \rvert \propto Z^2 / (f B)$ oranında azalır.

---

## 14. Optik Akış (Optical Flow) ve Parlaklık Sabitliği

Optik akış, ardışık iki kare arasındaki görünen piksel hareket alanını $\mathbf{v} = (u, v) = (\frac{dx}{dt}, \frac{dy}{dt})$ kestirir. **Parlaklık Sabitliği Varsayımı** (Brightness Constancy):

$$
I(x + dx, y + dy, t + dt) = I(x, y, t)
$$

Birinci mertebeden Taylor açılımı ile **Optik Akış Kısıt Denklemi** elde edilir:

$$
I_x u + I_y v + I_t = 0 \quad \Longleftrightarrow \quad \nabla I \cdot \mathbf{v} + I_t = 0
$$

Tek bir pikselde iki bilinmeyen $(u, v)$ olduğu için **Açıklık Problemi (Aperture Problem)** doğar. Lucas–Kanade yöntemi bunu yerel $W$ penceresi içinde sabit akış varsayarak en küçük kareler çözümüyle aşar:

$$
\begin{bmatrix} u \\ v \end{bmatrix} = -\left(\sum_{W} \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}\right)^{-1} \sum_{W} \begin{bmatrix} I_x I_t \\ I_y I_t \end{bmatrix}
$$

---

## 15. Kalman Filtresi (Durum Kestirimi ve İzleme)

Doğrusal dinamik sistemin $k$ anındaki durum vektörü $\mathbf{x}_k$ (örn. $[x, y, v_x, v_y]^T$) ve ölçüm vektörü $\mathbf{z}_k$ için durum uzayı modeli:

$$
\mathbf{x}_k = \mathbf{F}\mathbf{x}_{k-1} + \mathbf{w}_k, \quad \mathbf{w}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}), \qquad
\mathbf{z}_k = \mathbf{H}\mathbf{x}_k + \mathbf{v}_k, \quad \mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{R})
$$

**1. Öngörü (Predict) Adımı:**

$$
\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}\hat{\mathbf{x}}_{k-1|k-1}, \qquad
\mathbf{P}_{k|k-1} = \mathbf{F}\mathbf{P}_{k-1|k-1}\mathbf{F}^T + \mathbf{Q}
$$

**2. Güncelleme (Update) Adımı:**

$$
\mathbf{K}_k = \mathbf{P}_{k|k-1}\mathbf{H}^T \left(\mathbf{H}\mathbf{P}_{k|k-1}\mathbf{H}^T + \mathbf{R}\right)^{-1}
$$

$$
\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k \left(\mathbf{z}_k - \mathbf{H}\hat{\mathbf{x}}_{k|k-1}\right), \qquad
\mathbf{P}_{k|k} = \left(\mathbf{I} - \mathbf{K}_k\mathbf{H}\right)\mathbf{P}_{k|k-1}
$$

---

## 16. Görüntü Kalite Metrikleri: PSNR ve SSIM

### 16.1 MSE ve PSNR
Dinamik aralığı $L$ (8-bit için $L = 255$) olan $M \times N$ boyutlu $I$ ve $\hat{I}$ görüntüleri için Ortalama Karesel Hata ($\mathrm{MSE}$) ve Tepe Sinyal-Gürültü Oranı ($\mathrm{PSNR}$):

$$
\mathrm{MSE} = \frac{1}{MN} \sum_{x=0}^{M-1} \sum_{y=0}^{N-1} \left[I(x,y) - \hat{I}(x,y)\right]^2, \qquad
\mathrm{PSNR} = 10 \log_{10}\!\left(\frac{L^2}{\mathrm{MSE}}\right) \;\text{dB}
$$

### 16.2 Yapısal Benzerlik İndeksi (SSIM)
İnsan görsel algısına daha yakın olan SSIM; parlaklık, kontrast ve yapı bileşenlerini yerel ortalama ($\mu_x, \mu_y$), standart sapma ($\sigma_x, \sigma_y$) ve kovaryans ($\sigma_{xy}$) üzerinden birleştirir:

$$
\mathrm{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}
$$

Burada $C_1 = (k_1 L)^2$ ve $C_2 = (k_2 L)^2$ ($k_1 = 0.01, k_2 = 0.03$) sayısal kararlılık sabitleridir.

---

## 17. 2B Ayrık Kosinüs Dönüşümü (2D DCT)

JPEG gibi sıkıştırma standartlarının temelini oluşturan $N \times N$ blok ($N = 8$) için ortonormal 2B Tip-II Ayrık Kosinüs Dönüşümü:

$$
C(u, v) = \alpha(u)\alpha(v) \sum_{x=0}^{N-1} \sum_{y=0}^{N-1} f(x, y) \cos\!\left[\frac{\pi (2x + 1) u}{2N}\right] \cos\!\left[\frac{\pi (2y + 1) v}{2N}\right]
$$

Burada normalizasyon katsayıları $\alpha(0) = \sqrt{\frac{1}{N}}$ ve $u > 0$ için $\alpha(u) = \sqrt{\frac{2}{N}}$ biçimindedir. Enerji düşük frekanslı $(u, v)$ katsayılarında yoğunlaştığından yüksek frekansların kuantizasyonu/sıfırlanması yüksek sıkıştırma sağlar.
