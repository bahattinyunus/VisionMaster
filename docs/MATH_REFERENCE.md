# VisionMaster Matematiksel Referans Kılavuzu

Bu doküman, VisionMaster çekirdek modüllerinin (`00 Camera Tech` → `05 AI Forge`) arkasındaki temel matematiksel modelleri özetler.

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
