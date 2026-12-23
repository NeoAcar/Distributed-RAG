# Boyut-Bölünmüş (Dimension-Split) Dağıtık K-Means Tasarımı

Bu doküman, embedding vektörlerinin **halihazırda `W` worker'a boyut bazlı (`X_w ∈ R^{N × (D/W)}`) dağılmış** olduğu bir kümede, satır-bazlı (row-oriented) bir kopyaya ve atama sonrası dev vektör shuffle'ına (`~11.88 GB`) ihtiyaç duymadan **doğrudan dağıtık K-Means eğitimi (Fit) ve küme ataması (Assign)** yapmaya yönelik iki ana yöntemi (**Yöntem A** ve **Yöntem B — B1 & B2**) ayrıntılandırır.

Referans iş yükü: `N = 8,841,823` birim-normalize doküman, `D = 384`, `W = 8` worker (`D/W = 48` boyut/worker, ortogonal rotasyon uygulanmış), `C = 1,024` küme, Fit örneklemi `n = 131,072` (`12` Lloyd iterasyonu).

---

## 0. Neden Buna İhtiyaç Var? (Satır-Bazlı IVF ile Temel Fark)

| Aşama | Klasik Satır-Bazlı IVF (Spark + LPT) | Boyut-Bölünmüş (Dim-Split) K-Means |
|---|---|---|
| **M-Step (Centroid güncelleme)** | Her worker `C × D` kısmi toplam yollar (`1.57 MB × W` all-reduce + broadcast) | **Her worker kendi `D/W` boyutunu %100 lokal ortalar (`0 B` vektör trafiği!)** |
| **E-Step (Cluster atama)** | Her worker `1.57 MB` centroid alır, lokal atar (`0 B` mesafe trafiği) | Kısmi uzaklıklar `W` worker'a bölünmüştür → **ana mühendislik problemi burası!** |
| **Atama sonrası vektör shuffle** | **`((W-1)/W) · 4ND ≈ 11.88 GB`** zorunlu satır shuffle | **`0 B` vektör shuffle** (her worker kendi `1.70 GB`'ını lokal sıralar; sadece `17 MB` `assign.u16` gider) |
| **Re-clustering (Drift yenileme)** | Yine **`~11.88 GB`** satır shuffle | Yine **`0 B`** vektör shuffle |

---

## 1. Ortak Temel: `0 Bayt` Vektör Trafikli M-Step & Spherical Normalizasyon

Her iterasyon sonunda koordinatör küme atama vektörünü `a[0..n-1]` (`uint16`, `131k` için sadece `262 KB`; `8.84M` için `17.7 MB`) worker'lara yayınlar.

1. **Lokal Centroid Ortalaması (`O(n · D/W)` — tam `W×` paralel):**
   Her worker `w ∈ {0..W-1}`, kendi boyut dilimindeki centroid matrisini `M_w ∈ R^{C × (D/W)}` **hiçbir ağ iletişimi olmadan** lokal olarak günceller:
   ```
   M_w[c] = (1 / count[c]) * sum_{i : a[i] == c} X_w[i]
   ```
   $$\mu_{c,w} = \frac{1}{|S_c|} \sum_{i \in S_c} x_{i,w}$$

2. **Spherical K-Means Normalizasyonu (Toplam `32 KB` / iterasyon):**
   Birim küre üzerinde çalışıyorsak her centroid'in tam normu `‖μ_c‖` gerekir:
   - Her worker kendi parça kare normunu `r_{c,w} = ‖μ_{c,w}‖²` hesaplayıp koordinatöre yollar (`C × 4 B = 4 KB` / worker).
   - Koordinatör `‖μ_c‖ = sqrt(Σ_w r_{c,w})` hesaplayıp `1 / ‖μ_c‖` ölçeklerini geri yayınlar (`4 KB`).
   - Her worker `M_w[c] *= inv_norm[c]` uygular.
   - **Toplam M-Step ağı:** `W × (4 KB + 4 KB) = 64 KB` / iterasyon — pratikte sıfır!

3. **E-Step'in Toplamsal Parçalanması (Öklid / Negatif Yarı-L2):**
   Birim vektörlerde `argmin_c ‖x_i − μ_c‖²` ile `argmax_c (−½‖x_i − μ_c‖²)` özdeştir ve boyutlar boyunca tam toplamsaldır:
   ```
   score(i, c) = sum_{w=0..W-1} s_w(i, c)
   s_w(i, c)   = dot(x_{i,w}, mu_{c,w}) - 0.5*||x_{i,w}||^2 - 0.5*||mu_{c,w}||^2
   ```
   $$s(i,c) = \sum_{w=1}^{W} \Bigl(x_{i,w}\cdot\mu_{c,w} - \tfrac{1}{2}\|x_{i,w}\|^2 - \tfrac{1}{2}\|\mu_{c,w}\|^2\Bigr)$$

   **Saf (naive) E-Step neden olmaz?** Her worker'ın tüm `N × C` kısmi skorunu göndermesi `8.84M × 1,024 × 4 B × 8 = 289.7 GB` (`fp16` ile bile `144.9 GB`) ağ trafiği yaratır. Aşağıdaki **Yöntem A** ve **Yöntem B** bu darboğazı iki farklı yoldan kırar.

---

## 2. Yöntem A — Düz (`C = 1,024`) Dim-Split K-Means (Top-`L_c` + Sansürlü Birleştirme)

Online aramada kullandığımız fikrin birebir aynısını **K-Means'in E-step'ine** uyguluyoruz: bir doküman için `1,024` centroid'in tamamını değil, her worker'da yalnızca **en yakın `L_c` centroid adayını** gönderiyoruz.

### İş Akışı (Bloklu / Pipelined, ör. `B = 4,096` dokümanlık bloklar)
1. **Lokal GEMM (`W×` paralel):** Her worker `w`, `B` dokümanlık bloğu kendi centroid dilimiyle tek matris çarpımında puanlar:
   `S_w = X_w[block] @ M_w^T − half_x_w − half_mu_w` (`4,096 × 48` × `48 × 1,024`).
2. **Lokal Top-`L_c` Seçimi:** Her satır `i` için en büyük `L_c` skora sahip `(cid: u16, score: f16)` çifti seçilir (`4 · L_c` bayt/doküman/worker; ör. `L_c = 8` → `32 B`, `L_c = 16` → `64 B`).
3. **Koordinatör Birleştirmesi — İki Alt Varyant:**

#### Varyant A1 — Tek-Tur Yaklaşık (`distance_censored`, En Hızlı)
- Koordinatör her doküman `i` için `W` worker'dan gelen en fazla `W · L_c` adayın birleşimini alır.
- Bir centroid `c`, bazı worker'larda ilk `L_c`'ye giremediyse eksik skorları o worker'ın `L_c`. sıradaki cutoff değeri üzerinden **sansürlü normal / Mills-ratio (`distance_censored`)** ile kestirir.
- En yüksek tahmini skoru alan `a[i] = argmax_c` seçilir.
- **Doğruluk beklentisi:** Ortogonal rotasyon + negatif yarı-L2 ile `L_c = 8..16` (yani `1,024` centroid'in `%0.8–1.6`'sı) kullanıldığında gerçek en yakın centroid çok yüksek olasılıkla (`~%97–99+`) aday birleşimine girer; IVF zaten sorguda `64` komşu küme taradığı için `%1–2` sınır kayması retrieval Recall@10'u neredeyse hiç etkilemez.

#### Varyant A2 — İki-Tur `%100 Exact` Sertifikalı (Fagin-Benzeri Kesin Garanti)
Offline indeks inşasında (özellikle `Assign` veya son Fit iterasyonlarında) **sıfır yaklaşım hatası** istiyorsak:
1. **1. Tur sonunda üst-sınır (Upper Bound) sertifikası:**
   Her doküman `i` için:
   - Tüm `W` worker'da birden görünen (tam skorlu) en iyi centroid'in kesin skoru `T_i` olsun.
   - Eksik worker'ı olan bir aday centroid `c` için kesin üst sınır:
     ```
     UB(i, c) = sum_{w in obs(c)} s_w(i, c) + sum_{w not in obs(c)} cutoff_w(i)
     ```
   - Hiçbir worker'da görünmemiş tüm centroid'ler için kesin üst sınır: `UB_unseen(i) = sum_w cutoff_w(i)`.
   - **Sertifika koşulu:** Eğer `T_i > max(UB_unseen(i), max_{c != c*} UB(i, c))` ise `c*` **matematiksel olarak %100 kesin en yakın centroid'dir!** → 2. tura hiç girmez!
2. **2. Tur (yalnızca kararsız dokümanlar için toplu eksikleri isteme):**
   - Sertifikayı geçemeyen dokümanlar (`α` oranı) ve onların `UB(i, c) >= T_i` olan dar aday seti toplanır.
   - Koordinatör ilgili worker'lara blok halinde `(doc_idx, cid)` listesi yollar; worker'lar doğrudan `s_w(doc_idx, cid)` değerlerini tek pakette döner.
   - Eğer bir dokümanda `UB_unseen(i) >= T_i` kalmışsa (nadir), o doküman için `L_c` büyütülerek (ör. `2·L_c` veya tam tarama) kesin sonuca ulaşılır.
   - **Sonuç:** Düz `C = 1,024` K-Means ile **bitine kadar %100 exact aynı etiketler (`assign.u16`)**, ama `289 GB` yerine yalnızca birkaç GB ağ trafiği!

### Yöntem A — Maliyet & Scaling Law Özeti (`W = 8, C = 1,024`, `fp16` skor + `u16` ID)
- **Doküman başına 1. tur ağ yükü (tüm worker'lar toplamı):**
  `B_E1 = 4 · W · L_c` bayt/doküman.
  - `L_c = 8`: `256 B/doküman` → `131k` Fit'te **33.6 MB/iter** (12 iter = **403 MB**); `8.84M` Assign'da **2.26 GB toplam** (IVF'nin `11.88 GB` zorunlu shuffle'ının **beşte biri!**).
  - `L_c = 16`: `512 B/doküman` → `131k` Fit'te **67.1 MB/iter**; `8.84M` Assign'da **4.53 GB toplam** (hâlâ IVF shuffle'ının `2.6×` altında!).
- **Artılar:**
  - Online sorgu katmanıyla birebir aynı düz (`flat 1,024`) IVF yapısını üretir → hiyerarşik sınır kaybı yok.
  - A1 tek turda aşırı hızlı; A2 tam exact garanti verir.
- **Eksiler / Riskler:**
  - `W` çok büyüdüğünde (`D/W` küçüldüğünde) 1. turdaki sertifika oranı düşer, A2'de 2. tur büyüyebilir.
  - Koordinatör tarafında `N` doküman için merge/sertifika CPU maliyeti vardır (blok bazlı paralel `rayon` ile koordinatörde 8 çekirdekte kolayca paralel işlenir).

---

## 3. Yöntem B — Hiyerarşik `C_1 × C_2` (`32 × 32`) Dim-Split K-Means

`1,024` centroid'i tek seferde puanlamak yerine **2 seviyeli ağaç** (`C_1 = 32` kaba küme × her birinin içinde `C_2 = 32` ince küme = `1,024` yaprak) kuruyoruz.

**Neden Dim-Split için doğal olarak mükemmel?**
Her seviyede yalnızca **`32` centroid** vardır! Bir dokümanın `32` centroid'in **TAMAMINA** olan kısmi uzaklığını `fp16` (`2 B`) ile göndermek yalnızca **`64 B/doküman/worker`** (`512 B/doküman` toplam) tutar!
- Yani **hiç `Top-L_c` kesimi, hiç sansürlü tahmin, hiç 2. tur olmadan** her iki seviyede de **%100 EXACT argmin** hesaplanır!
- Üstelik worker'da `Top-L` heap/sorting maliyeti **sıfırdır**; sadece düz `X_w @ M_w^T` (`B × 48` × `48 × 32`) çarpımı yapıp çıkan `B × 32` `fp16` matrisini doğrudan sokete basar!
- Koordinatördeki birleştirme de `HashMap` / Mills-ratio yerine sadece **8 tane `B × 32` diziyi SIMD ile element-wise toplama + `argmin`**'dir (mikrosaniye seviyesi!).

Yöntem B'nin **iki önemli mimari tercihi** vardır:

---

### Tercih B1 — Tam Hiyerarşik (`32 → 32` Build + `32 → 32` Hiyerarşik Routing)

1. **Seviye 1 (Kaba K-Means, `C_1 = 32`):**
   - `131k` örneklem üzerinde 12 iterasyon: her worker `131k × 32` `fp16` mesafeyi (`8.4 MB/worker`, toplam `67.1 MB/iter`) koordinatöre yollar → koordinatör toplar, kesin `a_1[i] ∈ 0..31` bulur, `uint8` (`131 KB`) geri yayınlar → worker'lar `0 B` M-step ile `32` kaba merkezi günceller.
   - Tüm `8.84M` doküman tek geçişte kaba kümelere atanır: toplam `8.84M × 64 B × 8 = 4.53 GB` ağ, `%100 exact` `a_1[0..N-1]` (`8.8 MB`).
2. **Seviye 2 (İnce K-Means, her kaba kümede `C_2 = 32`):**
   - Her kaba küme `g ∈ 0..31` kendi doküman alt-kümesi üzerinde (`~4,096` örnek / `~276k` tam doküman) bağımsız olarak `32` ince merkez eğitir.
   - Her doküman yalnızca kendi kaba kümesinin `32` ince merkeziyle çarpılır → yine tam `64 B/doküman/worker` (`67.1 MB/iter` Fit, `4.53 GB` tam Assign).
   - Toplam `8.84M` Assign ağı: `4.53 + 4.53 =` **`9.05 GB`** (`uint8` kuantalama ile `4.53 GB`), **`0 B` vektör shuffle**!
3. **Sorgu Routing (Hiyerarşik):**
   - Koordinatör sorguyu önce `32` kaba merkezle çarpıp en yakın `p_1` (ör. `p_1 = 4` veya `8`) kaba kümeyi seçer.
   - Sadece o `p_1` kaba kümenin `p_1 × 32` ince merkeziyle çarpıp en yakın `nprobe = 64` yaprağı seçer.
   - **Routing hesabı:** `32 + 8 × 32 = 288` dot product (düz `1,024`'e göre **3.6× daha hızlı routing!** — özellikle `C = 65,536` gibi çok büyük korpuslarda `256 + 8×256` dev avantaj sağlar!).
4. **Risk / Dezavantaj (Kaba Sınır Etkisi):**
   - Seviye 1'de iki kaba kümenin sınırına yakın düşen bir doküman, komşu kaba kümedeki daha yakın bir yaprak merkeze atanamaz (ağaç kilidi).
   - Aynı `nprobe = 64`'te düz K-Means'e göre `0.5–1.5` puan Recall/Overlap kaybı oluşabilir *(bu yüzden `p_1` yeterince geniş, ör. `8/32` tutulmalıdır)*.

---

### Tercih B2 — Hiyerarşik Build (`32 × 32`) + Sınır Cilası (`r`-Komşu Polish) + Düz (`1,024`) Global Routing

Tercih B1'in hız ve basitliğini koruyup **kaba sınır kaybını ortadan kaldıran** hibrit tasarım:

1. **Aşama 1 (Hızlı Exact Hiyerarşik Başlangıç — B1 ile aynı):**
   - `32` kaba + `32 × 32` ince K-Means ile `0 B` M-step ve %100 exact ağaç adımlarıyla çok hızlı şekilde `1,024` kaliteli yaprak merkezi (`M_w ∈ R^{1024 × 48}`) elde edilir.
2. **Aşama 2 (Sınır Cilası — `r`-Komşu Kaba Küme Polish, 1–2 İterasyon):**
   - `1,024` yaprak merkezi oluştuktan sonra, her doküman `i` yalnızca kendi kaba kümesinin `32` yaprağına değil, **kendi kaba kümesine en yakın `r` kaba kümenin (`r = 2` → `64` yaprak, `r = 3` → `96` yaprak)** tamamına karşı **%100 exact** puanlanır!
   - *(Koordinatör `32 × 32` kaba merkez mesafe matrisinden her kaba kümenin en yakın `r` komşusunu zaten biliyor; ekstra kaba sorgu bile gerekmez!)*
   - `r = 2` (`64` yaprak) için ağ maliyeti `64 × 2 B × 8 = 1,024 B/doküman` (`131k` Fit cilası sadece `134 MB/iter`, `8.84M` son Assign cilası `9.05 GB` — hâlâ IVF'nin `11.88 GB` vektör shuffle'ından küçük ve **`0 B` vektör shuffle!**).
   - Bu 1–2 cila adımı, Seviye 1 sınırında hapsolmuş tüm dokümanları gerçek en yakın komşu yaprağa geçirir → **küme kalitesi düz `1,024` K-Means ile pratikte birebir eşitlenir!**
3. **Aşama 3 (Düz Global Routing — Mevcut Serving ile %100 Uyumlu):**
   - Koordinatör `1,024` yaprak merkezini **düz global IVF** gibi tutar (`1.57 MB`, `0.16 ms` routing) ve sorgu anında hiçbir hiyerarşik kısıt olmadan en yakın `nprobe = 64` yaprağı seçer.
   - Yani **online serving motorumuz (`cloud_eval.rs`) tek satır değişmeden** çalışır!

---

## 4. Tüm Yöntemlerin Karşılaştırması (`N = 8.84M, D = 384, W = 8, C = 1,024`)

| Özellik | Satır-Bazlı Spark IVF | **Yöntem A1** *(Top-`L_c=8` Censored)* | **Yöntem A2** *(Top-`L_c=8` + 2-Tur Exact)* | **Tercih B1** *(`32×32` Tam Hiyerarşik)* | **Tercih B2** *(`32×32` + `r=2` Cila + Flat Route)* |
|---|---:|---:|---:|---:|---:|
| **M-Step vektör ağı** | `1.57 MB × W` / iter | **`0 B`** (`64 KB` norm) | **`0 B`** (`64 KB` norm) | **`0 B`** (`64 KB` norm) | **`0 B`** (`64 KB` norm) |
| **Fit ağı (`131k`, 12 iter)** | `~300 MB` | **`~403 MB`** | `~500–700 MB` | `~1.6 GB` *(2 seviye)* | `~1.9 GB` *(+2 cila iter)* |
| **Assign ağı (`8.84M`)** | `~17 MB` | **`2.26 GB`** | `~2.6–3.2 GB` | `9.05 GB` *(`4.5 GB` u8)* | `9.05 GB` *(son cila ile)* |
| **Post-Assign Vektör Shuffle** | **`11.88 GB`** *(zorunlu!)* | **`0 B`** | **`0 B`** | **`0 B`** | **`0 B`** |
| **Toplam Kurulum Ağı** | `~12.2 GB` | **`~2.7 GB` (`4.5×` az!)** | **`~3.5 GB` (`3.5×` az!)** | `~10.7 GB` | `~11.0 GB` |
| **Re-Clustering Ağı** | **`~12.2 GB`** | **`~2.7 GB`** | **`~3.5 GB`** | `~10.7 GB` | `~11.0 GB` |
| **E-Step Exactlığı** | `%100` exact | Yaklaşık (`~98–99%`) | **`%100` exact (flat)** | **`%100` exact (ağaç içi)** | **`%100` exact (`r`-komşu)** |
| **Serving Kalite Riski** | Referans (`54.3%`) | İhmal edilebilir (`<0.1` pt) | **`0.0` pt (birebir aynı!)** | Orta (`~0.5–1.5` pt sınır) | Çok düşük (`~0.0–0.2` pt) |
| **Koordinatör CPU Yükü** | Çok düşük | Orta (`distance_censored`) | Orta-yüksek (sertifika) | **Çok düşük (SIMD toplama)** | **Çok düşük (SIMD toplama)** |
| **Çok Büyük `C` (`65K+`) Ölçeği** | Centroid `100 MB` | `L_c` biraz büyür | 2. tur artabilir | **Mükemmel (`256 × 256`)** | **Mükemmel (`256 × 256`)** |

---

## 5. Mühendislik ve Makale Açısından Hangi Seçim Ne Zaman Kazanır?

1. **En düşük ağ + en yüksek hız (`C = 1,024–4,096` için):** **Yöntem A1 (`L_c = 8`)** — toplam kurulum trafiğini klasik IVF'nin `12.2 GB`'ından **`2.7 GB`'a (`4.5×` düşüş!)** indirir ve tek turda biter.
2. **Teorik olarak kurşun geçirmez `%100 exact` düz K-Means:** **Yöntem A2** — "yaklaşık indeks mi ürettiniz?" itirazını tamamen kapatır, düz IVF ile bitine kadar aynı `assign.u16`'yı `3.5×` daha az ağla üretir.
3. **Milyar ölçek (`N = 1B, C = 65,536`) ve en basit/hızlı koordinatör:** **Tercih B2 (`256 × 256` + `r = 2..3` komşu cilası)** — `Top-L` heap veya `HashMap` olmadan saf GEMM + SIMD toplama ile lineer ölçeklenir, kaba sınır kaybını cila adımıyla kapatır.

### İleride Yapılacak Deney / Ablasyon Planı (Makale / Devam Çalışması İçin)
1. **Doğruluk & Küme Kalitesi:** Aynı `131k` örneklem ve `8.84M` MS MARCO üzerinde `A1 (L_c = 4, 8, 16)`, `A2 (Exact 2-Tur)`, `B1 (32×32)` ve `B2 (32×32 + r=2,3 cila)` ile üretilen indekslerin `nprobe = 64` altında `Overlap@10`, `Recall@10` ve `MRR@10`'unu klasik düz Spark IVF ile karşılaştırmak.
2. **Ağ & Duvar Saati (Wall-Clock) Süresi (8 Worker VM):** Klasik Spark `Fit + Assign + 11.88 GB Shuffle` süresi ile Dim-Split `A1 / A2 / B1 / B2` (`0 B` vektör shuffle + lokal bucket sort) toplam süresini ölçmek.
3. **Sertifika Oranı vs `W`:** `A2`'de `W = 2, 4, 8, 16` ve `L_c = 8, 16, 32` için 1. turda kesin sertifikalanan doküman yüzdesini (`%`) ölçmek.
