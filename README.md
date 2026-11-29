# Belajar Matematika untuk Data Science

Pengerjaan submission kelas **Belajar Matematika untuk Data Science** dari Dicoding. Proyek ini menerapkan prinsip probabilitas dan statistika dalam tiga studi kasus:

1. **Distribusi probabilitas & algoritma Naive Bayes**: membuat data sintetis dengan metode *inverse transform sampling*, lalu mengklasifikasikan jenis burung dengan Naive Bayes yang dibangun dari nol.
2. **A/B testing sistem rekomendasi**: uji t dua sampel (Welch's t-test) untuk membandingkan rata-rata artikel yang dibaca.
3. **A/B testing software development**: perhitungan ukuran sampel dan uji z dua proporsi untuk membandingkan *conversion rate*.

Semua uji statistik diimplementasikan langsung dari rumusnya, tanpa fungsi siap pakai seperti `scipy.stats.ttest_ind`, `scipy.stats.ttest_rel`, `statsmodels.stats.proportion.proportions_ztest`, atau model dari scikit-learn.

## Struktur Berkas

```
├── soal-1-distribusi-dan-algoritma-naive-bayes.ipynb
├── soal-1-distribusi-dan-algoritma-naive-bayes.py
├── soal-2-sistem-rekomendasi-ab.ipynb
├── soal-2-sistem-rekomendasi-ab.py
├── soal-3-software-dev-ab.ipynb
├── soal-3-software-dev-ab.py
├── assets/                  # Grafik hasil notebook soal 1
└── README.md
```

Setiap soal tersedia dalam format notebook (`.ipynb`, lengkap dengan output) dan skrip Python (`.py`).

## Soal 1: Distribusi Probabilitas dan Algoritma Naive Bayes

### Segmen 1: Menghasilkan data acak

Data acak dibuat dengan prinsip bahwa jika $Y \sim U(0,1)$, maka $F^{-1}(Y)$ memiliki distribusi yang sama dengan $X$.

| Distribusi | Cara menghasilkan data |
|---|---|
| Uniform | `numpy.random.uniform(a, b, n)` |
| Gaussian | $x = \sigma\sqrt{2}\cdot\text{erf}^{-1}(2y-1)+\mu$ menggunakan `scipy.special.erfinv` |
| Binomial | *Generalized quantile function* `scipy.stats.binom.ppf` |

| Uniform | Gaussian | Binomial |
|---|---|---|
| ![Distribusi uniform](assets/distribusi-uniform.png) | ![Distribusi Gaussian](assets/distribusi-gaussian.png) | ![Distribusi binomial](assets/distribusi-binomial.png) |

### Segmen 2: Klasifikasi Naive Bayes

Data sintetis tiga jenis burung dibuat dengan empat fitur:

| Fitur | Distribusi | Fungsi likelihood |
|---|---|---|
| `wingspan_cm` | Gaussian | PDF Gaussian |
| `weight_g` | Gaussian | PDF Gaussian |
| `sing_days` | Binomial (jumlah hari berkicau dalam 30 hari) | PMF binomial |
| `beak_head_ratio` | Uniform | PDF uniform |

Tahapan klasifikasi:

1. Mengestimasi parameter setiap distribusi per kelas dari data training (70%).
2. Menghitung likelihood $P(x \mid C_i) = \prod_k P(x_k \mid C_i)$ dengan asumsi independensi bersyarat.
3. Memilih kelas dengan nilai $P(x \mid C_i) \cdot P(C_i)$ tertinggi.

**Hasil:** akurasi pada data testing (30%) mencapai **1.00**. Nilai ini wajar karena datanya sintetis dan setiap kelas punya parameter distribusi yang cukup berbeda.

## Soal 2: A/B Testing Sistem Rekomendasi (t-test)

Studi kasus: apakah fitur rekomendasi artikel di akhir halaman membuat pengguna membaca lebih banyak artikel? Data `articles_read` disimulasikan dengan distribusi Poisson selama 20 hari.

- **H₀:** tidak ada perbedaan rata-rata artikel yang dibaca antara kedua kelompok.
- **Statistik uji (Welch):**

$$t = \frac{(\bar{x}_1 - \bar{x}_2) - (\mu_1 - \mu_2)}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}}$$

- **Derajat kebebasan:** rumus Welch–Satterthwaite.
- **p-value (dua sisi):** $p = 2 \times (1 - \text{CDF}_t(|t|))$

| Kelompok | n | Rata-rata | Standar deviasi |
|---|---|---|---|
| Origin (tanpa rekomendasi) | 2058 | 4.72 | 2.16 |
| Varian (dengan rekomendasi) | 2120 | 5.38 | 2.33 |

**Hasil:** DoF = 4168.28, t = -9.48, p < 0.05. **H₀ ditolak**, artinya fitur rekomendasi meningkatkan jumlah artikel yang dibaca secara signifikan.

## Soal 3: A/B Testing Software Development (z-test)

Studi kasus: apakah fitur baru menaikkan tingkat retensi (*conversion rate*) dari 69% menjadi 72%?

**1. Ukuran sampel minimum** (α = 0.05 dua sisi, power = 80%):

$$n_1 = \frac{\left[\sqrt{\bar{p}\bar{q}\left(1+\frac{1}{k}\right)}\,z_{1-\alpha/2} + \sqrt{p_1q_1 + \frac{p_2q_2}{k}}\,z_{1-\beta}\right]^2}{\Delta^2}, \qquad n_2 = k\,n_1$$

Hasilnya **3627 pengguna per kelompok**. Dengan 997 pengguna aktif per hari, pengujian perlu berjalan $\lceil 2 \times 3627 / 997 \rceil$ = **8 hari**.

**2. Uji z dua proporsi:**

$$z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}(1-\hat{p})\left(\frac{1}{n_1} + \frac{1}{n_2}\right)}}, \qquad \hat{p} = \frac{x_1 + x_2}{n_1 + n_2}$$

| Kelompok | n | Konversi (x) | Proporsi (p) |
|---|---|---|---|
| Origin | 3959 | 2734 | 0.6906 |
| Varian | 4041 | 2906 | 0.7191 |

**Hasil:** proporsi gabungan = 0.7050, z = -2.7996, p ≈ 0.005. **H₀ ditolak**, artinya fitur baru meningkatkan *conversion rate* secara signifikan.

## Cara Menjalankan

**Google Colab (disarankan):** unggah berkas `.ipynb`, lalu pilih **Runtime → Run all**.

**Lokal:**

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Seed acak sudah ditetapkan di setiap soal sehingga output dapat direproduksi.

## Teknologi

Python 3, NumPy, pandas, SciPy, Matplotlib, seaborn, dan scikit-learn (hanya `accuracy_score` untuk evaluasi).
