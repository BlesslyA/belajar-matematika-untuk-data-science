# Belajar Matematika untuk Data Science

![Program](https://img.shields.io/badge/Dicoding-Belajar_Matematika_untuk_Data_Science-2F81F7?style=flat-square)
![Python](https://img.shields.io/badge/Python-NumPy_|_SciPy-555555?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-555555?style=flat-square&logo=jupyter&logoColor=white)

Penerapan probabilitas dan statistika dalam tiga studi kasus: klasifikasi Naive Bayes dari nol, A/B testing dengan uji t, dan A/B testing dengan uji z dua proporsi. Semua uji statistik diimplementasikan langsung dari rumusnya.

| | |
|---|---|
| **Program** | Dicoding — Belajar Matematika untuk Data Science |
| **Jenis** | Individu |
| **Tautan** | — |

## Ringkasan

Proyek ini berisi tiga soal submission yang masing-masing membangun perhitungan statistik tanpa fungsi siap pakai seperti `scipy.stats.ttest_ind`, `scipy.stats.ttest_rel`, `statsmodels.stats.proportion.proportions_ztest`, atau model dari scikit-learn.

**Pertanyaan / tujuan analisis:**

1. **Soal 1**: Dapatkah jenis burung diklasifikasikan dengan Naive Bayes yang dibangun dari data sintetis berdistribusi uniform, Gaussian, dan binomial?
2. **Soal 2**: Apakah fitur rekomendasi artikel membuat pengguna membaca lebih banyak artikel?
3. **Soal 3**: Apakah fitur baru menaikkan *conversion rate* dari 69% menjadi 72%?

## Dataset

| | |
|---|---|
| **Sumber** | Data sintetis yang dibangkitkan di setiap notebook dengan *seed* tetap |
| **Cakupan** | Soal 1: 3.450 burung dari 3 jenis · Soal 2: 4.178 pengguna selama 20 hari · Soal 3: 8.000 pengguna selama 8 hari |
| **Fitur utama** | Soal 1: `wingspan_cm`, `weight_g`, `sing_days`, `beak_head_ratio` · Soal 2: `articles_read` · Soal 3: `converted` |

## Struktur Repositori

```text
.
├── soal-1-distribusi-dan-algoritma-naive-bayes.ipynb   # Distribusi probabilitas & Naive Bayes
├── soal-1-distribusi-dan-algoritma-naive-bayes.py
├── soal-2-sistem-rekomendasi-ab.ipynb                  # A/B testing dengan uji t
├── soal-2-sistem-rekomendasi-ab.py
├── soal-3-software-dev-ab.ipynb                        # A/B testing dengan uji z dua proporsi
├── soal-3-software-dev-ab.py
├── assets/                                             # Grafik distribusi dari notebook soal 1
└── README.md
```

## Metodologi

**Soal 1: Distribusi probabilitas dan Naive Bayes**

1. **Membangkitkan data acak** dengan *inverse transform sampling*: jika $Y \sim U(0,1)$, maka $F^{-1}(Y)$ berdistribusi sama dengan $X$.

   | Distribusi | Cara menghasilkan data |
   |---|---|
   | Uniform | `numpy.random.uniform(a, b, n)` |
   | Gaussian | $x = \sigma\sqrt{2}\cdot\text{erf}^{-1}(2y-1)+\mu$ dengan `scipy.special.erfinv` |
   | Binomial | *Generalized quantile function* `scipy.stats.binom.ppf` |

2. **Membuat data sintetis** tiga jenis burung: `wingspan_cm` dan `weight_g` (Gaussian), `sing_days` (binomial, jumlah hari berkicau dalam 30 hari), serta `beak_head_ratio` (uniform).
3. **Melatih Naive Bayes**: mengestimasi parameter distribusi per kelas dari 70% data, menghitung likelihood $P(x \mid C_i) = \prod_k P(x_k \mid C_i)$ dengan PDF/PMF yang sesuai, lalu memilih kelas dengan $P(x \mid C_i) \cdot P(C_i)$ tertinggi.

| Uniform | Gaussian | Binomial |
|---|---|---|
| ![Distribusi uniform](assets/distribusi-uniform.png) | ![Distribusi Gaussian](assets/distribusi-gaussian.png) | ![Distribusi binomial](assets/distribusi-binomial.png) |

**Soal 2: A/B testing sistem rekomendasi (uji t)**

1. Membangkitkan data `articles_read` berdistribusi Poisson untuk kelompok origin dan varian.
2. Menghitung derajat kebebasan dengan rumus Welch–Satterthwaite.
3. Menghitung statistik uji Welch:

$$t = \frac{(\bar{x}_1 - \bar{x}_2) - (\mu_1 - \mu_2)}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}}$$

4. Menghitung p-value dua sisi $p = 2 \times (1 - \text{CDF}_t(|t|))$ dan membandingkannya dengan α = 0,05.

**Soal 3: A/B testing software development (uji z)**

1. Menghitung ukuran sampel minimum (α = 0,05 dua sisi, power 80%):

$$n_1 = \frac{\left[\sqrt{\bar{p}\bar{q}\left(1+\frac{1}{k}\right)}\,z_{1-\alpha/2} + \sqrt{p_1q_1 + \frac{p_2q_2}{k}}\,z_{1-\beta}\right]^2}{\Delta^2}, \qquad n_2 = k\,n_1$$

2. Menghitung durasi pengujian dari jumlah pengguna aktif harian.
3. Menghitung uji z dua proporsi dengan proporsi gabungan:

$$z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}(1-\hat{p})\left(\frac{1}{n_1} + \frac{1}{n_2}\right)}}, \qquad \hat{p} = \frac{x_1 + x_2}{n_1 + n_2}$$

## Hasil Utama

**Soal 1:** Naive Bayes mencapai akurasi **1,00** pada data uji (30%). Nilai ini wajar karena datanya sintetis dan setiap kelas memiliki parameter distribusi yang cukup berbeda.

**Soal 2:**

| Kelompok | n | Rata-rata artikel | Standar deviasi |
|---|---|---|---|
| Origin (tanpa rekomendasi) | 2.058 | 4,72 | 2,16 |
| Varian (dengan rekomendasi) | 2.120 | 5,38 | 2,33 |

DoF = 4.168,28, t = -9,48, p < 0,05. **H₀ ditolak**, artinya fitur rekomendasi meningkatkan jumlah artikel yang dibaca secara signifikan.

**Soal 3:** dibutuhkan **3.627 pengguna per kelompok**, sehingga dengan 997 pengguna aktif per hari pengujian berjalan $\lceil 2 \times 3627 / 997 \rceil$ = **8 hari**.

| Kelompok | n | Konversi (x) | Proporsi (p) |
|---|---|---|---|
| Origin | 3.959 | 2.734 | 0,6906 |
| Varian | 4.041 | 2.906 | 0,7191 |

Proporsi gabungan = 0,7050, z = -2,7996, p ≈ 0,005. **H₀ ditolak**, artinya fitur baru meningkatkan *conversion rate* secara signifikan.

## Cara Menjalankan

**Google Colab (disarankan):** unggah berkas `.ipynb`, lalu pilih **Runtime → Run all**.

**Lokal:**

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

*Seed* acak sudah ditetapkan di setiap soal sehingga output dapat direproduksi.

## Teknologi

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/%F0%9F%93%88%20Matplotlib-11557C?style=for-the-badge)
![seaborn](https://img.shields.io/badge/%F0%9F%8C%8A%20seaborn-4C72B0?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

scikit-learn hanya dipakai untuk `accuracy_score` pada tahap evaluasi.

## Penulis

**Gabriel Jel Blessly Aipassa** — [GitHub @BlesslyA](https://github.com/BlesslyA)
