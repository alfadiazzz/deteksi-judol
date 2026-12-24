# Deteksi komentar promosi judi online dengan IndoBERT

**Pertanyaan:** apakah IndoBERT mengenali pola promosi judi online (judol), atau hanya hafal nama situsnya? Ini penting karena nama situs terus berganti.

**Jawaban:** campuran, tetapi jauh lebih tahan daripada model ringan. Pada situs yang belum pernah dilihat, IndoBERT masih menangkap 87,3% promosi yang menyebut situs, turun 11,1 poin dari 98,4%. Model ringan jatuh dari 94,9% ke 44,0%, turun 50,9 poin.

**Kelemahannya:** IndoBERT jauh lebih sering menuduh komentar biasa. Pada obrolan live chat dari sumber lain, rata-rata 4,2% obrolan biasa dituduh promosi, dan angkanya berkisar dari 0,15% sampai 11,7% tergantung data latih modelnya. Model ringan hanya 0,15%.

Batas putusannya ditetapkan sebelum pelatihan: turun kurang dari 5 poin berarti "pola", 5-15 poin "campuran", lebih dari 15 poin "nama". "Campuran" bukan "pola": IndoBERT masih sedikit bersandar pada nama situs.

| Ukuran | Model ringan (TF-IDF + Logistic Regression) | IndoBERT |
|---|---|---|
| F1, pembagian acak | 96,2% ± 0,3 | 96,7% ± 1,4 |
| F1, video baru | 94,1% ± 3,4 | 96,5% ± 1,2 |
| F1, situs baru | 66,9% ± 14,6 | 92,8% ± 3,9 |
| Presisi, situs baru | **99,3% ± 0,2** | 97,0% ± 1,9 |
| Recall promosi bersitus, acak ke situs baru | 94,9% ke 44,0% | **98,4% ke 87,3%** |
| Putusan | nama | campuran |
| Salah tuduh pada 2.656 obrolan biasa dari sumber lain | **0,15%** (0,11% sampai 0,23%) | 4,2% (0,15% sampai 11,7%) |
| Obrolan biasa yang dituduh sedikitnya satu dari lima model | **6** | 369 |

F1 dan presisi adalah rata-rata ± simpangan baku dari 5 lipatan. Recall promosi bersitus dihitung dari gabungan semua lipatan. Skor lengkap ada di [hasil/ringkasan.csv](hasil/ringkasan.csv), dan pembahasannya di [laporan.ipynb](laporan.ipynb).

## Demo

![Tangkapan layar demo. Komentar "terima kasih namasitus88, akhirnya bisa bayar kontrakan" dinilai PROMOSI JUDOL dengan keyakinan model 100%, dan kata "namasitus88" disorot merah sebagai kata paling berpengaruh.](gambar/demo.png)

Nama situs di gambar ini karangan. Model di demo dilatih dengan seluruh data latih, jadi tidak punya skor sendiri untuk tabel di atas. Pada data live chat, model ini salah menuduh 66 dari 2.656 obrolan biasa (2,48%) dan menangkap 11 dari 36 promosi. Model ini lebih cocok untuk menandai komentar yang perlu dicek manusia daripada menghapus komentar secara otomatis.

## Keterbatasan

- Ujian acak, video baru, dan situs baru memakai komentar dari satu dataset. Sumber lainnya hanya satu live chat dengan 36 promosi.
- Satu situs muncul di 36% promosi. Saat situs itu menjadi situs baru, recall IndoBERT hanya 78,3%.
- Sebagian label asli mungkin salah. Pemilik project melabeli ulang 100 komentar tanpa melihat label aslinya, dan 96% cocok.
- Skor berasal dari 5 lipatan dengan satu seed, tanpa uji signifikansi.

## Cara menjalankan

Dibuat dengan Python 3.13 di Apple M2 Pro. Semua perintah dijalankan dari folder project.

1. Pasang kebutuhan:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Unduh dua dataset Kaggle, lalu ekstrak masing-masing ke foldernya. Tiap folder harus berisi tepat satu file CSV.
   - [Judi Online](https://www.kaggle.com/datasets/yaemico/judionline) ke `data/judionline/`
   - [Deteksi Judi Online](https://www.kaggle.com/datasets/yaemico/deteksi-judi-online) ke `data/jogja/`

3. Jalankan berurutan:

   ```bash
   python siapkan_data.py      # membersihkan data dan membagi lipatan
   python latih.py baseline
   python latih.py indobert    # 15 model, sekitar 2 menit per model
   python nilai.py             # menulis hasil/ringkasan.csv
   python latih.py akhir       # model untuk demo, sekitar 2,5 menit
   python demo.py              # lalu buka alamat yang tercetak di terminal
   ```

Prediksi semua lipatan ikut di repo ini dan `latih.py` melewati lipatan yang prediksinya sudah ada. Untuk melatih dari nol, hapus dulu `hasil/prediksi`. Lakukan juga itu setelah mengubah data atau kode, karena prediksi yang usang tidak terdeteksi.

Laporan bisa dibaca langsung tanpa dijalankan. Untuk menjalankannya ulang, isi dulu kolom `label_manual` di `data/cek_label.csv` dengan 0 atau 1. Pemeriksaan otomatis: `python -m pytest -q`.

## Sumber dan lisensi

| Bahan | Lisensi |
|---|---|
| Dataset [Judi Online](https://www.kaggle.com/datasets/yaemico/judionline) | Apache 2.0 |
| Dataset [Deteksi Judi Online](https://www.kaggle.com/datasets/yaemico/deteksi-judi-online) | CC BY 4.0 |
| Model [indobenchmark/indobert-base-p1](https://huggingface.co/indobenchmark/indobert-base-p1) | MIT |

Data dan model tidak disertakan di repo. Nama situs disensor di README dan laporan.

## English summary

Does IndoBERT recognise the patterns of online gambling spam in Indonesian YouTube comments, or does it only memorise site names? On sites never seen in training, its recall on promotions that name a site drops from 98.4% to 87.3%. A TF-IDF baseline drops from 94.9% to 44.0%. By thresholds fixed before training, IndoBERT's result is "mixed" and the baseline relies on names. The cost is false accusations: on ordinary live chat messages from another source, IndoBERT flags 4.2% on average (0.15% to 11.7% depending on the training fold), against 0.15% for the baseline.
