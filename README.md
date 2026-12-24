# Deteksi komentar promosi judi online dengan IndoBERT

**Pertanyaan:** apakah IndoBERT mengenali pola promosi judi online (judol), atau hanya hafal nama situsnya? Ini penting karena nama situs terus berganti.

**Yang dilakukan:** IndoBERT dilatih lanjut (*fine-tuning*) dan diuji pada 8.934 komentar YouTube dengan 5 lipatan, lalu dibandingkan dengan model ringan (TF-IDF + Logistic Regression).

**Jawaban:** campuran. Pada situs yang belum pernah dilihat, IndoBERT masih menangkap 87,3% promosi yang menyebut situs, turun 11,1 poin dari 98,4%. Model ringan turun 50,9 poin, dari 94,9% ke 44,0%.

**Imbalannya salah tuduh:** pada live chat dari sumber lain, IndoBERT menuduh rata-rata 4,2% obrolan biasa (0,15% sampai 11,7% tergantung data latihnya), model ringan 0,15%. Keduanya juga melewatkan banyak promosi di sana: dari 36, model ringan menangkap 2 dan IndoBERT 4 sampai 29. Sebagian keunggulan IndoBERT datang dari lebih mudah menuduh. Kalau kedua model disetel agar menuduh sekitar 1% komentar biasa, selisih recall di situs baru menyusut dari 43,3 menjadi 15,1 poin (88,5% lawan 73,4%). Ini dihitung setelah hasilnya diketahui; putusannya tetap.

| Ukuran | Model ringan | IndoBERT |
|---|---|---|
| F1, pembagian acak | 96,2% ± 0,3 | 96,7% ± 1,4 |
| F1, video baru | 94,1% ± 3,4 | 96,5% ± 1,2 |
| F1, situs baru | 66,9% ± 14,6 | **92,8% ± 3,9** |
| Presisi, situs baru | **99,3% ± 0,2** | 97,0% ± 1,9 |
| Promosi yang menyebut situs dan tertangkap, situs pernah dilihat | 94,9% | 98,4% |
| Promosi yang menyebut situs dan tertangkap, situs baru | 44,0% | **87,3%** |
| Putusan dari penurunan dua baris di atas | nama | campuran |
| Obrolan biasa yang dituduh, sumber lain (2.656 pesan) | **0,15%** (0,11% sampai 0,23%) | 4,2% (0,15% sampai 11,7%) |
| Obrolan biasa yang dituduh sedikitnya satu dari lima model | **6** | 369 |
| Promosi yang tertangkap, sumber lain (dari 36) | 2 | **4 sampai 29, rata-rata 17** |

Batas putusan ditetapkan sebelum pelatihan: turun kurang dari 5 poin "pola", 5-15 poin "campuran", lebih dari 15 poin "nama". F1 dan presisi adalah rata-rata ± simpangan baku dari 5 lipatan. Saat nama situs disamarkan (angka, spasi, atau huruf mirip), recall IndoBERT turun paling banyak 9,0 poin dan model ringan 36,3 poin. Selengkapnya di [laporan.ipynb](laporan.ipynb) dan [hasil/ringkasan.csv](hasil/ringkasan.csv).

## Demo

![Tangkapan layar demo. Komentar "terima kasih namasitus88, akhirnya bisa bayar kontrakan" dinilai PROMOSI JUDOL dengan keyakinan model 100%, dan kata "namasitus88" disorot merah sebagai kata paling berpengaruh.](gambar/demo.png)

Nama situs di gambar ini karangan. Model di demo dilatih dengan seluruh data latih, jadi tidak punya skor sendiri untuk tabel di atas. Pada live chat, model ini salah menuduh 66 dari 2.656 obrolan biasa (2,48%) dan menangkap 11 dari 36 promosi. Pakai untuk menandai komentar yang perlu dicek manusia, bukan untuk menghapus otomatis.

## Keterbatasan

- Ujian acak, video baru, dan situs baru memakai komentar dari satu dataset. Sumber lainnya hanya satu live chat dengan 36 promosi.
- Satu situs muncul di 36% promosi. Saat situs itu menjadi situs baru, IndoBERT hanya menangkap 78,3%, tetapi modelnya juga dilatih dengan promosi paling sedikit, dan kedua sebab itu tidak bisa dipisahkan. Tanpa situs itu, penurunannya 4,3 poin (dihitung belakangan, putusan tidak berubah).
- Beberapa situs kecil tidak ada di daftar nama, jadi bisa muncul di data latih dan data uji sekaligus.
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
   python latih.py indobert    # mengunduh model sekitar 500 MB, lalu melatih 15 model, sekitar 2 menit per model
   python nilai.py             # menulis hasil/ringkasan.csv
   python latih.py akhir       # model untuk demo, sekitar 2,5 menit
   python demo.py              # lalu buka alamat yang tercetak di terminal
   ```

`latih.py` dan `demo.py` memakai GPU NVIDIA (CUDA) jika ada, lalu GPU Apple (MPS), lalu CPU.

Prediksi semua lipatan ikut di repo ini, dan `latih.py` melewati lipatan yang prediksinya sudah ada. Prediksi usang tidak terdeteksi, jadi hapus `hasil/prediksi` untuk melatih dari nol atau setelah mengubah data atau kode.

Laporan bisa dibaca langsung. Untuk menjalankannya ulang, isi kolom `label_manual` di `data/cek_label.csv` dengan 0 atau 1, pastikan `model/` sudah dibuat oleh `latih.py akhir`, lalu:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace laporan.ipynb
```

Kalau contoh kesalahan berubah setelah model dilatih ulang, bagian 8 berhenti dan meminta pembahasan baru. Pemeriksaan otomatis: `python -m pytest -q`.

## Sumber dan lisensi

| Bahan | Lisensi |
|---|---|
| Kode project ini | [MIT](LICENSE) |
| Dataset [Judi Online](https://www.kaggle.com/datasets/yaemico/judionline) | Apache 2.0 |
| Dataset [Deteksi Judi Online](https://www.kaggle.com/datasets/yaemico/deteksi-judi-online) | CC BY 4.0 |
| Model [indobenchmark/indobert-base-p1](https://huggingface.co/indobenchmark/indobert-base-p1) | MIT |

Data dan model tidak disertakan di repo. Nama situs disensor di README dan laporan. `situs.csv` memuat nama asli karena pengenalan situs membutuhkannya; isinya hanya untuk deteksi, tanpa tautan.

## English summary

Does IndoBERT recognise the patterns of online gambling spam in Indonesian YouTube comments, or does it only memorise site names? On sites never seen in training, its recall on promotions that name a site drops from 98.4% to 87.3%. A TF-IDF baseline drops from 94.9% to 44.0%. By thresholds fixed before training, IndoBERT's result is "mixed" and the baseline relies on names. The cost is false accusations: on ordinary live chat messages from another source, IndoBERT flags 4.2% on average (0.15% to 11.7% depending on the training fold), against 0.15% for the baseline. Both miss many promotions there: of 36, the baseline catches 2 and IndoBERT 4 to 29. Part of the gap comes from the 0.5 threshold: with both models set to flag about 1% of ordinary comments (computed afterwards), recall on new sites is 88.5% against 73.4%.
