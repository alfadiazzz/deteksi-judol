"""Mengubah prediksi per lipatan menjadi tabel skor di hasil/ringkasan.csv."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from latih import UJIAN
from siapkan_data import JUMLAH_LIPATAN, cetakan, muat_situs

MIN_PROMO_PER_SITUS = 10


def _baca(path) -> pd.DataFrame:
    # ada komentar yang isinya "nan"
    return pd.read_csv(path, keep_default_na=False)


def putusan(turun: float) -> str:
    turun = round(turun, 9)  # 15.000000000000002 tetap 15
    if turun < 5:
        return "pola"
    return "campuran" if turun <= 15 else "nama"


def kecocokan_label(path) -> float:
    cek = pd.read_csv(path, dtype=str, keep_default_na=False)
    manual = cek.label_manual.str.strip()
    salah = cek.id[~manual.isin(["0", "1"])]
    if len(salah):
        raise ValueError(f"label_manual harus 0 atau 1, periksa id: {', '.join(salah)}")
    asli = _baca("data/latih.csv").astype({"id": str, "teks": str}).set_index("id")
    gabung = asli.reindex(cek.id)
    # id yang tidak ada di latih.csv menjadi NaN, sehingga teksnya juga tidak cocok
    salah = cek.id[gabung.teks.to_numpy() != cek.teks.to_numpy()]
    if len(salah):
        raise ValueError(f"id tidak ada di data/latih.csv atau teksnya berubah: {', '.join(salah)}")
    return float((manual.astype(int).to_numpy() == gabung.label.to_numpy()).mean())


def _baca_prediksi(model: str, ujian: str, data: pd.DataFrame) -> pd.DataFrame:
    """Gabungan semua lipatan, dengan kolom lipatan dan kena (diprediksi promosi)."""
    semua = []
    for k in range(JUMLAH_LIPATAN):
        path = Path("hasil/prediksi") / f"{model}_{ujian}_{k}.csv"
        if not path.exists():
            raise ValueError(f"{path} belum ada, jalankan latih.py")
        hasil = _baca(path)
        if sorted(hasil.id[hasil.set == "uji"]) != sorted(data.id[data[f"lipatan_{ujian}"] == k]):
            raise ValueError(f"id uji di {path} tidak sama dengan lipatannya di data/latih.csv")
        semua.append(hasil.assign(lipatan=k, kena=(hasil.skor >= 0.5).astype(int)))
    return pd.concat(semua, ignore_index=True)


def ringkas() -> pd.DataFrame:
    data = _baca("data/latih.csv")
    pola = muat_situs()
    data["cetakan"] = data.teks.astype(str).map(lambda t: cetakan(t, pola))
    model_ada = sorted({p.name.rsplit("_", 2)[0] for p in Path("hasil/prediksi").glob("*.csv")})
    if not model_ada:
        raise ValueError("hasil/prediksi kosong, jalankan latih.py")

    baris = []
    for model in model_ada:

        def catat(ujian, ukuran, nilai, simpangan=None):
            baris.append((model, ujian, ukuran, nilai, simpangan))

        prediksi = {ujian: _baca_prediksi(model, ujian, data) for ujian in UJIAN}
        for ujian, p in prediksi.items():
            per_lipatan = p[p.set == "uji"].groupby("lipatan")
            for ukuran, fungsi in (("f1", f1_score), ("presisi", precision_score), ("recall", recall_score)):
                skor = per_lipatan[["label", "kena"]].apply(lambda d: fungsi(d.label, d.kena, zero_division=0))
                catat(ujian, ukuran, skor.mean(), skor.std())

        bersitus = {}
        for ujian in ("acak", "situs"):
            p = prediksi[ujian]
            b = p[p.set == "uji"].merge(data[["id", "situs", "cetakan"]], on="id")
            bersitus[ujian] = b = b[(b.label == 1) & (b.situs != "")]
            catat(ujian, "recall_bersitus", b.kena.mean())
            per_situs = b.assign(situs=b.situs.str.split("|")).explode("situs").groupby("situs").kena.agg(["mean", "size"])
            cukup = per_situs[per_situs["size"] >= MIN_PROMO_PER_SITUS]
            if len(cukup):
                catat(ujian, "recall_per_situs", cukup["mean"].mean())
        catat("situs", "turun_situs", 100 * (bersitus["acak"].kena.mean() - bersitus["situs"].kena.mean()))

        b = bersitus["situs"]
        di_latih = {k: set(data.cetakan[data.lipatan_situs != k]) for k in range(JUMLAH_LIPATAN)}
        baru = b[[c not in di_latih[k] for c, k in zip(b.cetakan, b.lipatan)]]
        catat("situs", "jumlah_kalimat_baru", len(baru))
        if len(baru):
            catat("situs", "recall_bersitus_kalimat_baru", baru.kena.mean())

        acak = prediksi["acak"]
        jogja = acak[acak.set == "jogja"]
        catat("jogja", "salah_tuduh", jogja.kena[jogja.label == 0].mean())
        catat("jogja", "jogja_promo_tertangkap", jogja.kena[jogja.label == 1].sum())
        catat("jogja", "jogja_promo_total", (jogja.label == 1).sum())

        recall = acak.groupby("set").kena.mean()
        for cara in ("angka", "spasi", "mirip"):
            catat("penyamaran", f"turun_{cara}", 100 * (recall["polos"] - recall[cara]))

    tabel = pd.DataFrame(baris, columns=["model", "ujian", "ukuran", "nilai", "simpangan"])
    tabel.to_csv("hasil/ringkasan.csv", index=False)
    return tabel


def main():
    tabel = ringkas()
    print(tabel.to_string(index=False, na_rep=""))
    for r in tabel[tabel.ukuran == "turun_situs"].itertuples():
        print(f"{r.model}: recall bersitus turun {r.nilai:.1f} poin, putusan: {putusan(r.nilai)}")

    cek = "data/cek_label.csv"
    if (pd.read_csv(cek, dtype=str, keep_default_na=False).label_manual.str.strip() == "").all():
        print(f"label_manual di {cek} belum diisi")
    else:
        print(f"kecocokan label manual dengan label asli: {kecocokan_label(cek):.1%}")


if __name__ == "__main__":
    main()
