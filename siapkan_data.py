"""Membersihkan data komentar dan mengenali nama situs judi."""

import glob
import os
import re
import unicodedata

import pandas as pd

# huruf aksara lain yang mirip Latin dan tidak dipulihkan NFKC
MIRIP = dict(zip("λаеорсхіѕυρя" "αάοβκτвмпцԁԝᗩᗷᗯᑎᑭᑌᒪꮤꭵꀤل", "aaeopcxisupr" "aaobktbmnudwabwnpulwiil"))
# ü, ø, ᴜ, 🅼 dan sejenisnya: huruf Latinnya tertulis di nama Unicode-nya
NAMA_LATIN = re.compile(r"LATIN (?:SMALL |CAPITAL )?LETTER (?:SMALL CAPITAL )?([A-Z])(?: WITH .+)?$")


def normalisasi(teks: str) -> str:
    teks = unicodedata.normalize("NFKC", teks)
    teks = "".join(h for h in teks if unicodedata.category(h) != "Cf")
    return " ".join(teks.lower().split())


def muat_situs(path="situs.csv") -> dict[str, list[str]]:
    return pd.read_csv(path).groupby("situs", sort=False)["pola"].agg(list).to_dict()


def _latin(huruf: str) -> str:
    if huruf in MIRIP:
        return MIRIP[huruf]
    angka = unicodedata.digit(huruf, None)  # ❼ -> 7
    if angka is not None:
        return str(angka)
    cocok = NAMA_LATIN.search(unicodedata.name(huruf, ""))
    return cocok[1].lower() if cocok else huruf


def posisi_situs(teks: str, pola: dict[str, list[str]]) -> list[tuple[int, int, str]]:
    """(awal, akhir, situs) pada teks yang sudah dinormalisasi."""
    huruf = [(i, latin) for i, h in enumerate(teks) if (latin := _latin(h)).isalnum()]
    posisi = [i for i, _ in huruf]
    padat = "".join(latin for _, latin in huruf)
    calon = []
    for situs, daftar in pola.items():
        for p in daftar:
            i = padat.find(p)
            while i >= 0:
                calon.append((posisi[i], posisi[i + len(p) - 1] + 1, situs))
                i = padat.find(p, i + 1)
    hasil = []
    for awal, akhir, situs in sorted(calon, key=lambda c: (c[0] - c[1], c[0])):
        if all(akhir <= a or awal >= z for a, z, _ in hasil):
            hasil.append((awal, akhir, situs))
    return sorted(hasil)


def sensor(teks: str, pola: dict[str, list[str]]) -> str:
    teks = normalisasi(teks)
    for awal, akhir, _ in reversed(posisi_situs(teks, pola)):
        teks = teks[:awal] + teks[awal] + "***" + teks[akhir:]
    return teks


def cetakan(teks: str, pola: dict[str, list[str]]) -> str:
    """Kalimat tanpa nama situs, untuk mengenali templat yang sama."""
    teks = normalisasi(teks)
    for awal, akhir, _ in reversed(posisi_situs(teks, pola)):
        teks = teks[:awal] + teks[akhir:]
    return "".join(h for h in teks if h.isalnum())


def baca_csv(folder: str) -> pd.DataFrame:
    berkas = glob.glob(os.path.join(glob.escape(folder), "*.csv"))
    if not berkas:
        slug = "deteksi-judi-online" if os.path.basename(os.path.normpath(folder)) == "jogja" else "judionline"
        raise FileNotFoundError(
            f"Tidak ada CSV di folder {folder}. "
            f"Unduh dari https://www.kaggle.com/datasets/yaemico/{slug} lalu ekstrak ke folder itu."
        )
    (satu,) = berkas
    # komentar "nan"/"null"/"NA" adalah teks, bukan nilai kosong
    return pd.read_csv(satu, usecols=lambda k: k not in ("author", "author_name"), keep_default_na=False)


def bersihkan(df: pd.DataFrame, kolom_teks: str) -> tuple[pd.DataFrame, dict]:
    hasil = pd.DataFrame(
        {"id": df.index, "teks": df[kolom_teks].fillna("").astype(str).map(normalisasi), "label": df["label"]}
    )
    if "video_id" in df:
        hasil["video_id"] = df["video_id"]
    hasil = hasil[hasil.teks != ""]
    jumlah_label = hasil.groupby("teks").label.nunique()
    konflik = jumlah_label[jumlah_label > 1].index
    hasil = hasil[~hasil.teks.isin(konflik)]
    bersih = hasil.drop_duplicates("teks").reset_index(drop=True)
    jumlah = {
        "awal": len(df),
        "konflik": len(konflik),
        "duplikat": len(hasil) - len(bersih),
        "bersih": len(bersih),
    }
    return bersih, jumlah
