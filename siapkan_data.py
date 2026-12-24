"""Membersihkan data komentar, mengenali nama situs judi, dan membagi lipatan."""

import glob
import json
import os
import re
import unicodedata

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

JUMLAH_LIPATAN = 5

# huruf aksara lain yang mirip Latin dan tidak dipulihkan NFKC
MIRIP = dict(zip("λаеорсхіѕυρя" "αάοβκτвмпцԁԝᗩᗷᗯᑎᑭᑌᒪꮤꭵꀤل@!", "aaeopcxisupr" "aaobktbmnudwabwnpulwiilai"))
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
    if len(berkas) > 1:
        raise ValueError(f"Ada {len(berkas)} CSV di folder {folder}, sisakan satu saja.")
    # komentar "nan"/"null"/"NA" adalah teks, bukan nilai kosong
    return pd.read_csv(berkas[0], usecols=lambda k: k not in ("author", "author_name"), keep_default_na=False)


def bersihkan(df: pd.DataFrame, kolom_teks: str) -> tuple[pd.DataFrame, dict]:
    hasil = pd.DataFrame(
        {"id": df.index, "teks": df[kolom_teks].fillna("").astype(str).map(normalisasi), "label": df["label"].astype(int)}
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


def kolom_situs(teks: pd.Series, pola: dict[str, list[str]]) -> pd.Series:
    return teks.map(lambda t: "|".join(sorted({s for *_, s in posisi_situs(t, pola)})))


def bagi_lipatan(df: pd.DataFrame, pola: dict[str, list[str]]) -> pd.DataFrame:
    """Nilai lipatan_* = nomor putaran saat baris itu menjadi data uji."""
    df = df.assign(situs=kolom_situs(df.teks, pola))
    daftar_situs = [s.split("|") if s else [] for s in df.situs]

    induk = {}

    def akar(s):
        while induk.setdefault(s, s) != s:
            s = induk[s]
        return s

    for daftar in daftar_situs:
        for s in daftar[1:]:
            induk[akar(s)] = akar(daftar[0])
    # baris tanpa nama menjadi kelompok sendiri
    kelompok_situs = [akar(d[0]) if d else f"#{i}" for i, d in enumerate(daftar_situs)]

    for kolom, pembagi, kelompok in (
        ("lipatan_acak", StratifiedKFold, None),
        ("lipatan_video", StratifiedGroupKFold, df.video_id),
        ("lipatan_situs", StratifiedGroupKFold, kelompok_situs),
    ):
        df[kolom] = -1
        lipatan = pembagi(JUMLAH_LIPATAN, shuffle=True, random_state=42).split(df, df.label, kelompok)
        for nomor, (_, uji) in enumerate(lipatan):
            df.iloc[uji, df.columns.get_loc(kolom)] = nomor
    return df


def _hitung_label(df: pd.DataFrame) -> dict:
    return {"promo": int((df.label == 1).sum()), "bukan": int((df.label == 0).sum())}


def main():
    pola = muat_situs()
    latih, jumlah_latih = bersihkan(baca_csv("data/judionline"), "komentar")
    jogja, jumlah_jogja = bersihkan(baca_csv("data/jogja"), "message")
    tumpang = jogja.teks.isin(latih.teks)
    jogja = jogja.loc[~tumpang, ["id", "teks", "label"]]
    jogja = jogja.assign(situs=kolom_situs(jogja.teks, pola))
    jumlah_jogja["bersih"] = len(jogja)
    latih = bagi_lipatan(latih, pola)
    latih.to_csv("data/latih.csv", index=False)
    jogja.to_csv("data/jogja.csv", index=False)

    # sudah mungkin berisi label buatan tangan
    if not os.path.exists("data/cek_label.csv"):
        contoh = latih.groupby("label").sample(50, random_state=42).sample(frac=1, random_state=42)
        contoh[["id", "teks"]].assign(label_manual="").to_csv("data/cek_label.csv", index=False)

    ringkasan = {
        "latih": jumlah_latih | _hitung_label(latih),
        "jogja": jumlah_jogja | {"tumpang_tindih": int(tumpang.sum())} | _hitung_label(jogja),
    }
    os.makedirs("hasil", exist_ok=True)
    with open("hasil/data.json", "w", encoding="utf-8") as f:
        json.dump(ringkasan, f, indent=2)
    print(json.dumps(ringkasan, indent=2))


if __name__ == "__main__":
    main()
