import pandas as pd
import pytest

from siapkan_data import (
    baca_csv,
    bersihkan,
    cetakan,
    muat_situs,
    normalisasi,
    posisi_situs,
    sensor,
)

POLA = muat_situs()


def test_normalisasi():
    assert normalisasi("  𝐒𝐆𝐈𝟖𝟖   Gacor ") == "sgi88 gacor"
    assert normalisasi("ha\u200br\u200bi") == "hari"


@pytest.mark.parametrize("teks", ["main alexis17 yuk", "a l e x i s 1 7", "alexis⭐17⭐", "λlexis17"])
def test_situs_dikenali_walau_disamarkan(teks):
    assert {s for *_, s in posisi_situs(normalisasi(teks), POLA)} == {"alexis17"}


def test_posisi_pada_teks_asli_dan_pola_terpanjang():
    assert posisi_situs("di a-lexis17!", POLA) == [(3, 12, "alexis17")]


def test_pola_bisa_disamarkan():
    # Task 3 menyamarkan nama dengan menukar huruf-huruf ini
    for pola in (p for daftar in POLA.values() for p in daftar):
        assert set(pola) & set("aeiosg") and set(pola) & set("aeopcxis"), pola


def test_sensor_dan_cetakan():
    assert sensor("main a l e x i s 1 7 yuk", POLA) == "main a*** yuk"
    assert sensor("Main 𝐒𝐆𝐈𝟖𝟖", POLA) == "main s***"
    assert cetakan("main alexis17 yuk", POLA) == cetakan("main sgi88 yuk", POLA)


def test_bersihkan():
    df = pd.DataFrame({"komentar": ["Halo", "halo ", "x", "X", " "], "label": [0, 0, 0, 1, 0]})
    bersih, jumlah = bersihkan(df, "komentar")
    assert bersih.teks.tolist() == ["halo"] and jumlah["konflik"] == 1
    assert jumlah == {"awal": 5, "konflik": 1, "duplikat": 1, "bersih": 1}
    assert bersih.columns.tolist() == ["id", "teks", "label"]


def test_bersihkan_menyimpan_nomor_baris_dan_video():
    df = pd.DataFrame({"message": [None, "a"], "label": [0, 1], "video_id": ["v1", "v2"]})
    bersih, _ = bersihkan(df, "message")
    assert bersih.to_dict("records") == [{"id": 1, "teks": "a", "label": 1, "video_id": "v2"}]


@pytest.mark.parametrize("folder, slug", [("judionline", "judionline"), ("jogja", "deteksi-judi-online")])
def test_file_kaggle_belum_ada(tmp_path, folder, slug):
    with pytest.raises(FileNotFoundError, match=f"kaggle.com/datasets/yaemico/{slug}") as e:
        baca_csv(str(tmp_path / folder))
    assert folder in str(e.value)


def test_nama_penulis_dibuang(tmp_path):
    (tmp_path / "a.csv").write_text("author,author_name,komentar,label\nx,y,halo,0\n", encoding="utf-8")
    assert baca_csv(str(tmp_path)).columns.tolist() == ["komentar", "label"]


@pytest.mark.parametrize(
    "teks, situs",
    [
        ("🅼🅰🅽🅳🅰🅻🅸🅺🅰77", "mandalika77"),
        ("ᗩᗷgᗯiᑎ", "abgwin"),
        ("b·ø·w·ø·❼·7", "bowo77"),
        ("ρülaυ777", "pulau777"),
        ("ᴘᴜʟᴀᴜ777", "pulau777"),
    ],
)
def test_situs_dikenali_dari_huruf_mirip_yang_ada_di_data(teks, situs):
    assert [s for *_, s in posisi_situs(normalisasi(teks), POLA)] == [situs]


def test_komentar_bertuliskan_nan_atau_null_tidak_hilang(tmp_path):
    (tmp_path / "a.csv").write_text("message,label\nnan,0\nnull,1\n,0\n", encoding="utf-8")
    bersih, _ = bersihkan(baca_csv(str(tmp_path)), "message")
    assert bersih.teks.tolist() == ["nan", "null"]
    assert bersih.label.tolist() == [0, 1]
