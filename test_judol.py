import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

import latih as latih_mod
from latih import jalankan, latih_baseline, latih_indobert, samarkan
from siapkan_data import (
    JUMLAH_LIPATAN,
    baca_csv,
    bagi_lipatan,
    bersihkan,
    cetakan,
    main,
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


def test_label_kosong_ditolak():
    with pytest.raises(ValueError):
        bersihkan(pd.DataFrame({"komentar": ["a", "b"], "label": [0, ""]}), "komentar")


def test_bagi_lipatan():
    # alexis17-sgi88 dan sgi88-dora77 muncul bersama, jadi ketiganya satu kelompok
    gabungan = ["alexis17 sgi88", "sgi88 dora77"] + [f"{s} {i}" for s in ("alexis17", "dora77") for i in range(10)]
    teks = gabungan + [f"weton88 {i}" for i in range(10)] + [f"halo {i}" for i in range(50)]
    df = pd.DataFrame({"teks": teks, "label": [1] * 32 + [0] * 50, "video_id": [f"v{i % 11}" for i in range(82)]})
    hasil = bagi_lipatan(df, POLA)
    assert hasil.situs[0] == "alexis17|sgi88" and hasil.situs.iloc[-1] == ""
    assert hasil.lipatan_situs[: len(gabungan)].nunique() == 1
    assert (hasil.groupby("video_id").lipatan_video.nunique() == 1).all()
    for kolom in ("lipatan_acak", "lipatan_video", "lipatan_situs"):
        assert set(hasil[kolom]) == set(range(JUMLAH_LIPATAN)), kolom
    pd.testing.assert_frame_equal(hasil, bagi_lipatan(df, POLA))
    assert "situs" not in df


def _baca_hasil(path):
    if not os.path.exists(path):
        pytest.skip(f"{path} belum ada, jalankan siapkan_data.py")
    return pd.read_csv(path, keep_default_na=False)


@pytest.fixture
def latih():
    return _baca_hasil("data/latih.csv")


@pytest.fixture
def jogja():
    return _baca_hasil("data/jogja.csv")


def test_tidak_ada_kebocoran(latih, jogja):
    assert latih.teks.is_unique
    assert not set(latih.teks) & set(jogja.teks)
    assert (latih.groupby("video_id").lipatan_video.nunique() == 1).all()
    per_situs = latih[latih.situs != ""].assign(s=lambda d: d.situs.str.split("|")).explode("s")
    assert (per_situs.groupby("s").lipatan_situs.nunique() == 1).all()


def test_nama_penulis_tidak_tersimpan(latih, jogja):
    assert not {"author", "author_name"} & (set(latih) | set(jogja))


@pytest.mark.parametrize("teks", ["m@ndalika77", "mandal!ka77"])
def test_tanda_baca_pengganti_huruf(teks):
    assert [s for *_, s in posisi_situs(teks, POLA)] == ["mandalika77"]
    assert sensor(f"main {teks} yuk", POLA) == "main m*** yuk"


def test_tanda_seru_di_akhir_tidak_ikut_nama():
    assert sensor("main alexis17! yuk", POLA) == "main a***! yuk"


@pytest.fixture
def folder_mentah(tmp_path, monkeypatch):
    shutil.copy("situs.csv", tmp_path)
    monkeypatch.chdir(tmp_path)
    Path("data/judionline").mkdir(parents=True)
    Path("data/jogja").mkdir()
    pd.DataFrame(
        {
            "komentar": [f"halo {i}" for i in range(20)],
            "label": [0, 1] * 10,
            "video_id": [f"v{i // 2}" for i in range(20)],
        }
    ).to_csv("data/judionline/a.csv", index=False)
    pd.DataFrame({"message": ["halo 0", "pagi", "siang"], "label": [0, 0, 1]}).to_csv("data/jogja/b.csv", index=False)


def test_main_tidak_menimpa_cek_label(folder_mentah):
    Path("data/cek_label.csv").write_text("label buatan tangan\n", encoding="utf-8")
    main()
    assert Path("data/cek_label.csv").read_text(encoding="utf-8") == "label buatan tangan\n"


def test_jumlah_jogja_bersih_setelah_tumpang_tindih(folder_mentah):
    Path("data/cek_label.csv").write_text("", encoding="utf-8")
    main()
    jogja = json.loads(Path("hasil/data.json").read_text(encoding="utf-8"))["jogja"]
    assert jogja["tumpang_tindih"] == 1
    assert jogja["bersih"] == jogja["promo"] + jogja["bukan"] == 2


@pytest.mark.parametrize("cara", ["angka", "spasi", "mirip"])
def test_penyamaran_mengubah_setiap_situs(cara):
    for daftar in muat_situs().values():
        for nama in daftar:
            assert samarkan(f"main {nama} yuk", POLA, cara) != f"main {nama} yuk"


def test_contoh_penyamaran():
    assert samarkan("main alexis17 yuk", POLA, "angka") == "main 4l3x1517 yuk"
    assert samarkan("main alexis17 yuk", POLA, "spasi") == "main a l e x i s 1 7 yuk"
    assert samarkan("mantap bang", POLA, "angka") is None


def test_penyamaran_hanya_nama_yang_tertulis_utuh():
    assert samarkan("alexis17! asli, sgi88", POLA, "spasi") == "a l e x i s 1 7! asli, s g i 8 8"
    assert samarkan("alexis 17 dan sgi88", POLA, "angka") == "alexis 17 dan 59188"
    assert samarkan("main a l e x i s", POLA, "angka") is None


@pytest.mark.parametrize("cara", ["angka", "spasi", "mirip"])
def test_hasil_penyamaran_tetap_setelah_normalisasi(cara):
    for nama in (p for daftar in POLA.values() for p in daftar):
        samar = samarkan(f"main {nama} yuk", POLA, cara)
        assert normalisasi(samar) == samar


@pytest.fixture
def proyek_kecil(tmp_path, monkeypatch):
    shutil.copy("situs.csv", tmp_path)
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    teks = [f"main alexis17 {i}" for i in range(10)] + [f"gacor sekali {i}" for i in range(10)]
    teks += ["nan"] + [f"halo bang {i}" for i in range(19)]
    df = pd.DataFrame({"id": range(100, 140), "teks": teks, "label": [1] * 20 + [0] * 20})
    df["video_id"] = [f"v{i % 10}" for i in range(40)]
    bagi_lipatan(df, muat_situs()).to_csv("data/latih.csv", index=False)
    pd.DataFrame({"id": [7, 8], "teks": ["nan", "main sgi88"], "label": [0, 1], "situs": ["", "sgi88"]}).to_csv(
        "data/jogja.csv", index=False
    )
    return tmp_path


def test_pelatihan_terputus_diulang(proyek_kecil):
    def putus(*a, **k):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        jalankan("baseline", "acak", 0, putus)
    assert not list(Path("hasil/prediksi").glob("*.csv"))
    assert jalankan("baseline", "acak", 0, latih_baseline).exists()


def test_isi_berkas_prediksi(proyek_kecil):
    latih = pd.read_csv("data/latih.csv", keep_default_na=False)
    uji = latih[latih.lipatan_acak == 0]
    disamarkan = uji[(uji.label == 1) & uji.teks.str.contains("alexis17")]

    def pelatih(teks, label, teks_uji):
        assert sorted(teks) == sorted(latih.teks[latih.lipatan_acak != 0]) and len(label) == len(teks)
        assert teks_uji["polos"] == disamarkan.teks.tolist()
        assert teks_uji["spasi"] == [samarkan(t, POLA, "spasi") for t in disamarkan.teks]
        return {nama: [0.25] * len(t) for nama, t in teks_uji.items()}

    path = jalankan("baseline", "acak", 0, pelatih)
    assert path == Path("hasil/prediksi/baseline_acak_0.csv")
    hasil = pd.read_csv(path)
    assert hasil.columns.tolist() == ["set", "id", "label", "skor"]
    assert hasil.set.unique().tolist() == ["uji", "jogja", "polos", "angka", "spasi", "mirip"]
    per_set = {nama: d.id.tolist() for nama, d in hasil.groupby("set")}
    assert per_set["uji"] == uji.id.tolist() and per_set["jogja"] == [7, 8]
    assert per_set["polos"] == per_set["angka"] == per_set["spasi"] == per_set["mirip"] == disamarkan.id.tolist()
    # lipatan yang sudah ada tidak dilatih lagi
    assert jalankan("baseline", "acak", 0, None) == path
    lain = pd.read_csv(jalankan("baseline", "video", 0, latih_baseline))
    assert lain.set.unique().tolist() == ["uji"] and lain.skor.between(0, 1).all()


def test_latih_indobert_model_kecil(tmp_path, monkeypatch):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertModel, BertTokenizer

    kata = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "main", "gacor", "halo", "bang", "yuk"]
    asal, simpan = tmp_path / "asal", tmp_path / "simpan"
    torch.manual_seed(0)
    BertModel(
        BertConfig(
            vocab_size=len(kata), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
        )
    ).save_pretrained(asal)
    BertTokenizer(vocab={k: i for i, k in enumerate(kata)}).save_pretrained(asal)
    monkeypatch.setattr(latih_mod, "NAMA_INDOBERT", str(asal))

    teks = ["main gacor yuk", "halo bang"] * 3
    uji = {"campur": ["halo", "main gacor " * 100, "halo bang yuk"], "sendiri": ["halo bang yuk"], "kosong": []}
    skor = latih_indobert(teks, [1, 0] * 3, uji, simpan=simpan)

    assert {n: len(s) for n, s in skor.items()} == {"campur": 3, "sendiri": 1, "kosong": 0}
    assert ((skor["campur"] >= 0) & (skor["campur"] <= 1)).all()
    assert skor["campur"][2] == pytest.approx(skor["sendiri"][0], abs=1e-5)
    assert skor["campur"][0] != pytest.approx(skor["campur"][2], abs=1e-6)
    model = AutoModelForSequenceClassification.from_pretrained(simpan).eval()
    ulang = latih_mod.peluang(model, AutoTokenizer.from_pretrained(simpan), uji["campur"])
    assert ulang == pytest.approx(skor["campur"], abs=1e-5)
