import json
import os
import pickle
import shutil
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pytest

import demo
import latih as latih_mod
from demo import kata_berpengaruh, periksa
from latih import jalankan, latih_baseline, latih_indobert, samarkan
from nilai import kecocokan_label, putusan, ringkas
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


def test_penulisan_prediksi_terputus(proyek_kecil, monkeypatch):
    def putus(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(latih_mod.os, "replace", putus)
    with pytest.raises(KeyboardInterrupt):
        jalankan("baseline", "acak", 0, latih_baseline)
    assert not list(Path("hasil/prediksi").glob("*.csv"))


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


def test_putusan():
    assert [putusan(x) for x in (4.9, 5, 15, 15.1)] == ["pola", "campuran", "campuran", "nama"]
    # 0.90 - 0.75 dalam poin adalah 15.000000000000002
    assert putusan((0.90 - 0.75) * 100) == "campuran"


def test_label_manual_tidak_sah(tmp_path):
    f = tmp_path / "cek.csv"
    f.write_text("id,teks,label_manual\n7,halo,\n")
    with pytest.raises(ValueError, match="7"):
        kecocokan_label(f)


def test_kecocokan_label(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    Path("data/latih.csv").write_text("id,teks,label\n1,nan,1\n2,halo,0\n", encoding="utf-8")
    cek = Path("data/cek_label.csv")
    cek.write_text("id,teks,label_manual\n1,nan, 1 \n2,halo,1\n", encoding="utf-8")
    assert kecocokan_label(cek) == 0.5
    for isi in ("3,halo,0", "2,halo bang,0"):
        cek.write_text(f"id,teks,label_manual\n{isi}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=isi[0]):
            kecocokan_label(cek)


@pytest.fixture
def proyek_nilai(tmp_path, monkeypatch):
    """Satu baris promo bersitus per lipatan (id 0-4), angka ukurannya bisa dihitung tangan."""
    shutil.copy("situs.csv", tmp_path)
    monkeypatch.chdir(tmp_path)
    Path("hasil/prediksi").mkdir(parents=True)
    Path("data").mkdir()
    baris = [  # id, teks, label, situs, lipatan
        (0, "main alexis17 yuk", 1, "alexis17", 0),
        (1, "main sgi88 yuk", 1, "sgi88", 1),  # sekalimat dengan id 0
        (2, "daftar dora77", 1, "dora77", 2),  # kalimat baru
        (3, "gas alexis17", 1, "alexis17", 3),  # sekalimat dengan id 8, bukan promosi
        (4, "wd lancar weton88", 1, "weton88", 4),  # kalimat baru
        (5, "promo tanpa nama", 1, "", 0),
        (8, "gas", 0, "", 0),
    ] + [(10 + k, f"halo {k}", 0, "", k) for k in range(1, 5)]
    data = pd.DataFrame(baris, columns=["id", "teks", "label", "situs", "k"])
    data = data.assign(lipatan_acak=data.k, lipatan_video=data.k, lipatan_situs=data.k)
    data.to_csv("data/latih.csv", index=False)
    tertangkap = {"acak": {0, 1, 2, 3, 4}, "video": set(), "situs": {0, 1, 2}}
    for ujian, kena in tertangkap.items():
        for k in range(5):
            hasil = [("uji", r.id, r.label, 0.5 if r.id in kena else 0.49) for r in data[data.k == k].itertuples()]
            if ujian == "acak":
                hasil += [("jogja", 1, 0, 0.9 if k == 0 else 0.1), ("jogja", 2, 1, 0.9 if k < 3 else 0.1)]
                hasil += [(s, k, 1, 0.1 if s == "angka" and k < 2 else 0.9) for s in ("polos", "angka", "spasi", "mirip")]
            pd.DataFrame(hasil, columns=["set", "id", "label", "skor"]).to_csv(
                f"hasil/prediksi/baseline_{ujian}_{k}.csv", index=False
            )


def test_ringkas(proyek_nilai):
    tabel = ringkas()
    nilai = tabel.set_index(["ujian", "ukuran"]).nilai
    assert nilai["acak", "recall_bersitus"] == 1
    assert nilai["situs", "recall_bersitus"] == pytest.approx(3 / 5)
    assert nilai["situs", "turun_situs"] == pytest.approx(40)
    assert nilai["situs", "recall_bersitus_kalimat_baru"] == pytest.approx(1 / 2)
    assert nilai["situs", "jumlah_kalimat_baru"] == 2
    assert nilai["jogja", "salah_tuduh"] == pytest.approx(1 / 5)
    assert (nilai["jogja", "jogja_promo_tertangkap"], nilai["jogja", "jogja_promo_total"]) == (3, 5)
    assert nilai["penyamaran", "turun_angka"] == pytest.approx(40)
    assert nilai["penyamaran", "turun_spasi"] == 0
    # recall per lipatan uji acak: 0.5, 1, 1, 1, 1
    acak = tabel[(tabel.ujian == "acak") & (tabel.ukuran == "recall")].iloc[0]
    assert (acak.nilai, acak.simpangan) == (pytest.approx(0.9), pytest.approx(0.05**0.5))
    assert tabel.nilai.notna().all()
    assert pd.read_csv("hasil/ringkasan.csv").columns.tolist() == ["model", "ujian", "ukuran", "nilai", "simpangan"]


def test_ringkas_menolak_lipatan_yang_kurang(proyek_nilai):
    Path("hasil/prediksi/baseline_situs_3.csv").unlink()
    with pytest.raises(ValueError, match="baseline_situs_3"):
        ringkas()


class Jahat:
    def __reduce__(self):
        return os.system, ("touch terjalankan",)


@pytest.mark.parametrize("letak", ["pembuka", "isi"])
def test_pemuat_terbatas_menolak_rujukan_lain(tmp_path, monkeypatch, letak):
    import torch

    monkeypatch.chdir(tmp_path)
    if letak == "pembuka":
        # format lama membaca beberapa pickle pembuka lewat pickle_module.load
        Path("a.bin").write_bytes(pickle.dumps(Jahat(), protocol=2))
    else:
        torch.save({"a": Jahat()}, "a.bin", _use_new_zipfile_serialization=False)
    with pytest.raises(pickle.UnpicklingError, match="system"):
        latih_mod.muat_aman("a.bin")
    assert not Path("terjalankan").exists()


def test_pemuat_terbatas_membaca_format_lama(tmp_path):
    import torch

    asal = OrderedDict(a=torch.arange(6.0).reshape(2, 3), b=torch.ones(4))
    torch.save(asal, tmp_path / "a.bin", _use_new_zipfile_serialization=False)
    hasil = latih_mod.muat_aman(tmp_path / "a.bin")
    assert hasil.keys() == asal.keys() and all(torch.equal(hasil[k], asal[k]) for k in asal)


@pytest.mark.parametrize("rusak", [None, "kurang", "lebih"])
def test_model_awal_mengubah_checkpoint_sekali(tmp_path, monkeypatch, rusak):
    import huggingface_hub
    import torch
    from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizer

    sumber = tmp_path / "sumber"
    bert = BertModel(
        BertConfig(vocab_size=6, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, num_labels=5)
    )
    bert.config.save_pretrained(sumber)
    BertTokenizer(vocab={k: i for i, k in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "halo"])}).save_pretrained(sumber)
    bobot = bert.state_dict()
    if rusak == "kurang":
        del bobot["pooler.dense.weight"]
    if rusak == "lebih":
        bobot["cls.lain"] = torch.ones(1)
    torch.save(bobot, sumber / "pytorch_model.bin", _use_new_zipfile_serialization=False)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(latih_mod, "NAMA_INDOBERT", "tidak/ada")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(sumber))

    if rusak:
        with pytest.raises(RuntimeError, match="pooler.dense.weight|cls.lain"):
            latih_mod.model_awal()
        assert not Path("model/awal").exists()
        return
    assert latih_mod.model_awal() == str(Path("model/awal"))
    model = AutoModel.from_pretrained("model/awal")
    assert model.config.num_labels == 2
    assert all(torch.equal(model.state_dict()[k], v) for k, v in bobot.items())
    assert AutoTokenizer.from_pretrained("model/awal")("halo").input_ids == [2, 5, 3]
    assert Path("model/awal/model.safetensors").exists()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", None)
    assert latih_mod.model_awal() == str(Path("model/awal"))


def skor_palsu(daftar):
    return [0.9 if "gacor" in t else 0.1 for t in daftar]


def test_kata_berpengaruh():
    assert max(kata_berpengaruh("situs gacor banget", skor_palsu), key=lambda x: x[1])[0] == "gacor"


def test_kata_tunggal_tidak_menilai_teks_kosong():
    def skor(daftar):
        assert all(daftar)
        return skor_palsu(daftar)

    assert kata_berpengaruh("gacor", skor) == [("gacor", pytest.approx(0.4))]


@pytest.mark.parametrize("p,warna", [(0.9, 1), (0.0003, -1), (0.5, 0)])
def test_warna_kata_tunggal(p, warna):
    assert periksa("halo", lambda daftar: [p] * len(daftar), lambda t: 1)[1] == [("halo", warna)]


@pytest.mark.parametrize("teks", ["", "   ", "\u200b", "\u3164", "\u115f", "\u2800", "\u034f", "\ufe0f", "\x00"])
def test_masukan_kosong(teks):
    assert periksa(teks, skor_palsu, len) == ("Tulis komentar dulu.", [])


@pytest.mark.parametrize("teks,putusan_", [("Situs GA\u200bCOR", "PROMOSI JUDOL"), ("halo bang", "BUKAN PROMOSI JUDOL")])
def test_putusan_demo(teks, putusan_):
    pesan, kata = periksa(teks, skor_palsu, lambda t: 4)
    assert pesan.startswith(putusan_) and "90%" in pesan and "dipotong" not in pesan
    assert [k for k, _ in kata] == normalisasi(teks).split()


@pytest.mark.parametrize("teks", ["\U0001f525", "halo\u3164bang", "halo \u2800 bang \ufe0f"])
def test_emoji_atau_teks_bercampur_tetap_dinilai(teks):
    assert periksa(teks, skor_palsu, lambda t: 4)[0].startswith("BUKAN PROMOSI JUDOL")


def skor_bobot(bobot):
    return lambda daftar: [0.5 + sum(bobot.get(k, 0) for k in t.split()) for t in daftar]


@pytest.mark.parametrize("skala", [0.4, 0.001])
def test_warna_dibagi_pengaruh_terbesar(skala):
    skor = skor_bobot({"a": skala / 2, "b": -skala, "c": skala / 4})
    pesan, kata = periksa("a b c", skor, lambda t: 3)
    assert [k for k, _ in kata] == ["a", "b", "c"]
    assert [v for _, v in kata] == pytest.approx([0.5, -1, 0.25])
    assert ("Tidak ada satu kata pun" in pesan) == (skala < 0.01)


@pytest.mark.parametrize("p,putusan_", [(0.9, "PROMOSI"), (0.1, "BUKAN")])
def test_semua_pengaruh_nol(p, putusan_):
    pesan, kata = periksa("halo bang", lambda daftar: [p] * len(daftar), lambda t: 2)
    assert pesan.startswith(putusan_)
    assert pesan.endswith(
        "\nTidak ada satu kata pun yang menentukan sendirian. Warna hanya menunjukkan urutan pengaruhnya."
    )
    assert kata == [("halo", 0), ("bang", 0)]


def test_teks_panjang_diberi_tahu():
    pesan, kata = periksa("gacor " * 200, skor_palsu, lambda t: len(t.split()))
    assert "dipotong" in pesan
    # kata di luar jendela model tidak dihitung
    assert len(kata) == latih_mod.MAKS_TOKEN


def test_contoh_demo_tanpa_nama_situs():
    assert not any(posisi_situs(normalisasi(t), POLA) for t in demo.CONTOH)


def test_demo_tanpa_model(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "FOLDER_MODEL", tmp_path)
    (tmp_path / "awal").mkdir()
    (tmp_path / "awal" / "config.json").write_text("{}")
    with pytest.raises(SystemExit, match="python latih.py akhir"):
        demo.main()
