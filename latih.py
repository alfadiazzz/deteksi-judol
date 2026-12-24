"""Melatih baseline dan IndoBERT, lalu menulis peluang promosi per lipatan."""

import argparse
import os
import pickle
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from siapkan_data import JUMLAH_LIPATAN, muat_situs, posisi_situs

NAMA_INDOBERT = "indobenchmark/indobert-base-p1"
REVISI = "c2cd0b51ddce6580eb35263b39b0a1e5fb0a39e2"
# satu-satunya rujukan di pytorch_model.bin pada revisi itu
RUJUKAN_BOLEH = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch", "FloatStorage"),
}
BATCH = 32
MAKS_TOKEN = 128
EPOCH = 3
UJIAN = ("acak", "video", "situs")
TUKAR = {
    "angka": str.maketrans("aeiosg", "431059"),
    # a e o p c x i s Kiril, yang tidak dipulihkan NFKC
    "mirip": str.maketrans("aeopcxis", "\u0430\u0435\u043e\u0440\u0441\u0445\u0456\u0455"),
}


def samarkan(teks: str, pola, cara: str) -> str | None:
    """Menyamarkan nama situs yang tertulis utuh pada teks yang sudah dinormalisasi."""
    utuh = [(awal, akhir) for awal, akhir, situs in posisi_situs(teks, pola) if teks[awal:akhir] in pola[situs]]
    if not utuh:
        return None
    for awal, akhir in reversed(utuh):
        nama = teks[awal:akhir]
        samar = " ".join(nama) if cara == "spasi" else nama.translate(TUKAR[cara])
        teks = teks[:awal] + samar + teks[akhir:]
    return teks


def latih_baseline(teks, label, uji: dict[str, list[str]]) -> dict[str, np.ndarray]:
    vektor = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    model = LogisticRegression(max_iter=1000).fit(vektor.fit_transform(teks), label)
    return {n: model.predict_proba(vektor.transform(t))[:, 1] if t else np.empty(0) for n, t in uji.items()}


class _Unpickler(pickle.Unpickler):
    def find_class(self, modul, nama):
        if (modul, nama) not in RUJUKAN_BOLEH:
            raise pickle.UnpicklingError(f"rujukan ditolak: {modul}.{nama}")
        return super().find_class(modul, nama)


def muat_aman(path) -> dict:
    """Membaca checkpoint pickle lama tanpa bisa menjalankan kode di dalamnya."""
    import torch

    # load juga harus dibatasi: torch memakainya untuk pickle pembuka format lama
    terbatas = types.SimpleNamespace(
        __name__="pickle_terbatas", Unpickler=_Unpickler, load=lambda f, **k: _Unpickler(f, **k).load()
    )
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=terbatas)


def model_awal() -> str:
    """Folder IndoBERT awal; checkpoint pickle diubah ke safetensors satu kali."""
    if os.path.isdir(NAMA_INDOBERT):
        return NAMA_INDOBERT
    tujuan = Path("model/awal")
    if tujuan.exists():
        return str(tujuan)

    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    asal = Path(
        snapshot_download(
            NAMA_INDOBERT,
            revision=REVISI,
            allow_patterns=["config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json", "pytorch_model.bin"],
        )
    )
    config = AutoConfig.from_pretrained(asal)
    config.num_labels = 2
    model = AutoModel.from_config(config)
    kurang, lebih = model.load_state_dict(muat_aman(asal / "pytorch_model.bin"), strict=False)
    lebih = [k for k in lebih if not k.endswith("position_ids")]
    if kurang or lebih:
        raise RuntimeError(f"bobot tidak cocok, kurang: {kurang}, lebih: {lebih}")

    # ganti nama di akhir agar konversi yang terputus tidak dianggap selesai
    sementara = tujuan.with_suffix(".tmp")
    model.save_pretrained(sementara)
    AutoTokenizer.from_pretrained(asal).save_pretrained(sementara)
    os.replace(sementara, tujuan)
    return str(tujuan)


def _token(tokenizer, teks, alat):
    return tokenizer(teks, padding=True, truncation=True, max_length=MAKS_TOKEN, return_tensors="pt").to(alat)


def peluang(model, tokenizer, teks: list[str]) -> np.ndarray:
    """Peluang promosi, urut sesuai teks masukan."""
    import torch

    model.eval()
    hasil = []
    with torch.no_grad():
        for i in range(0, len(teks), BATCH):
            keluaran = model(**_token(tokenizer, teks[i : i + BATCH], model.device)).logits
            hasil += keluaran.softmax(-1)[:, 1].tolist()
    return np.array(hasil, dtype=float)


def latih_indobert(teks, label, uji: dict[str, list[str]], simpan: Path | None = None) -> dict[str, np.ndarray]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # sebelum seed: konversi pertama ikut memakai angka acak
    asal = model_awal()
    mulai = time.time()
    # sebelum memuat model: lapisan klasifikasinya diisi acak
    torch.manual_seed(42)
    alat = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(asal)
    model = AutoModelForSequenceClassification.from_pretrained(asal, num_labels=2).to(alat)
    pengoptimal = torch.optim.AdamW(model.parameters(), lr=2e-5)
    teks, label = list(teks), torch.tensor(list(label), device=alat)

    model.train()
    for epoch in range(EPOCH):
        total = 0.0
        batch = torch.randperm(len(teks)).split(BATCH)
        for pilih in batch:
            masukan = _token(tokenizer, [teks[i] for i in pilih.tolist()], alat)
            rugi = model(**masukan, labels=label[pilih.to(alat)]).loss
            pengoptimal.zero_grad()
            rugi.backward()
            pengoptimal.step()
            total += rugi.item()
        print(f"epoch {epoch + 1}/{EPOCH}: rugi {total / len(batch):.4f}, {time.time() - mulai:.0f} dtk", flush=True)

    if simpan:
        model.save_pretrained(simpan)
        tokenizer.save_pretrained(simpan)
    return {n: peluang(model, tokenizer, t) for n, t in uji.items()}


def _baca(path: str) -> pd.DataFrame:
    # ada komentar yang isinya "nan"
    return pd.read_csv(path, keep_default_na=False)


def jalankan(model: str, ujian: str, lipatan: int, pelatih) -> Path:
    tujuan = Path("hasil/prediksi") / f"{model}_{ujian}_{lipatan}.csv"
    if tujuan.exists():
        return tujuan
    data = _baca("data/latih.csv")
    di_uji = data[f"lipatan_{ujian}"] == lipatan
    latih, uji = data[~di_uji], data[di_uji]

    himpunan = {"uji": (uji, uji.teks.tolist())}
    if ujian == "acak":
        jogja = _baca("data/jogja.csv")
        himpunan["jogja"] = (jogja, jogja.teks.tolist())
        pola = muat_situs()
        promo = uji[uji.label == 1]
        samar = {cara: [samarkan(t, pola, cara) for t in promo.teks] for cara in ("angka", "spasi", "mirip")}
        utuh = [s is not None for s in samar["angka"]]
        polos = promo[utuh]
        himpunan["polos"] = (polos, polos.teks.tolist())
        for cara, daftar in samar.items():
            himpunan[cara] = (polos, [s for s in daftar if s is not None])

    skor = pelatih(latih.teks.tolist(), latih.label.tolist(), {n: t for n, (_, t) in himpunan.items()})

    hasil = pd.concat(
        [df[["id", "label"]].assign(set=nama, skor=skor[nama]) for nama, (df, _) in himpunan.items()]
    )
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    # ganti nama di akhir agar pelatihan yang terputus tidak dianggap selesai
    sementara = tujuan.with_suffix(".tmp")
    hasil[["set", "id", "label", "skor"]].to_csv(sementara, index=False)
    os.replace(sementara, tujuan)
    return tujuan


def main():
    argumen = argparse.ArgumentParser(description=__doc__)
    argumen.add_argument("model", choices=["baseline", "indobert", "akhir"])
    argumen.add_argument("--ujian", choices=UJIAN)
    argumen.add_argument("--lipatan", type=int, choices=range(JUMLAH_LIPATAN))
    a = argumen.parse_args()

    if a.model == "akhir":
        data = _baca("data/latih.csv")
        latih_indobert(data.teks, data.label, {}, simpan=Path("model"))
        return
    pelatih = latih_baseline if a.model == "baseline" else latih_indobert
    for ujian in [a.ujian] if a.ujian else UJIAN:
        for lipatan in range(JUMLAH_LIPATAN) if a.lipatan is None else [a.lipatan]:
            print(jalankan(a.model, ujian, lipatan, pelatih), flush=True)


if __name__ == "__main__":
    main()
