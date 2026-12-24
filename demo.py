"""Demo lokal: cek apakah sebuah komentar mempromosikan judi online."""

import unicodedata
from pathlib import Path

from latih import MAKS_TOKEN, peluang
from siapkan_data import normalisasi

FOLDER_MODEL = Path(__file__).parent / "model"
CONTOH = [
    "gacor parah, modal 50rb langsung cair jutaan, buruan daftar",
    "videonya bagus bang, ditunggu part 2",
    "blokir aja yang promosi judol",
]


def kata_berpengaruh(teks: str, skor) -> list[tuple[str, float]]:
    """Pengaruh tiap kata: skor awal dikurangi skor tanpa kata itu."""
    # tiap kata minimal satu token, jadi kata ke-129 dan seterusnya tidak pernah sampai ke model
    kata = teks.split()[:MAKS_TOKEN]
    if len(kata) == 1:
        # tidak ada teks tersisa sebagai pembanding, jadi dibandingkan dengan ambang keputusan 0,5
        return [(kata[0], skor(kata)[0] - 0.5)]
    awal, *tanpa = skor([" ".join(kata)] + [" ".join(kata[:i] + kata[i + 1 :]) for i in range(len(kata))])
    return [(k, awal - s) for k, s in zip(kata, tanpa)]


def periksa(teks: str, skor, hitung_token) -> tuple[str, list[tuple[str, float]]]:
    teks = normalisasi(teks)
    # normalisasi menyisakan karakter yang tampak kosong (pengisi Hangul, braille kosong, kontrol)
    if not any(unicodedata.category(h)[0] in "LNPS" and h not in "\u115f\u1160\u3164\uffa0\u2800" for h in teks):
        return "Tulis komentar dulu.", []
    p = skor([teks])[0]
    putusan = "PROMOSI JUDOL" if p >= 0.5 else "BUKAN PROMOSI JUDOL"
    pesan = f"{putusan} (keyakinan model: {round(max(p, 1 - p) * 100)}%)"
    if hitung_token(teks) > MAKS_TOKEN:
        pesan += f"\nTeks terlalu panjang, jadi dipotong: hanya {MAKS_TOKEN} token pertama yang dibaca model."
    kata = kata_berpengaruh(teks, skor)
    # model yang sangat yakin membuat selisih skor terlalu kecil untuk terlihat, jadi warnanya relatif
    puncak = max(abs(v) for _, v in kata)
    if puncak < 0.01:
        pesan += "\nTidak ada satu kata pun yang menentukan sendirian. Warna hanya menunjukkan urutan pengaruhnya."
    return pesan, [(k, v / puncak if puncak else 0.0) for k, v in kata]


def main():
    # model/awal selalu ada, jadi yang dicek config.json hasil latihan akhir
    if not (FOLDER_MODEL / "config.json").exists():
        raise SystemExit(f"Model belum ada di {FOLDER_MODEL}. Jalankan dulu: python latih.py akhir")

    import gradio as gr
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    alat = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(FOLDER_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FOLDER_MODEL).to(alat)

    def jalankan(teks):
        return periksa(
            teks,
            lambda daftar: peluang(model, tokenizer, daftar).tolist(),
            lambda t: len(tokenizer(t, verbose=False).input_ids),
        )

    with gr.Blocks(title="Cek komentar judol", analytics_enabled=False) as halaman:
        gr.Markdown(
            "# Cek komentar judol\n"
            "Tempel sebuah komentar berbahasa Indonesia, lalu model IndoBERT menebak "
            "apakah isinya promosi judi online."
        )
        masukan = gr.Textbox(label="Komentar", lines=3)
        tombol = gr.Button("Periksa", variant="primary")
        hasil = gr.Textbox(label="Hasil")
        sorotan = gr.HighlightedText(label="Kata paling berpengaruh")
        gr.Markdown(
            "Merah: kata yang mendorong ke arah promosi. Ungu: kata yang mendorong ke arah bukan promosi. "
            "Warna paling pekat adalah kata yang paling berpengaruh di komentar ini.\n\n"
            "Model bisa salah, terutama pada situs baru."
        )
        gr.Examples(CONTOH, masukan, label="Contoh")
        # bawaannya menampilkan tulisan Inggris "processing"
        tombol.click(jalankan, masukan, [hasil, sorotan], show_progress="minimal")

    # run_history=False: Gradio bawaannya menyimpan masukan di peramban
    halaman.launch(server_name="127.0.0.1", share=False, run_history=False, footer_links=[])


if __name__ == "__main__":
    main()
