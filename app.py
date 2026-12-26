import os
import re
import glob
import numpy as np
import pandas as pd
import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import google.generativeai as genai

# --- SAYFA AYARLARI ---
st.set_page_config(
    page_title="Türkçe Sağlık Bilgi Asistanı",
    page_icon="ikon.png" if os.path.exists("ikon.png") else "🩺",
    layout="wide",
)

# --- YARDIMCI FONKSİYONLAR ---
def metin_temizle(metin):
    if not isinstance(metin, str):
        return ""
    metin = metin.replace("İ", "i").replace("I", "ı").lower()
    metin = re.sub(r"[^a-zçğıöşü0-9\s]", " ", metin)
    return re.sub(r"\s+", " ", metin).strip()


def pdf_parcala(klasor="ilac_pdf", kelime_limiti=250, ortusme=50):
    parcalar = []
    if not os.path.exists(klasor):
        return parcalar

    for pdf_yolu in sorted(glob.glob(os.path.join(klasor, "*.pdf"))):
        dosya_adi = os.path.basename(pdf_yolu)
        ilac_adi = re.sub(r"\.pdf$", "", dosya_adi, flags=re.IGNORECASE)
        ilac_adi = re.sub(r"\.pdf$", "", ilac_adi, flags=re.IGNORECASE).replace("_", " ").replace("-", " ").upper()
        try:
            reader = PdfReader(pdf_yolu)
            tam_metin = "\n".join(page.extract_text() or "" for page in reader.pages)
            kelimeler = tam_metin.split()
            adim = max(1, kelime_limiti - ortusme)
            for i in range(0, len(kelimeler), adim):
                blok = " ".join(kelimeler[i : i + kelime_limiti]).strip()
                if len(blok) > 50:
                    parcalar.append({
                        "baslik": f"{ilac_adi} Prospektüs (KÜB/KT)",
                        "icerik": blok,
                        "kaynak": dosya_adi,
                        "kategori": "İlaç Prospektüsü",
                    })
        except Exception:
            continue
    return parcalar


def csv_yukle_standart(dosya_yolu, varsayilan_kategori):
    if not os.path.exists(dosya_yolu):
        return pd.DataFrame(columns=["baslik", "icerik", "kaynak", "kategori"])
    df = pd.read_csv(dosya_yolu)
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ["baslik", "title", "konu", "ilac", "hastalik", "test_adi", "tahlil"]:
            col_map[c] = "baslik"
        elif cl in ["icerik", "text", "metin", "aciklama", "ozet", "content"]:
            col_map[c] = "icerik"
        elif cl in ["kaynak", "source", "url", "dosya"]:
            col_map[c] = "kaynak"
        elif cl in ["kategori", "category", "tur"]:
            col_map[c] = "kategori"
    df = df.rename(columns=col_map)
    if "baslik" not in df.columns:
        df["baslik"] = df.iloc[:, 0].astype(str)
    if "icerik" not in df.columns:
        df["icerik"] = df.iloc[:, -1].astype(str)
    if "kaynak" not in df.columns:
        df["kaynak"] = dosya_yolu
    if "kategori" not in df.columns:
        df["kategori"] = varsayilan_kategori
    return df[["baslik", "icerik", "kaynak", "kategori"]].fillna("")


# --- VERİ VE MODELLERİ ÖNBELLEĞE AL ---
@st.cache_resource(show_spinner="Veri seti ve modeller yükleniyor...")
def sistem_hazirla():
    df_ana = csv_yukle_standart("ilac_hastalik_guncel.csv", "Genel Sağlık")
    if df_ana.empty:
        df_ana = csv_yukle_standart("ilac_hastalik_veriseti.csv", "Genel Sağlık")

    df_tahlil = csv_yukle_standart("medlineplus_tahlil_resmi.csv", "Tahlil")
    pdf_verileri = pdf_parcala("ilac_pdf")
    df_pdf = pd.DataFrame(pdf_verileri) if pdf_verileri else pd.DataFrame(
        columns=["baslik", "icerik", "kaynak", "kategori"]
    )

    df = pd.concat([df_ana, df_tahlil, df_pdf], ignore_index=True)
    df["birlesik_metin"] = (df["baslik"].astype(str) + " " + df["icerik"].astype(str)).apply(metin_temizle)

    # BM25 İndeksi
    tokenized_corpus = [doc.split() for doc in df["birlesik_metin"]]
    bm25 = BM25Okapi(tokenized_corpus)

    # Multilingual-E5 Modeli ve Vektörler
    e5_model = SentenceTransformer("intfloat/multilingual-e5-small")
    vektor_dosyasi = "e5_dokuman_vektorleri_yeni.npy"
    vektorler = None
    if os.path.exists(vektor_dosyasi):
        yuklenen = np.load(vektor_dosyasi)
        if len(yuklenen) == len(df):
            vektorler = yuklenen

    if vektorler is None:
        pasajlar = ("passage: " + df["birlesik_metin"]).tolist()
        vektorler = e5_model.encode(pasajlar, normalize_embeddings=True, show_progress_bar=False)

    return df, bm25, e5_model, vektorler


def normalize_et(skorlar):
    skorlar = np.array(skorlar, dtype=float)
    min_s, max_s = skorlar.min(), skorlar.max()
    if max_s - min_s < 1e-9:
        return np.zeros_like(skorlar)
    return (skorlar - min_s) / (max_s - min_s)


def hibrit_ara(sorgu, df, bm25, e5_model, vektorler, top_k=3):
    sorgu_temiz = metin_temizle(sorgu)

    # BM25 Skoru (%45)
    bm25_skor = normalize_et(bm25.get_scores(sorgu_temiz.split()))

    # E5 Skoru (%55)
    q_vec = e5_model.encode(["query: " + sorgu_temiz], normalize_embeddings=True)[0]
    e5_skor = normalize_et(np.dot(vektorler, q_vec))

    toplam_skor = 0.45 * bm25_skor + 0.55 * e5_skor

    # İlaç adı / prospektüs ve tahlil önceliklendirme
    sorgu_kelimeler = set(sorgu_temiz.split())
    tahlil_anahtar = {"tahlil", "kan", "deger", "değeri", "referans", "yuksek", "dusuk", "ferritin", "hemoglobin", "vitamin", "tsh"}
    tahlil_mi = bool(sorgu_kelimeler & tahlil_anahtar)

    for idx, row in df.iterrows():
        baslik_t = metin_temizle(row["baslik"])
        kaynak_t = metin_temizle(row["kaynak"])
        if tahlil_mi and "tahlil" in metin_temizle(row["kategori"]):
            toplam_skor[idx] += 0.35
        for k in sorgu_kelimeler:
            if len(k) >= 4 and (k in baslik_t or k in kaynak_t):
                if row["kategori"] == "İlaç Prospektüsü":
                    toplam_skor[idx] += 0.8
                else:
                    toplam_skor[idx] += 0.25

    en_iyi_idx = np.argsort(toplam_skor)[::-1][:top_k]
    sonuclar = df.iloc[en_iyi_idx].copy()
    sonuclar["skor"] = toplam_skor[en_iyi_idx]
    return sonuclar


def gemini_ozetle(sorgu, kaynaklar_df):
    api_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
    if not api_key:
        return "⚠️ `GEMINI_API_KEY` ayarlanmamış. Streamlit Cloud → Settings → Secrets bölümünden anahtarını ekleyebilirsin. Aşağıdaki kaynaklardan ham bilgileri inceleyebilirsin."

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-3.5-flash-lite")

    baglam = ""
    for i, (_, row) in enumerate(kaynaklar_df.iterrows(), 1):
        baglam += f"\n--- KAYNAK {i}: {row['baslik']} ({row['kaynak']}) ---\n{str(row['icerik'])[:1500]}\n"

    prompt = f"""Sen güvenilir bir Türkçe sağlık ve ilk yardım bilgi asistanısın.
Aşağıdaki kaynaklara dayanarak kullanıcının sorusunu açık, anlaşılır ve madde madde yanıtla.
Tıbbi tanı koyma; gerekirse bir doktora veya 112'ye başvurulması gerektiğini kısaca hatırlat.

Kullanıcı Sorusu: {sorgu}

Kaynaklar:
{baglam}
"""
    try:
        yanit = model.generate_content(prompt)
        return yanit.text
    except Exception as e:
        return f"Özet oluşturulurken bir hata oluştu: {e}"


# --- ARAYÜZ ---
st.title("🩺 Türkçe Sağlık, İlk Yardım ve İlaç Bilgi Asistanı")
st.caption("BM25 + Multilingual-E5 Hibrit Arama & RAG Tabanlı Akıllı Bilgi Sistemi")

df, bm25, e5_model, vektorler = sistem_hazirla()

with st.sidebar:
    if os.path.exists("ikon.png"):
        st.image("ikon.png", width=110)
    st.subheader("Sistem Bilgisi")
    st.write(f"📚 Toplam Belge Parçası: **{len(df)}**")
    st.write("🔍 Arama Motoru: **%45 BM25 + %55 Multilingual-E5**")
    st.divider()
    st.info("Bu uygulama bilgilendirme amaçlıdır, tıbbi tanı veya tedavi yerine geçmez. Acil durumlarda **112**'yi arayın.")

if "mesajlar" not in st.session_state:
    st.session_state.mesajlar = []

# Örnek soru butonları (sadece sohbet boşken görünür)
if not st.session_state.mesajlar:
    st.markdown("##### 💡 Hızlı Başlangıç — Bir örnek soru seçebilirsin:")
    ornekler = [
        "Parol ne işe yarar, nasıl kullanılır?",
        "Yanık durumunda ilk yardım nasıl yapılır?",
        "Augmentin yan etkileri nelerdir?",
        "Ferritin düşüklüğü nedir?",
    ]
    cols = st.columns(2)
    secilen_ornek = None
    for i, ornek in enumerate(ornekler):
        if cols[i % 2].button(ornek, use_container_width=True):
            secilen_ornek = ornek
else:
    secilen_ornek = None

for mesaj in st.session_state.mesajlar:
    with st.chat_message(mesaj["rol"]):
        st.markdown(mesaj["icerik"])

sorgu = st.chat_input("Örn: Parol ne işe yarar? / Yanık durumunda ilk yardım nasıl yapılır?")
if secilen_ornek:
    sorgu = secilen_ornek

if sorgu:
    st.session_state.mesajlar.append({"rol": "user", "icerik": sorgu})
    with st.chat_message("user"):
        st.markdown(sorgu)

    with st.chat_message("assistant"):
        with st.spinner("Kaynaklar taranıyor ve yanıt hazırlanıyor..."):
            sonuclar = hibrit_ara(sorgu, df, bm25, e5_model, vektorler, top_k=3)
            yanit = gemini_ozetle(sorgu, sonuclar)
            st.markdown(yanit)

            with st.expander("📄 Getirilen Kaynaklar (En İyi 3)"):
                for i, (_, row) in enumerate(sonuclar.iterrows(), 1):
                    st.markdown(f"**{i}. {row['baslik']}** — `{row['kaynak']}` *(Skor: {row['skor']:.2f})*")
                    st.write(str(row["icerik"])[:600] + ("..." if len(str(row["icerik"])) > 600 else ""))
                    st.divider()

    st.session_state.mesajlar.append({"rol": "assistant", "icerik": yanit})
    st.rerun()
