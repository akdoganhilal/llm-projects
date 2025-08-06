import datetime
import streamlit as st
import google.generativeai as genai
import chromadb
from sentence_transformers import SentenceTransformer
import PyPDF2
import hashlib
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from collections import defaultdict
import torch
import re
import nltk
from nltk.tokenize import sent_tokenize
import time
import sys
import random

API_KEY = st.secrets["API_KEY"]
genai.configure(api_key=API_KEY)
gemini = genai.GenerativeModel("gemini-1.5-flash") 

try:
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
except NotImplementedError as e:
    print(f"Model yüklemede bir sorun oluştu (konsol): {e}. Alternatif yöntem deneniyor...", file=sys.stderr)
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device='meta')
    embedding_model.to_empty(device='cpu')
except Exception as e:
    st.error(f"Beklenmedik bir hata oluştu: {e}. Uygulama başlatılamıyor.")
    st.stop()

def metni_temizle(metin):
    metin = re.sub(r'\n+', ' ', metin)
    metin = re.sub(r'-\s+', '', metin)
    metin = re.sub(r'\s+', ' ', metin)
    return metin.strip()

def pdfoku(dosya):
    dosya.seek(0)
    reader = PyPDF2.PdfReader(dosya)
    metin = ''
    for sayfa in reader.pages:
        sayfa_metni = sayfa.extract_text()
        if sayfa_metni:
            metin += sayfa_metni + "\n"
    return metin

def parcalacumle(metin, max_cumle=5):
    cumleler = sent_tokenize(metin)
    parcalar = []
    for i in range(0, len(cumleler), max_cumle):
        parca = " ".join(cumleler[i:i+max_cumle])
        parcalar.append(parca)
    return parcalar

def hash_dosya_icerik(icerik):
    return hashlib.md5(icerik.encode("utf-8")).hexdigest()

def metni_ozetle(metin, model):
    max_input_tokens = 25000
    if len(metin) > max_input_tokens:
        metin = metin[:max_input_tokens] + "\n\n(Metin çok uzun olduğu için özet belgenin sadece ilk kısmına odaklanmıştır.)"

    prompt = f"""Aşağıdaki metnin önemli noktalarını içeren, anlaşılır ve özlü bir özetini çıkar.
    Özet en fazla 3-5 paragraf uzunluğunda olsun.

    Metin:
    {metin}

    Özet:
    """
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        error_message = str(e)
        if "429 You exceeded your current quota" in error_message:
            retry_after_seconds = e.retry_delay.seconds if hasattr(e, 'retry_delay') and e.retry_delay is not None else 60
            print(f"API Kota Aşıldı Uyarısı (Konsol): {int(retry_after_seconds)} saniye bekleniyor... Hata: {e}", file=sys.stderr)

            st.error("API kullanım kotanız aşıldı. Lütfen daha sonra tekrar deneyin veya Google Cloud Console'dan kota detaylarınızı kontrol edin.")
            st.stop()

        else:
            print(f"Özetleme sırasında beklenmedik hata (konsol): {e}", file=sys.stderr)
            return "Özetleme yapılamadı."

def anahtar_kelime_cikar(metin, model):
    """
    Verilen metinden Gemini modeli kullanarak en önemli 5 ila 10 anahtar kelime veya ifadeyi çıkarır.
    Metin çok uzunsa kırpma işlemi yapar ve API kota hatalarını yönetir.
    """
    max_input_tokens = 25000
    if len(metin) > max_input_tokens:
        metin = metin[:max_input_tokens] + "..."

    prompt = f"""Aşağıdaki metinden en önemli 5 ila 10 adet anahtar kelime veya anahtar ifadeyi (keyphrase) virgülle ayırarak listele.
    Sadece anahtar kelimeleri/ifadeleri listele, başka açıklama yapma.

    Metin:
    {metin}

    Anahtar Kelimeler:
    """
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        error_message = str(e)
        if "429 You exceeded your current quota" in error_message:
            retry_after_seconds = e.retry_delay.seconds if hasattr(e, 'retry_delay') and e.retry_delay is not None else 60
            print(f"API Kota Aşıldı Uyarısı (Anahtar Kelime - Konsol): {int(retry_after_seconds)} saniye bekleniyor... Hata: {e}", file=sys.stderr)
            st.error("API kullanım kotanız aşıldı (Anahtar Kelime Çıkarma). Lütfen daha sonra tekrar deneyin veya Google Cloud Console'dan kota detaylarınızı kontrol edin.")
            st.stop()
        else:
            print(f"Anahtar kelime çıkarma sırasında beklenmedik hata (konsol): {e}", file=sys.stderr)
            return "Anahtar kelime çıkarılamadı."

def temizle_konu_basligi(metin):
    """
    Modelin yanıtındaki olası ön ekleri, etiketleri ve gereksiz açıklamaları temizler.
    Başlıkları Türkçe imla kurallarına uygun olarak düzenler (ilk harfi büyük).
    """
    if not metin:
        return ""
    
    temiz_metin = re.sub(r'^(konu başlığı|konu|başlık|cevap|yanıt|açıklama|topic|title|başlık|konu başlığı):?\s*', '', metin, flags=re.IGNORECASE).strip()
    temiz_metin = re.sub(r'^["\']|["\']$', '', temiz_metin)
    temiz_metin = re.sub(r'\s+', ' ', temiz_metin).strip()
    temiz_metin = temiz_metin.replace('.', '')

    if temiz_metin:
        return temiz_metin[0].upper() + temiz_metin[1:].lower()
    return ""

# Tarih
aylar_turkce = {
    'January': 'Ocak',
    'February': 'Şubat',
    'March': 'Mart',
    'April': 'Nisan',
    'May': 'Mayıs',
    'June': 'Haziran',
    'July': 'Temmuz',
    'August': 'Ağustos',
    'September': 'Eylül',
    'October': 'Ekim',
    'November': 'Kasım',
    'December': 'Aralık'
}
current_date_ingilizce = datetime.datetime.now().strftime("%d %B %Y")
ingilizce_ay = datetime.datetime.now().strftime("%B")
turkce_ay = aylar_turkce.get(ingilizce_ay, ingilizce_ay)
current_date_turkce = current_date_ingilizce.replace(ingilizce_ay, turkce_ay)

col1, col2, col3 = st.columns([0.2, 0.6, 0.2])
with col3:
    st.markdown(f"**{current_date_turkce}**", unsafe_allow_html=True)

# Logo
logo_dosyasi = "logo.png" 
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.image(logo_dosyasi, width=300)

st.markdown("-----")
st.set_page_config(page_title="SmartStudy AI", page_icon="📘")
st.title("📘 Kişisel Öğrenme Koçun")

# Streamlit 
if 'uploaded_files_data' not in st.session_state:
    st.session_state.uploaded_files_data = {}
if 'processed_pdfs_list_session' not in st.session_state:
    st.session_state.processed_pdfs_list_session = []
if 'max_topics_per_pdf' not in st.session_state:
    st.session_state.max_topics_per_pdf = 3
if 'search_history' not in st.session_state:
    st.session_state.search_history = []

# PDF Yükleyici Yan Menü
with st.sidebar:
    st.header("📚 PDF Yükle")
    uploaded_files = st.file_uploader("Dosyaları Buraya Sürükle veya Gözat", type=["pdf"], accept_multiple_files=True, key="main_file_uploader")
    st.markdown("---")
    st.info("Uygulamadan memnun kaldıysanız oy verebilirsiniz")

    oy_degeri = st.slider(
        "★★★★★", 
        min_value=1,
        max_value=5,
        value=5, 
        step=1,
        help="Uygulamaya 1'den 5'e kadar oy verin."
    )
    
    if st.button("Oy Ver"):
        st.success(f"Teşekkür ederiz! {oy_degeri} yıldız oyu alındı.")
        with open("oylar.txt", "a") as f:
            f.write(f"Zaman: {time.time()}, Oy: {oy_degeri}\n")

# Ana Uygulama Mantığı 
if uploaded_files:
    koleksiyon_adi = "smartstudy_main_data"
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name=koleksiyon_adi)

    current_uploaded_hashes = {hashlib.md5(f.getvalue()).hexdigest() for f in uploaded_files}

    st.session_state.processed_pdfs_list_session = [
        pdf_data_item for pdf_data_item in st.session_state.processed_pdfs_list_session
        if pdf_data_item["hash"] in current_uploaded_hashes
    ]

    st.info(f"{len(uploaded_files)} PDF dosyası yükleniyor...")

    overall_processing_bar = st.progress(0)
    overall_processing_text = st.empty()

    for idx, pdf_dosya in enumerate(uploaded_files):
        pdf_content_hash = hashlib.md5(pdf_dosya.getvalue()).hexdigest()

        is_already_in_session_state = pdf_content_hash in st.session_state.uploaded_files_data

        existing_pdf_metadata_in_db = collection.get(
            where={"$and": [
                {"type": {"$eq": "pdf_metadata"}},
                {"pdf_hash": {"$eq": pdf_content_hash}}
            ]},
            limit=1
        )
        is_in_db = existing_pdf_metadata_in_db and existing_pdf_metadata_in_db["ids"]

        overall_processing_text.text(f"İşleniyor: {pdf_dosya.name} ({idx + 1}/{len(uploaded_files)})")
        overall_processing_bar.progress((idx + 1) / len(uploaded_files))

        if not is_already_in_session_state:
            if is_in_db:
                metin = pdfoku(pdf_dosya)
                temiz_pdf_metni = metni_temizle(metin)
                pdf_parcalari = parcalacumle(temiz_pdf_metni)

                pdf_data = {
                    "name": pdf_dosya.name,
                    "hash": pdf_content_hash,
                    "raw_text": metin,
                    "clean_text": temiz_pdf_metni,
                    "parts": pdf_parcalari,
                    "topics": set()
                }

                konu_baslik_dokumanlari = collection.get(
                    where={"$and": [
                        {"type": {"$eq": "konu_baslik"}},
                        {"pdf_name": {"$eq": pdf_dosya.name}},
                        {"pdf_hash": {"$eq": pdf_content_hash}}
                    ]}
                )
                if konu_baslik_dokumanlari and konu_baslik_dokumanlari["documents"]:
                    pdf_data["topics"].update(konu_baslik_dokumanlari["documents"])
                else:
                    st.warning(f"'{pdf_dosya.name}' için konu başlıkları belirlenemedi.")

                should_process_pdf_from_scratch = True

            else:
                metin = pdfoku(pdf_dosya)
                temiz_pdf_metni = metni_temizle(metin)
                pdf_parcalari = parcalacumle(temiz_pdf_metni)

                pdf_data = {
                    "name": pdf_dosya.name,
                    "hash": pdf_content_hash,
                    "raw_text": metin,
                    "clean_text": temiz_pdf_metni,
                    "parts": pdf_parcalari,
                    "topics": set()
                }
                should_process_pdf_from_scratch = True

            if should_process_pdf_from_scratch:
                with st.spinner(f"🔎 '{pdf_dosya.name}' için konular oluşturuluyor..."):
                    if not pdf_parcalari:
                        print(f"Uyarı: '{pdf_data['name']}' için metin bulunamadı, konu başlığı oluşturulamayacak.", file=sys.stderr)
                        st.warning(f"'{pdf_data['name']}' için metin bulunamadı, konu başlıkları atlandı.")
                        st.session_state.uploaded_files_data[pdf_content_hash] = pdf_data
                        st.session_state.processed_pdfs_list_session.append(pdf_data)
                        continue

                    if not is_in_db:
                        collection.add(
                            documents=[f"PDF Metni: {pdf_data['name']}"],
                            embeddings=[embedding_model.encode(pdf_data['name']).tolist()],
                            ids=[f"pdf_metadata_{pdf_content_hash}"],
                            metadatas=[{"type": "pdf_metadata", "pdf_name": pdf_data['name'], "pdf_hash": pdf_content_hash}]
                        )

                    for i, par in enumerate(pdf_data['parts']):
                        embedding = embedding_model.encode(par).tolist()
                        benzersiz_id = f"{pdf_data['name'].replace(' ', '_')}_part_{i}_{pdf_content_hash[:8]}"
                        collection.add(
                            documents=[par],
                            embeddings=[embedding],
                            ids=[benzersiz_id],
                            metadatas=[{"type": "parca", "pdf_name": pdf_data['name'], "pdf_hash": pdf_content_hash}]
                        )

                    embedding_list_for_pdf = [embedding_model.encode(par).tolist() for par in pdf_data['parts']]
                    user_defined_max_topics = st.session_state.max_topics_per_pdf

                    if len(pdf_parcalari) <= 1:
                        k_for_pdf = 1
                    elif len(pdf_parcalari) < 10:
                        k_for_pdf = random.randint(1, min(len(pdf_parcalari), user_defined_max_topics, 2))
                    elif len(pdf_parcalari) < 50:
                        k_for_pdf = random.randint(2, min(len(pdf_parcalari), user_defined_max_topics, 3))
                    else:
                        calculated_k = len(pdf_parcalari) // 20
                        k_for_pdf = min(user_defined_max_topics, max(2, calculated_k))
                        k_for_pdf = min(k_for_pdf, len(pdf_parcalari))

                    if k_for_pdf > 0:
                        try:
                            kmeans = KMeans(n_clusters=k_for_pdf, random_state=42, n_init='auto')
                            etiketler = kmeans.fit_predict(embedding_list_for_pdf)

                            for cluster_no in range(k_for_pdf):
                                cluster_indices = [i for i, etiket in enumerate(etiketler) if etiket == cluster_no]
                                if not cluster_indices:
                                    print(f"Uyarı: '{pdf_data['name']}' için Küme {cluster_no+1} boş çıktı. Atlanıyor.", file=sys.stderr)
                                    continue

                                cluster_embeddings = [embedding_list_for_pdf[i] for i in cluster_indices]
                                cluster_center = np.mean(cluster_embeddings, axis=0)

                                similarities = cosine_similarity([cluster_center], cluster_embeddings)[0]
                                en_yakin_idx_in_cluster = np.argmax(similarities)
                                en_yakin_metin = pdf_parcalari[en_yakin_idx_in_cluster]

                                konu_prompt = f"""Aşağıdaki metin parçası ne hakkında?
                                SADECE VE SADECE konunun adını, açıklama yapmadan, kısa ve net bir cümle olarak yaz.
                                Başlık gibi ön ekler kullanma. Sadece çıktıyı ver. Başlığın ilk harfi büyük, diğerleri küçük olsun.

                                Metin:
                                {en_yakin_metin}
                                Başlık:"""
                                
                                attempt = 0
                                while attempt < 3:
                                    try:
                                        print(f"'{pdf_data['name']}' için konu başlığı API isteği gönderiliyor (Küme {cluster_no+1}, Deneme {attempt+1})...", file=sys.stderr)
                                        konu_cevap = gemini.generate_content(konu_prompt)
                                        full_response = konu_cevap.text.strip()
         
                                        konu_baslik = temizle_konu_basligi(full_response)

                                        if not konu_baslik:
                                            print(f"Uyarı: '{pdf_data['name']}' için konu başlığı API'den boş yanıt geldi. (Küme {cluster_no+1}, Deneme {attempt+1})", file=sys.stderr)
                                            attempt += 1
                                            continue

                                        if konu_baslik not in pdf_data["topics"]:
                                            pdf_data["topics"].add(konu_baslik)

                                            konu_embedding = embedding_model.encode(konu_baslik).tolist()
                                            konu_id = f"konu_baslik_{pdf_data['name'].replace(' ', '_')}_{len(pdf_data['topics']) - 1}_{pdf_content_hash[:8]}"
                                            collection.add(
                                                documents=[konu_baslik],
                                                embeddings=[konu_embedding],
                                                ids=[konu_id],
                                                metadatas=[{"type": "konu_baslik", "pdf_name": pdf_data['name'], "pdf_hash": pdf_content_hash}]
                                            )
                                            print(f"Konu başlığı başarıyla eklendi: '{konu_baslik}' (PDF: {pdf_data['name']})", file=sys.stderr)
                                        break
                                    except Exception as e:
                                        error_message = str(e)
                                        if "429 You exceeded your current quota" in error_message:
                                            retry_after_seconds = e.retry_delay.seconds if hasattr(e, 'retry_delay') and e.retry_delay is not None else 60
                                            print(f"Konu başlığı oluştururken günlük kota aşıldı! {int(retry_after_seconds)} saniye bekleniyor... (PDF: {pdf_data['name']}, Deneme {attempt+1})", file=sys.stderr)
                                            st.error("API kullanım kotanız aşıldı. Lütfen daha sonra tekrar deneyin veya Google Cloud Console'dan kota detaylarınızı kontrol edin.")
                                            st.stop()
                                        else:
                                            print(f"Konu başlığı oluştururken beklenmedik hata (konsol): {e} (PDF: {pdf_data['name']})", file=sys.stderr)
                                            break
                                    attempt += 1
                                else:
                                    print(f"'{pdf_data['name']}' için konu başlığı oluşturulurken maksimum deneme aşıldı. Bu küme atlanıyor.", file=sys.stderr)           
                        except ValueError as ve:
                            print(f"KMeans hatası: '{pdf_data['name']}' için yeterli veri noktası yok veya küme sayısı çok fazla: {ve}", file=sys.stderr)
                            st.warning(f"'{pdf_data['name']}' için KMeans hatası oluştu, konu başlıkları belirlenemedi: {ve}")
                        except Exception as ex:
                            print(f"Konu başlığı oluşturma sürecinde beklenmedik bir hata oluştu: {ex}", file=sys.stderr)
                            st.warning(f"'{pdf_data['name']}' için konu başlıkları oluşturulamadı: {ex}")
                    else:
                        print(f"'{pdf_data['name']}' için k_for_pdf 0 olarak hesaplandı, konu başlığı oluşturulmayacak.", file=sys.stderr)

            st.success(f"✅ '{pdf_dosya.name}' için işlem tamamlandı.")

            st.session_state.uploaded_files_data[pdf_content_hash] = pdf_data

            if pdf_data not in st.session_state.processed_pdfs_list_session:
                st.session_state.processed_pdfs_list_session.append(pdf_data)

        else: 
            pdf_data = st.session_state.uploaded_files_data.get(pdf_content_hash, {})

            if not pdf_data:
                konu_baslik_dokumanlari = collection.get(
                    where={"$and": [
                        {"type": {"$eq": "konu_baslik"}},
                        {"pdf_name": {"$eq": pdf_dosya.name}},
                        {"pdf_hash": {"$eq": pdf_content_hash}}
                    ]}
                )
                if konu_baslik_dokumanlari and konu_baslik_dokumanlari["documents"]:
                    pdf_data["topics"].update(konu_baslik_dokumanlari["documents"])
                else:
                    print(f"Uyarı: '{pdf_dosya.name}' için daha önce işlenmiş konu başlığı bulunamadı. (Hash: {pdf_content_hash[:8]})", file=sys.stderr)
                    st.warning(f"'{pdf_dosya.name}' için konu başlıkları belirlenemedi.")
            found_in_processed_list = False
            for i, item in enumerate(st.session_state.processed_pdfs_list_session):
                if item["hash"] == pdf_content_hash:
                    st.session_state.processed_pdfs_list_session[i] = pdf_data
                    found_in_processed_list = True
                    break
            if not found_in_processed_list:
                st.session_state.processed_pdfs_list_session.append(pdf_data)

    if 'search_input_value' not in st.session_state:
        initial_query_from_url = st.query_params.get("sorgu", "")
        st.session_state.search_input_value = initial_query_from_url

        if initial_query_from_url:
            st.query_params.clear()

    def _on_text_input_change_callback():
        st.session_state.search_input_value = st.session_state.search_text_input_key 

    soru_input_widget = st.text_input(
        "Soru Sor:",
        key='search_text_input_key', 
        on_change=_on_text_input_change_callback 
    )

    # Arama Geçmişi
    with st.expander("🔍 Arama Geçmişi"):
        if st.session_state.search_history:
            for item in st.session_state.search_history:
                st.write(f"- {item}")
        else:
            st.info("Henüz bir arama geçmişi yok.")

    current_search_query = st.session_state.search_input_value

    if current_search_query:
        if current_search_query.strip() != "":
            if current_search_query not in st.session_state.search_history:
                st.session_state.search_history.insert(0, current_search_query)
        
        soru_embed = embedding_model.encode(current_search_query).tolist()
        current_pdf_hashes_in_session = [pdf_data_item["hash"] for pdf_data_item in st.session_state.processed_pdfs_list_session]

        if not current_pdf_hashes_in_session:
            sonuc = {"documents": [], "metadatas": [[]]}
            st.warning("⚠️ Lütfen PDF dosyalarını yükleyin ve işlenmesini bekleyin.")
        else:
            sonuc = collection.query(
                query_embeddings=[soru_embed],
                n_results=10,
                where={"pdf_hash": {"$in": current_pdf_hashes_in_session}}
            )

        if not sonuc["documents"]:
            st.warning("⚠️ Uygun bilgi bulunamadı.")
        else:
            bilgiler = ""
            returned_documents = sonuc["documents"][0]
            returned_metadatas = sonuc["metadatas"][0]

            found_topics_general = []
            found_segments_general = []

            for i, doc_text in enumerate(returned_documents):
                doc_type = returned_metadatas[i].get("type")
                doc_pdf_name = returned_metadatas[i].get("pdf_name", "Bilinmiyor")

                if doc_type == "konu_baslik":
                    found_topics_general.append(f"[{doc_pdf_name}] Konu: {doc_text}")
                else:
                    found_segments_general.append(f"[{doc_pdf_name}] Metin: {doc_text[:300]}...")

            if found_topics_general:
                bilgiler += "#### İlgili Konu Başlıkları:\n"
                for topic in found_topics_general:
                    bilgiler += f"- {topic}\n"
                bilgiler += "\n"

            if found_segments_general:
                bilgiler += "#### İlgili Metin Parçaları:\n"
                for segment in found_segments_general:
                    bilgiler += f"> {segment}\n"

                bilgiler += "\n"

            prompt = f"""Aşağıdaki metin parçaları ve konu başlıkları bir PDF dosyasından alınmıştır.
            Verilen metin ve başlıkları kullanarak '{current_search_query}' sorusunu en iyi şekilde yanıtla.
            Eğer doğrudan bir cevap bulamıyorsan, verilen bağlamdan mantıklı çıkarımlar yaparak veya konuyu açıklayarak yanıtını oluştur.
            Cevabını detaylı ve açıklayıcı bir şekilde ver.

            İlgili Bilgiler:
            {bilgiler}

            Soru: {current_search_query}
            Cevap:"""

            with st.spinner("Yanıtlanıyor..."):
                yanit = gemini.generate_content(prompt)
                st.markdown("### ✅ Cevap:")
                st.write(yanit.text)

    st.markdown("---")
    with st.expander("📚 PDF'lere Göre Konu Başlıklarını Göster"):
        if not st.session_state.processed_pdfs_list_session:
            st.info("İşlenecek PDF bulunamadı.")
        else:
            for pdf_data in st.session_state.processed_pdfs_list_session:
                pdf_name = pdf_data["name"]
                pdf_topics = pdf_data["topics"] 

                st.markdown(f"### <span style='color:red;'>{pdf_name}</span> - Konu Başlıkları:", unsafe_allow_html=True) 
                
                if not pdf_topics:
                    st.info(f"'{pdf_name}' için konu başlıkları belirlenemedi.")
                else:
                    sorted_pdf_topics = sorted(list(pdf_topics))
                    for konu_baslik in sorted_pdf_topics:
                        col1, col2 = st.columns([0.9, 0.1])

                        with col1:
                            st.markdown(f"**{konu_baslik}**") 

                        with col2:
                            def _on_topic_button_click_final(topic_to_set):
                                st.session_state.search_input_value = topic_to_set
                                st.rerun() 

                            if st.button("🔍", key=f"search_btn_{pdf_name.replace(' ', '_')}_{konu_baslik.replace(' ', '_')}"):
                                _on_topic_button_click_final(konu_baslik)

    st.markdown("---")
    with st.expander("📝 PDF'lere Göre Özetleri Göster"):
        if st.button("Tüm PDF'leri Özetle"):
            if st.session_state.processed_pdfs_list_session:

                overall_progress_bar = st.progress(0)
                overall_progress_text = st.empty()

                for idx, pdf_data_item in enumerate(st.session_state.processed_pdfs_list_session):
                    pdf_file_name = pdf_data_item["name"]
                    temiz_pdf_metni = pdf_data_item["clean_text"]

                    overall_progress_text.text(f"Özetleniyor: {pdf_file_name} ({idx + 1}/{len(st.session_state.processed_pdfs_list_session)}). Lütfen bekleyiniz...")
                    overall_progress_bar.progress((idx + 1) / len(st.session_state.processed_pdfs_list_session))

                    st.markdown(f"#### {pdf_file_name} için Özet:")

                    if temiz_pdf_metni:
                        with st.spinner(f"'{pdf_file_name}' için özet oluşturuluyor..."):
                            ozet = metni_ozetle(temiz_pdf_metni, gemini)
                            st.success(f"✅ '{pdf_file_name}' için Özet Başarılı!")
                            st.write(ozet)
                    else:
                        st.warning(f"'{pdf_file_name}' PDF'inden metin çıkarılamadı veya çok kısa.")

                    st.markdown("---")

                overall_progress_bar.empty()
                overall_progress_text.empty()
                st.success("Tüm PDF'ler özetlendi!")
            else:
                st.info("Lütfen özetlemek için PDF dosyalarını yükleyin.")

    st.markdown("---")
    with st.expander("🔑 PDF'lere Göre Anahtar Kelimeleri Göster"):
        if st.button("Tüm PDF'lerden Anahtar Kelimeleri Çıkar"):
            if st.session_state.processed_pdfs_list_session:
                
                overall_progress_bar_keywords = st.progress(0)
                overall_progress_text_keywords = st.empty()

                for idx, pdf_data_item in enumerate(st.session_state.processed_pdfs_list_session):
                    pdf_file_name = pdf_data_item["name"]
                    clean_pdf_text = pdf_data_item["clean_text"] 

                    overall_progress_text_keywords.text(f"Anahtar Kelime Çıkarılıyor: {pdf_file_name} ({idx + 1}/{len(st.session_state.processed_pdfs_list_session)}). Lütfen bekleyiniz...")
                    overall_progress_bar_keywords.progress((idx + 1) / len(st.session_state.processed_pdfs_list_session))

                    st.markdown(f"#### {pdf_file_name} için Anahtar Kelimeler:")

                    if clean_pdf_text:
                        with st.spinner(f"'{pdf_file_name}' için anahtar kelimeler oluşturuluyor..."):
                            anahtar_kelimeler = anahtar_kelime_cikar(clean_pdf_text, gemini)
                            st.success(f"✅ '{pdf_file_name}' için Anahtar Kelimeler Başarılı!")
                            st.write(anahtar_kelimeler)
                    else:
                        st.warning(f"'{pdf_file_name}' PDF'inden metin çıkarılamadı veya çok kısa.")

                    st.markdown("---")

                overall_progress_bar_keywords.empty()
                overall_progress_text_keywords.empty()
                st.success("Tüm PDF'lerden anahtar kelimeler çıkarıldı!")
            else:
                st.info("Lütfen anahtar kelimeleri çıkarmak için PDF dosyalarını yükleyin.")

else:
    st.info("Merhaba! SmartStudy'e Hoş Geldin🤗 Lütfen başlamak için yan çubuktan bir veya birden fazla PDF dosyası yükleyin.")
    st.markdown("---")
    st.markdown("## Uygulama Bilgisi")
    st.write("""
    SmartStudy, yüklediğiniz PDF belgelerini analiz eder, ana konuları çıkarır, özetler ve anahtar kelimeleri çıkartır Kullandığınız için teşekkür ederiz.
    """)

# Geliştirici
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.write(f"<center>HİLAL AKDOĞAN - 2025</center>", unsafe_allow_html=True)