import streamlit as st
import numpy as np
import librosa
import scipy.signal as signal
import matplotlib.pyplot as plt
from scipy.stats import linregress

# ─────────────────────────────────────────────────────────────
# MULTILINGUAL MESSAGES
# ─────────────────────────────────────────────────────────────

MESSAGES = {
    "en": {
        "title": "GenDoc",
        "subtitle": "Record or upload one or two short sounds (5–15 seconds). One is enough, two is better for prediction.",
        "info": "GenDoc analyzes the sound of your generator to detect bearing wear and other mechanical issues. It uses advanced audio processing to identify changes in sound patterns that indicate potential problems.",
        "lang_select": "Choose Language",
        "record_label": "Record from microphone",
        "upload_label": "Or upload audio file (wav / mp3)",
        "days_ago_label": "How many days ago was this recorded? (0 = today)",
        "analyze_btn": "Analyze Sound(s)",
        "processing": "Checking the sound...",
        "need_at_least_one": "Please record or upload at least one sound.",
        
        "healthy": "The generator sounds good right now.",
        "mild": "Small changes detected — probably still okay, but keep watching.",
        "faulty": "The sound shows a problem — likely bearing wear or similar issue.",
        "severe": "Serious problem detected — fix as soon as possible.",
        
        "cause_healthy": "No clear fault from the sound.",
        "cause_mild": "Slight increase in noise — early wear or loose part possible.",
        "cause_faulty": "High noise + irregular pattern — typical of worn bearings.",
        "cause_severe": "Strong irregular noise — advanced bearing damage or bigger mechanical fault likely.",
        
        "fix_healthy": "Keep using normally. Check again in 1–2 months.",
        "fix_mild": "Check oil • Listen for strange noises • Tighten anything loose • Re-check in 2–4 weeks.",
        "fix_faulty": "Take to mechanic soon • Ask for bearing check/replacement • Don't delay too long.",
        "fix_severe": "Urgent mechanic visit • Likely needs bearing replacement + other checks • Risk of breakdown soon.",
        
        "days_prefix": "Estimated time before major problem",
        "days_suffix": "days (rough estimate — based on sound)",
        
        "single_note": "Only one sound → rough estimate only.",
        "two_note": "Two sounds → better trend-based estimate.",
        
        "health_title": "Health Score",
        "health_label": "Health % (100 = perfect, 20 = danger)",
        
        "graph_title": "Health Trend & Prediction",
        "verdict_label": "Verdict",
        "cause_label": "Possible causes",
        "action_label": "Recommended actions",
    },
    
    "ig": {  # Igbo (approximate natural phrasing)
        "title": "GenDoc",
        "subtitle": "Dekọọ ma ọ bụ bulite otu ma ọ bụ abụọ mkpụrụ ụda dị mkpirikpi (sekọnd 5–15). Otu ezuru, abụọ ka mma maka amụma.",
        "info": "GenDoc na-anayocha ụda nke generator gị iji chọpụta mmebi bearing na nsogbu igwe ndị ọzọ. O na-eji mmepụta ụda dị elu iji chọpụta mgbanwe na usoro ụda nke egosi nsogbu ọ ga-adịrị.",
        "lang_select": "Họrọ Asụsụ",
        "record_label": "Dekọọ site na igwe okwu",
        "upload_label": "Ma ọ bụ bulite faịlụ ụda (wav / mp3)",
        "days_ago_label": "Ụbọchị ole gara aga ka e dekọrọ nke a? (0 = taa)",
        "analyze_btn": "Nyochaa Ụda",
        "processing": "Na-enyocha ụda ahụ...",
        "need_at_least_one": "Biko dekọọ ma ọ bụ bulite otu ụda ma ọ dịkarịa ala.",
        
        "healthy": "Ụda generator dị mma ugbu a.",
        "mild": "Enwere obere mgbanwe — eleghị anya ọ ka dị mma, mana na-ekiri ya.",
        "faulty": "Ụda na-egosi nsogbu — eleghị anya mmebi bearing ma ọ bụ nsogbu yiri ya.",
        "severe": "Nnukwu nsogbu achọpụtara — dozie ngwa ngwa.",
        
        "cause_healthy": "Enweghị nsogbu doro anya site na ụda.",
        "cause_mild": "Ụda na-abawanye nke nta — mmebi mmalite ma ọ bụ akụkụ na-atọghị.",
        "cause_faulty": "Ụda dị elu + usoro na-adịghị mma — ihe a na-ahụkarị na bearing emechiela.",
        "cause_severe": "Ụda na-adịghị mma nke ukwuu — mmebi bearing dị elu ma ọ bụ nsogbu igwe buru ibu.",
        
        "fix_healthy": "Jide n'aka na-eji ya. Nyochaa ọzọ n'ime ọnwa 1–2.",
        "fix_mild": "Lelee mmanụ • Gee ntị na ụda na-adịghị mma • Kpọchie ihe ọ bụla na-atọghị • Nyochaa ọzọ n'ime izu 2–4.",
        "fix_faulty": "Bugara onye na-arụ ọrụ ngwa ngwa • Rịọ maka nyocha / ngbanwe bearing • Echekwala ogologo oge.",
        "fix_severe": "Nleta onye na-arụ ọrụ ngwa ngwa • Eleghị anya chọrọ ngbanwe bearing + nyocha ndị ọzọ • Ihe ize ndụ nke mmebi ngwa ngwa.",
        
        "days_prefix": "Oge a na-atụ anya tupu nnukwu nsogbu",
        "days_suffix": "ụbọchị (amụma siri ike — dabere na ụda)",
        
        "single_note": "Naanị otu ụda → amụma siri ike naanị.",
        "two_note": "Abụọ ụda → amụma dabere na usoro ka mma.",
        
        "health_title": "Akara Ahụike",
        "health_label": "Ahụike % (100 = zuru oke, 20 = ihe ize ndụ)",
        
        "graph_title": "Usoro Ahụike & Amụma",
        "verdict_label": "Nhazi",
        "cause_label": "Ihe dị ka nsogbu",
        "action_label": "Ihe ọzọ ga-esonụ",
    },
    
    "yo": {  # Yoruba (approximate natural phrasing)
        "title": "GenDoc",
        "subtitle": "Gba ohùn silẹ tabi gbejade ohùn kukuru kan tabi meji (iṣẹ́jú-aaya 5–15). Ọkan to, meji dara julọ fun asọtẹlẹ.",
        "info": "GenDoc ṣe ayẹwo ohùn jẹ́nẹ́rẹ́tọ̀ rẹ lati rii irú ohun tí ó ń ṣẹlẹ nínú bearing ati àwọn ìṣòro mìíràn. O lo ìṣàlẹsì ohùn tó ga lati rii àwọn àyípadà nínú àwọn àpẹrẹ ohùn tí ó fihan àwọn ìṣòro tí ó ṣeé.",
        "lang_select": "Yan Ede",
        "record_label": "Gba ohùn lati inu maki",
        "upload_label": "Tabi gbejade faili ohùn (wav / mp3)",
        "days_ago_label": "Ọjọ́ melòó lọ́ ti o ti gbasilẹ̀ èyí? (0 = loni)",
        "analyze_btn": "Ṣàyẹ̀wò Ohùn",
        "processing": "N ṣàyẹ̀wò ohùn...",
        "need_at_least_one": "Jọ̀wọ́ gba tabi gbejade o kere ju ohùn kan lọ.",
        
        "healthy": "Ohùn jẹ́nẹ́rẹ́tọ̀ dára gan-an lọ́wọ́lọ́wọ́.",
        "mild": "Ìyípadà kékeré — ó ṣì lè dára, ṣùgbọ́n máa wo ó.",
        "faulty": "Ohùn fi ìṣòro hàn — ó ṣeé ṣe kí ó jẹ́ mmebi bearing tabi ìṣòro tó jọra.",
        "severe": "Ìṣòro ńlá ti hàn — ṣe àtúnṣe kíákíá.",
        
        "cause_healthy": "Kò sí ìṣòro tó hàn kedere lati ohùn.",
        "cause_mild": "Ohùn pọ̀ díẹ̀ — mmebi ìbẹ̀rẹ̀ tabi apá tí kò ní ìdí.",
        "cause_faulty": "Ohùn ga + ìṣètò tí kò dára — ohun tí ó wọ́pọ̀ ní bearing tó ti bàjẹ́.",
        "cause_severe": "Ohùn tí kò dára gan-an — mmebi bearing tó ti lọ jù tabi ìṣòro igwe ńlá.",
        
        "fix_healthy": "Máa ń lo deede. Ṣàyẹ̀wò lẹ́ẹ̀kan sí i ní ọjọ́ 30–60.",
        "fix_mild": "Wo epo • Gbọ ohùn tí kò dára • Dín ohun tí ó ṣí • Tun wo ní ọjọ́ 14–28.",
        "fix_faulty": "Gbé lọ sí oníṣẹ́ ngwa ngwa • Beere fun ayẹwo / atunṣe bearing • Maṣe pẹ́ ju.",
        "fix_severe": "Lọ sí oníṣẹ́ kíákíá • Ó ṣeé ṣe kí ó nilo atunṣe bearing + ayẹwo miiran • Ewu mmebi ngwa ngwa.",
        
        "days_prefix": "Ìgbà tí a fojú sọ́nà kí ìṣòro ńlá tó dé",
        "days_suffix": "ọjọ́ (àmọ̀ tó wúlò — dá lórí ohùn)",
        
        "single_note": "Ohùn kan ṣoṣo → àmọ̀ tó wúlò nìkan.",
        "two_note": "Ohùn meji → àmọ̀ tó dára jù lọ.",
        
        "health_title": "Ìwọ̀n Ilera",
        "health_label": "Ilera % (100 = pipe, 20 = ewu)",
        
        "graph_title": "Ìtọ́sọ́nà Ilera àti Àsọtẹ́lẹ̀",
        "verdict_label": "Ise agbekalẹ",
        "cause_label": "Awọn idi ti o ṣeé",
        "action_label": "Awọn iṣe afikun",
    },
    
    "ha": {  # Hausa (approximate natural phrasing)
        "title": "GenDoc",
        "subtitle": "Yi rikodi ko ƙaddamar da sauti ɗaya ko biyu na gajere (daƙiƙa 5–15). Ɗaya ya isa, biyu ya fi kyau don hasashen.",
        "info": "GenDoc yana bincika sautin jeneretar ka don ganin lalacewar bearing da wasu matsalolin injina. Yana amfani da sarrafa sauti mai zurfi don ganin canje-canjen cikin tsarin sauti wanda ya nuna matsalolin da za su faru.",
        "lang_select": "Zaɓi Harshe",
        "record_label": "Yi rikodi daga makirufo",
        "upload_label": "Ko ƙaddamar da fayil ɗin sauti (wav / mp3)",
        "days_ago_label": "Kwanaki nawa da aka yi rikodin wannan? (0 = yau)",
        "analyze_btn": "Bincika Sauti",
        "processing": "Ana bincika sauti...",
        "need_at_least_one": "Don Allah yi rikodi ko ƙaddamar da aƙalla sauti ɗaya.",
        
        "healthy": "Sautin generator yana da kyau a yanzu.",
        "mild": "An gano ƙananan canje-canje — mai yiwuwa har yanzu yana da kyau, amma ci gaba da saurare.",
        "faulty": "Sauti yana nuna matsala — mai yiwuwa lalacewar bearing ko matsala makamancin haka.",
        "severe": "An gano matsala mai tsanani — gyara nan da nan.",
        
        "cause_healthy": "Babu matsala bayyane daga sauti.",
        "cause_mild": "Ƙaruwar surutu kaɗan — lalacewa ta farko ko sassa masu sutsutsutsutsutsutsu mai yiwuwa.",
        "cause_faulty": "Surutu mai yawa + tsari mara kyau — abin da aka saba gani a cikin bearing da ya lalace.",
        "cause_severe": "Surutu mara kyau sosai — lalacewar bearing mai zurfi ko babbar matsalar injina mai yiwuwa.",
        
        "fix_healthy": "Ci gaba da amfani da shi. Bincika sake a cikin watanni 1–2.",
        "fix_mild": "Duba mai • Saurari surutu mara kyau • Ƙulla duk abin da ya sutsutsutsutsu • Bincika sake a cikin makonni 2–4.",
        "fix_faulty": "Kai wa mai gyara nan da nan • Tambaya don binciken bearing / gyara • Kada ku jira tsawaita.",
        "fix_severe": "Ziyarar mai gyara nan take • Mai yiwuwa yana buƙatar gyaran bearing + bincike na wasu sassa • Haɗarin lalacewa nan ba da jimawa ba.",
        
        "days_prefix": "Lokacin da ake tsammanin kafin babbar matsala",
        "days_suffix": "kwanaki (ƙiyasin ƙiyasin — bisa sauti)",
        
        "single_note": "Sauti ɗaya kawai → ƙiyasin ƙiyasin kawai.",
        "two_note": "Sauti biyu → ƙiyasin bisa yanayin da ya fi kyau.",
        
        "health_title": "Matsayin Lafiya",
        "health_label": "Lafiya % (100 = cikakke, 20 = haɗari)",
        
        "graph_title": "Yanayin Lafiya & Hasashen",
        "verdict_label": "Gaya",
        "cause_label": "Dalilai na iya zama",
        "action_label": "Abinda za a sake yin",
    }
}

# Default to English
if "lang" not in st.session_state:
    st.session_state.lang = "en"

def t(key):
    return MESSAGES[st.session_state.lang][key]

# ─────────────────────────────────────────────────────────────
# Processing functions (unchanged from previous)
# ─────────────────────────────────────────────────────────────

def preprocess_audio(y, sr):
    y = y - np.mean(y)
    y = y / (np.max(np.abs(y)) + 1e-10)
    sos = signal.butter(4, [50, 2000], btype='band', fs=sr, output='sos')
    return signal.sosfiltfilt(sos, y)

def extract_features(y, sr):
    features = {}
    features['zcr']     = np.mean(librosa.feature.zero_crossing_rate(y)[0])
    features['rms']     = np.mean(librosa.feature.rms(y=y)[0])
    features['centroid']= np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0])
    features['rolloff'] = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0])
    features['bw']      = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0])
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=3)
    features['mfcc1'], features['mfcc2'], features['mfcc3'] = [np.mean(row) for row in mfcc]
    
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    features['dom_freq'] = freqs[np.argmax(np.mean(S, axis=1))]
    
    return features

HEALTHY_BASE = {
    'zcr':0.035, 'rms':0.13, 'centroid':280, 'rolloff':1500, 'bw':1200,
    'mfcc1':-300, 'mfcc2':100, 'mfcc3':-10, 'dom_freq':50
}

def compute_health_score(features):
    devs = [abs(features[k] - HEALTHY_BASE[k]) / (HEALTHY_BASE[k] + 1e-8) for k in HEALTHY_BASE]
    score = 100 * (1 - np.mean(devs))
    return np.clip(score, 0, 100)

# ─────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────

st.title(t("title"))
st.write(t("subtitle"))
st.info(t("info"))

# Define the language mapping
LANG_MAP = {"English":"en", "Igbo":"ig", "Yoruba":"yo", "Hausa":"ha"}
LANG_REV_MAP = {"en":"English", "ig":"Igbo", "yo":"Yoruba", "ha":"Hausa"}

# Set the index for the selectbox based on current language
lang_options = ["English", "Igbo", "Yoruba", "Hausa"]
current_lang_index = lang_options.index(LANG_REV_MAP[st.session_state.lang])

lang_choice = st.selectbox(
    t("lang_select"), 
    lang_options,
    index=current_lang_index
)

# Update language only if it has changed
if LANG_MAP[lang_choice] != st.session_state.lang:
    st.session_state.lang = LANG_MAP[lang_choice]
    st.rerun()

record1 = st.audio_input(t("record_label") + " 1")
upload1 = st.file_uploader(t("upload_label") + " 1", type=["wav", "mp3"], key="u1")
days1   = st.number_input(t("days_ago_label") + " 1", min_value=0, max_value=365, value=0)

record2 = st.audio_input(t("record_label") + " 2 (optional)")
upload2 = st.file_uploader(t("upload_label") + " 2 (optional)", type=["wav", "mp3"], key="u2")
days2   = st.number_input(t("days_ago_label") + " 2", min_value=0, max_value=365, value=7)

if st.button(t("analyze_btn")):
    inputs = []
    if record1:   inputs.append((record1, days1))
    elif upload1: inputs.append((upload1, days1))
    
    if record2:   inputs.append((record2, days2))
    elif upload2: inputs.append((upload2, days2))
    
    if not inputs:
        st.warning(t("need_at_least_one"))
        st.stop()
    
    with st.spinner(t("processing")):
        results = []
        for audio, day in inputs:
            y, sr = librosa.load(audio, sr=None, mono=True)
            if sr != 8000:
                y = librosa.resample(y, orig_sr=sr, target_sr=8000)
            y = preprocess_audio(y, sr=8000)
            feat = extract_features(y, sr=8000)
            health = compute_health_score(feat)
            results.append((day, health))
    
    results.sort(key=lambda x: x[0], reverse=True)  # most recent last
    days_list, health_list = zip(*results) if results else ([], [])
    current_health = health_list[-1] if health_list else 0
    
    # Categorize
    if current_health > 82:     verdict_key = "healthy"
    elif current_health > 65:   verdict_key = "mild"
    elif current_health > 40:   verdict_key = "faulty"
    else:                       verdict_key = "severe"
    
    verdict = t(verdict_key)
    cause   = t(f"cause_{verdict_key}")
    fix     = t(f"fix_{verdict_key}")
    
    # RUL
    if len(health_list) >= 2:
        slope, intercept, _, _, _ = linregress(days_list, health_list)
        if slope >= 0:
            remaining = "> 180 " + t("days_suffix")
        else:
            remaining = round((current_health - 20) / -slope)
            remaining = max(5, remaining)
        note = t("two_note")
    else:
        remaining = round((current_health - 20) / 0.45)
        remaining = max(5, remaining)
        note = t("single_note")
    
    # Results
    st.markdown("### " + t("health_title"))
    st.metric(t("health_label"), f"{current_health:.1f}%")
    
    st.markdown(f"**{t('verdict_label')}:** {verdict}")
    st.markdown(f"**{t('cause_label')}:** " + cause)
    st.markdown(f"**{t('action_label')}:** " + fix)
    st.markdown(f"**{t('days_prefix')}:** ≈ **{remaining}**")
    st.caption(note)
    
    # One visual
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(["Current"], [current_health], color="green" if current_health > 65 else "orange" if current_health > 40 else "red")
    ax.set_xlim(0, 100)
    ax.axvline(20, color="red", linestyle="--", label="Danger")
    ax.set_xlabel("Health %")
    
    if len(days_list) >= 2:
        ax2 = ax.twiny()
        ax2.plot(days_list, health_list, 'o-', color="blue")
        ax2.set_xlabel("Days ago")
        ax2.invert_xaxis()
    
    ax.legend()
    st.pyplot(fig)

else:
    st.info("Ready when you click Analyze!")