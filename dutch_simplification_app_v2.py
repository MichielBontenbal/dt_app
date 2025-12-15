"""
Dutch Language Simplification App
A Streamlit application for simplifying Dutch text and analyzing readability metrics.
"""

import streamlit as st
import spacy
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer, util
import torch
import evaluate
from lint_ii import ReadabilityAnalysis
import warnings
warnings.filterwarnings("ignore")


# Page configuration
st.set_page_config(
    page_title="Nederlandse Tekstvereenvoudiging",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    .stApp {
        font-family: 'DM Sans', sans-serif;
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
    }
    
    .main-header {
        text-align: center;
        padding: 1.5rem 0;
        margin-bottom: 1rem;
    }
    
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a5f;
        margin-bottom: 0.3rem;
        letter-spacing: -0.02em;
    }
    
    .main-header p {
        color: #64748b;
        font-size: 1rem;
        font-weight: 400;
    }
    
    .text-panel {
        background: white;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
        border: 1px solid #e2e8f0;
        height: 100%;
    }
    
    .panel-title {
        font-weight: 600;
        color: #334155;
        font-size: 1rem;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .metrics-container {
        background: white;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
        border: 1px solid #e2e8f0;
        margin-top: 1.5rem;
    }
    
    .metrics-header {
        font-weight: 700;
        font-size: 1.1rem;
        color: #1e3a5f;
        padding-bottom: 0.75rem;
        border-bottom: 2px solid #e2e8f0;
        margin-bottom: 1rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #f1f5f9 0%, #f8fafc 100%);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        border: 1px solid #e2e8f0;
    }
    
    .metric-label {
        font-size: 0.75rem;
        color: #64748b;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1e3a5f;
        font-family: 'JetBrains Mono', monospace;
    }
    
    .metric-sublabel {
        font-size: 0.7rem;
        color: #94a3b8;
        margin-top: 0.25rem;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.35);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.45);
    }
    
    .stTextArea textarea {
        border-radius: 12px;
        border: 2px solid #e2e8f0;
        font-family: 'DM Sans', sans-serif;
        font-size: 0.95rem;
        padding: 1rem;
        transition: border-color 0.2s ease;
    }
    
    .stTextArea textarea:focus {
        border-color: #3b82f6;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1);
    }
    
    .column-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #334155 100%);
        color: white;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        font-weight: 600;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    .original-header {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
    }
    
    .simplified-header {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    }
    
    .comparison-header {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
    }
    
    .info-badge {
        display: inline-block;
        background: #dbeafe;
        color: #1d4ed8;
        padding: 0.25rem 0.5rem;
        border-radius: 6px;
        font-size: 0.7rem;
        font-weight: 500;
        margin-left: 0.5rem;
    }
    
    div[data-testid="stHorizontalBlock"] {
        gap: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'simplified_text_display' not in st.session_state:
    st.session_state.simplified_text_display = ""
if 'metrics_calculated' not in st.session_state:
    st.session_state.metrics_calculated = False
if 'original_metrics' not in st.session_state:
    st.session_state.original_metrics = {}
if 'simplified_metrics' not in st.session_state:
    st.session_state.simplified_metrics = {}
if 'comparison_metrics' not in st.session_state:
    st.session_state.comparison_metrics = {}


@st.cache_resource
def load_spacy_model():
    """Load SpaCy Dutch model."""
    try:
        return spacy.load("nl_core_news_lg")
    except OSError:
        st.info("Downloading Dutch SpaCy model...")
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "nl_core_news_sm"])
        return spacy.load("nl_core_news_lg")


@st.cache_resource
def load_cefr_model():
    """Load CEFR classification model."""
    device = "mps"# "cuda" if torch.cuda.is_available() else "cpu"
    return pipeline(
        "text-classification",
        model="UniversalCEFR/ModernBERT-base-cefr-all-classifier",
        framework="pt",
        device=device
    )


@st.cache_resource
def load_simplification_model():
    """Load the Dutch simplification model."""
    model_name = "UWV/leesplank-noot-eurollm-1.7b"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Use MPS on macOS
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device in ["cuda", "mps"] else torch.float32,
    )
    model = model.to(device)
    return model, tokenizer, device


@st.cache_resource
def load_sbert_model():
    """Load Sentence-BERT model for semantic similarity."""
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')


@st.cache_resource
def load_bertscore():
    """Load BERTScore evaluator."""
    return evaluate.load("bertscore")


@st.cache_resource
def load_sari():
    """Load SARI evaluator."""
    return evaluate.load("sari")


def calculate_spacy_metrics(text, nlp):
    """Calculate SpaCy-based metrics."""
    doc = nlp(text)
    sentences = list(doc.sents)
    num_sentences = len(sentences)
    
    if num_sentences == 0:
        return {
            'num_sentences': 0,
            'avg_sentence_length': 0,
            'max_sentence_length': 0
        }
    
    sentence_lengths = [len([token for token in sent if not token.is_punct and not token.is_space]) for sent in sentences]
    
    return {
        'num_sentences': num_sentences,
        'avg_sentence_length': round(sum(sentence_lengths) / num_sentences, 1) if num_sentences > 0 else 0,
        'max_sentence_length': max(sentence_lengths) if sentence_lengths else 0
    }


def calculate_lint_metrics(text):
    """Calculate LiNT readability metrics."""
    try:
        analysis = ReadabilityAnalysis.from_text(text)
        return {
            'score': round(analysis.lint.score, 2),
            'level': analysis.lint.level
        }
    except Exception as e:
        return {
            'score': "N/A",
            'level': "N/A"
        }


def calculate_cefr(text, cefr_pipe):
    """Calculate CEFR level."""
    try:
        result = cefr_pipe(text[:512])  # Limit text length for model
        return result[0]['label']
    except Exception as e:
        return "N/A"


def simplify_text(text, model, tokenizer, device):
    """Simplify Dutch text using the loaded model."""
    # Prepare the prompt for text simplification
    prompt = f"""Vereenvoudig de volgende tekst naar eenvoudig Nederlands. Behoud de belangrijkste informatie maar gebruik kortere zinnen en eenvoudigere woorden.

Originele tekst: {text}

Vereenvoudigde tekst:"""
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the simplified text (after the prompt)
    if "Vereenvoudigde tekst:" in generated_text:
        simplified = generated_text.split("Vereenvoudigde tekst:")[-1].strip()
    else:
        simplified = generated_text[len(prompt):].strip()
    
    return simplified


def calculate_sari(original, simplified, sari_metric):
    """Calculate SARI score."""
    try:
        # SARI requires references (original text as reference)
        results = sari_metric.compute(
            sources=[original],
            predictions=[simplified],
            references=[[original]]  # Using original as reference
        )
        return round(results['sari'], 2)
    except Exception as e:
        return "N/A"


def calculate_bertscore_metric(original, simplified, bertscore_metric):
    """Calculate BERTScore."""
    try:
        results = bertscore_metric.compute(
            predictions=[simplified],
            references=[original],
            lang="nl"
        )
        return round(results['f1'][0] * 100, 2)
    except Exception as e:
        return "N/A"


def calculate_semantic_similarity(original, simplified, sbert_model):
    """Calculate semantic similarity using SBERT."""
    try:
        embeddings = sbert_model.encode([original, simplified])
        similarity = util.cos_sim(embeddings[0], embeddings[1])
        return round(float(similarity[0][0]) * 100, 2)
    except Exception as e:
        return "N/A"


def render_metric_card(label, value, sublabel=""):
    """Render a styled metric card."""
    sublabel_html = f'<div class="metric-sublabel">{sublabel}</div>' if sublabel else ""
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {sublabel_html}
        </div>
    """, unsafe_allow_html=True)


# Main App Header
st.markdown("""
    <div class="main-header">
        <h1>📝 Nederlandse Tekstvereenvoudiging</h1>
        <p>Vereenvoudig Nederlandse tekst en analyseer leesbaarheid met AI</p>
    </div>
""", unsafe_allow_html=True)

# Text Input/Output Panels
col_input, col_output = st.columns(2)

with col_input:
    st.markdown('<div class="panel-title">📄 Originele Tekst</div>', unsafe_allow_html=True)
    original_text = st.text_area(
        "Voer hier de tekst in die u wilt vereenvoudigen",
        height=250,
        placeholder="Typ of plak hier uw Nederlandse tekst...",
        label_visibility="collapsed",
        key="original_text_input"
    )

with col_output:
    st.markdown('<div class="panel-title">✨ Vereenvoudigde Tekst</div>', unsafe_allow_html=True)
    # Don't use key parameter - use value parameter to display session state
    simplified_display = st.text_area(
        "Vereenvoudigde tekst verschijnt hier",
        value=st.session_state.simplified_text_display,
        height=250,
        placeholder="De vereenvoudigde tekst verschijnt hier na het klikken op 'Versimpel met AI'...",
        label_visibility="collapsed"
    )
    # Update session state if user manually edits the text
    st.session_state.simplified_text_display = simplified_display

# Buttons
st.markdown("<br>", unsafe_allow_html=True)
col_btn1, col_btn2, col_spacer = st.columns([1, 1, 2])

with col_btn1:
    simplify_button = st.button("🤖 Versimpel met AI", use_container_width=True)

with col_btn2:
    calculate_button = st.button("📊 Bereken Scores", use_container_width=True)

# Handle Simplification
if simplify_button:
    if original_text.strip():
        with st.spinner("Tekst wordt vereenvoudigd..."):
            try:
                model, tokenizer, device = load_simplification_model()
                simplified = simplify_text(original_text, model, tokenizer, device)
                st.session_state.simplified_text_display = simplified
                st.session_state.metrics_calculated = False
                st.rerun()
            except Exception as e:
                st.error(f"Fout bij het vereenvoudigen: {str(e)}")
    else:
        st.warning("Voer eerst een tekst in om te vereenvoudigen.")

# Handle Score Calculation
if calculate_button:
    if original_text.strip():
        with st.spinner("Scores worden berekend..."):
            try:
                # Load models
                nlp = load_spacy_model()
                cefr_pipe = load_cefr_model()
                
                # Calculate original metrics
                st.session_state.original_metrics = {
                    'lint': calculate_lint_metrics(original_text),
                    'spacy': calculate_spacy_metrics(original_text, nlp),
                    'cefr': calculate_cefr(original_text, cefr_pipe)
                }
                
                # Use the current value from session state
                simplified_text = st.session_state.simplified_text_display
                if simplified_text and simplified_text.strip():
                    st.session_state.simplified_metrics = {
                        'lint': calculate_lint_metrics(simplified_text),
                        'spacy': calculate_spacy_metrics(simplified_text, nlp),
                        'cefr': calculate_cefr(simplified_text, cefr_pipe)
                    }
                    
                    # Calculate comparison metrics
                    sbert_model = load_sbert_model()
                    bertscore_metric = load_bertscore()
                    sari_metric = load_sari()
                    
                    st.session_state.comparison_metrics = {
                        'sari': calculate_sari(original_text, simplified_text, sari_metric),
                        'bertscore': calculate_bertscore_metric(original_text, simplified_text, bertscore_metric),
                        'semantic_similarity': calculate_semantic_similarity(original_text, simplified_text, sbert_model)
                    }
                else:
                    st.session_state.simplified_metrics = {}
                    st.session_state.comparison_metrics = {}
                
                st.session_state.metrics_calculated = True
                
            except Exception as e:
                st.error(f"Fout bij het berekenen van scores: {str(e)}")
    else:
        st.warning("Voer eerst een tekst in om te analyseren.")

# Metrics Display
if st.session_state.metrics_calculated:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="metrics-container">', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    # Column 1: Original Metrics
    with col1:
        st.markdown('<div class="column-header original-header">📄 Origineel</div>', unsafe_allow_html=True)
        
        orig_metrics = st.session_state.original_metrics
        
        if orig_metrics:
            # LiNT
            lint_data = orig_metrics.get('lint', {})
            render_metric_card(
                "LiNT Score",
                lint_data.get('score', 'N/A'),
                f"Niveau: {lint_data.get('level', 'N/A')}"
            )
            
            # SpaCy
            spacy_data = orig_metrics.get('spacy', {})
            render_metric_card(
                "Aantal Zinnen",
                spacy_data.get('num_sentences', 'N/A')
            )
            render_metric_card(
                "Gem. Zinslengte",
                f"{spacy_data.get('avg_sentence_length', 'N/A')} woorden"
            )
            render_metric_card(
                "Max. Zinslengte",
                f"{spacy_data.get('max_sentence_length', 'N/A')} woorden"
            )
            
            # CEFR
            render_metric_card(
                "CEFR Niveau",
                orig_metrics.get('cefr', 'N/A'),
                "Taalvaardigheidsniveau"
            )
    
    # Column 2: Simplified Metrics
    with col2:
        st.markdown('<div class="column-header simplified-header">✨ Versimpeld</div>', unsafe_allow_html=True)
        
        simp_metrics = st.session_state.simplified_metrics
        
        if simp_metrics:
            # LiNT
            lint_data = simp_metrics.get('lint', {})
            render_metric_card(
                "LiNT Score",
                lint_data.get('score', 'N/A'),
                f"Niveau: {lint_data.get('level', 'N/A')}"
            )
            
            # SpaCy
            spacy_data = simp_metrics.get('spacy', {})
            render_metric_card(
                "Aantal Zinnen",
                spacy_data.get('num_sentences', 'N/A')
            )
            render_metric_card(
                "Gem. Zinslengte",
                f"{spacy_data.get('avg_sentence_length', 'N/A')} woorden"
            )
            render_metric_card(
                "Max. Zinslengte",
                f"{spacy_data.get('max_sentence_length', 'N/A')} woorden"
            )
            
            # CEFR
            render_metric_card(
                "CEFR Niveau",
                simp_metrics.get('cefr', 'N/A'),
                "Taalvaardigheidsniveau"
            )
        else:
            st.info("Versimpel eerst de tekst om deze scores te berekenen.")
    
    # Column 3: Comparison Metrics
    with col3:
        st.markdown('<div class="column-header comparison-header">📊 Vergelijking</div>', unsafe_allow_html=True)
        
        comp_metrics = st.session_state.comparison_metrics
        
        if comp_metrics:
            render_metric_card(
                "SARI Score",
                comp_metrics.get('sari', 'N/A'),
                "Simplificatie kwaliteit"
            )
            render_metric_card(
                "BERTScore (F1)",
                f"{comp_metrics.get('bertscore', 'N/A')}%",
                "Semantische gelijkenis"
            )
            render_metric_card(
                "SBERT Similarity",
                f"{comp_metrics.get('semantic_similarity', 'N/A')}%",
                "Betekenisbehoud"
            )
        else:
            st.info("Versimpel eerst de tekst om vergelijkingsscores te berekenen.")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
    <div style="text-align: center; color: #94a3b8; font-size: 0.8rem; padding: 1rem;">
        Model: <a href="https://huggingface.co/UWV/leesplank-noot-eurollm-1.7b" target="_blank" style="color: #3b82f6;">UWV/leesplank-noot-eurollm-1.7b</a> | 
        Models used are LiNT, SpaCy, CEFR & SBERT
    </div>
""", unsafe_allow_html=True)
