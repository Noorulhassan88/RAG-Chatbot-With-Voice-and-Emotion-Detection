import os
import tempfile
import streamlit as st
from gtts import gTTS
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA, LLMChain
from langchain.prompts import PromptTemplate
from streamlit_mic_recorder import mic_recorder, speech_to_text

# ===================== API Key Setup =====================
# OPTION 1: Hardcode API key here (not recommended for production)
# os.environ["OPENAI_API_KEY"] = "your_api_key_here"

# OPTION 2: Ask user to input API key in the app
if "OPENAI_API_KEY" not in st.session_state:
    st.session_state.OPENAI_API_KEY = ""

st.sidebar.subheader("🔑 API Key Setup")
api_key_input = st.sidebar.text_input(
    "Enter your OpenAI API key:", 
    type="password", 
    value=st.session_state.OPENAI_API_KEY
)
if api_key_input:
    st.session_state.OPENAI_API_KEY = api_key_input
    os.environ["OPENAI_API_KEY"] = api_key_input
    st.sidebar.success("✅ API key set!")

# ===================== Emoji Mapper =====================
def get_emotion_emoji(emotion: str) -> str:
    mapping = {
        "happy": "😊",
        "sad": "😢",
        "angry": "😠",
        "neutral": "😐",
        "surprised": "😲",
        "fearful": "😨",
        "disgusted": "🤢"
    }
    return mapping.get(emotion.lower(), "😐")

# ===================== Emotion Classifier =====================
class EmotionClassifier:
    def __init__(self, llm=None):
        if llm is None:
            llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
        self.llm = llm
        self.prompt = PromptTemplate(
            input_variables=["text"],
            template=(
                "You are an expert emotion analyst. Analyze the emotional tone of the following text carefully.\n"
                "Respond with ONLY ONE WORD from this list: "
                "happy, sad, angry, neutral, surprised, fearful, disgusted\n\n"
                "Text: \"{text}\"\n\n"
                "Emotion:"
            )
        )
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)

    def classify(self, text: str) -> str:
        try:
            emotion = self.chain.run({"text": text}).strip().lower()
            valid_emotions = ["happy", "sad", "angry", "neutral", "surprised", "fearful", "disgusted"]
            return emotion if emotion in valid_emotions else "neutral"
        except:
            return "neutral"

# ===================== Simple RAG =====================
class SimpleRAG:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
        self.qa_chain = None
        self.emotion_classifier = EmotionClassifier(llm=self.llm)

    def load_pdf(self, pdf_file):
        loader = PyPDFLoader(pdf_file)
        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = splitter.split_documents(documents)
        vectorstore = FAISS.from_documents(texts, self.embeddings)
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm, chain_type="stuff", retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
        )

    def ask(self, question):
        if not self.qa_chain:
            return "⚠️ Please upload a PDF first.", "neutral"
        response_text = self.qa_chain.run(question)
        emotion = self.emotion_classifier.classify(response_text)
        return response_text, emotion

# ===================== Streamlit UI =====================
st.set_page_config(page_title="📚 AI Mascot Tutor", page_icon="🤖", layout="centered")
st.title("🤖 AI Mascot Tutor with Voice & Emotions")

# Initialize RAG in session state
if "rag" not in st.session_state:
    st.session_state.rag = SimpleRAG()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Mascot Avatar
def mascot_display(emotion):
    emojis = {
        "happy": "😄",
        "sad": "😢",
        "angry": "😠",
        "neutral": "😐",
        "surprised": "😲",
        "fearful": "😨",
        "disgusted": "🤢"
    }
    st.markdown(
        f"<div style='font-size:100px;text-align:center'>{emojis.get(emotion,'🤖')}</div>",
        unsafe_allow_html=True
    )

# Upload PDF
pdf_file = st.file_uploader("📂 Upload your study PDF", type=["pdf"])
if pdf_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_file.read())
        st.session_state.rag.load_pdf(tmp.name)
    st.success("✅ PDF uploaded and processed!")

# Text Input
st.subheader("💬 Ask a question")
user_input = st.text_input("Type your question here:")

# Mic Input
st.subheader("🎤 Or ask with your voice")
voice_text = speech_to_text(language="en", use_container_width=True, just_once=True, key="STT")

# Handle Question
query = user_input or voice_text
if query:
    answer, emotion = st.session_state.rag.ask(query)
    mascot_display(emotion)
    st.session_state.chat_history.append(("You", query))
    st.session_state.chat_history.append((f"Mascot [{emotion}]", answer))

    # TTS response
    tts = gTTS(text=answer, lang="en")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_audio:
        tts.save(tmp_audio.name)
        st.audio(tmp_audio.name, format="audio/mp3")

# Show Chat History
st.subheader("📜 Conversation")
for speaker, text in st.session_state.chat_history:
    st.markdown(f"**{speaker}:** {text}")


