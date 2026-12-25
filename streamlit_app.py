import streamlit as st
from src.generate import answer
from src.pipeline import build_retrievers
import html


st.set_page_config(
    page_title="RAG ЭЛОУ-АВТ",
    page_icon="",
    layout="wide"
)

# Изображение нефтеперерабатывающего комплекса
REFINERY_IMAGE = "data/refinery_banner.png"


# Стили интерфейса
st.markdown("""
<style>
:root {
    --navy: #063B78;
    --blue: #0093D0;
    --light-blue: #E7F5FC;
    --orange: #F58220;
    --text: #173D5E;
    --muted: #71869A;
}

.stApp {
    background-color: #FFFFFF;
    color: var(--text);
    font-family: 'Segoe UI', Roboto, sans-serif;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* Заголовок */
.main-header {
    display: flex;
    align-items: center;
    gap: 12px;
    min-height: 58px;
}

.main-header {
    display: flex;
    align-items: center;
    min-height: 190px;
}

.main-header-title {
    color: #063B78;
    font-size: 2.35rem;
    font-weight: 750;
    line-height: 1.3;
    max-width: 850px;
}

.header-line {
    width: 100%;
    height: 4px;
    background: linear-gradient(
        to right,
        #F58220 0,
        #F58220 78px,
        #0093D0 78px,
        #0093D0 100%
    );
    border-radius: 2px;
    margin: 10px 0 15px;
}

.sub-header {
    color: var(--muted);
    font-size: 0.95rem;
    margin-bottom: 1.4rem;
}

/* Баннер завода */
.refinery-banner {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #D7EAF4;
    margin: 0.4rem 0 1.3rem;
}

/* Боковая панель */
[data-testid="stSidebar"] {
    background-color: var(--navy);
    border-right: 4px solid var(--blue);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] h3 {
    font-weight: 700;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.22);
}

/* Поля */
.stSelectbox > div > div {
    background-color: #FFFFFF;
    border: 1px solid #B7D9EA;
    border-radius: 6px;
}

.stTextInput input {
    border: 1px solid #B7D9EA !important;
    border-radius: 7px !important;
    background-color: #FFFFFF !important;
    color: var(--navy) !important;
    padding: 0.7rem !important;
}

.stTextInput input:focus {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 2px rgba(0,147,208,0.15) !important;
}

.stTextInput label {
    color: var(--navy) !important;
    font-weight: 600;
}

/* Кнопки */
.stButton > button {
    background-color: var(--blue) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--blue) !important;
    border-radius: 6px;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background-color: var(--orange) !important;
    border-color: var(--orange) !important;
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] .stButton > button {
    background-color: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
    color: #FFFFFF !important;
    text-align: left;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background-color: var(--orange) !important;
    border-color: var(--orange) !important;
}

/* Ответ */
.answer-box {
    background-color: #F5FAFE;
    border: 1px solid #B7D9EA;
    border-left: 6px solid var(--orange);
    border-radius: 7px;
    padding: 22px 25px;
    margin: 22px 0;
    box-shadow: 0 2px 7px rgba(6,59,120,0.06);
}

.answer-label {
    color: var(--blue);
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 12px;
}

.answer-text {
    color: var(--text);
    font-size: 1rem;
    line-height: 1.75;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

/* Источники */
[data-testid="stExpander"] {
    border: 1px solid #B7D9EA;
    border-radius: 7px;
    background-color: #FFFFFF;
    margin-bottom: 8px;
}

[data-testid="stExpander"] summary {
    color: var(--navy);
    font-weight: 600;
}

.source-text {
    color: var(--text);
    font-size: 0.92rem;
    line-height: 1.7;
    padding: 10px;
    background-color: #F5FAFE;
    border-left: 3px solid var(--blue);
    border-radius: 3px;
    overflow-wrap: anywhere;
}

h1, h2, h3 {
    color: var(--navy) !important;
    font-family: 'Segoe UI', Roboto, sans-serif;
    font-weight: 700;
}

hr {
    border: none;
    border-top: 1px solid #DCEAF2;
    margin: 1.5rem 0;
}

.footer {
    text-align: center;
    color: #8799A9;
    font-size: 0.78rem;
    padding: 18px 0 5px;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# Верхняя часть: название и заводская иллюстрация
header_left, header_right = st.columns(
    [1.35, 1],
    vertical_alignment="center"
)

with header_left:
    st.markdown("""
    <div class="main-header">
        <div class="main-header-title">
            Семантический поиск по регламенту ЭЛОУ-АВТ
        </div>
    </div>
    """, unsafe_allow_html=True)

with header_right:
    st.image(
        "data/refinery_banner.png",
        use_container_width=True
    )

st.markdown('<div class="header-line"></div>', unsafe_allow_html=True)

st.markdown("""
<div class="sub-header">
    Система автоматического поиска ответов в технологическом
    регламенте на основе RAG-технологии
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_retrievers():
    return build_retrievers(alpha=0.9, use_rerank=False)


retrievers = load_retrievers()


if "question_input" not in st.session_state:
    st.session_state["question_input"] = ""


# Боковая панель
with st.sidebar:
    st.markdown("### ПАРАМЕТРЫ ПОИСКА")
    st.markdown("---")

    retriever_name = st.selectbox(
        "Метод поиска",
        ["hybrid", "bm25", "dense"],
        index=0
    )

    llm_name = st.selectbox(
        "Метод генерации",
        ["extractive", "groq"],
        index=1
    )

    k = 10

    expand = st.checkbox(
        "Раскрывать аббревиатуры",
        value=True
    )

    st.markdown("---")
    st.markdown("### ПРИМЕРЫ ЗАПРОСОВ")

    examples = [
        "Какое давление в колонне К-1?",
        "Какая температура низа К-2?",
        "Что такое тяжёлый остаток вакуумной перегонки?",
        "Какое октановое число у бензина после риформинга?"
    ]

    for i, example in enumerate(examples):
        if st.button(
            example,
            key=f"ex_{i}",
            use_container_width=True
        ):
            st.session_state["question_input"] = example

    st.markdown("---")

    # Небольшая иллюстрация внизу панели
    st.image(REFINERY_IMAGE, use_container_width=True)

    st.markdown("""
    <div style="
        color: rgba(255,255,255,0.68);
        font-size: 0.76rem;
        line-height: 1.6;
        text-align: center;
        padding-top: 8px;
    ">
        RAG-СИСТЕМА<br>
        СЕМАНТИЧЕСКИЙ ПОИСК<br>
        ЭЛОУ-АВТ
    </div>
    """, unsafe_allow_html=True)


# Поле запроса
question = st.text_input(
    "Введите вопрос по технологическому регламенту:",
    placeholder=(
        "Например: При какой температуре отбирается "
        "керосиновая фракция?"
    ),
    key="question_input"
)


# Поиск и генерация
if question:
    with st.spinner("Выполняется поиск информации..."):
        res = answer(
            question,
            retrievers[retriever_name],
            k=k,
            llm=llm_name,
            expand=expand
        )

    safe_answer = html.escape(str(res["answer"]))

    st.markdown(f"""
    <div class="answer-box">
        <div class="answer-label">ОТВЕТ СИСТЕМЫ</div>
        <div class="answer-text">{safe_answer}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Источники информации")

    for source, (context, _) in zip(res["sources"], res["context"]):
        title = (
            f'[{source["n"]}] '
            f'{source["document"]} — {source["section"]}'
        )

        with st.expander(title):
            safe_text = html.escape(str(context["text"]))
            st.markdown(
                f'<div class="source-text">{safe_text}</div>',
                unsafe_allow_html=True
            )


# Подвал
st.markdown("---")

st.markdown("""
<div class="footer">
    Курсовая работа · Семантический поиск по технологическому
    регламенту ЭЛОУ-АВТ · RAG-система
    <br><br>
    ОМГТУ | 2026
</div>
""", unsafe_allow_html=True)
