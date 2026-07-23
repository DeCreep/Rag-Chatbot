import streamlit as st
from crawler import WebCrawler
from embedder import Embedder
from chatbot import RAGChatbot
from config import MAX_PAGES, EXCLUDED_URL_PATTERNS


st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
)
st.markdown("""
<style>
    /* فونت فارسی */
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;700&display=swap');

    * {
        font-family: 'Vazirmatn', sans-serif !important;
    }

    /* راست‌چین کردن همه چیز */
    .stChatMessage, 
    .stMarkdown, 
    p, li, div {
        direction: rtl !important;
        text-align: right !important;
    }

    /* پیام‌های چت */
    [data-testid="stChatMessageContent"] {
        direction: rtl !important;
        text-align: right !important;
        font-size: 15px !important;
        line-height: 2 !important;
    }

    /* input چت */
    [data-testid="stChatInput"] textarea {
        direction: rtl !important;
        font-family: 'Vazirmatn', sans-serif !important;
        font-size: 15px !important;
    }

    /* sidebar */
    [data-testid="stSidebar"] * {
        direction: rtl !important;
        text-align: right !important;
        font-family: 'Vazirmatn', sans-serif !important;
    }

    /* عنوان اصلی */
    h1, h2, h3 {
        direction: rtl !important;
        text-align: right !important;
        font-weight: 700 !important;
    }

    /* expander منابع */
    [data-testid="stExpander"] {
        direction: rtl !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🤖 چت‌بات هوشمند وب‌سایت")
st.caption("آدرس وب‌سایت را وارد کنید تا محتوا تحلیل شده و چت‌بات فعال شود.")


defaults = {
    "embedder": None,
    "chatbot": None,
    "messages": [],
    "crawled_url": "",
    "crawl_done": False,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

with st.sidebar:
    st.header("⚙️ تنظیمات")

    website_url = st.text_input(
        "آدرس وب‌سایت",
        placeholder="https://example.com",
        value=st.session_state.crawled_url,
    )

    max_pages = st.slider(
        "حداکثر تعداد صفحات",
        min_value=5,
        max_value=300,
        value=MAX_PAGES,
        step=5,
    )

    with st.expander("🚫 صفحات حذف‌شونده (pattern)"):
        patterns_text = st.text_area(
            "هر pattern در یک خط",
            value="\n".join(EXCLUDED_URL_PATTERNS),
            height=150,
        )
        custom_patterns = [
            p.strip() for p in patterns_text.splitlines() if p.strip()
        ]

    st.divider()

    if Embedder.exists() and not st.session_state.crawl_done:
        if st.button("📂 بارگذاری داده‌های قبلی"):
            with st.spinner("در حال بارگذاری..."):
                st.session_state.embedder = Embedder.load()
                st.session_state.chatbot = RAGChatbot(st.session_state.embedder)
                st.session_state.crawl_done = True
            st.success("✅ بارگذاری موفق!")
            st.rerun()

    crawl_button = st.button(
        "🕷️ شروع Crawl و Embed",
        type="primary",
        disabled=not website_url,
        use_container_width=True,
    )

    if st.session_state.embedder:
        st.divider()
        st.subheader("📊 آمار")
        e = st.session_state.embedder
        num_pages = len({c.page_url for c in e.chunks})
        col1, col2 = st.columns(2)
        col1.metric("صفحات", num_pages)
        col2.metric("Chunk", len(e.chunks))

if crawl_button and website_url:
    st.session_state.messages = []
    st.session_state.crawl_done = False

    with st.status("🔄 در حال پردازش وب‌سایت...", expanded=True) as status:

        st.write("🕷️ **مرحله ۱: Crawl صفحات**")
        crawl_bar = st.progress(0)
        crawl_info = st.empty()

        def on_crawl_progress(p, url):
            crawl_bar.progress(p)
            crawl_info.caption(f"در حال crawl: `{url[:70]}`")

        crawler = WebCrawler(
            base_url=website_url,
            max_pages=max_pages,
            excluded_patterns=custom_patterns,
            progress_callback=on_crawl_progress,
        )
        pages = crawler.crawl()
        stats = crawler.get_stats()
        crawl_bar.progress(1.0)
        crawl_info.empty()

        if not pages:
            status.update(label="❌ خطا!", state="error")
            st.error("هیچ صفحه‌ای یافت نشد. URL را بررسی کنید.")
            st.stop()

        st.success(f"✅ {stats['total_pages']} صفحه crawl شد.")

        st.write("🔢 **مرحله ۲: Embedding محتوا**")
        embed_bar = st.progress(0)
        embed_info = st.empty()

        embedder = Embedder()
        chunks = embedder.build_chunks(pages)
        embed_info.caption(f"{len(chunks)} chunk ساخته شد. در حال embed...")

        embedder.build_index(progress_callback=lambda p: embed_bar.progress(p))
        embedder.save()
        embed_bar.progress(1.0)
        embed_info.empty()
        st.success(f"✅ {len(chunks)} chunk embed شد و ذخیره شد.")

        st.session_state.embedder = embedder
        st.session_state.chatbot = RAGChatbot(embedder)
        st.session_state.crawled_url = website_url
        st.session_state.crawl_done = True

        status.update(label="✅ سیستم آماده است!", state="complete")

    st.rerun()


if not st.session_state.chatbot:
    st.info("👈 ابتدا آدرس وب‌سایت را وارد کرده و Crawl را شروع کنید.")
    st.stop()

st.divider()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📎 منابع استفاده شده"):
                for src in msg["sources"]:
                    st.markdown(f"- [{src['title']}]({src['url']})")

if prompt := st.chat_input("سوال خود را بپرسید..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("در حال جستجو و پاسخ‌دهی..."):
            result = st.session_state.chatbot.answer(
                prompt,
                chat_history=st.session_state.messages  
            )
        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander("📎 منابع استفاده شده"):
                for src in result["sources"]:
                    st.markdown(f"- [{src['title']}]({src['url']})")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        }
    )