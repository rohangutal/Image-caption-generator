"""Portfolio-style Streamlit frontend for the AI Image Caption Generator."""

from __future__ import annotations

import base64
import html
import sys
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.blip_caption import generate_blip_caption  # noqa: E402


ALLOWED_FILE_TYPES = {"jpg", "jpeg", "png", "webp"}
AUTHOR_NAME = "Rohan"
AUTHOR_ROLE = "Data Science / ML Engineer"
GITHUB_URL = "https://github.com/rohangutal"


def inject_css() -> None:
    """Inject custom CSS for a premium light-themed Streamlit experience."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Poppins:wght@600;700;800&display=swap');

        :root {
            --ink: #172033;
            --muted: #667085;
            --line: rgba(87, 110, 148, 0.16);
            --surface: rgba(255, 255, 255, 0.78);
            --blue: #5b8cff;
            --violet: #9b6dff;
            --mint: #46d7ac;
            --rose: #ff7ea8;
        }

        html {
            scroll-behavior: smooth;
        }

        body,
        .stApp {
            color: var(--ink);
            font-family: 'Inter', sans-serif;
            background:
                radial-gradient(circle at 12% 10%, rgba(91, 140, 255, 0.20), transparent 30%),
                radial-gradient(circle at 85% 15%, rgba(255, 126, 168, 0.16), transparent 28%),
                radial-gradient(circle at 78% 85%, rgba(70, 215, 172, 0.16), transparent 30%),
                linear-gradient(135deg, #f8fbff 0%, #f4efff 48%, #f7fffb 100%);
            background-attachment: fixed;
        }

        .block-container {
            max-width: 1120px;
            padding: 3.5rem 1.2rem 2.25rem;
        }

        header,
        #MainMenu,
        footer {
            visibility: hidden;
        }

        .hero {
            position: relative;
            overflow: hidden;
            text-align: center;
            padding: 3.25rem 2rem 2.5rem;
            border: 1px solid var(--line);
            border-radius: 30px;
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.88), rgba(255, 255, 255, 0.58));
            box-shadow: 0 24px 70px rgba(80, 90, 130, 0.14);
            backdrop-filter: blur(24px);
            animation: fadeUp 0.8s ease both;
        }

        .hero::before {
            content: "";
            position: absolute;
            inset: 0;
            background:
                linear-gradient(120deg, rgba(91, 140, 255, 0.16), transparent 38%),
                linear-gradient(260deg, rgba(155, 109, 255, 0.12), transparent 42%);
            pointer-events: none;
        }

        .hero-badge {
            position: relative;
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.45rem 0.85rem;
            border: 1px solid rgba(91, 140, 255, 0.22);
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.7);
            color: #4563c7;
            font-size: 0.86rem;
            font-weight: 700;
            box-shadow: 0 12px 32px rgba(91, 140, 255, 0.12);
        }

        .hero h1 {
            position: relative;
            margin: 1rem 0 0.65rem;
            font-family: 'Poppins', sans-serif;
            font-size: clamp(2.15rem, 6vw, 4.8rem);
            line-height: 1.02;
            letter-spacing: 0;
            color: #16213e;
        }

        .hero p {
            position: relative;
            max-width: 680px;
            margin: 0 auto;
            color: var(--muted);
            font-size: clamp(1rem, 2vw, 1.22rem);
            line-height: 1.7;
        }

        [data-testid="column"] {
            padding: 1.5rem;
            border: 1px solid var(--line);
            border-radius: 24px;
            background: var(--surface);
            box-shadow: 0 18px 55px rgba(78, 88, 124, 0.13);
            backdrop-filter: blur(22px);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
            animation: fadeUp 0.9s ease both;
        }

        [data-testid="column"]:hover {
            transform: translateY(-4px);
            box-shadow: 0 24px 65px rgba(78, 88, 124, 0.18);
        }

        .section-label {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin-bottom: 0.9rem;
            color: #23314f;
            font-family: 'Poppins', sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
        }

        .upload-hint {
            display: grid;
            place-items: center;
            min-height: 150px;
            margin-bottom: 1rem;
            padding: 1.25rem;
            border: 1.6px dashed rgba(91, 140, 255, 0.45);
            border-radius: 22px;
            background:
                linear-gradient(135deg, rgba(91, 140, 255, 0.08), rgba(155, 109, 255, 0.08)),
                rgba(255, 255, 255, 0.5);
            text-align: center;
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        }

        .upload-hint:hover {
            transform: translateY(-2px);
            border-color: rgba(91, 140, 255, 0.78);
            box-shadow: 0 16px 34px rgba(91, 140, 255, 0.12);
        }

        .upload-icon {
            width: 64px;
            height: 64px;
            display: grid;
            place-items: center;
            margin: 0 auto 0.75rem;
            border-radius: 20px;
            background: linear-gradient(135deg, var(--blue), var(--violet));
            color: white;
            font-size: 1.8rem;
            box-shadow: 0 18px 35px rgba(91, 140, 255, 0.28);
        }

        .upload-title {
            margin: 0;
            color: #24304f;
            font-size: 1rem;
            font-weight: 800;
        }

        .upload-copy {
            margin: 0.35rem 0 0;
            color: var(--muted);
            font-size: 0.92rem;
        }

        [data-testid="stFileUploader"] {
            padding: 0;
        }

        [data-testid="stFileUploader"] section {
            border: 1px solid rgba(91, 140, 255, 0.2);
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.72);
            box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.75);
        }

        [data-testid="stFileUploader"] button {
            border: 0;
            border-radius: 999px;
            background: linear-gradient(135deg, var(--blue), var(--violet));
            color: white;
            font-weight: 800;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        [data-testid="stFileUploader"] button:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 26px rgba(91, 140, 255, 0.28);
        }

        .stButton > button {
            width: 100%;
            min-height: 3.45rem;
            border: 0;
            border-radius: 18px;
            background: linear-gradient(135deg, #5b8cff 0%, #9b6dff 55%, #ff7ea8 120%);
            color: white;
            font-size: 1.03rem;
            font-weight: 800;
            box-shadow: 0 18px 38px rgba(91, 140, 255, 0.24);
            transition: transform 0.22s ease, box-shadow 0.22s ease, filter 0.22s ease;
        }

        .stButton > button:hover {
            transform: translateY(-2px) scale(1.01);
            box-shadow: 0 24px 46px rgba(91, 140, 255, 0.34);
            filter: saturate(1.08);
        }

        .stButton > button:active {
            transform: translateY(0) scale(0.99);
        }

        .image-frame {
            overflow: hidden;
            border: 1px solid rgba(87, 110, 148, 0.14);
            border-radius: 24px;
            background: white;
            box-shadow: 0 18px 45px rgba(80, 90, 130, 0.12);
        }

        .image-frame img {
            display: block;
            width: 100%;
            max-height: 430px;
            object-fit: cover;
            transition: transform 0.5s ease;
        }

        .image-frame:hover img {
            transform: scale(1.035);
        }

        .empty-preview {
            display: grid;
            place-items: center;
            min-height: 310px;
            border: 1px dashed rgba(87, 110, 148, 0.25);
            border-radius: 24px;
            background: rgba(255, 255, 255, 0.54);
            color: var(--muted);
            text-align: center;
        }

        .empty-preview strong {
            display: block;
            margin-bottom: 0.35rem;
            color: #263454;
            font-size: 1.08rem;
        }

        .caption-card {
            position: relative;
            overflow: hidden;
            margin-top: 1.1rem;
            padding: 1.35rem;
            border: 1px solid rgba(70, 215, 172, 0.24);
            border-radius: 24px;
            background:
                linear-gradient(135deg, rgba(255, 255, 255, 0.86), rgba(244, 255, 251, 0.72)),
                linear-gradient(135deg, rgba(70, 215, 172, 0.09), rgba(91, 140, 255, 0.08));
            box-shadow: 0 22px 52px rgba(70, 130, 150, 0.13);
            animation: popIn 0.55s ease both;
        }

        .caption-card::after {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(110deg, transparent 0%, rgba(255, 255, 255, 0.56) 45%, transparent 70%);
            transform: translateX(-120%);
            animation: shimmer 1.2s ease 0.2s 1;
            pointer-events: none;
        }

        .caption-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            margin-bottom: 0.6rem;
            color: #208a73;
            font-size: 0.88rem;
            font-weight: 800;
            text-transform: uppercase;
        }

        .caption-text {
            margin: 0;
            color: #1e2a44;
            font-family: 'Poppins', sans-serif;
            font-size: clamp(1.15rem, 2.4vw, 1.75rem);
            font-weight: 700;
            line-height: 1.45;
            animation: fadeUp 0.65s ease both;
        }

        .copy-box textarea {
            border-radius: 16px;
            border: 1px solid rgba(87, 110, 148, 0.16);
            background: rgba(255, 255, 255, 0.78);
            color: #263454;
            font-family: 'Inter', sans-serif;
        }

        .stDownloadButton > button {
            border-radius: 16px;
            border: 1px solid rgba(91, 140, 255, 0.2);
            background: white;
            color: #4464cf;
            font-weight: 800;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .stDownloadButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 25px rgba(91, 140, 255, 0.16);
        }

        .status-note {
            margin-top: 0.9rem;
            padding: 0.9rem 1rem;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.62);
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.55;
        }

        .footer-card {
            margin-top: 1.3rem;
            padding: 1.15rem;
            border: 1px solid var(--line);
            border-radius: 22px;
            background: rgba(255, 255, 255, 0.64);
            color: var(--muted);
            text-align: center;
            box-shadow: 0 16px 42px rgba(80, 90, 130, 0.1);
            animation: fadeUp 1s ease both;
        }

        .footer-card strong {
            color: #23314f;
        }

        .footer-card a {
            color: #5b62d8;
            font-weight: 800;
            text-decoration: none;
        }

        @keyframes fadeUp {
            from {
                opacity: 0;
                transform: translateY(18px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes popIn {
            from {
                opacity: 0;
                transform: translateY(10px) scale(0.98);
            }
            to {
                opacity: 1;
                transform: translateY(0) scale(1);
            }
        }

        @keyframes shimmer {
            to {
                transform: translateX(120%);
            }
        }

        @media (max-width: 860px) {
            .block-container {
                padding-top: 1.4rem;
            }

            .hero {
                padding: 2.35rem 1.1rem 2rem;
                border-radius: 24px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the centered page header."""
    st.markdown(
        """
        <section class="hero">
            <div class="hero-badge">✨ Lightweight BLIP Vision + Language AI</div>
            <h1>🧠 AI Image Caption Generator</h1>
            <p>Upload an image and let AI describe it with a clean, natural caption.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def image_to_base64(uploaded_file) -> str:
    """Convert an uploaded image into a base64 data URL for custom preview HTML."""
    encoded = base64.b64encode(uploaded_file.getvalue()).decode("utf-8")
    mime_type = uploaded_file.type or "image/png"
    return f"data:{mime_type};base64,{encoded}"


def render_preview(uploaded_file) -> None:
    """Render an animated image preview card."""
    st.markdown('<div class="section-label">🖼️ Image Preview</div>', unsafe_allow_html=True)

    if uploaded_file is None:
        st.markdown(
            """
            <div class="empty-preview">
                <div>
                    <strong>No image selected yet</strong>
                    Your preview will appear here after upload.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        image_src = image_to_base64(uploaded_file)
        safe_name = html.escape(uploaded_file.name)
        st.markdown(
            f"""
            <div class="image-frame">
                <img src="{image_src}" alt="{safe_name}">
            </div>
            """,
            unsafe_allow_html=True,
        )


def save_uploaded_image(uploaded_file) -> Path:
    """Save the uploaded image to a temporary file for model inference."""
    suffix = Path(uploaded_file.name).suffix.lower() or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return Path(temp_file.name)


def is_valid_image(uploaded_file) -> bool:
    """Check file extension and MIME type before calling the model."""
    if uploaded_file is None:
        return False

    extension = Path(uploaded_file.name).suffix.lower().lstrip(".")
    return extension in ALLOWED_FILE_TYPES and uploaded_file.type.startswith("image/")


def render_caption(caption: str) -> None:
    """Render generated caption with reveal animation and actions."""
    escaped_caption = html.escape(caption)
    js_caption = caption.replace("\\", "\\\\").replace("`", "\\`").replace("$", "\\$")
    st.markdown(
        f"""
        <div class="caption-card">
            <div class="caption-kicker">📝 Generated Caption</div>
            <p class="caption-text">{escaped_caption}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    components.html(
        f"""
        <button
            onclick="navigator.clipboard.writeText(`{js_caption}`).then(() => {{
                const button = document.getElementById('copy-caption-button');
                button.innerText = '✅ Copied caption';
                setTimeout(() => button.innerText = '📋 Copy caption', 1400);
            }})"
            id="copy-caption-button"
            style="
                width: 100%;
                min-height: 48px;
                margin: 8px 0 10px;
                border: 0;
                border-radius: 16px;
                background: linear-gradient(135deg, #5b8cff, #9b6dff);
                color: white;
                font-family: Inter, sans-serif;
                font-size: 15px;
                font-weight: 800;
                cursor: pointer;
                box-shadow: 0 14px 28px rgba(91, 140, 255, 0.24);
                transition: transform 0.2s ease, box-shadow 0.2s ease;
            "
            onmouseover="this.style.transform='translateY(-1px)'; this.style.boxShadow='0 18px 34px rgba(91, 140, 255, 0.30)'"
            onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='0 14px 28px rgba(91, 140, 255, 0.24)'"
        >
            📋 Copy caption
        </button>
        """,
        height=68,
    )

    st.markdown('<div class="copy-box">', unsafe_allow_html=True)
    st.text_area(
        "Copy caption",
        value=caption,
        height=92,
        label_visibility="collapsed",
        help="Select the text and copy it, or use the download button below.",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.download_button(
        "⬇️ Download caption as TXT",
        data=caption,
        file_name="generated_caption.txt",
        mime="text/plain",
        use_container_width=True,
    )


def render_upload_panel():
    """Render upload controls and generation workflow."""
    st.markdown('<div class="section-label">📤 Upload Image</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="upload-hint">
            <div>
                <div class="upload-icon">☁️</div>
                <p class="upload-title">Drag and drop your image</p>
                <p class="upload-copy">JPG, JPEG, PNG, or WEBP files work best.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=sorted(ALLOWED_FILE_TYPES),
        accept_multiple_files=False,
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        st.markdown(
            '<div class="status-note">Upload an image to activate caption generation.</div>',
            unsafe_allow_html=True,
        )
        return uploaded_file

    if not is_valid_image(uploaded_file):
        st.error("Please upload a valid JPG, JPEG, PNG, or WEBP image file.")
        return uploaded_file

    if st.button("✨ Generate Caption", use_container_width=True):
        temp_image_path: Path | None = None

        try:
            temp_image_path = save_uploaded_image(uploaded_file)
            with st.spinner("Loading BLIP and generating caption..."):
                caption = generate_blip_caption(temp_image_path)

            if caption:
                st.toast("Caption generated successfully!", icon="✅")
                render_caption(caption)
            else:
                st.warning("The model ran, but no caption was produced. Try another image.")
        except FileNotFoundError as error:
            st.error(f"Missing model artifact: {error}")
        except Exception as error:
            st.error("Something went wrong while generating the caption.")
            st.caption(str(error))
        finally:
            if temp_image_path is not None:
                temp_image_path.unlink(missing_ok=True)

    return uploaded_file


def render_footer() -> None:
    """Render portfolio footer."""
    st.markdown(
        f"""
        <div class="footer-card">
            Built by <strong>{html.escape(AUTHOR_NAME)}</strong> · {html.escape(AUTHOR_ROLE)}
            · <a href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(
        page_title="AI Image Caption Generator",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    inject_css()
    render_header()

    left_column, right_column = st.columns([0.95, 1.05], gap="large")

    with left_column:
        uploaded_file = render_upload_panel()

    with right_column:
        render_preview(uploaded_file)
    render_footer()


if __name__ == "__main__":
    main()
