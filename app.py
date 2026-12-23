
import gradio as gr

from src.pipeline import RAGPipeline
from src.providers import provider_choices

pipeline = RAGPipeline()


# --------------------------------------------------
# CUSTOM CSS - DARK NAVY + YELLOW THEME
# --------------------------------------------------

CUSTOM_CSS = """
.gradio-container {
    max-width: 1450px !important;
    margin: auto !important;
    padding: 28px !important;
}

#app-header {
    text-align: center;
    margin-bottom: 25px;
    padding: 20px;
    border-bottom: 1px solid #334155;
}

#app-header h1 {
    color: #f8fafc !important;
    font-size: 32px !important;
    font-weight: 750 !important;
}

#app-header p {
    color: #aab4c5 !important;
}

#run-button button {
    background: #facc15 !important;
    color: #111827 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 750 !important;
    min-height: 48px !important;
    transition: 0.2s ease-in-out;
}

#run-button button:hover {
    background: #eab308 !important;
    transform: translateY(-1px);
}

.gradio-container label {
    background: transparent !important;
    color: #e2e8f0 !important;
    font-weight: 600 !important;
}

.gradio-container input:focus,
.gradio-container textarea:focus {
    border-color: #eab308 !important;
    box-shadow: 0 0 0 1px #eab308 !important;
}

.gradio-container .wrap {
    border-radius: 10px;
}

#app-footer {
    text-align: center;
    color: #94a3b8;
    margin-top: 25px;
    padding: 15px;
    border-top: 1px solid #334155;
}

footer {
    display: none !important;
}
"""


# --------------------------------------------------
# RAG ANALYSIS FUNCTION
# --------------------------------------------------

def analyze(
    files, question, answer_provider, judge_provider, top_k, chunk_size, overlap
):
    if not files:
        raise gr.Error("Upload at least one PDF or TXT document.")

    if not question or not question.strip():
        raise gr.Error("Enter a question.")

    try:
        docs = pipeline.load_files(
            files,
            int(chunk_size),
            int(overlap)
        )

        if not docs:
            raise gr.Error("No readable text was found in the uploaded files.")

        retrieved = pipeline.retrieve(
            question,
            docs,
            int(top_k)
        )

        if not retrieved:
            raise gr.Error("No relevant passages could be retrieved.")

        answer = pipeline.generate_answer(
            question,
            retrieved,
            answer_provider
        )

        evaluation = pipeline.evaluate(
            question,
            answer,
            retrieved,
            judge_provider
        )

        return (
            answer,
            evaluation["summary"],
            evaluation["claims_table"],
            evaluation["evidence"],
            evaluation["raw_json"],
        )

    except gr.Error:
        raise

    except Exception as exc:
        raise gr.Error(
            f"Analysis failed: {type(exc).__name__}: {exc}"
        )


# --------------------------------------------------
# GRADIO INTERFACE
# --------------------------------------------------

with gr.Blocks(
    title="RAG Hallucination Detector",
    theme=gr.themes.Soft(
        primary_hue="slate",
        secondary_hue="slate",
        neutral_hue="slate"
    ),
    css=CUSTOM_CSS
) as demo:

    # HEADER
    gr.Markdown(
        """
        # 🔎 RAG Hallucination Detector

        **Evidence-based evaluation for Retrieval-Augmented Generation systems**

        Upload documents, ask questions, retrieve relevant evidence,
        and evaluate generated answers for hallucinations.
        """,
        elem_id="app-header"
    )

    # MAIN INPUT AND OUTPUT
    with gr.Row():

        # LEFT COLUMN
        with gr.Column(scale=1):

            files_input = gr.File(
                label="Upload Knowledge Sources (PDF or TXT)",
                file_count="multiple",
                file_types=[".pdf", ".txt"],
                type="filepath",
            )

            question = gr.Textbox(
                label="Your Question",
                placeholder="Ask a question grounded in your uploaded documents...",
                lines=3,
            )

            answer_provider = gr.Dropdown(
                choices=provider_choices(),
                value="gemini",
                label="Answer Generation Provider",
            )

            judge_provider = gr.Dropdown(
                choices=provider_choices(),
                value="gemini",
                label="Evaluation / Judge Provider",
            )

            with gr.Accordion("⚙️ Retrieval Settings", open=False):

                top_k = gr.Slider(
                    1, 8,
                    value=4,
                    step=1,
                    label="Retrieved Chunks"
                )

                chunk_size = gr.Slider(
                    300, 1200,
                    value=700,
                    step=50,
                    label="Chunk Size (characters)"
                )

                overlap = gr.Slider(
                    0, 250,
                    value=100,
                    step=25,
                    label="Chunk Overlap"
                )

            run = gr.Button(
                "⚡ Generate and Evaluate",
                variant="primary",
                elem_id="run-button"
            )

        # RIGHT COLUMN
        with gr.Column(scale=1):

            answer_output = gr.Textbox(
                label="Generated Answer",
                lines=9,
            )

            summary_output = gr.Markdown(
                label="Evaluation Summary"
            )

    # CLAIM VERIFICATION
    gr.Markdown("## 📊 Claim-Level Verification")

    claims_output = gr.Dataframe(
        headers=[
            "Claim",
            "Verdict",
            "Confidence",
            "Evidence IDs",
            "Reason"
        ],
        datatype=[
            "str",
            "str",
            "str",
            "str",
            "str"
        ],
        label="Claim Verification Results",
        interactive=False,
        wrap=True,
    )

    # RETRIEVED EVIDENCE
    gr.Markdown("## 📚 Retrieved Evidence")

    evidence_output = gr.Markdown()

    # RAW JSON
    with gr.Accordion("🔍 Raw Evaluator Output", open=False):

        raw_output = gr.Code(
            label="Evaluation JSON",
            language="json"
        )

    # BUTTON ACTION
    run.click(
        fn=analyze,
        inputs=[
            files_input,
            question,
            answer_provider,
            judge_provider,
            top_k,
            chunk_size,
            overlap,
        ],
        outputs=[
            answer_output,
            summary_output,
            claims_output,
            evidence_output,
            raw_output,
        ],
    )

    # FOOTER
    gr.Markdown(
        """
        **Privacy:** Documents are processed in the running app's temporary
        environment. Do not upload confidential or sensitive documents to a public demo.

        Built for evidence-grounded RAG evaluation.
        """,
        elem_id="app-footer"
    )


# --------------------------------------------------
# LAUNCH APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
