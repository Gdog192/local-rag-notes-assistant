import gradio as gr
from mini_rag_local import rag_with_context  # make sure this name matches your file


def ui_rag(question: str):
    ctx, ans = rag_with_context(question)
    return ctx, ans


with gr.Blocks(title="Local RAG Tutor") as demo:
    gr.Markdown("## Local RAG Tutor\nAsk a question about your notes.")

    with gr.Row():
        question_box = gr.Textbox(
            label="Your question",
            placeholder="Ask a question about your notes...",
            lines=2,
        )
        ask_btn = gr.Button("Ask", variant="primary")

    with gr.Row():
        with gr.Column(scale=1):
            retrieved_box = gr.Textbox(
                label="Retrieved context",
                lines=15,
            )
        with gr.Column(scale=1):
            answer_box = gr.Textbox(
                label="Model answer",
                lines=15,
            )

    ask_btn.click(
        fn=ui_rag,
        inputs=question_box,
        outputs=[retrieved_box, answer_box],
    )

demo.launch()
