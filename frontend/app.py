"""A small web page over the five MCP tools. The page is an MCP client: every button calls a tool through the same
server code an agent would use, so the page shows the same warnings and writes the same traces.

    # on Kaggle, next to the vLLM server (see frontend/README.md)
    LABLENS_SERVER_URL=http://localhost:8000 python frontend/app.py --share

Gradio is an optional dependency (`uv sync --group frontend`); nothing else in the project needs it.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _folder in ("mcp_server", "serve", "eval"):  # flat layout on Kaggle; repo layout everywhere else
    sys.path.insert(0, str(_ROOT / _folder))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import views  # noqa: E402
from observe import build_tracer  # noqa: E402
from server import DEFAULT_RESULTS, DEFAULT_URL, create_server  # noqa: E402

CallTool = Callable[[str, dict], dict]
DEFAULT_TRACE_FILE = "traces/frontend_trace.jsonl"
MAX_UPLOAD = "10mb"
QUEUE_SIZE, CONCURRENT_REQUESTS = 8, 2  # a public link must not let one visitor tie up the GPU
PASSWORD_VARIABLE = "DEMO_PASSWORD"
NO_IMAGE = "Upload an image first."


class UserError(Exception):
    """A tool refused the request or the model server could not answer; the message is meant for the visitor."""


def run_coroutine(make: Callable[[], Awaitable]):
    """Run a coroutine to completion from ordinary code. Inside a running event loop (a Jupyter or Kaggle
    notebook, where `asyncio.run` refuses to start) it runs in a short-lived worker thread with its own loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make())
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(lambda: asyncio.run(make())).result()


def mcp_caller(server) -> CallTool:
    """A synchronous `call(tool, arguments) -> dict` that runs the tool through the MCP server in this process."""
    from fastmcp import Client
    from fastmcp.exceptions import ToolError

    def call(name: str, arguments: dict) -> dict:
        async def go():
            async with Client(server) as client:
                return (await client.call_tool(name, arguments)).data

        try:
            return run_coroutine(go)
        except ToolError as err:
            raise UserError(str(err)) from err

    return call


# ---------------------------------------------------------------- handlers (plain functions, tested without Gradio)


def molecule_handler(call: CallTool) -> Callable:
    def run(image_path: str | None):
        if not image_path:
            return NO_IMAGE, "", "", "", None, "", ""
        try:
            view = views.smiles_view(call("image_to_smiles", {"image_path": image_path}))
        except UserError as err:
            return f"**Could not read the image.** {err}", "", "", "", None, "", ""
        return (
            view["status"],
            view["smiles"],
            view["canonical"],
            view["formula"],
            view["picture"],
            view["flags"],
            view["caveat"],
        )

    return run


def dose_handler(call: CallTool) -> Callable:
    def run(image_path: str | None, compound: str):
        if not image_path:
            return [], NO_IMAGE, ""
        try:
            data = call("analyze_dose_response", {"image_path": image_path, "compound": compound})
        except UserError as err:
            return [], f"**Could not analyse the plot.** {err}", ""
        return views.dose_rows(data), views.flags_markdown(data["flags"]), data["caveat"]

    return run


def figure_handler(call: CallTool) -> Callable:
    def run(image_path: str | None, question: str):
        if not image_path:
            return NO_IMAGE, ""
        try:
            data = call("ask_figure", {"image_path": image_path, "question": question})
        except UserError as err:
            return f"**Could not answer.** {err}", ""
        return f"{data['answer']}\n\n_{data['note']}_", views.flags_markdown(data["flags"])

    return run


def compare_handler(call: CallTool) -> Callable:
    def run(image_a: str | None, image_b: str | None):
        blank = ("", "", None, "", None, "", "")
        if not image_a or not image_b:
            return ("Upload both images first.", *blank[1:])
        try:
            view = views.compare_view(call("compare_molecules", {"image_path_a": image_a, "image_path_b": image_b}))
        except UserError as err:
            return (f"**Could not compare.** {err}", *blank[1:])
        return (
            view["summary"],
            view["smiles_a"],
            view["picture_a"],
            view["smiles_b"],
            view["picture_b"],
            view["flags"],
            view["caveat"],
        )

    return run


def about_handler(call: CallTool) -> Callable:
    def run():
        try:
            return views.about_markdown(call("model_info", {}))
        except UserError as err:
            return f"Could not load the model information: {err}"

    return run


def banner_text(call: CallTool) -> str:
    try:
        return views.banner(call("model_info", {}))
    except UserError:
        return "**Research demo.** Answers are predictions from a small model, not ground truth."


# ---------------------------------------------------------------- the page


def create_app(call: CallTool):
    import gradio as gr

    with gr.Blocks(title="LabLens") as app:
        gr.Markdown("# LabLens\nRead molecule drawings and dose-response plots with a small fine-tuned model.")
        gr.Markdown(banner_text(call))
        with gr.Tabs():
            with gr.Tab("Molecule to SMILES"):
                molecule_image = gr.Image(type="filepath", sources=["upload"], label="Molecule drawing", height=320)
                molecule_button = gr.Button("Read the structure", variant="primary")
                molecule_status = gr.Markdown()
                with gr.Row():
                    smiles_box = gr.Textbox(label="SMILES (model answer)", interactive=False)
                    canonical_box = gr.Textbox(label="Canonical SMILES (RDKit)", interactive=False)
                    formula_box = gr.Textbox(label="Formula", interactive=False)
                molecule_picture = gr.Image(label="What the model's answer looks like", interactive=False, height=280)
                molecule_flags = gr.Markdown()
                molecule_caveat = gr.Markdown()
                molecule_button.click(
                    molecule_handler(call),
                    molecule_image,
                    [
                        molecule_status,
                        smiles_box,
                        canonical_box,
                        formula_box,
                        molecule_picture,
                        molecule_flags,
                        molecule_caveat,
                    ],
                )
            with gr.Tab("Dose-response plot"):
                plot_image = gr.Image(type="filepath", sources=["upload"], label="Dose-response plot", height=360)
                compound_box = gr.Textbox(label="Compound label (as written in the plot's legend)", value="Compound A")
                dose_button = gr.Button("Ask the four questions", variant="primary")
                dose_table = gr.Dataframe(
                    headers=["Question", "Answer", "Check", "Note"], interactive=False, wrap=True, label="Answers"
                )
                dose_flags = gr.Markdown()
                dose_caveat = gr.Markdown()
                dose_button.click(dose_handler(call), [plot_image, compound_box], [dose_table, dose_flags, dose_caveat])
                gr.Markdown("---\n**Or ask your own question about the same plot** (written answer):")
                question_box = gr.Textbox(
                    label="Question", placeholder="Which compound is more potent, and by how much?"
                )
                figure_button = gr.Button("Ask")
                figure_answer = gr.Markdown()
                figure_flags = gr.Markdown()
                figure_button.click(figure_handler(call), [plot_image, question_box], [figure_answer, figure_flags])
            with gr.Tab("Compare two molecules"):
                with gr.Row():
                    image_a = gr.Image(type="filepath", sources=["upload"], label="First drawing", height=260)
                    image_b = gr.Image(type="filepath", sources=["upload"], label="Second drawing", height=260)
                compare_button = gr.Button("Compare", variant="primary")
                compare_summary = gr.Markdown()
                with gr.Row():
                    compare_smiles_a = gr.Textbox(label="First: SMILES (model answer)", interactive=False)
                    compare_smiles_b = gr.Textbox(label="Second: SMILES (model answer)", interactive=False)
                with gr.Row():
                    compare_picture_a = gr.Image(label="First, as read", interactive=False, height=240)
                    compare_picture_b = gr.Image(label="Second, as read", interactive=False, height=240)
                compare_flags = gr.Markdown()
                compare_caveat = gr.Markdown()
                compare_button.click(
                    compare_handler(call),
                    [image_a, image_b],
                    [
                        compare_summary,
                        compare_smiles_a,
                        compare_picture_a,
                        compare_smiles_b,
                        compare_picture_b,
                        compare_flags,
                        compare_caveat,
                    ],
                )
            with gr.Tab("About"):
                about = gr.Markdown()
                about_button = gr.Button("Refresh")
                about_button.click(about_handler(call), None, about)
                app.load(about_handler(call), None, about)
    return app


def build_page(env: dict[str, str]):
    """The whole page, wired to the real vLLM server named in `env` (LABLENS_SERVER_URL, LABLENS_RESULTS_DIR, ...)."""
    server = create_server(
        base_url=env.get("LABLENS_SERVER_URL", DEFAULT_URL),
        results_dir=Path(env.get("LABLENS_RESULTS_DIR") or DEFAULT_RESULTS),
        tracer=build_tracer(env, Path(env.get("LABLENS_TRACE_FILE", DEFAULT_TRACE_FILE))),
    )
    page = create_app(mcp_caller(server))
    return page.queue(max_size=QUEUE_SIZE, default_concurrency_limit=CONCURRENT_REQUESTS)


def launch_options(env: dict[str, str], share: bool, port: int = 7860) -> dict:
    """Keyword arguments for `page.launch`. The password (from the environment, e.g. a Kaggle Secret) is optional."""
    password = env.get(PASSWORD_VARIABLE)
    return {
        "share": share,
        "server_port": port,
        "auth": ("lablens", password) if password else None,
        "max_file_size": MAX_UPLOAD,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="make a temporary public link (Kaggle)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_page(dict(os.environ)).launch(**launch_options(dict(os.environ), args.share, args.port))


if __name__ == "__main__":
    main()
