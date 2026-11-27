"""The LabLens MCP server: five tools over the vLLM server.

    LABLENS_SERVER_URL=http://localhost:8000 uv run --group mcp python mcp_server/server.py

Speaks MCP over stdio. Set LABLENS_SERVER_URL to wherever the vLLM server is (see serve/README.md); it defaults to
http://localhost:8000. All the logic is in tools.py; this file only wires it to FastMCP and turns errors into
tool errors an agent can read.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from functools import wraps
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError as McpToolError

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run as a script: find tools.py next to this file

import tools  # noqa: E402
from client import ServingError, chat, is_up  # noqa: E402
from observe import Tracer, build_tracer, describe_image  # noqa: E402

DEFAULT_URL = "http://localhost:8000"
DEFAULT_RESULTS = Path(__file__).resolve().parent.parent / "results"
DEFAULT_TRACE_FILE = "traces/mcp_trace.jsonl"  # relative to where the server is started; git-ignored
INSTRUCTIONS = (
    "Tools for reading drug-discovery figures with a small fine-tuned vision-language model: molecule drawings to "
    "SMILES, and questions about dose-response plots. Answers are model output, not ground truth: each result says "
    "whether the answer passed a validity check, and model_info reports how accurate the model measured. "
    "Image paths are files on the machine running this server."
)


def guarded(function: Callable) -> Callable:
    """Turn our own errors into MCP tool errors, so the caller sees a message and not a stack trace."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (tools.ToolError, ServingError) as err:
            raise McpToolError(str(err)) from err

    return wrapper


def create_server(
    ask: tools.Ask | None = None,
    base_url: str = DEFAULT_URL,
    results_dir: Path = DEFAULT_RESULTS,
    tracer: Tracer | None = None,
) -> FastMCP:
    """Build the server. `ask` defaults to the real vLLM client; tests pass a scripted one. With no tracer
    nothing is traced; `main` builds the real one."""
    ask = ask or (lambda model, path, question: chat(base_url, model, path, question))
    tracer = tracer or Tracer()
    mcp = FastMCP("lablens", instructions=INSTRUCTIONS)

    def traced(tool: str, inputs: dict, call: Callable[[tools.Ask], dict]) -> dict:
        """Run one tool call inside a trace; the trace carries the result's guardrail flags."""
        with tracer.span(tool, inputs) as span:
            result = call(span.wrap(ask))
            span.flags = list(result.get("flags", []))
            return result

    @mcp.tool
    @guarded
    def image_to_smiles(image_path: str) -> dict:
        """Read a drawn chemical structure (PNG or JPEG) and return its SMILES string.

        The answer is checked with RDKit: `valid` says whether it parses, `canonical_smiles` is the normalised form.
        A valid answer is not necessarily the right molecule."""
        return traced("image_to_smiles", describe_image(image_path), lambda a: tools.image_to_smiles(a, image_path))

    @mcp.tool
    @guarded
    def analyze_dose_response(image_path: str, compound: str) -> dict:
        """Ask four questions about a dose-response plot: the IC50, maximum inhibition and whether the curve is complete
        for the named compound (use the label in the plot's legend, e.g. 'Compound A'), and which compound in the plot
        is the most potent. Each answer says whether it was valid JSON of the expected shape."""
        inputs = {**describe_image(image_path), "compound": compound}
        return traced("analyze_dose_response", inputs, lambda a: tools.analyze_dose_response(a, image_path, compound))

    @mcp.tool
    @guarded
    def ask_figure(image_path: str, question: str) -> dict:
        """Ask a free-text question about a dose-response plot and get a short written answer. The model was only
        evaluated on dose-response plots."""
        inputs = {**describe_image(image_path), "question": question}
        return traced("ask_figure", inputs, lambda a: tools.ask_figure(a, image_path, question))

    @mcp.tool
    @guarded
    def compare_molecules(image_path_a: str, image_path_b: str) -> dict:
        """Read the structures in two drawings and compare them: whether they are the same molecule and their
        Tanimoto similarity (1.0 = identical fingerprints). If either read is invalid no comparison is made."""
        inputs = {**describe_image(image_path_a, "image_a"), **describe_image(image_path_b, "image_b")}
        return traced("compare_molecules", inputs, lambda a: tools.compare_molecules(a, image_path_a, image_path_b))

    @mcp.tool
    @guarded
    def model_info() -> dict:
        """Which model and adapters are served, whether the vLLM server is reachable, and how accurate the model
        measured on held-out test sets (with 95% intervals)."""
        return traced("model_info", {}, lambda a: tools.model_info(results_dir, lambda: is_up(base_url)))

    return mcp


def main() -> None:
    tracer = build_tracer(dict(os.environ), Path(os.environ.get("LABLENS_TRACE_FILE", DEFAULT_TRACE_FILE)))
    create_server(base_url=os.environ.get("LABLENS_SERVER_URL", DEFAULT_URL), tracer=tracer).run(show_banner=False)


if __name__ == "__main__":
    main()
