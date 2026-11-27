# MCP server

Five tools over the vLLM server, so an MCP client (Claude Desktop, an agent, a script) can read molecule drawings and ask
questions about dose-response plots. Built with [FastMCP](https://gofastmcp.com). It talks to the model server through
`serve/client.py` and never loads a model itself.

| Tool | Inputs | Returns |
|---|---|---|
| `image_to_smiles` | `image_path` | `smiles`, `valid`, `canonical_smiles`, `formula`, `truncated`, and a note when the answer is not a valid SMILES |
| `analyze_dose_response` | `image_path`, `compound` | four answers (`ic50`, `max_inhibition`, `complete`, `most_potent`), each with `valid`, the parsed `answer`, the raw text, and whether it answers the compound that was asked about |
| `ask_figure` | `image_path`, `question` | a short written `answer` from the plot adapter (`task_b`) |
| `compare_molecules` | `image_path_a`, `image_path_b` | both reads, `same_molecule`, `tanimoto`, and a warning instead of a comparison if either read is invalid |
| `model_info` | none | base model and pinned revision, adapter hashes, whether the model server is reachable, and the measured accuracy copied from `results/` |

## What the tools promise

- **Model answers are checked, not trusted.** SMILES go through RDKit; Task B answers go through the same strict schemas the
  scorer uses (`eval/schemas.py`). A failed check is returned as `valid: false` with the raw text. Nothing is repaired.
- **The prompts are the training prompts.** `tests/test_mcp_tools.py` compares what the tools send with the real dataset
  questions, so a drift fails the tests.
- **Requests are checked before any model call:** PNG or JPEG only, at most 10 MB, a compound label of at most 60 plain
  characters (so a label cannot rewrite the prompt), and a question of at most 1,000 characters.
- **Errors are readable.** An unreachable model server or a bad path comes back as a tool error with a message, not a crash.
- **No accuracy numbers are written in the code.** `model_info` reads them from `results/*/metrics.json`; without that
  folder it says so and returns none.

## Guardrails and flags

Every result carries a `flags` list. A flag warns; it never changes the answer. Format checks (invalid SMILES, JSON of the
wrong shape, an answer about a different compound) were already reported, and `guardrails.py` adds the rest:

| Flag | Meaning |
|---|---|
| `invalid_smiles`, `not_a_single_smiles_string` | RDKit rejects the answer, or it is prose or several lines |
| `truncated_answer`, `empty_answer` | the model hit the token limit, or said nothing |
| `<question>:invalid_json`, `<question>:wrong_compound` | a dose-response answer failed the strict schema, or names another compound |
| `ic50:implausible_magnitude` | IC50 outside 1e-13 to 1e-2 M |
| `max_inhibition:implausible_value` | max inhibition outside -25 to 125 |
| `a:...` / `b:...` | the same flags for each side of `compare_molecules` |

The two ranges are sanity checks against the data, not accuracy checks. A 0-100 rule for max inhibition would have flagged correct
answers, because the ground truth itself runs from -4.3 to 105 (noisy measurements) and 14% of the model's test answers fall outside
0-100; the wider range is not tripped by any of the 1,200 test answers. A flag-free answer can still be wrong.

## Tracing

Each tool call is one trace and each model call inside it a step: tool, timings, outcome, flags, and per model call the model,
prompt, seconds, finish reason, whether it was truncated and the answer's LENGTH. Inputs are sanitised: an image appears only as
its file name, a 12-character content hash and its size. A trace never holds image bytes, directory paths, the model's answer
text, or any key. Question text and compound labels you type are recorded.

- **Local file, always:** `traces/mcp_trace.jsonl` (one JSON line per tool call; set `LABLENS_TRACE_FILE` to move it; git-ignored).
- **Langfuse, optional:** set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (and `LANGFUSE_HOST` for a region other than the
  SDK's default, https://cloud.langfuse.com) and the same traces also go to Langfuse, with each model call as a generation under
  its tool call. On Kaggle put the keys in Kaggle Secrets and export them in the notebook; never in code or files. Rejected or
  unreachable credentials fall back to the local file with a message on stderr.
- Tracing never breaks a tool: a sink that raises is reported on stderr and skipped.

## Run it

```bash
LABLENS_SERVER_URL=http://localhost:8000 uv run python mcp_server/server.py     # MCP over stdio
```

`LABLENS_SERVER_URL` points at the vLLM server (default `http://localhost:8000`; see [serve/README.md](../serve/README.md)).
Image paths are files on the machine that runs this server. For Claude Desktop, add it under `mcpServers` in its config with
`command: uv`, `args: ["run", "--directory", "<this repo>", "python", "mcp_server/server.py"]` and the environment variable.

The vLLM server lives inside a Kaggle session and has no public address, so the demo runs everything in Kaggle: install
`fastmcp`, put the code pack (`make pack-code`) on `sys.path`, and call the tools in-process:

```python
from fastmcp import Client
from server import create_server

async with Client(create_server(base_url="http://localhost:8000")) as client:
    print((await client.call_tool("image_to_smiles", {"image_path": "molecule.png"})).data)
```

## Tested and not tested

Tested (`tests/test_mcp_tools.py`, `tests/test_mcp_server.py`, no GPU): every tool against a scripted fake model, including
invalid SMILES, malformed JSON, a truncated answer, a wrong-compound answer and an unreachable server; tool registration
and error handling through FastMCP's in-memory client; and the real script started as a stdio subprocess.
The packed code was also imported and run from an empty folder, the layout Kaggle uses.
Tracing and guardrails: `tests/test_observe.py` and `tests/test_guardrails.py` (including the real Langfuse SDK, with its output
captured offline instead of sent).

Run live: all five tools against the vLLM server on a Kaggle T4 with real images (synthetic molecule, real patent drawing, a plot,
comparison pairs, a bad path); the outputs are saved in `results/mcp_live/outputs.json`. Outputs matched the Hugging Face evaluation of
the same adapters for the items checked (the model's own mistakes included).

**Not run:** a connection from Claude Desktop (the demo runs inside Kaggle instead), and sending traces to Langfuse itself (it needs an
account and keys; only the SDK calls were checked offline).
