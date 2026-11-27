# Web page

A small [Gradio](https://www.gradio.app) page over the five MCP tools. It is an MCP client: each button calls a tool through
the same server code an agent would use (`mcp_server/`), so the page shows the same warnings and writes the same traces.

| Tab | What it does |
|---|---|
| Molecule to SMILES | upload a drawing; shows the model's SMILES, whether RDKit can read it, the canonical form, the formula, a picture of the answer next to your upload, and the warnings |
| Dose-response plot | upload a plot and a compound label; shows the four answers (IC50, maximum inhibition, curve complete, most potent) with a check column, plus a box for a free-text question about the same plot |
| Compare two molecules | upload two drawings; says same or different with the Tanimoto similarity, or why no comparison was made |
| About | base model, adapter hashes, whether the model server is reachable, and the measured accuracy with 95% intervals, copied from `results/` |

A banner on every tab says the answers are predictions and quotes the measured exact-match rates for molecule drawings
(synthetic and real). Nothing numeric is typed into the page code: the numbers come from `model_info`.

| File | Job |
|---|---|
| `views.py` | pure functions that turn a tool result into page text (no Gradio, tested directly) |
| `app.py` | the Gradio layout, the handlers, `build_page(env)` and `launch_options(env, share)` |

## Run it

The model lives in a Kaggle session, so that is where the page runs, next to vLLM (setup in [serve/README.md](../serve/README.md)).
After the server is up:

```python
!pip install -q "gradio>=6.32.0"          # Kaggle's own gradio is older and wants an older Pillow than vLLM leaves behind
import os, sys
CODE = "/kaggle/input/datasets/<you>/lablens-code"       # the dataset made by `make pack-code`
sys.path.insert(0, CODE)
os.environ["LABLENS_RESULTS_DIR"] = CODE + "/results"    # the small metrics files shipped in the code pack
os.environ["LABLENS_TRACE_FILE"] = "/kaggle/working/traces/frontend.jsonl"
import app
page = app.build_page(dict(os.environ))
page.launch(**app.launch_options(dict(os.environ), share=True))
```

`share=True` gives a temporary public link that dies with the session. Only the page is exposed, never the vLLM server.

**Safety for a public link:** the link is random; set `DEMO_PASSWORD` (from a Kaggle Secret, never in code) and the page asks
for it (user name `lablens`); at most 8 requests wait in the queue and 2 run at once, so one visitor cannot tie up the GPU;
uploads are limited to 10 MB and to PNG or JPEG, and the compound label and question are length- and character-limited
by the tools. Locally, `uv run --group frontend python frontend/app.py` starts the same page (it needs a reachable server).

## Tested and not tested

Tested (`tests/test_frontend_views.py`, `tests/test_frontend_app.py`): the page text against real tool results, every handler
through the MCP server with a scripted model, a model server that is down, bad uploads, and the page building from the
environment. The real Gradio server was also started over HTTP and driven with Gradio's own client (uploads, picture and table
outputs, empty uploads); the code pack was run from an empty folder, the layout Kaggle uses.

Run live: the page was started in a Kaggle session next to the real vLLM server and used in a browser (confirmed by the project owner;
no recording or screenshots are saved yet). That run found one notebook-only bug, now fixed and covered by a test: `asyncio.run` fails
inside a notebook's running event loop, so the caller runs in a worker thread when a loop is already running.

Gradio is an optional dependency (`frontend` group); `make test` adds it, so CI covers the page.
