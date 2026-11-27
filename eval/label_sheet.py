"""Build the human labeling sheet used to calibrate the free-text judge.

    uv run python eval/label_sheet.py --predictions results/base_free_text/predictions.jsonl
    open build/label_sheet.html

Picks a seeded, type-balanced sample of free-text items, shuffles them, and writes ONE self-contained
HTML page: plot image, question, the model's answer, and each rubric fact with its true value and accepted
range, plus yes / no / unsure buttons. Nothing from any judge appears on the page, so labels are made blind.
Progress is kept in the browser; the Export button saves labels.json (put it in results/calibration/).
The selected ids are written to calibration_ids.json so the judge is later scored on the same items.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path

DEFAULT_DATASET = Path("data/datasets/free_text/test.jsonl")
DEFAULT_IDS = Path("data/datasets/free_text/calibration_ids.json")
DEFAULT_OUT = Path("build/label_sheet.html")
N_PER_TYPE = 8
SEED = 42


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_ids(records: list[dict], n_per_type: int, seed: int) -> list[str]:
    """A type-balanced sample, shuffled so question types are mixed on the sheet."""
    by_type: dict[str, list[str]] = defaultdict(list)
    for r in records:
        by_type[r["metadata"]["question_type"]].append(r["id"])
    rng = random.Random(f"{seed}:calibration")
    chosen: list[str] = []
    for qtype in sorted(by_type):
        ids = sorted(by_type[qtype])
        if len(ids) < n_per_type:
            raise ValueError(f"{qtype}: only {len(ids)} items, wanted {n_per_type}")
        chosen += rng.sample(ids, n_per_type)
    rng.shuffle(chosen)
    return chosen


def sheet_items(records: list[dict], outputs: dict[str, str], ids: list[str], image_prefix: str) -> list[dict]:
    """What the page needs per item. Deliberately excludes anything a judge produced."""
    by_id = {r["id"]: r for r in records}
    missing = [i for i in ids if i not in outputs]
    if missing:
        raise ValueError(f"no model output for {len(missing)} selected items, e.g. {missing[:3]}")
    return [
        {
            "id": i,
            "image": f"{image_prefix}/{by_id[i]['image_path']}",
            "question": by_id[i]["question"],
            "answer": outputs[i],
            "facts": [
                {k: f[k] for k in ("key", "statement", "truth", "accepted")} for f in by_id[i]["metadata"]["facts"]
            ],
        }
        for i in ids
    ]


def embed_json(obj: object) -> str:
    """JSON safe to place inside a <script> tag (no early </script> or comment openers)."""
    return json.dumps(obj).replace("</", "<\\/").replace("<!--", "<\\u0021--")


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LabLens labeling</title>
<style>
body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1b1f24}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d0d7de;padding:10px 16px;display:flex;gap:16px;
align-items:center;flex-wrap:wrap;z-index:2}
header b{font-size:16px} #progress{flex:1}
button,label.btn{font:inherit;padding:6px 12px;border:1px solid #8c959f;border-radius:6px;
background:#f6f8fa;cursor:pointer}
main{max-width:980px;margin:0 auto;padding:12px 16px 80px}
.card{background:#fff;border:1px solid #d0d7de;border-radius:8px;margin:16px 0;padding:14px}
.card.done{border-color:#2da44e}
.card img{max-width:100%;max-height:420px;display:block;margin:8px 0;border:1px solid #eaeef2}
.q{font-weight:600}
.ans{white-space:pre-wrap;background:#f0f6ff;border-left:3px solid #4493f8;padding:8px 10px;margin:8px 0}
.fact{border-top:1px solid #eaeef2;padding:8px 0}.truth{font-size:13px;color:#57606a}
.truth b{color:#1b1f24}.choices label{margin-right:14px;cursor:pointer}
.small{font-size:13px;color:#57606a}
@media (prefers-color-scheme:dark){body{background:#0d1117;color:#e6edf3}
header,.card{background:#161b22;border-color:#30363d}
button,label.btn{background:#21262d;color:#e6edf3;border-color:#6e7681}.ans{background:#0d2036}.truth{color:#9198a1}
.truth b{color:#e6edf3}.fact{border-color:#30363d}.small{color:#9198a1}}
</style></head><body>
<header><b>LabLens: label the model's answers</b><span id="progress"></span>
<button id="export">Export labels.json</button>
<label class="btn">Load saved labels<input id="load" type="file" accept=".json" hidden></label></header>
<main>
<p class="small">For each fact, mark whether the MODEL'S ANSWER satisfies it, judged against the true value shown.
<b>yes</b> = the answer clearly says it. <b>no</b> = it says something else or does not say it.
<b>unsure</b> = a fair reader could disagree (these are counted separately and not forced).
Export often: progress lives in this browser only.</p>
<div id="items"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const items = JSON.parse(document.getElementById('data').textContent);
const KEY = 'lablens-labels-__KEY__';  // changes with the sheet's content, so stale labels never reload
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) {}
const total = items.reduce((n, it) => n + it.facts.length, 0);
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text; return e; }
function count() { return items.reduce((n, it) => n + it.facts.filter(f => (labels[it.id] || {})[f.key]).length, 0); }
function refresh() {
  try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {}
  document.getElementById('progress').textContent = count() + ' / ' + total + ' facts labeled';
  document.querySelectorAll('.card').forEach(c => {
    const it = items.find(x => x.id === c.dataset.id);
    c.classList.toggle('done', it.facts.every(f => (labels[it.id] || {})[f.key]));
  });
}
function render() {
  const root = document.getElementById('items'); root.textContent = '';
  items.forEach((it, n) => {
    const card = el('div', 'card'); card.dataset.id = it.id;
    card.append(el('div', 'small', 'Item ' + (n + 1) + ' of ' + items.length));
    const img = el('img'); img.src = it.image; img.alt = 'dose-response plot'; card.append(img);
    card.append(el('div', 'q', it.question));
    card.append(el('div', 'ans', it.answer));
    it.facts.forEach(f => {
      const row = el('div', 'fact'); row.append(el('div', '', f.statement));
      const t = el('div', 'truth'); const b = el('b', '', f.truth);
      t.append('True value: '); t.append(b);
      if (f.accepted) t.append('   |   accepted: ' + f.accepted);
      row.append(t);
      const ch = el('div', 'choices');
      ['yes', 'no', 'unsure'].forEach(v => {
        const lab = el('label'); const r = el('input'); r.type = 'radio'; r.name = it.id + '|' + f.key; r.value = v;
        r.checked = ((labels[it.id] || {})[f.key] === v);
        r.addEventListener('change', () => { (labels[it.id] = labels[it.id] || {})[f.key] = v; refresh(); });
        lab.append(r, ' ' + v); ch.append(lab);
      });
      row.append(ch); card.append(row);
    });
    root.append(card);
  });
  refresh();
}
document.getElementById('export').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify({labels: labels, n_items: items.length, n_facts: total,
    n_labeled: count()}, null, 2)], {type: 'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'labels.json'; a.click();
});
document.getElementById('load').addEventListener('change', ev => {
  const file = ev.target.files[0]; if (!file) return;
  file.text().then(s => { labels = JSON.parse(s).labels || {}; render(); });
});
render();
</script></body></html>
"""


def content_key(items: list[dict]) -> str:
    """Short hash of the sheet's content. Browser-saved labels are filed under it, so a regenerated sheet
    (new ranges, new answers) starts empty instead of silently reusing labels made against old content."""
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:10]


def build_page(items: list[dict]) -> str:
    return PAGE.replace("__KEY__", content_key(items)).replace("__DATA__", embed_json(items))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--ids-out", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--n-per-type", type=int, default=N_PER_TYPE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    records = read_jsonl(args.dataset)
    outputs = {r["id"]: r["output"] for r in read_jsonl(args.predictions)}
    ids = select_ids(records, args.n_per_type, args.seed)
    prefix = Path(os.path.relpath(args.data_root, args.out.parent)).as_posix()
    items = sheet_items(records, outputs, ids, prefix)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_page(items))
    args.ids_out.write_text(json.dumps({"seed": args.seed, "n_per_type": args.n_per_type, "ids": ids}, indent=2))
    n_facts = sum(len(i["facts"]) for i in items)
    print(f"{args.out}: {len(items)} items, {n_facts} facts to label; ids saved to {args.ids_out}")


if __name__ == "__main__":
    main()
