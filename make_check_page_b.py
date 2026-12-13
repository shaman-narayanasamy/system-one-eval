"""Marking page for the blinded epmc2026b key check (plan entry 2026-10-22): the same items, order and
instructions as make_check_sheet_b.py, one item per screen, keys Y / N / M, marks kept in the
browser's localStorage. The page holds no key.

    .venv/bin/python make_check_page_b.py <out.html>
"""
import html
import json
import os
import random
import sys

import paths

SEED = 20261022   # same as make_check_sheet_b.py, so item n is the same item on both
src = os.path.join(paths.DATA, "epmc-2026-10-r2", "items.jsonl")
items = [r for r in map(json.loads, open(src)) if r.get("answer") in ("yes", "no", "maybe")]
random.Random(SEED).shuffle(items)
data = [{"n": n, "pmcid": r["pmcid"], "title": r["title"], "journal": r["journal"],
         "abstract": r["abstract_without_conclusion"], "conclusion": r["conclusion"], "question": r["question"]}
        for n, r in enumerate(items, 1)]
page = """<!doctype html><html><head><meta charset="utf-8"><title>Key check</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#fbfaf7;--ink:#1d1d1f;--muted:#6b6b70;--card:#fff;--line:#e4e1da;--accent:#4059ad;--yes:#2f7d4f;--no:#be3455;--maybe:#b8860b}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--ink:#ececee;--muted:#9a9aa0;--card:#202023;--line:#333338}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 -apple-system,system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}
.top{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:14px}
.bar{height:6px;background:var(--line);border-radius:3px;margin:8px 0 16px}.bar i{display:block;height:100%;background:var(--accent);border-radius:3px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px}
h1{font-size:19px;margin:0 0 4px}.meta{color:var(--muted);font-size:13px;margin-bottom:12px}
.concl{border-left:3px solid var(--accent);padding:6px 12px;margin:14px 0;background:color-mix(in srgb,var(--accent) 7%,transparent)}
.q{font-weight:600;font-size:17px;margin:16px 0}
.btns{display:flex;gap:10px;flex-wrap:wrap}button{font:inherit;padding:10px 18px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button.y{border-color:var(--yes)}button.n{border-color:var(--no)}button.m{border-color:var(--maybe)}
button.sel.y{background:var(--yes);color:#fff}button.sel.n{background:var(--no);color:#fff}button.sel.m{background:var(--maybe);color:#fff}
.nav{display:flex;justify-content:space-between;margin-top:14px;color:var(--muted);font-size:13px}
</style></head><body><main>
<div class="top"><span id="pos"></span><span id="done"></span></div><div class="bar"><i id="fill"></i></div>
<div class="card"><h1 id="t"></h1><div class="meta" id="m"></div><div id="a"></div>
<div class="concl"><b>Conclusion:</b> <span id="c"></span></div><div class="q" id="q"></div>
<div class="btns"><button class="y" data-v="yes">Yes (Y)</button><button class="n" data-v="no">No (N)</button>
<button class="m" data-v="maybe">Maybe (M)</button><button data-v="">Skip (S)</button></div>
<div class="nav"><span>&larr; previous</span><span>Answer as the authors' conclusion answers it.</span><span>next &rarr;</span></div></div>
</main><script>
const D=__DATA__;const K='epmc2026b-check-v1';let S={};try{S=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}
let i=0;try{i=+(localStorage.getItem(K+':i')||0)}catch(e){}
function save(){try{localStorage.setItem(K,JSON.stringify(S));localStorage.setItem(K+':i',i)}catch(e){}}
function show(){const r=D[i];t.textContent=r.n+'. '+r.title;m.textContent=r.journal+' · '+r.pmcid;a.textContent=r.abstract;c.textContent=r.conclusion;q.textContent=r.question;
pos.textContent='Item '+(i+1)+' of '+D.length;const n=Object.values(S).filter(x=>x&&x.v).length;done.textContent=n+' marked';fill.style.width=(100*n/D.length)+'%';
document.querySelectorAll('button').forEach(b=>b.classList.toggle('sel',!!S[r.n]&&S[r.n].v===b.dataset.v&&b.dataset.v!==''));save();scrollTo(0,0)}
function mark(v){const r=D[i];if(v)S[r.n]={v,pmcid:r.pmcid,at:new Date().toISOString(),first:S[r.n]?S[r.n].first:v};else delete S[r.n];if(i<D.length-1)i++;show()}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>mark(b.dataset.v));
addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(k==='y')mark('yes');else if(k==='n')mark('no');else if(k==='m')mark('maybe');else if(k==='s')mark('');
else if(e.key==='ArrowLeft'&&i>0){i--;show()}else if(e.key==='ArrowRight'&&i<D.length-1){i++;show()}});
window.results=()=>S;show();
</script></body></html>"""
open(sys.argv[1], "w").write(page.replace("__DATA__", json.dumps(data, ensure_ascii=False)))
print(len(data), "items ->", sys.argv[1])
