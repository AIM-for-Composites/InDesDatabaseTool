import asyncio, json, os, re, sys, time
from playwright.async_api import async_playwright

URL = "https://aim4composites-autonomousagent.hf.space/Database"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw3")
os.makedirs(OUT, exist_ok=True)
BUDGET = float(os.environ.get("BUDGET", "150"))
NW = int(os.environ.get("NW", "4"))
T0 = time.time()
TABLES = os.environ.get("TABLES","Fibers,Polymers,Composites_materials").split(",")
TERMS = os.environ["TERMS"].split(",") if "TERMS" in os.environ else [c + ".pdf" for c in "0123456789abcdefghijklmnopqrstuvwxyz"]
NEEDLE = os.environ.get("NEEDLE","material_key")
JOBS = [(t, s) for t in TABLES for s in TERMS]

STUB = """
window.__cur = null;
window.showSaveFilePicker = async () => ({ createWritable: async () => { const parts=[]; return {
  write: async (c)=>{ parts.push(typeof c==='string'?c:(c instanceof Blob? await c.text(): new TextDecoder().decode(c))); },
  close: async ()=>{ window.__cur = parts.join(''); } }; } });
"""
JS_STATUS = """() => { const t=document.body.innerText; const m=t.match(/([\\d,]+) rows? match · page (\\d+) of (\\d+)/);
  if (m) return {total:+m[1].replace(/,/g,''),page:+m[2],of:+m[3]};
  if (t.includes('No rows match the current filters')) return {total:0,page:1,of:1};
  return null; }"""
JS_DL = """async (needle) => {
  const sleep = ms => new Promise(r=>setTimeout(r,ms));
  const gs=[...document.querySelectorAll('[data-testid="stDataFrame"]')].filter(e=>e.offsetParent!==null);
  for (const g of gs) {
    window.__cur=null;
    g.dispatchEvent(new MouseEvent('mouseover',{bubbles:true})); g.dispatchEvent(new MouseEvent('mousemove',{bubbles:true}));
    await sleep(120);
    const b=[...document.querySelectorAll('[aria-label="Download as CSV"]')].find(e=>g.contains(e)||g.parentElement.contains(e));
    if(!b) continue; b.click();
    for(let i=0;i<60 && window.__cur===null;i++) await sleep(50);
    const r=window.__cur; if (r && r.split('\\n')[0].includes(needle)) return r;
  }
  return null; }"""
JS_SET = """([label, val]) => { const inp=[...document.querySelectorAll('input[aria-label="'+label+'"]')].filter(e=>e.offsetParent!==null).pop(); if(!inp) return false;
  const setter=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set; inp.focus(); setter.call(inp,String(val));
  inp.dispatchEvent(new Event('input',{bubbles:true})); inp.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',code:'Enter',keyCode:13,bubbles:true}));
  inp.dispatchEvent(new KeyboardEvent('keypress',{key:'Enter',code:'Enter',keyCode:13,bubbles:true})); inp.blur(); return true; }"""

def left(): return BUDGET - (time.time() - T0)
def key(t, s): return f"{t}__{s.replace('.pdf','')}"
def done(t, s): return os.path.exists(os.path.join(OUT, key(t, s) + ".done"))

async def status(page): return await page.evaluate(JS_STATUS)

JS_STATE = """() => { const a=document.querySelector('[data-testid="stApp"]'); return a ? a.getAttribute('data-test-script-state') : null; }"""

async def idle(page, timeout=90):
    """Wait for the Streamlit rerun triggered by the last action to finish."""
    t = time.time(); seen_run = False
    while time.time() - t < timeout:
        st = await page.evaluate(JS_STATE)
        if st == "running": seen_run = True
        elif seen_run or time.time() - t > 2.5: 
            if st != "running": return True
        await page.wait_for_timeout(120)
    return False

async def pick(page, label, value):
    box = page.locator(f'input[aria-label="{label}"]:visible').last
    await box.click()
    await page.get_by_role("option", name=str(value), exact=True).click()
    await idle(page)

async def settle(page, pred, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        await page.wait_for_timeout(300)
        s = await status(page)
        if s and pred(s): return s
    return None

async def worker(ctx, wid, queue):
    page = await ctx.new_page()
    await page.goto(URL, wait_until="domcontentloaded", timeout=120000)
    await page.get_by_role("tab", name=re.compile("Raw tables")).click(timeout=120000)
    await page.wait_for_function(JS_STATUS, timeout=120000)
    cur_table = None
    while queue and left() > 25:
        table, term = queue.pop(0)
        k = key(table, term)
        if table != cur_table:
            # narrow first (cheap reruns), then switch table and page size
            await page.evaluate(JS_SET, ["Search", "zzzz-none"]); await idle(page)
            await pick(page, "Table", table)
            await pick(page, "Rows / page", 250)
            cur_table = table
        await page.evaluate(JS_SET, ["Search", term])
        await idle(page)
        s = await status(page)
        if not s: print(wid, "no status", k, flush=True); queue.append((table, term)); continue
        total, n = s["total"], s["of"]
        if total == 0:
            open(os.path.join(OUT, k + ".done"), "w").write("0"); print(wid, k, 0, flush=True); continue
        prev_first = None; ok = True
        for pno in range(1, n + 1):
            path = os.path.join(OUT, f"{k}__{pno:03d}.csv")
            if left() < 12: ok = False; break
            if os.path.exists(path): prev_first = None; continue
            s = await status(page)
            if not s or s["page"] != pno:
                await page.evaluate(JS_SET, ["Page", pno])
                await idle(page)
                if not await settle(page, lambda x: x["page"] == pno, 30): ok = False; break
            csv = None
            for _ in range(60):
                await page.wait_for_timeout(250)
                c = await page.evaluate(JS_DL, NEEDLE)
                if c:
                    first = "|".join(c.split("\n")[1:4])
                    if first != prev_first: csv = c; prev_first = first; break
            if not csv: ok = False; break
            open(path, "w", encoding="utf-8").write(csv)
        if ok:
            open(os.path.join(OUT, k + ".done"), "w").write(str(total))
            print(wid, k, total, n, round(time.time() - T0), flush=True)
        else:
            print(wid, k, "incomplete", flush=True)
        if n > 1:  # back to page 1 so the next search starts clean
            await page.evaluate(JS_SET, ["Page", 1]); await idle(page)

async def main():
    queue = [j for j in JOBS if not done(*j)]
    print("jobs left", len(queue), flush=True)
    if not queue: return
    async with async_playwright() as p:
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        br = await p.chromium.launch(proxy={"server": proxy} if proxy else None)
        ctx = await br.new_context(viewport={"width": 1600, "height": 1200})
        await ctx.add_init_script(STUB)
        # each worker takes a contiguous slice so it stays on one table
        nw = min(NW, len(queue)); size = -(-len(queue) // nw)
        slices = [queue[i * size:(i + 1) * size] for i in range(nw)]
        await asyncio.gather(*[worker(ctx, i, sl) for i, sl in enumerate(slices) if sl], return_exceptions=True)
        await br.close()

asyncio.run(main())
