"""Build the AIM composites knowledge graph from a snapshot of the agent database.
Input : rows.pkl (rows exported from the Space's Database page), raw3/SRC_*.csv (sources table)
Output: nodes.csv, relationships.csv (Neo4j), graph.graphml (aggregated), kg-data.json (explorer)"""
import csv, glob, json, os, pickle, re, sys, collections, html
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
rows = pickle.load(open('rows.pkl', 'rb'))
C = collections.Counter

POLY = [  # (id, label, regex) — first match wins, most specific first
 ('PEKK','PEKK', r'\bpekk\b|polyetherketoneketone|poly\W*ether\W*ketone\W*ketone'),
 ('PEEK','PEEK', r'\bpeek\b|poly\W*ether\W*ether\W*ketone'),
 ('PAEK','PAEK', r'paek\b|polyaryletherketone'),
 ('PEI','PEI', r'\bpei\b|polyetherimide|ultem'),
 ('PPS','PPS', r'\bpps\b|polyphenylene\W*sul(f|ph)ide'),
 ('PPA','PPA', r'\bppa\b|polyphthalamide'),
 ('PA66','PA 6,6', r'\bpa\W{0,2}6[,./ ]?6\b|polyamide\W{0,2}6[,./ ]{0,2}6\b|nylon\W{0,2}6[,./ ]?6\b'),
 ('PA6','PA 6', r'\bpa\W{0,2}6\b|polyamide\W{0,2}6\b|nylon\W{0,2}6\b|polycaprolactam'),
 ('PA12','PA 12', r'\bpa\W{0,2}12\b|polyamide\W{0,2}12\b|nylon\W{0,2}12\b'),
 ('PA11','PA 11', r'\bpa\W{0,2}11\b|polyamide\W{0,2}11\b|nylon\W{0,2}11\b'),
 ('PA','Polyamide (other)', r'polyamide|nylon|\bpa\d{2,4}\b|\bpa\b|onyx'),
 ('PETG','PETG', r'\bpetg\b|terephthalate glycol'),
 ('PET','PET', r'\br?pet\b|polyethylene\W*terephthalate'),
 ('PBT','PBT', r'\bpbt\b|polybutylene\W*terephthalate'),
 ('PP','Polypropylene', r'polypropylene|\bi?pp\b'),
 ('PE','Polyethylene', r'polyethylene|\b(hd|ld|lld|uhmw)?pe\b'),
 ('PLA','PLA', r'\bpla\b|polylactic|poly\W*lactic|polylactide'),
 ('PC','Polycarbonate', r'polycarbonate|poly\(carbonate\)|\bpc\b'),
 ('ABS','ABS', r'\babs\b|acrylonitrile\W*butadiene\W*styrene'),
 ('PS','Polystyrene', r'polystyrene|\bps\b'),
 ('PVC','PVC', r'\bpvc\b|polyvinyl\W*chloride'),
 ('PVDF','PVDF', r'\bpvdf\b|polyvinylidene'),
 ('PTFE','PTFE', r'\bptfe\b|polytetrafluoro'),
 ('PMMA','Acrylic (PMMA, Elium)', r'\bpmma\b|methacrylate|elium|acrylic'),
 ('POM','POM', r'\bpom\b|polyoxymethylene|acetal'),
 ('PSU','Polysulfones (PSU, PES, PPSU)', r'polysulfone|\bpsu\b|\bpes\b|\bppsu\b|polyethersulfone|polyphenylsulfone'),
 ('PI','Polyimide', r'polyimide|\bpeti\b|\btpi\b|kapton'),
 ('PU','Polyurethane', r'polyurethane|\btpu\b|\bpur?\b'),
 ('LCP','LCP', r'\blcp\b|liquid crystal'),
 ('VE','Vinyl ester', r'vinyl\W*ester|derakane'),
 ('UP','Unsaturated polyester', r'unsaturated polyester|polyester resin|orthophthalic|isophthalic'),
 ('BMI','Bismaleimide', r'bismaleimide|\bbmi\b'),
 ('CE','Cyanate ester', r'cyanate|\bbtcy'),
 ('PF','Phenolic', r'phenol'),
 ('EP','Epoxy', r'epoxy|\bdgeba\b|\btgddm\b|\b8552\b|\b3501\b|\b977-\d|rtm\W?6|araldite|\bmtm\W?\d|\b913\b|\bep\b|toray e7\d\d|\be7[2-6]\d\b|cycom 5320|rigidite 5208|\bm21\b'),
 ('STARCH','Starch', r'starch|\btps\b'),
 ('PCL','PCL', r'\bpcl\b|polycaprolactone'),
 ('ASA','ASA', r'\basa\b|acrylonitrile styrene acrylate'),
 ('PAN','PAN', r'polyacrylonitrile'),
 ('SIL','Silicone', r'siloxane|silicone|\bpdms\b'),
 ('PES_T','Polyester (unspecified)', r'polyester'),
 ('PO','Polyolefin (unspecified)', r'polyolefin'),
 ('PVA','PVA', r'vinyl alcohol|\bpva\b|\bpvoh\b'),
 ('CEM','Cementitious', r'cement|concrete|mortar|geopolymer'),
 ('MET','Metal', r'alumin|magnesium|titanium|\bsteel\b|\baa\d{4}'),
]
FIB = [
 ('CNT','Carbon nanotubes', r'nanotube|\b(mw|sw)?cnts?\b|\bcntf\b'),
 ('GRA','Graphene / graphite', r'graphene|\bgnps?\b|\bgo\b|nanoplatelet|graphite(?! fib)'),
 ('CF','Carbon fiber', r'(?<!poly)(?<!poly\()carbon(?!ate)(?! black)|\br?cf\b|\bas-?[47]\b|\bim-?\d\b|\bt-?[3-9]00|\bt1[01]00|\bhta\b|thornel|panex|graphite fib|tenax|\bhexto?w\b|\bcfrp\b'),
 ('GF','Glass fiber', r'glass|\bgf\b|\bs-?2\b|\bgfrp\b|starrov|roving'),
 ('AF','Aramid fiber', r'aramid|kevlar|twaron|nomex|technora'),
 ('BF','Basalt fiber', r'basalt'),
 ('FLAX','Flax', r'flax|linen'),
 ('HEMP','Hemp', r'hemp'),
 ('JUTE','Jute', r'jute'),
 ('KENAF','Kenaf', r'kenaf'),
 ('SISAL','Sisal', r'sisal'),
 ('BAMBOO','Bamboo', r'bamboo'),
 ('COIR','Coir / coconut', r'coir|coconut'),
 ('WOOD','Wood', r'wood|sawdust|birch|pine|poplar|spruce|\bwpc\b'),
 ('CELL','Cellulose (lyocell, cotton, nanocellulose)', r'cellulos|lyocell|cotton|viscose|rayon'),
 ('NAT','Other natural fibers', r'straw|husk|hull|palm|yucca|ramie|banana|pineapple|abaca|bagasse|kapok|areca|calotropis|dracaena|natural fib|plant fib|biochar|lignin'),
 ('UHMWPE','UHMWPE fiber', r'dyneema|spectra|uhmwpe'),
 ('SIC','Ceramic fibers (SiC, alumina)', r'\bsic\b|silicon carbide|alumina|ceramic|nextel'),
 ('BORON','Boron fiber', r'boron'),
 ('QUARTZ','Quartz fiber', r'quartz'),
 ('SILK','Silk', r'silk'),
 ('MIN','Mineral fillers (talc, clay)', r'\btalc|clay|cloisite|caco3|calcium carbonate|silica|sillikolloid|montmorillonite'),
 ('POLYF','Polymer fibers (nylon, PET, PP)', r'nylon|polyester|\bpet\b|\bpp\b|polypropylene|polyimide fib|liquid crystal|polyethylene'),
 ('MFIB','Metal fibers', r'steel|copper|silver|nickel|metal'),
]
POLY = [(a, b, re.compile(c, re.I)) for a, b, c in POLY]
FIB = [(a, b, re.compile(c, re.I)) for a, b, c in FIB]

def fam(text, table):
    for fid, lab, rx in table:
        if rx.search(text or ''): return fid
    return None

PARENS = re.compile(r'\s*\((tg|tm|tc|ilss|uts|cte|hdt|e|mfi|mfr|ifss|sbs)\)\s*$', re.I)
SYN = {}
def syn(canon, *alts):
    for a in (canon,) + alts: SYN[a] = canon
syn('tensile strength', 'ultimate tensile strength', 'uts', 'tensile strength at break', 'tensile stress at break', 'tensile strength (ultimate)', 'tensile strength, ultimate', 'ultimate tensile stress')
syn("tensile modulus (Young's)", 'tensile modulus', "young's modulus", "young’s modulus", 'youngs modulus', 'elastic modulus', 'modulus of elasticity', 'e-modulus', "tensile modulus (young's modulus)", 'tensile elastic modulus')
syn('elongation at break', 'strain at break', 'tensile elongation', 'failure strain', 'strain to failure', 'tensile strain (break)', 'tensile strain at break', 'elongation', 'tensile elongation at break', 'strain at failure', 'elongation at failure', 'elongation to break')
syn('melting temperature', 'melting point', 'melt temperature', 'melting peak temperature')
syn('crystallinity', 'degree of crystallinity', 'crystallinity degree')
syn('fiber volume fraction', 'fibre volume fraction', 'fiber volume content', 'fibre volume content', 'fiber volume')
syn('fiber weight fraction', 'fibre weight fraction', 'fiber mass fraction', 'fibre mass fraction', 'fiber content', 'fibre content')
syn('interlaminar shear strength', 'short beam shear strength', 'short beam strength', 'short-beam shear strength', 'short beam shear')
syn('coefficient of thermal expansion', 'coefficient of linear thermal expansion', 'cte', 'thermal expansion coefficient', 'linear thermal expansion coefficient')
syn('heat deflection temperature', 'heat distortion temperature', 'hdt', 'deflection temperature under load', 'heat deflection temperature (hdt)')
syn('impact strength (Izod, notched)', 'notched izod impact strength', 'izod impact strength (notched)', 'notched izod impact', 'izod notched impact strength', 'notched izod')
syn('impact strength (Izod, unnotched)', 'unnotched izod impact strength', 'unnotched izod impact', 'izod unnotched impact strength')
syn('impact strength (Charpy)', 'charpy impact strength', 'charpy impact value', 'charpy impact')
syn('areal weight', 'areal density', 'fabric areal weight', 'fiber areal weight', 'fibre areal weight')
syn('void content', 'void fraction', 'void volume', 'void volume fraction', 'porosity')
syn('melt flow index', 'melt flow rate', 'mfi', 'mfr', 'melt flow')
syn('crystallization temperature', 'crystallisation temperature')

def prop_canon(name):
    n = re.sub(r'\s+', ' ', (name or '').strip().lower()).replace('fibre', 'fiber')
    n = PARENS.sub('', n)
    return SYN.get(n) or SYN.get(n.replace('fiber', 'fibre')) or n

def clean(s): return re.sub(r'\s+', ' ', (s or '').strip())
MFR_SUFFIX = re.compile(r',?\s*\b(inc|ltd|gmbh|llc|co|corp|corporation|company|s\.?a\.?r?\.?l?|sp\. z o\.o|b\.v|ag|plc|limited)\b\.?', re.I)
def mfr_key(s):
    k = MFR_SUFFIX.sub('', clean(s)).strip(' ,.').lower()
    return re.sub(r'\s+', ' ', k)

def src_meta(fn):
    lane = fn.split('_')[0] if '_' in fn and fn.split('_')[0] in ('openalex','arxiv','datasheet','udspace','semanticscholar','ntrs','core') else 'other'
    t = re.sub(r'\.pdf$', '', fn, flags=re.I)
    if lane != 'other': t = t[len(lane) + 1:]
    t = re.sub(r'_+[0-9a-f]{8}$', '', t).replace('_', ' ').strip()
    return lane, (t[:1].upper() + t[1:]) if t else fn

# ---------------- nodes ----------------
nodes = []; idx = {}
def node(key, **kw):
    if key not in idx:
        idx[key] = len(nodes); nodes.append(dict(key=key, **kw))
    return idx[key]

SECTIONS = sorted({r['section'] for r in rows if r['section']})
for s in SECTIONS: node(('C', s), t='C', l=s)
for fid, lab, _ in POLY: pass
polylab = {a: b for a, b, _ in POLY}; fiblab = {a: b for a, b, _ in FIB}

# sources
src_ing = {}
for f in sorted(glob.glob('raw3/SRC_*.csv')):
    for r in csv.DictReader(open(f, encoding='utf-8')):
        src_ing[r['pdf_filename']] = r.get('ingested_at', '')

# materials: group rows
mats = collections.defaultdict(list)
for r in rows: mats[(r['_table'], r['material_key'])].append(r)

def mode(vals):
    vals = [clean(v) for v in vals if clean(v)]
    return C(vals).most_common(1)[0][0] if vals else ''

edges = C(); eprops = {}
def edge(a, b, typ, w=1): edges[(a, b, typ)] += w

meas = []
STATUS = ['ok', 'figure_estimate', 'unit_review', 'unverified', 'out_of_range', 'empty_value']
def num(x):
    try: return float(x)
    except Exception: return None

for (table, mkey), rs in mats.items():
    cls = mode(r['material_class'] for r in rs) or {'Polymers': 'Polymer', 'Fibers': 'Fiber'}.get(table, 'Composite')
    abbr = mode(r['material_abbreviation'] for r in rs)
    grade = mode(r['trade_grade'] for r in rs); mfr = mode(r['manufacturer'] for r in rs)
    matrix = mode(r['matrix'] for r in rs); fiber = mode(r['fiber'] for r in rs)
    name = mkey.split('|')[0]
    label = name if len(name) <= 60 else name[:57] + '…'
    mi = node(('M', table, mkey), t='M', l=label, c=cls, ab=abbr, g=grade, mx=matrix, fb=fiber, mf=mfr, n=0, v=0)
    text_all = ' '.join([name, abbr, grade])
    pf = ff = None
    if cls == 'Composite':
        pf = fam(matrix, POLY) or fam(text_all, POLY)
        ff = fam(fiber, FIB) or fam(text_all, FIB)
    elif cls == 'Polymer':
        pf = fam(text_all, POLY) or fam(matrix, POLY)
    else:
        ff = fam(text_all, FIB) or fam(fiber, FIB)
    if pf: edge(mi, node(('P', pf), t='P', l=polylab[pf]), 'HAS_MATRIX' if cls == 'Composite' else 'IS_A')
    if ff: edge(mi, node(('F', ff), t='F', l=fiblab[ff]), 'HAS_FIBER' if cls == 'Composite' else 'IS_A')
    nodes[mi]['pf'] = pf or ''; nodes[mi]['ff'] = ff or ''
    if mfr and mfr_key(mfr):
        ui = node(('U', mfr_key(mfr)), t='U', l=clean(MFR_SUFFIX.sub('', mfr)).strip(' ,.'))
        edge(mi, ui, 'MADE_BY')
    for r in rs:
        pc = prop_canon(r['property_name'])
        if not pc: continue
        pi = node(('R', pc), t='R', l=pc[:1].upper() + pc[1:], secs=C(), n=0, v=0)
        nodes[pi]['secs'][r['section']] += 1
        lane, title = src_meta(r['source_pdf'])
        si = node(('S', r['source_pdf']), t='S', l=title, lane=lane, f=r['source_pdf'], ing=src_ing.get(r['source_pdf'], ''), n=0, v=0)
        ok = r['status'] == 'ok'
        for i in (mi, pi, si):
            nodes[i]['n'] += 1; nodes[i]['v'] += ok
        edge(mi, pi, 'HAS_PROPERTY'); edge(mi, si, 'REPORTED_IN')
        if ok: edges[(mi, pi, 'HAS_PROPERTY_OK')] += 1; edges[(mi, si, 'REPORTED_IN_OK')] += 1
        val = clean(r['value_raw'] or r['value'])
        unit = clean(r['unit'])
        if unit and unit.lower() not in val.lower(): val = f'{val} {unit}'
        meas.append(dict(m=mi, p=pi, s=si, val=val, cond=clean(r['test_condition']), st=STATUS.index(r['status']) if r['status'] in STATUS else 3,
                         pg=r['page'], si_val=num(r['value_si']), uc=clean(r['unit_canonical']), origin=r['origin'], raw=r))

for n in nodes:
    if n['t'] == 'R':
        sec = n.pop('secs').most_common(1)[0][0]
        n['sec'] = sec
        edge(idx[n['key']], idx[('C', sec)], 'IN_CATEGORY')

types = C(n['t'] for n in nodes)
print('nodes', len(nodes), dict(types), 'measurements', len(meas), 'verified', sum(m['st'] == 0 for m in meas))
unm = [n for n in nodes if n['t'] == 'M' and not n['pf'] and not n['ff']]
print('materials without any family:', len(unm), 'of', types['M'])
print('composites w/o matrix family', sum(1 for n in nodes if n['t']=='M' and n['c']=='Composite' and not n['pf']), 'w/o fiber family', sum(1 for n in nodes if n['t']=='M' and n['c']=='Composite' and not n['ff']), 'of', sum(1 for n in nodes if n['t']=='M' and n['c']=='Composite'))
print('polymers w/o family', sum(1 for n in nodes if n['t']=='M' and n['c']=='Polymer' and not n['pf']), 'of', sum(1 for n in nodes if n['t']=='M' and n['c']=='Polymer'))
print('fibers w/o family', sum(1 for n in nodes if n['t']=='M' and n['c']=='Fiber' and not n['ff']), 'of', sum(1 for n in nodes if n['t']=='M' and n['c']=='Fiber'))
print('sample unmatched:', [ (n['c'], n['l'][:40], n['mx'][:25], n['fb'][:25]) for n in unm[:25]])
fc = C(); 
for (a, b, t), w in edges.items():
    if t in ('HAS_MATRIX', 'HAS_FIBER', 'IS_A'): fc[nodes[b]['l']] += 1
print(fc.most_common(60))

# ---------------- explorer JSON ----------------
TL = {'M': 'Material', 'P': 'Polymer', 'F': 'Fiber', 'R': 'Property', 'S': 'Source', 'U': 'Manufacturer', 'C': 'Category'}
jn = []
for n in nodes:
    d = {'t': n['t'], 'l': n['l']}
    for k in ('c', 'ab', 'g', 'mx', 'fb', 'mf', 'n', 'v', 'sec', 'lane', 'f', 'ing'):
        if n.get(k) not in (None, ''): d[k] = n[k]
    jn.append(d)
je = [[a, b, t, w, edges.get((a, b, t + '_OK'), 0)] if t in ('HAS_PROPERTY', 'REPORTED_IN') else [a, b, t]
      for (a, b, t), w in edges.items() if not t.endswith('_OK')]
jm = [[m['m'], m['p'], m['s'], m['val'], m['cond'], m['st'], m['pg'], m['si_val'], m['uc']] for m in meas]
data = {'snapshot': '2026-10-01', 'status': STATUS, 'nodes': jn, 'edges': je, 'meas': jm}
json.dump(data, open(os.path.join(OUT, 'kg-data.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print('kg-data.json', os.path.getsize(os.path.join(OUT, 'kg-data.json')) // 1024, 'KB')

# ---------------- Neo4j CSVs ----------------
def nid(i): return f"{nodes[i]['t']}{i}"
with open(os.path.join(OUT, 'nodes.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['id:ID', ':LABEL', 'name', 'material_class', 'abbreviation', 'trade_grade', 'matrix_as_reported', 'fiber_as_reported', 'manufacturer_as_reported',
                'category', 'lane', 'pdf_filename', 'ingested_at', 'measurements:int', 'verified_measurements:int',
                'value', 'unit', 'value_si:float', 'unit_canonical', 'test_condition', 'status', 'origin', 'page'])
    for i, n in enumerate(nodes):
        w.writerow([nid(i), TL[n['t']], n['l'], n.get('c', ''), n.get('ab', ''), n.get('g', ''), n.get('mx', ''), n.get('fb', ''), n.get('mf', ''),
                    n.get('sec', ''), n.get('lane', ''), n.get('f', ''), n.get('ing', ''), n.get('n', ''), n.get('v', ''), '', '', '', '', '', '', '', ''])
    for j, m in enumerate(meas):
        r = m['raw']
        w.writerow([f'X{j}', 'Measurement', f"{nodes[m['p']]['l']}: {m['val']}", '', '', '', '', '', '', '', '', '', r['extracted_at'], '', '',
                    clean(r['value_raw'] or r['value']), clean(r['unit']), m['si_val'] if m['si_val'] is not None else '', m['uc'], m['cond'], r['status'], r['origin'], r['page']])
with open(os.path.join(OUT, 'relationships.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow([':START_ID', ':END_ID', ':TYPE'])
    for (a, b, t), _ in edges.items():
        if t in ('HAS_MATRIX', 'HAS_FIBER', 'IS_A', 'MADE_BY', 'IN_CATEGORY'): w.writerow([nid(a), nid(b), t])
    for j, m in enumerate(meas):
        w.writerow([nid(m['m']), f'X{j}', 'HAS_MEASUREMENT'])
        w.writerow([f'X{j}', nid(m['p']), 'OF_PROPERTY'])
        w.writerow([f'X{j}', nid(m['s']), 'REPORTED_IN'])

# ---------------- GraphML (aggregated, for Gephi / Cytoscape) ----------------
esc = lambda s: html.escape(str(s), quote=True)
with open(os.path.join(OUT, 'graph.graphml'), 'w', encoding='utf-8') as f:
    f.write('<?xml version="1.0" encoding="UTF-8"?>\n<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n')
    for k, typ, dom in (('label', 'string', 'node'), ('type', 'string', 'node'), ('material_class', 'string', 'node'), ('measurements', 'int', 'node'),
                        ('verified', 'int', 'node'), ('rel', 'string', 'edge'), ('weight', 'int', 'edge'), ('verified_weight', 'int', 'edge')):
        f.write(f'<key id="{k}" for="{dom}" attr.name="{k}" attr.type="{typ}"/>\n')
    f.write('<graph edgedefault="directed">\n')
    for i, n in enumerate(nodes):
        f.write(f'<node id="{nid(i)}"><data key="label">{esc(n["l"])}</data><data key="type">{TL[n["t"]]}</data>'
                f'<data key="material_class">{esc(n.get("c", ""))}</data><data key="measurements">{n.get("n", 0)}</data><data key="verified">{n.get("v", 0)}</data></node>\n')
    for (a, b, t), wgt in edges.items():
        if t.endswith('_OK'): continue
        f.write(f'<edge source="{nid(a)}" target="{nid(b)}"><data key="rel">{t}</data><data key="weight">{wgt}</data>'
                f'<data key="verified_weight">{edges.get((a, b, t + "_OK"), wgt if t not in ("HAS_PROPERTY", "REPORTED_IN") else 0)}</data></edge>\n')
    f.write('</graph>\n</graphml>\n')
json.dump({'nodes': dict(types), 'measurements': len(meas), 'verified': sum(m['st'] == 0 for m in meas),
           'aggregated_edges': sum(1 for k in edges if not k[2].endswith('_OK'))}, open(os.path.join(OUT, 'stats.json'), 'w'))
print(open(os.path.join(OUT, 'stats.json')).read())
