#!/usr/bin/env python3
"""Read-only, offline structural checks; never verifies publication facts."""
import csv, re, sys, unicodedata
from pathlib import Path
from collections import Counter
from datetime import date
ROOT=Path(__file__).resolve().parents[1]
FIELDS='ID|标题|第一作者|正式年份|渠道|DOI|正式链接|arXiv ID|类别|方向|P|M|L|C|代码链接|核验日期|备注'.split('|')
RAW='hit_id,query_id,source,venue,year,title,first_author,doi,arxiv_id,url,retrieved_at,source_excerpt'.split(',')
SCREEN='hit_id,record_id,decision,reason,category,directions,p,m,l,c,topic,method,evidence,venue_score,feasibility,archival,total,score_reason,source_locator'.split(',')
COV='venue,year,status,batch_id,query_ids,scope,raw_count,screened_count,updated_at,notes'.split(',')
P={'P-UNKNOWN','P-PREPRINT','P-ACCEPTED','P-ONLINE','P-FORMAL','P-WITHDRAWN','P-CORRECTED'}
M={'M0','M1','M2','MX'};L={f'L{i}' for i in range(5)};C={f'C{i}' for i in range(4)}
CATEGORIES={'A','B','C','NA'}; DIRECTIONS={f'R{i:02}' for i in range(1,9)}|{'R-new'}
COV_ST={'NOT_STARTED','PARTIAL','SEARCHED','TOC_CHECKED','BLOCKED','NO_EVENT','NOT_RELEASED'}
errors=[]; warnings=[]
def check(ok,msg):
 if not ok: errors.append(msg)
def valid_date(v):
 if v=='NA': return True
 try:return date.fromisoformat(v).isoformat()==v
 except ValueError:return False
def get_table(path):
 try:
  s=path.read_text(encoding='utf-8'); assert s.count('<!-- RECORDS:START -->')==s.count('<!-- RECORDS:END -->')==1
  block=s.split('<!-- RECORDS:START -->')[1].split('<!-- RECORDS:END -->')[0].strip().splitlines(); rows=[[v.strip() for v in l.strip('|').split('|')] for l in block];assert rows[0]==FIELDS and len(rows[1])==len(FIELDS) and all(re.fullmatch(r':?-{3,}:?',v) for v in rows[1])
 except (OSError,AssertionError,IndexError) as e: errors.append(f'{path}: missing or invalid table/anchors/header: {e}');return []
 out=[]
 for i,r in enumerate(rows[2:],1):
  if len(r)!=len(FIELDS) or not all(r):errors.append(f'{path}: row {i}: wrong column count or empty field');continue
  out.append(dict(zip(FIELDS,r)))
 return out
def readcsv(path,header):
 try:
  with path.open(encoding='utf-8-sig',newline='') as f:
   rd=csv.DictReader(f);check(rd.fieldnames==header,f'{path}: CSV header mismatch');rr=list(rd)
  out=[]
  for i,r in enumerate(rr,2):
   if None in r or any(v is None or v=='' for v in r.values()) or set(r)!=set(header):errors.append(f'{path}:{i}: invalid/missing fields');continue
   out.append(r)
  return out
 except OSError as e: errors.append(str(e));return []
def norm(s):return ''.join(ch for ch in unicodedata.normalize('NFKC',s).casefold() if ch.isalnum())
def keys(r):
 if r['DOI']!='NA':yield ('doi',r['DOI'].lower().strip().removeprefix('https://doi.org/'))
 if r['arXiv ID']!='NA':yield ('arxiv',re.sub(r'v\d+$','',r['arXiv ID'].lower()))
 if r['第一作者']!='NA' and r['正式年份']!='NA':yield ('title-author-year',norm(r['标题']),norm(r['第一作者']),r['正式年份'])
def record_check(rr,formal,staged=False):
 for r in rr:
  i=r['ID']; check(bool(re.fullmatch(r'(?:26-[FPX]\d+|[QH]\d+|L\d{6,}|TMP-\d{4}-\d{2}-\d{2}-B\d+-\d{4,})',i)),f'{i}: invalid ID')
  if not staged:check(not i.startswith('TMP-'),f'{i}: temp ID in canonical file')
  check(r['标题']!='NA',f'{i}: no title');check(r['P'] in P and r['M'] in M and r['L'] in L and r['C'] in C,f'{i}: invalid P/M/L/C')
  check(r['类别'] in CATEGORIES,f'{i}: invalid category');check(r['方向']=='NA' or set(r['方向'].split(','))<=DIRECTIONS,f'{i}: invalid direction')
  check(r['正式年份']=='NA' or bool(re.fullmatch(r'\d{4}',r['正式年份'])),f'{i}: invalid year');check(valid_date(r['核验日期']),f'{i}: invalid check date')
  check(r['DOI']=='NA' or bool(re.fullmatch(r'10\.\d{4,9}/\S+',r['DOI'])),f'{i}: invalid DOI format')
  check(r['arXiv ID']=='NA' or bool(re.fullmatch(r'(?:\d{4}\.\d{4,5}|[a-zA-Z.\-]+/\d{7})',r['arXiv ID'])),f'{i}: invalid arXiv ID')
  for f in ['正式链接','代码链接']:check(r[f]=='NA' or r[f].startswith(('https://','http://')),f'{i}: invalid {f}')
  if r['C']!='C0':check(r['代码链接']!='NA',f'{i}: missing code link')
  if formal:check(r['P'] in {'P-FORMAL','P-ONLINE','P-CORRECTED'} and r['M'] in {'M1','M2'} and r['正式年份']!='NA' and (r['正式链接']!='NA' or r['DOI']!='NA'),f'{i}: does not qualify for INDEX')
def duplicate_check(rr):
 ids=Counter(r['ID'] for r in rr);check(all(n==1 for n in ids.values()),f'duplicate IDs: {[i for i,n in ids.items() if n>1]}')
 seen={};titles={}
 for r in rr:
  for k in keys(r):
   check(k not in seen or seen[k]==r['ID'],f'duplicate key {k}: {seen.get(k)} / {r["ID"]}');seen[k]=r['ID']
  t=norm(r['标题']);
  if t in titles and titles[t]!=r['ID']:warnings.append(f'possible duplicate title {titles[t]} / {r["ID"]}; manually review')
  titles[t]=r['ID']
idx=get_table(ROOT/'INDEX.md');cand=get_table(ROOT/'CANDIDATES.md');record_check(idx,True);record_check(cand,False);duplicate_check(idx+cand)
coverage=readcsv(ROOT/'COVERAGE.csv',COV);cvkeys=[(r['venue'],r['year']) for r in coverage];check(len(cvkeys)==len(set(cvkeys)),'duplicate coverage venue/year')
for r in coverage:
 check(r['status'] in COV_ST and bool(re.fullmatch(r'\d{4}',r['year'])) and valid_date(r['updated_at']),f'invalid coverage row: {r["venue"]} {r["year"]}')
 for f in ['raw_count','screened_count']:check(r[f]=='NA' or r[f].isdigit(),f'invalid coverage count: {r["venue"]} {f}')
for l in (ROOT/'VENUES.md').read_text().splitlines():
 if l.startswith('|'):
  p=[v.strip() for v in l.strip('|').split('|')]
  if len(p)>=4 and p[3]=='P0':
   for y in ('2025','2026'):check((p[1],y) in cvkeys,f'missing initial P0 coverage: {p[1]} {y}')
print(f'Canonical: {len(idx)} index, {len(cand)} candidates, {len(coverage)} coverage units')
if len(sys.argv)>1:
 b=Path(sys.argv[1]); b=b if b.is_absolute() else (Path.cwd()/b)
 if not b.exists() and not Path(sys.argv[1]).is_absolute():b=ROOT/sys.argv[1]
 for name in ['plan.md','notes.md','patches.md']:check((b/name).is_file(),f'missing {b/name}')
 template=b.resolve()==(ROOT/'templates/batch').resolve()
 def kv(path):
  if not path.is_file():return {}
  return dict(re.findall(r'^- ([a-z_]+): ([^\n]+)$',path.read_text(encoding='utf-8'),re.M))
 plan=kv(b/'plan.md');notes=kv(b/'notes.md');mode=plan.get('mode','NA')
 if not template:
  check(plan.get('batch_id')==b.name and bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}-B\d+',b.name)),'batch ID must match directory name')
  check(plan.get('execution_date','NA')!='NA' and valid_date(plan.get('execution_date','NA')),'missing/invalid execution_date')
  check(mode in {'PASS1','PASS2','TOPIC'},'invalid batch mode')
  check(notes.get('stop_code') in {'PLAN_DONE','BUDGET','SATURATION','CITE_CONVERGED','NO_HITS','BLOCKED'},'missing/invalid stop_code')
 raw=readcsv(b/'raw_hits.csv',RAW);sc=readcsv(b/'screened.csv',SCREEN);a=get_table(b/'staged_index.md');c=get_table(b/'staged_candidates.md');record_check(a,True,True);record_check(c,False,True);duplicate_check(idx+cand+a+c)
 known={r['ID'] for r in idx+cand+a+c};rawids=Counter(r['hit_id'] for r in raw);scids=Counter(r['hit_id'] for r in sc);check(rawids==scids and all(n==1 for n in rawids.values()),'raw vs screened: each hit must occur exactly once in each file')
 for r in raw:check(r['source']!='NA' and r['query_id']!='NA' and (r['title']!='NA' or r['source_excerpt']!='NA') and r['url']!='NA',f'{r["hit_id"]}: missing raw source/locator')
 for r in sc:
  i=r['hit_id']; dec=r['decision'];check(dec in {'INCLUDE','CANDIDATE','DUPLICATE','EXCLUDE'},f'{i}: invalid decision');check(r['reason']!='NA',f'{i}: missing screening reason');check((r['record_id']=='NA' if dec=='EXCLUDE' else r['record_id'] in known),f'{i}: bad record reference')
  check(r['category'] in CATEGORIES and (r['directions']=='NA' or set(r['directions'].split(','))<=DIRECTIONS),f'{i}: bad category/directions')
  for f,en in [('p',P),('m',M),('l',L),('c',C)]:check(r[f] in en|{'NA'},f'{i}: invalid {f}')
  scores=[]
  for f,cap in [('topic',30),('method',25),('evidence',15),('venue_score',10),('feasibility',10),('archival',10)]:
   v=r[f];check(v=='NA' or (v.isdigit() and 0<=int(v)<=cap),f'{i}: bad {f} score');scores.append(int(v) if v.isdigit() else None)
  check(r['total']==('NA' if None in scores else str(sum(scores))),f'{i}: inconsistent total')
 if not template:
  counts=Counter(r['decision'] for r in sc)
  expected={'raw_count':len(raw),'screened_count':len(sc),'include_count':counts['INCLUDE'],'candidate_count':counts['CANDIDATE'],'duplicate_count':counts['DUPLICATE'],'exclude_count':counts['EXCLUDE']}
  for k,v in expected.items():check(notes.get(k)==str(v),f'notes {k} must equal {v}')
  nt=(b/'notes.md').read_text(encoding='utf-8') if (b/'notes.md').is_file() else ''
  for q in {r['query_id'] for r in raw}:check(q in nt,f'missing query {q} in notes')
  if mode=='PASS1':
   for r in a+c:check(r['L'] in {'L0','L1'} and r['C'] in {'C0','C1'},f'{r["ID"]}: Pass1 advanced L/C not permitted')
 staged={r['ID'] for r in a+c};check(staged<={r['record_id'] for r in sc if r['decision'] in {'INCLUDE','CANDIDATE'}},'staged records without included/candidate source hit')
 for r in a+c:check(r['ID'].startswith('TMP-'),f'{r["ID"]}: staged new rows require TMP ID; existing updates use patches')
 print(f'Batch: {len(raw)} raw, {len(sc)} screened, {len(a)} staged index, {len(c)} staged candidates; {dict(Counter(r["decision"] for r in sc))}')
for w in warnings:print('WARNING:',w)
for e in errors:print('ERROR:',e)
print('FAIL' if errors else 'PASS (structural checks only; no claim of factual verification)')
sys.exit(1 if errors else 0)
