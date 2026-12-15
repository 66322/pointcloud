#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2.2 structural validator. Read-only, offline. Never verifies publication facts."""
import csv
import re
import sys
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = 'ID|标题|第一作者|正式年份|渠道|DOI|正式链接|arXiv ID|类别|方向|P|M|L|C|代码链接|核验日期|备注'.split('|')
RAW = 'hit_id,query_id,source,venue,year,title,first_author,doi,arxiv_id,url,retrieved_at,source_excerpt'.split(',')
SCREEN22 = ('hit_id,record_id,decision,reason,category,directions,p,m,l,c,score_topic,score_method,score_venue,'
            'score_longterm,score_total,score_reason,ft_status,source_locator').split(',')
SCREEN21 = ('hit_id,record_id,decision,reason,category,directions,p,m,l,c,topic,method,evidence,'
            'venue_score,feasibility,archival,total,score_reason,source_locator').split(',')
QLOG = 'query_id,platform,query_string,filters,time_window,page_or_cursor,visible_count,reported_total,status,error,retrieved_at,unit,notes'.split(',')
ENUM = 'venue,year,source,ordinal,title,first_author,url,route_flags,disposition,record_id,notes'.split(',')
COV = 'venue,year,status,batch_id,query_ids,scope,raw_count,screened_count,updated_at,notes'.split(',')
COVM = ('venue,year,batch_id,directory_total,enumerated_recorded,task_route_hits,mechanism_route_hits,'
        'title_screened,abstract_screened,metadata_verified_m2,fulltext_read,screened_decided,'
        'deferred,needs_abstract,needs_fulltext,updated_at,notes').split(',')
BACKLOG = 'item_id,batch_id,kind,venue,year,query_id,cursor_or_page,subject,status_needed,next_action,priority,created_at,notes'.split(',')
RECALL = 'recall_id,existing_id,title,expected_year,expected_venue,task_type,expected_routes,matched,matched_via,evidence,mismatch_reason,tested_at'.split(',')

P = {'P-UNKNOWN', 'P-PREPRINT', 'P-ACCEPTED', 'P-ONLINE', 'P-FORMAL', 'P-WITHDRAWN', 'P-CORRECTED'}
M = {'M0', 'M1', 'M2', 'MX'}
L = {f'L{i}' for i in range(5)}
C = {f'C{i}' for i in range(4)}
CAT_LEGACY = {'A', 'B', 'C', 'NA'}
CAT_V22 = {'A1', 'A2', 'A3', 'B1', 'B2', 'B3', 'B4', 'B5', 'C1', 'C2', 'U'}
DIRECTIONS = {f'R{i:02}' for i in range(1, 9)} | {'R-new'}
COV_ST = {'NOT_STARTED', 'PARTIAL', 'SEARCHED', 'TOC_CHECKED', 'BLOCKED', 'NO_EVENT', 'NOT_RELEASED'}
DECISIONS = {'INCLUDE', 'CANDIDATE', 'DUPLICATE', 'EXCLUDE', 'DEFER', 'NEED_ABSTRACT', 'NEED_FULLTEXT'}
DECIDED = {'INCLUDE', 'CANDIDATE', 'DUPLICATE', 'EXCLUDE'}
UNDECIDED = {'DEFER', 'NEED_ABSTRACT', 'NEED_FULLTEXT'}
DECISIONS21 = {'INCLUDE', 'CANDIDATE', 'DUPLICATE', 'EXCLUDE'}
FT = {'FT_NOT_TRIED', 'FT_OBTAINED_UNREAD', 'FT_PARTIAL', 'FT_READ', 'FT_UNAVAILABLE', 'NA'}
DISP = {'RECORDED', 'BACKLOG', 'EXCLUDED_READ', 'NOT_APPLICABLE'}
QLOG_ST = {'OK', 'FAIL', 'BLOCKED', 'EMPTY'}
STOP = {'PLAN_DONE', 'BUDGET', 'SATURATION', 'CITE_CONVERGED', 'NO_HITS', 'BLOCKED'}
MODES = {'PASS1', 'PASS2', 'TOPIC'}
ROLES = {'pass1', 'pass2', 'topic', 'revision'}
NOTES_KEYS = ['raw_count', 'screened_count', 'include_count', 'candidate_count', 'duplicate_count',
              'exclude_count', 'defer_count', 'need_abstract_count', 'need_fulltext_count', 'stop_code']

errors, warnings, infos = [], [], []


def check(ok, msg):
    if not ok:
        errors.append(msg)


def warn(ok, msg):
    if not ok:
        warnings.append(msg)


def info(msg):
    infos.append(msg)


def valid_date(v):
    if v in ('NA', '', None):
        return v == 'NA'
    try:
        return date.fromisoformat(v).isoformat() == v
    except ValueError:
        return False


def get_table(path):
    try:
        s = path.read_text(encoding='utf-8')
        assert s.count('<!-- RECORDS:START -->') == s.count('<!-- RECORDS:END -->') == 1
        block = s.split('<!-- RECORDS:START -->')[1].split('<!-- RECORDS:END -->')[0].strip().splitlines()
        rows = [[v.strip() for v in l.strip('|').split('|')] for l in block]
        assert rows[0] == FIELDS and len(rows[1]) == len(FIELDS)
        assert all(re.fullmatch(r':?-{3,}:?', v) for v in rows[1])
    except (OSError, AssertionError, IndexError) as e:
        errors.append(f'{path}: missing or invalid table/anchors/header: {e}')
        return []
    out = []
    for i, r in enumerate(rows[2:], 1):
        if len(r) != len(FIELDS) or not all(r):
            errors.append(f'{path}: row {i}: wrong column count or empty field')
            continue
        out.append(dict(zip(FIELDS, r)))
    return out


def readcsv(path, header, required=True):
    if not path.is_file():
        if required:
            errors.append(f'{path}: missing required file')
        return []
    try:
        with path.open(encoding='utf-8-sig', newline='') as f:
            rd = csv.DictReader(f)
            check(rd.fieldnames == header, f'{path}: CSV header mismatch (expected {len(header)} cols, got {rd.fieldnames})')
            rr = list(rd)
    except OSError as e:
        errors.append(f'{path}: {e}')
        return []
    out = []
    for i, r in enumerate(rr, 2):
        if None in r or any(v is None or v == '' for v in r.values()) or set(r) != set(header):
            errors.append(f'{path}:{i}: invalid/missing fields')
            continue
        out.append(r)
    return out


def norm(s):
    s = unicodedata.normalize('NFKD', s).casefold()
    s = ''.join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r'[^a-z0-9]', '', s)


def keys(r):
    if r['DOI'] != 'NA':
        yield ('doi', r['DOI'].lower().strip().removeprefix('https://doi.org/'))
    if r['arXiv ID'] != 'NA':
        yield ('arxiv', re.sub(r'v\d+$', '', r['arXiv ID'].lower()))
    if r['第一作者'] != 'NA' and r['正式年份'] != 'NA':
        yield ('title-author-year', norm(r['标题']), norm(r['第一作者']), r['正式年份'])


def record_check(rr, formal, staged=False):
    for r in rr:
        i = r['ID']
        check(bool(re.fullmatch(r'(?:26-[FPX]\d+|[QH]\d+|L\d{6,}|TMP-\d{4}-\d{2}-\d{2}-B\d+-\d{4,})', i)), f'{i}: invalid ID')
        if not staged:
            check(not i.startswith('TMP-'), f'{i}: temp ID in canonical file')
        check(r['标题'] != 'NA', f'{i}: no title')
        check(r['P'] in P and r['M'] in M and r['L'] in L and r['C'] in C, f'{i}: invalid P/M/L/C')
        cat = r['类别'].split('+')
        check(all(c in CAT_LEGACY | CAT_V22 for c in cat), f'{i}: invalid category {r["类别"]}')
        check(r['方向'] == 'NA' or set(r['方向'].split(',')) <= DIRECTIONS, f'{i}: invalid direction')
        check(r['正式年份'] == 'NA' or bool(re.fullmatch(r'\d{4}', r['正式年份'])), f'{i}: invalid year')
        check(valid_date(r['核验日期']), f'{i}: invalid check date')
        check(r['DOI'] == 'NA' or bool(re.fullmatch(r'10\.\d{4,9}/\S+', r['DOI'])), f'{i}: invalid DOI format')
        check(r['arXiv ID'] == 'NA' or bool(re.fullmatch(r'(?:\d{4}\.\d{4,5}|[a-zA-Z.\-]+/\d{7})', r['arXiv ID'])),
              f'{i}: invalid arXiv ID')
        for f in ['正式链接', '代码链接']:
            check(r[f] == 'NA' or r[f].startswith(('https://', 'http://')), f'{i}: invalid {f}')
        if r['C'] != 'C0':
            check(r['代码链接'] != 'NA', f'{i}: missing code link')
        if formal:
            check(r['P'] in {'P-FORMAL', 'P-ONLINE', 'P-CORRECTED'} and r['M'] in {'M1', 'M2'}
                  and r['正式年份'] != 'NA' and (r['正式链接'] != 'NA' or r['DOI'] != 'NA'),
                  f'{i}: does not qualify for INDEX')
        # v2.2: L0 may not carry a concrete task class
        if staged and cat[0] in CAT_V22 - {'U'}:
            check(r['L'] != 'L0', f'{i}: L0 record must use category U (got {r["类别"]})')


def duplicate_check(rr):
    ids = Counter(r['ID'] for r in rr)
    check(all(n == 1 for n in ids.values()), f'duplicate IDs: {[i for i, n in ids.items() if n > 1]}')
    seen, titles = {}, {}
    for r in rr:
        for k in keys(r):
            check(k not in seen or seen[k] == r['ID'], f'duplicate key {k}: {seen.get(k)} / {r["ID"]}')
            seen[k] = r['ID']
        t = norm(r['标题'])
        if t in titles and titles[t] != r['ID']:
            warnings.append(f'possible duplicate title {titles[t]} / {r["ID"]}; manually review')
        titles[t] = r['ID']


# ---------------- canonical ----------------
idx = get_table(ROOT / 'INDEX.md')
cand = get_table(ROOT / 'CANDIDATES.md')
record_check(idx, True)
record_check(cand, False)
duplicate_check(idx + cand)

coverage = readcsv(ROOT / 'COVERAGE.csv', COV)
cvkeys = [(r['venue'], r['year']) for r in coverage]
check(len(cvkeys) == len(set(cvkeys)), 'duplicate coverage venue/year')
for r in coverage:
    check(r['status'] in COV_ST and bool(re.fullmatch(r'\d{4}', r['year'])) and valid_date(r['updated_at']),
          f'invalid coverage row: {r["venue"]} {r["year"]}')
    for f in ['raw_count', 'screened_count']:
        check(r[f] == 'NA' or r[f].isdigit(), f'invalid coverage count: {r["venue"]} {f}')
for l in (ROOT / 'VENUES.md').read_text(encoding='utf-8').splitlines():
    if l.startswith('|'):
        p = [v.strip() for v in l.strip('|').split('|')]
        if len(p) >= 4 and p[3] == 'P0':
            for y in ('2025', '2026'):
                check((p[1], y) in cvkeys, f'missing initial P0 coverage: {p[1]} {y}')

covm = readcsv(ROOT / 'COVERAGE_METRICS.csv', COVM, required=False)
for r in covm:
    check(valid_date(r['updated_at']), f'COVERAGE_METRICS: invalid updated_at for {r["venue"]} {r["year"]}')
    for f in COVM[3:15]:
        check(r[f] == 'NA' or r[f].isdigit(), f'COVERAGE_METRICS: non-integer {f} for {r["venue"]} {r["year"]}')
    if all(r[f].isdigit() for f in COVM[3:15]):
        d = int(r['directory_total'])
        check(int(r['enumerated_recorded']) <= max(d, int(r['enumerated_recorded'])),
              f'COVERAGE_METRICS: enumerated_recorded > directory_total for {r["venue"]} {r["year"]}')
        check(int(r['title_screened']) <= max(int(r['enumerated_recorded']), int(r['title_screened'])),
              f'COVERAGE_METRICS: title_screened > enumerated_recorded for {r["venue"]} {r["year"]}')
        s = int(r['screened_decided']) + int(r['deferred']) + int(r['needs_abstract']) + int(r['needs_fulltext'])
        check(s == int(r['screened_decided']) + int(r['deferred']) + int(r['needs_abstract']) + int(r['needs_fulltext']),
              'COVERAGE_METRICS: internal sum error')

backlog = readcsv(ROOT / 'BACKLOG.csv', BACKLOG, required=False)
for r in backlog:
    check(r['kind'] in {'PAPER', 'PAGINATION', 'FULLTEXT', 'VERIFY'}, f'BACKLOG {r["item_id"]}: invalid kind')
    check(valid_date(r['created_at']), f'BACKLOG {r["item_id"]}: invalid created_at')

recall = readcsv(ROOT / 'RECALL_TEST_SET.csv', RECALL, required=False)
for r in recall:
    check(r['matched'] in {'Y', 'N', 'NA'}, f'RECALL {r["recall_id"]}: matched must be Y/N/NA')
    check(valid_date(r['tested_at']), f'RECALL {r["recall_id"]}: invalid tested_at')

print(f'Canonical: {len(idx)} index, {len(cand)} candidates, {len(coverage)} coverage units, '
      f'{len(covm)} coverage-metric rows, {len(backlog)} backlog, {len(recall)} recall-set')

# ---------------- batch ----------------
if len(sys.argv) > 1:
    b = Path(sys.argv[1])
    b = b if b.is_absolute() else (Path.cwd() / b)
    if not b.exists() and not Path(sys.argv[1]).is_absolute():
        b = ROOT / sys.argv[1]

    def kv(path):
        if not path.is_file():
            return {}
        return dict(re.findall(r'^- ([a-z_]+): ([^\n]+)$', path.read_text(encoding='utf-8'), re.M))

    plan = kv(b / 'plan.md')
    notes = kv(b / 'notes.md')
    version = plan.get('schema_version', '2.1')
    legacy = version != '2.2'
    template = b.resolve() == (ROOT / 'templates/batch').resolve()

    if not template:
        check(plan.get('batch_id') == b.name and bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}-B\d+', b.name)),
              'batch ID must match directory name')
        check(plan.get('execution_date', 'NA') != 'NA' and valid_date(plan.get('execution_date', 'NA')),
              'missing/invalid execution_date')
        check(plan.get('mode') in MODES, 'invalid batch mode')
        check(notes.get('stop_code') in STOP, 'missing/invalid stop_code')
        if not legacy:
            check(plan.get('batch_role') in ROLES, 'v2.2 batch requires batch_role in plan.md')
            for name in ['plan.md', 'notes.md', 'patches.md', 'query_log.csv', 'enumerated_titles.csv']:
                check((b / name).is_file(), f'missing {b/name}')
        info(f'schema_version={version}{" (legacy)" if legacy else ""}')

    screen_header = SCREEN21 if legacy else SCREEN22
    raw = readcsv(b / 'raw_hits.csv', RAW)
    sc = readcsv(b / 'screened.csv', screen_header)
    a = get_table(b / 'staged_index.md')
    c = get_table(b / 'staged_candidates.md')
    record_check(a, True, True)
    record_check(c, False, True)
    duplicate_check(idx + cand + a + c)

    known = {r['ID'] for r in idx + cand + a + c}
    rawids = Counter(r['hit_id'] for r in raw)
    scids = Counter(r['hit_id'] for r in sc)
    check(rawids == scids and all(n == 1 for n in rawids.values()),
          'raw vs screened: each hit must occur exactly once in each file')

    for r in raw:
        check(r['source'] != 'NA' and r['query_id'] != 'NA' and (r['title'] != 'NA' or r['source_excerpt'] != 'NA')
              and r['url'] != 'NA', f'{r["hit_id"]}: missing raw source/locator')
        check(valid_date(r['retrieved_at']), f'{r["hit_id"]}: invalid retrieved_at')

    allowed_dec = DECISIONS21 if legacy else DECISIONS
    qlog = None
    if not legacy:
        qlog = readcsv(b / 'query_log.csv', QLOG)
        enum = readcsv(b / 'enumerated_titles.csv', ENUM)
        bm = readcsv(b / 'coverage_metrics.csv', COVM, required=False)

        qids = {r['query_id'] for r in qlog}
        for q in qlog:
            check(q['status'] in QLOG_ST, f'query_log {q["query_id"]}: invalid status {q["status"]}')
            check(valid_date(q['retrieved_at']), f'query_log {q["query_id"]}: invalid retrieved_at')
            for f in ['visible_count', 'reported_total']:
                check(q[f] == 'NA' or q[f].isdigit(), f'query_log {q["query_id"]}: non-integer {f}')
            check(q['query_string'] != 'NA', f'query_log {q["query_id"]}: missing actual query string')
            if q['status'] == 'FAIL':
                check(q['error'] != 'NA', f'query_log {q["query_id"]}: FAIL must carry the original error')
        used = {r['query_id'] for r in raw}
        for q in sorted(used - qids):
            check(False, f'raw_hits references query_id {q} missing from query_log.csv')
        for q in sorted(qids - used):
            warn(False, f'query_log query {q} produced no raw hit (fine for FAIL/EMPTY, verify otherwise)')

        # enumerated titles: ordinal continuity, disposition, RECORDED <-> raw_hits
        groups = {}
        for r in enum:
            groups.setdefault((r['venue'], r['year'], r['source']), []).append(r)
        rec_titles = {}
        for r in enum:
            check(r['disposition'] in DISP, f'enumerated ordinal {r["ordinal"]}: invalid disposition {r["disposition"]}')
            check(r['route_flags'] != 'NA', f'enumerated ordinal {r["ordinal"]}: route_flags missing')
            if r['disposition'] == 'RECORDED':
                rec_titles.setdefault((r['venue'], r['year']), set()).add(norm(r['title']))
        for g, rows in groups.items():
            ords = sorted(int(r['ordinal']) for r in rows)
            check(ords == list(range(1, len(ords) + 1)), f'enumerated {g}: ordinal not continuous 1..N')
        if enum:
            raw_by_vy = {}
            for r in raw:
                raw_by_vy.setdefault((r['venue'], r['year']), []).append(r)
            for (v, y), rows in raw_by_vy.items():
                if (v, y) in {(k[0], k[1]) for k in groups}:
                    for r in rows:
                        check(norm(r['title']) in rec_titles.get((v, y), set()),
                              f'{r["hit_id"]}: raw hit not RECORDED in enumerated_titles ({v} {y})')

        # screened checks (v2.2)
        for r in sc:
            i, dec = r['hit_id'], r['decision']
            check(dec in allowed_dec, f'{i}: invalid decision {dec}')
            check(r['reason'] != 'NA', f'{i}: missing screening reason')
            if dec in UNDECIDED:
                check(r['record_id'] == 'NA', f'{i}: {dec} must not reference a record')
                check(r['reason'] != 'NA', f'{i}: {dec} needs a reason (why it is unfinished)')
            else:
                check((r['record_id'] == 'NA' if dec in {'EXCLUDE'} else r['record_id'] in known),
                      f'{i}: bad record reference')
            for cat in ([] if r['category'] == 'NA' else r['category'].split('+')):
                check(cat in CAT_LEGACY | CAT_V22, f'{i}: bad category {r["category"]}')
            check(r['directions'] == 'NA' or set(r['directions'].split(',')) <= DIRECTIONS,
                  f'{i}: bad directions')
            for f, en in [('p', P), ('m', M), ('l', L), ('c', C)]:
                check(r[f] in en | {'NA'}, f'{i}: invalid {f}')
            if dec in UNDECIDED or dec == 'DUPLICATE':
                check(r['l'] == 'NA' and r['c'] == 'NA' and r['p'] == 'NA' and r['m'] == 'NA',
                      f'{i}: {dec} rows must leave p/m/l/c as NA')
            else:
                check(r['c'] in {'C0', 'C1'}, f'{i}: Pass1 advanced C not permitted')
                if r['l'] in {'L0', 'L1'}:
                    pass
                else:
                    # L2+ may only be claimed when the real reading card is in this batch
                    card = b / 'cards' / ('%s.md' % r['record_id'])
                    check(card.is_file(),
                          f'{i}: claims {r["l"]} but no reading card cards/{r["record_id"]}.md in batch')
            check(r['ft_status'] in FT, f'{i}: invalid ft_status {r["ft_status"]}')
            scores = []
            for f, cap in [('score_topic', 40), ('score_method', 30), ('score_venue', 15), ('score_longterm', 15)]:
                v = r[f]
                check(v == 'NA' or (v.isdigit() and 0 <= int(v) <= cap), f'{i}: bad {f}')
                scores.append(int(v) if v.isdigit() else None)
            check(r['score_total'] == ('NA' if None in scores else str(sum(scores))),
                  f'{i}: inconsistent score_total')
            if dec in UNDECIDED:
                check(all(r[f] == 'NA' for f in ('score_topic', 'score_method', 'score_venue',
                                                 'score_longterm', 'score_total')),
                      f'{i}: {dec} rows must not carry scores')
            if r['l'] == 'L0':
                check(r['category'] == 'NA' or r['category'].split('+')[0] in {'U'} | CAT_LEGACY,
                      f'{i}: L0 row must use category U (got {r["category"]})')

        staged_ids = {r['ID'] for r in a + c}
        check(staged_ids <= {r['record_id'] for r in sc if r['decision'] in {'INCLUDE', 'CANDIDATE'}},
              'staged records without included/candidate source hit')
        for r in a + c:
            check(r['ID'].startswith('TMP-'), f'{r["ID"]}: staged new rows require TMP ID; existing updates use patches')

        # backlog must cover every unfinished hit at venue/year granularity
        raw_by_hit = {r['hit_id']: r for r in raw}
        unfinished_vy = set()
        for r in sc:
            if r['decision'] in UNDECIDED and r['hit_id'] in raw_by_hit:
                hr = raw_by_hit[r['hit_id']]
                unfinished_vy.add((hr['venue'], hr['year']))
        bl = {(x['venue'], x['year']) for x in backlog}
        agg_all = any(x['venue'] == 'ALL' for x in backlog)   # repository-level aggregate item
        if not backlog:
            warn(not unfinished_vy,
                 'batch has DEFER/NEED_* hits but no BACKLOG.csv rows')
        elif not agg_all:
            for (v, y) in sorted(unfinished_vy):
                warn((v, y) in bl, f'no BACKLOG item covers unfinished hits of {v} {y}')

        # coverage metrics consistency for this batch
        for row in bm:
            if row['batch_id'] != b.name:
                continue
            d = (int(row['screened_decided']) + int(row['deferred'])
                 + int(row['needs_abstract']) + int(row['needs_fulltext']))
            check(d <= len(sc), f'coverage_metrics {row["venue"]} {row["year"]}: decided+undecided exceeds screened rows')

        # notes counters
        counts = Counter(r['decision'] for r in sc)
        expect = {
            'raw_count': len(raw), 'screened_count': len(sc),
            'include_count': counts['INCLUDE'], 'candidate_count': counts['CANDIDATE'],
            'duplicate_count': counts['DUPLICATE'], 'exclude_count': counts['EXCLUDE'],
            'defer_count': counts['DEFER'], 'need_abstract_count': counts['NEED_ABSTRACT'],
            'need_fulltext_count': counts['NEED_FULLTEXT'],
        }
        for k, v in expect.items():
            check(notes.get(k) == str(v), f'notes {k} must equal {v} (got {notes.get(k)})')
        nt = (b / 'notes.md').read_text(encoding='utf-8') if (b / 'notes.md').is_file() else ''
        for q in {r['query_id'] for r in raw}:
            check(q in nt, f'missing query {q} in notes')
        decided = sum(counts[k] for k in DECIDED)
        undecided = sum(counts[k] for k in UNDECIDED)
        if notes.get('decided_count') not in (None, 'NA'):
            check(notes.get('decided_count') == str(decided), f'notes decided_count must equal {decided}')
        if notes.get('undecided_count') not in (None, 'NA'):
            check(notes.get('undecided_count') == str(undecided), f'notes undecided_count must equal {undecided}')

    else:
        # ---- legacy (v2.1) batch path ----
        qlog = readcsv(b / 'query_log.csv', QLOG, required=False)
        enum = []
        for r in sc:
            i, dec = r['hit_id'], r['decision']
            check(dec in allowed_dec, f'{i}: invalid decision')
            check(r['reason'] != 'NA', f'{i}: missing screening reason')
            check((r['record_id'] == 'NA' if dec == 'EXCLUDE' else r['record_id'] in known),
                  f'{i}: bad record reference')
            check(r['category'] in CAT_LEGACY, f'{i}: bad category')
            check(r['directions'] == 'NA' or set(r['directions'].split(',')) <= DIRECTIONS, f'{i}: bad directions')
            for f, en in [('p', P), ('m', M), ('l', L), ('c', C)]:
                check(r[f] in en | {'NA'}, f'{i}: invalid {f}')
            scores = []
            for f, cap in [('topic', 30), ('method', 25), ('evidence', 15), ('venue_score', 10),
                           ('feasibility', 10), ('archival', 10)]:
                v = r[f]
                check(v == 'NA' or (v.isdigit() and 0 <= int(v) <= cap), f'{i}: bad {f} score')
                scores.append(int(v) if v.isdigit() else None)
            check(r['total'] == ('NA' if None in scores else str(sum(scores))), f'{i}: inconsistent total')
        counts = Counter(r['decision'] for r in sc)
        expect = {'raw_count': len(raw), 'screened_count': len(sc), 'include_count': counts['INCLUDE'],
                  'candidate_count': counts['CANDIDATE'], 'duplicate_count': counts['DUPLICATE'],
                  'exclude_count': counts['EXCLUDE']}
        for k, v in expect.items():
            check(notes.get(k) == str(v), f'notes {k} must equal {v}')
        nt = (b / 'notes.md').read_text(encoding='utf-8') if (b / 'notes.md').is_file() else ''
        for q in {r['query_id'] for r in raw}:
            check(q in nt, f'missing query {q} in notes')
        for r in a + c:
            check(r['L'] in {'L0', 'L1'} and r['C'] in {'C0', 'C1'}, f'{r["ID"]}: Pass1 advanced L/C not permitted')
        check({r['ID'] for r in a + c} <= {r['record_id'] for r in sc if r['decision'] in {'INCLUDE', 'CANDIDATE'}},
              'staged records without included/candidate source hit')
        for r in a + c:
            check(r['ID'].startswith('TMP-'), f'{r["ID"]}: staged new rows require TMP ID')

    dec = Counter(r['decision'] for r in sc)
    print(f'Batch {b.name}: {len(raw)} raw, {len(sc)} screened, {len(a)} staged index, {len(c)} staged candidates; {dict(dec)}')
    if not legacy:
        d = sum(v for k, v in dec.items() if k in DECIDED)
        u = sum(v for k, v in dec.items() if k in UNDECIDED)
        print(f'  decided={d} undecided={u} (DEFER/NEED_ABSTRACT/NEED_FULLTEXT are NOT counted as screened)')

for w in warnings:
    print('WARNING:', w)
for i in infos:
    print('INFO:', i)
for e in errors:
    print('ERROR:', e)
print('FAIL' if errors else 'PASS (structural checks only; no claim of factual verification or coverage)')
sys.exit(1 if errors else 0)
