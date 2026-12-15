#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Positive/negative tests for scripts/validate.py (v2.2).

Builds throwaway batches under scripts/_selftest/, runs the validator as a
subprocess and asserts exit code. Never touches real batches or canonical tables.
"""
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SELF = HERE / '_selftest'
VALIDATOR = HERE / 'validate.py'
BID = '2026-12-15-B99'

REC_HDR = 'ID|标题|第一作者|正式年份|渠道|DOI|正式链接|arXiv ID|类别|方向|P|M|L|C|代码链接|核验日期|备注'.split('|')
RAW_HDR = 'hit_id,query_id,source,venue,year,title,first_author,doi,arxiv_id,url,retrieved_at,source_excerpt'.split(',')
SC22 = ('hit_id,record_id,decision,reason,category,directions,p,m,l,c,score_topic,score_method,score_venue,'
        'score_longterm,score_total,score_reason,ft_status,source_locator').split(',')
SC21 = ('hit_id,record_id,decision,reason,category,directions,p,m,l,c,topic,method,evidence,'
        'venue_score,feasibility,archival,total,score_reason,source_locator').split(',')
QLOG = 'query_id,platform,query_string,filters,time_window,page_or_cursor,visible_count,reported_total,status,error,retrieved_at,unit,notes'.split(',')
ENUM = 'venue,year,source,ordinal,title,first_author,url,route_flags,disposition,record_id,notes'.split(',')


def table(rows):
    out = ['<!-- RECORDS:START -->', '| ' + ' | '.join(REC_HDR) + ' |',
           '|' + '|'.join(['---'] * len(REC_HDR)) + '|']
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    out.append('<!-- RECORDS:END -->')
    return '\n'.join(out) + '\n'


def wcsv(path, header, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def base_batch(name=BID, legacy=False):
    d = SELF / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / 'plan.md').write_text(
        '# 批次计划\n\n- batch_id: %s\n- batch_role: pass1\n%s- execution_date: 2026-12-15\n- mode: PASS1\n'
        % (name, '' if legacy else '- schema_version: 2.2\n'), encoding='utf-8')
    (d / 'patches.md').write_text('# 待审批字段修订\n\n| ID | 字段 | 旧值 | 新值 | 证据链接及实际定位 | 日期 | 理由/迁移目标 |\n|---|---|---|---|---|---|---|\n',
                                  encoding='utf-8')
    (d / 'notes.md').write_text(
        '# 批次实际执行记录\n\n- raw_count: 1\n- screened_count: 1\n- include_count: 1\n- candidate_count: 0\n'
        '- duplicate_count: 0\n- exclude_count: 0\n- defer_count: 0\n- need_abstract_count: 0\n'
        '- need_fulltext_count: 0\n- stop_code: PLAN_DONE\n\nq_t1 查询见 query_log.csv。\n', encoding='utf-8')
    wcsv(d / 'raw_hits.csv', RAW_HDR, [[
        'H0001', 'q_t1', 'CVF Open Access', 'CVPR', '2026', 'Test Paper on Point Cloud Segmentation',
        'Alice Zhang', 'NA', 'NA', 'https://openaccess.thecvf.com/content/CVPR2026/html/x.html', '2026-12-15',
        'Test abstract excerpt']])
    if legacy:
        wcsv(d / 'screened.csv', SC21, [[
            'H0001', 'TMP-2026-12-15-B99-0001', 'INCLUDE', '相关', 'B', 'R02', 'NA', 'NA', 'L1', 'C0',
            '28', '21', '9', '8', '7', '7', '80', '分档B1', 'https://openaccess.thecvf.com/x']])
    else:
        wcsv(d / 'screened.csv', SC22, [[
            'H0001', 'TMP-2026-12-15-B99-0001', 'INCLUDE', '相关', 'B2', 'R02', 'NA', 'NA', 'L1', 'C0',
            '38', '27', '13', '12', '90', '分档B1', 'FT_NOT_TRIED', 'https://openaccess.thecvf.com/x']])
        wcsv(d / 'query_log.csv', QLOG, [[
            'q_t1', 'CVF Open Access', 'openaccess.thecvf.com/CVPR2026?day=all', 'none', '2026', '1/1',
            '2', '2', 'OK', 'NA', '2026-12-15', 'U1', 'TOC sweep']])
        wcsv(d / 'enumerated_titles.csv', ENUM, [[
            'CVPR', '2026', 'CVF Open Access', '1', 'Test Paper on Point Cloud Segmentation', 'Alice Zhang',
            'https://openaccess.thecvf.com/content/CVPR2026/html/x.html', 'T', 'RECORDED',
            'TMP-2026-12-15-B99-0001', 'route T'],
            ['CVPR', '2026', 'CVF Open Access', '2', 'Another Unrelated Paper', 'Bob Li',
             'https://openaccess.thecvf.com/content/CVPR2026/html/y.html', 'NONE', 'BACKLOG', 'NA', 'route S pending']])
    (d / 'staged_index.md').write_text('# 批次暂存记录\n\n' + table([[
        'TMP-2026-12-15-B99-0001', 'Test Paper on Point Cloud Segmentation', 'Alice Zhang', '2026', 'CVPR',
        'NA', 'https://openaccess.thecvf.com/content/CVPR2026/html/x.html', 'NA', 'B2', 'R02',
        'P-FORMAL', 'M1', 'L1', 'C0', 'NA', '2026-12-15', '测试记录；FT_NOT_TRIED']]), encoding='utf-8')
    (d / 'staged_candidates.md').write_text('# 批次暂存候选\n\n' + table([]), encoding='utf-8')
    return d


def run(d):
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    p = subprocess.run([sys.executable, str(VALIDATOR), str(d)], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


CASES = []


def case(name, expect_fail, mutate, legacy=False):
    CASES.append((name, expect_fail, mutate, legacy))


def m_notes_wrong(d):
    t = (d / 'notes.md').read_text(encoding='utf-8').replace('- defer_count: 0', '- defer_count: 3')
    (d / 'notes.md').write_text(t, encoding='utf-8')


def m_defer_scored(d):
    p = d / 'screened.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows[1][2] = 'DEFER'
    rows[1][1] = 'NA'
    (d / 'staged_candidates.md')  # no-op
    wcsv(p, SC22, rows[1:])
    t = (d / 'notes.md').read_text(encoding='utf-8')
    t = t.replace('- include_count: 1', '- include_count: 0').replace('- defer_count: 0', '- defer_count: 1')
    (d / 'notes.md').write_text(t, encoding='utf-8')


def m_l0_with_class(d):
    p = d / 'staged_index.md'
    t = p.read_text(encoding='utf-8')
    t = t.replace('| P-FORMAL | M1 | L1 | C0 |', '| P-FORMAL | M1 | L0 | C0 |')
    p.write_text(t, encoding='utf-8')


def m_bad_disposition(d):
    p = d / 'enumerated_titles.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows[1][8] = 'MAYBE'
    wcsv(p, ENUM, rows[1:])


def m_missing_querylog(d):
    p = d / 'query_log.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    wcsv(p, QLOG, rows[1:2])  # keep header only -> q_t1 missing
    wcsv(p, QLOG, [])


def m_fail_without_error(d):
    p = d / 'query_log.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows[1][8] = 'FAIL'
    rows[1][9] = 'NA'
    wcsv(p, QLOG, rows[1:])


def m_enum_not_recorded(d):
    p = d / 'enumerated_titles.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows[1][8] = 'BACKLOG'
    wcsv(p, ENUM, rows[1:])


def m_staged_without_hit(d):
    p = d / 'screened.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows[1][1] = 'NA'
    rows[1][2] = 'EXCLUDE'
    wcsv(p, SC22, rows[1:])
    t = (d / 'notes.md').read_text(encoding='utf-8')
    t = t.replace('- include_count: 1', '- include_count: 0').replace('- exclude_count: 0', '- exclude_count: 1')
    (d / 'notes.md').write_text(t, encoding='utf-8')


def m_raw_screened_mismatch(d):
    p = d / 'screened.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows[1][0] = 'H0002'
    wcsv(p, SC22, rows[1:])


def m_bad_total(d):
    p = d / 'screened.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows[1][14] = '80'
    wcsv(p, SC22, rows[1:])


def m_legacy_l2(d):
    p = d / 'staged_index.md'
    t = p.read_text(encoding='utf-8').replace('| P-FORMAL | M1 | L1 | C0 |', '| P-FORMAL | M1 | L2 | C0 |')
    p.write_text(t, encoding='utf-8')


def m_v22_l3_without_card(d):
    """v2.2: L2+ is only accepted when a real reading card exists in the batch."""
    p = d / 'screened.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows[1][8] = 'L3'
    rows[1][16] = 'FT_READ'
    wcsv(p, SC22, rows[1:])
    p2 = d / 'staged_index.md'
    t = p2.read_text(encoding='utf-8').replace('| P-FORMAL | M1 | L1 | C0 |', '| P-FORMAL | M1 | L3 | C0 |')
    p2.write_text(t, encoding='utf-8')


def m_v22_l3_with_card(d):
    p = d / 'screened.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows[1][8] = 'L3'
    rows[1][16] = 'FT_READ'
    wcsv(p, SC22, rows[1:])
    p2 = d / 'staged_index.md'
    t = p2.read_text(encoding='utf-8').replace('| P-FORMAL | M1 | L1 | C0 |', '| P-FORMAL | M1 | L3 | C0 |')
    p2.write_text(t, encoding='utf-8')
    (d / 'cards').mkdir(exist_ok=True)
    (d / 'cards' / 'TMP-2026-12-15-B99-0001.md').write_text('# card\n', encoding='utf-8')


def m_good_defer(d):
    """DEFER row with no scores + matching backlog is legal."""
    p = d / 'screened.csv'
    rows = list(csv.reader(open(p, encoding='utf-8')))
    rows.append(['H0001', 'NA', 'DEFER', '本批未判读', 'NA', 'NA', 'NA', 'NA', 'NA', 'NA',
                 'NA', 'NA', 'NA', 'NA', 'NA', 'NA', 'NA', 'https://openaccess.thecvf.com/x'])
    # raw/screened must still be 1:1 -> instead convert the existing row
    rows = rows[:1] + rows[1:]
    wcsv(p, SC22, rows[1:])
    t = (d / 'notes.md').read_text(encoding='utf-8')
    t = t.replace('- include_count: 1', '- include_count: 0').replace('- defer_count: 0', '- defer_count: 1')
    (d / 'notes.md').write_text(t, encoding='utf-8')
    t = (d / 'staged_candidates.md')
    (d / 'enumerated_titles.csv').write_text(
        'venue,year,source,ordinal,title,first_author,url,route_flags,disposition,record_id,notes\n'
        'CVPR,2026,CVF Open Access,1,Test Paper on Point Cloud Segmentation,Alice Zhang,'
        'https://openaccess.thecvf.com/content/CVPR2026/html/x.html,T,RECORDED,NA,deferred\n', encoding='utf-8')


case('v2.2 good batch', False, lambda d: None)
case('v2.2 notes defer_count wrong', True, m_notes_wrong)
case('v2.2 DEFER with scores', True, m_defer_scored)
case('v2.2 L0 record with class B2', True, m_l0_with_class)
case('v2.2 enumerated bad disposition', True, m_bad_disposition)
case('v2.2 raw query_id missing from query_log', True, m_missing_querylog)
case('v2.2 FAIL without error text', True, m_fail_without_error)
case('v2.2 raw hit not RECORDED in enumeration', True, m_enum_not_recorded)
case('v2.2 staged record without INCLUDE hit', True, m_staged_without_hit)
case('v2.2 raw/screened hit_id mismatch', True, m_raw_screened_mismatch)
case('v2.2 score_total mismatch', True, m_bad_total)
case('v2.2 L3 without reading card', True, m_v22_l3_without_card)
case('v2.2 L3 with reading card', False, m_v22_l3_with_card)
case('v2.1 legacy good batch', False, lambda d: None, legacy=True)
case('v2.1 legacy L2 in Pass1', True, m_legacy_l2, legacy=True)


def main():
    if SELF.exists():
        shutil.rmtree(SELF)
    SELF.mkdir()
    failed = 0
    for name, expect_fail, mutate, legacy in CASES:
        d = base_batch(legacy=legacy)
        mutate(d)
        rc, out = run(d)
        ok = (rc != 0) == expect_fail
        print('%-46s expect=%s rc=%d %s' % (name, 'FAIL' if expect_fail else 'PASS', rc,
                                            'OK' if ok else '<<< MISMATCH'))
        if not ok:
            failed += 1
            print(out[-1200:])
    shutil.rmtree(SELF, ignore_errors=True)
    print('\n%d/%d cases behaved as expected' % (len(CASES) - failed, len(CASES)))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
