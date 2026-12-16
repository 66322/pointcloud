"""实验入口不得使用未注册的 argparse 参数。

真实数据入口靠 `python <dir>/train.py --paths ...` 直接启动，缺一个 add_argument 就
在训练循环前 AttributeError（P1 曾因 args.plan_epochs 未注册而无法启动）。
这里静态扫描每个入口：用到的 args.X 必须在同一文件的 add_argument 里注册过。
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def registered_arguments(source):
    names = set()
    for match in re.finditer(r'add_argument\(\s*"(--[^"]+)"([^)]*)\)', source):
        option, rest = match.group(1), match.group(2)
        dest = re.search(r'dest\s*=\s*"([^"]+)"', rest)
        names.add(dest.group(1) if dest else option.lstrip("-").replace("-", "_"))
    return names


def test_every_used_argument_is_registered():
    problems = []
    for path in sorted((*ROOT.glob("experiments/**/train.py"), *ROOT.glob("experiments/**/evaluate.py"))):
        source = path.read_text(encoding="utf-8", errors="replace")
        if "parse_args" not in source:
            continue
        missing = sorted(set(re.findall(r'\bargs\.([A-Za-z_][A-Za-z0-9_]*)', source))
                         - registered_arguments(source))
        if missing:
            problems.append(f"{path.relative_to(ROOT)}: {missing}")
    assert not problems, "未注册的 argparse 参数：" + "; ".join(problems)
