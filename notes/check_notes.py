"""Strict validator for the 6.S184 lecture notes.

Usage
-----
    python notes/check_notes.py
    python notes/check_notes.py --verbose
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LECTURES = {
    "lecture-01-flow-and-diffusion.md": "L01",
    "lecture-02-flow-matching.md": "L02",
    "lecture-03a-score-matching.md": "L03A",
    "lecture-03b-classifier-free-guidance.md": "L03B",
    "lecture-04-latent-architectures.md": "L04",
    "lecture-05-discrete-flow-matching.md": "L05",
}

DEEP_LEARNINGS = set(LECTURES.values())

REQUIRED_SECTIONS = [
    "## 摘要",
    "## 一页速览卡",
    "## 学习目标",
    "## 先修知识",
    "## 核心概念",
    "## 关键推导",
    "## 深入推导",
    "## 实现映射",
    "## 易错点与反例",
    "## 实验或练习",
    "## 高频问题",
    "## 面试追问链",
    "## 自测题",
    "## 关联笔记",
    "## 本讲小结",
    "## 延伸阅读",
]

REQUIRED_METADATA = ["- 课程版本", "- 日期", "- 官方材料", "- 状态"]

MIN_LINES = 200
MIN_FORMULA_BLOCKS = 2
MIN_RELATED_LINKS = 2

KEY_GLOSSARY_TERMS = [
    "flow",
    "diffusion",
    "probability path",
    "conditional vector field",
    "score",
    "flow matching",
    "CFG",
    "VAE",
    "DiT",
    "CTMC",
    "Kolmogorov",
    "discrete flow matching",
    "Euler–Maruyama",
    "guidance scale",
]

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")
FORMULA_RE = re.compile(r"```(?:text|python|bash)\b", re.IGNORECASE)
FORBIDDEN = re.compile(r"^\s*[-*#>]*\s*(TODO|TBD)\s*[:：]?\s*$|待补|待写", re.MULTILINE)


def check_note(path: Path) -> tuple[dict[str, int], list[str]]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    issues: list[str] = []

    for section in REQUIRED_SECTIONS:
        if section not in text:
            issues.append(f"缺少章节 {section}")

    for meta in REQUIRED_METADATA:
        if meta not in text:
            issues.append(f"缺少元信息 {meta}")

    if len(lines) < MIN_LINES:
        issues.append(f"行数 {len(lines)} < {MIN_LINES}")

    formula_blocks = len(FORMULA_RE.findall(text))
    if formula_blocks < MIN_FORMULA_BLOCKS:
        issues.append(f"公式块 {formula_blocks} < {MIN_FORMULA_BLOCKS}")

    if "## 关联笔记" in text:
        block = text.split("## 关联笔记", 1)[1].split("\n## ", 1)[0]
        links = [t for t in LINK_RE.findall(block) if t.endswith(".md")]
        if len(links) < MIN_RELATED_LINKS:
            issues.append(f"关联笔记链接 {len(links)} < {MIN_RELATED_LINKS}")

    hit = FORBIDDEN.search(text)
    if hit:
        issues.append(f"存在占位符 {hit.group(0)!r}")

    stats = {
        "lines": len(lines),
        "formulas": formula_blocks,
        "questions": text.count("?") + text.count("？"),
    }
    return stats, issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    issues: list[str] = []

    if args.verbose:
        print(f"{'lecture':<52}{'lines':>6}{'formulas':>9}{'questions':>10}")
        print("-" * 78)

    for name, label in LECTURES.items():
        path = root / name
        if not path.exists():
            issues.append(f"{label}: 文件缺失 {name}")
            continue
        stats, note_issues = check_note(path)
        if label in DEEP_LEARNINGS and "## 深入推导" not in path.read_text(encoding="utf-8"):
            note_issues.append("缺少 ## 深入推导")
        if args.verbose:
            print(f"{name:<52}{stats['lines']:>6}{stats['formulas']:>9}{stats['questions']:>10}")
        for item in note_issues:
            issues.append(f"{label}: {item}")

        for target in LINK_RE.findall(path.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                issues.append(f"{label}: 失效链接 {target}")

    readme = root / "README.md"
    if not readme.exists():
        issues.append("notes/README.md 缺失")
    else:
        readme_text = readme.read_text(encoding="utf-8")
        for name in LECTURES:
            if name not in readme_text:
                issues.append(f"notes/README.md 未索引 {name}")

    glossary = root / "GLOSSARY.md"
    if not glossary.exists():
        issues.append("GLOSSARY.md 缺失")
    else:
        glossary_text = glossary.read_text(encoding="utf-8")
        missing = [t for t in KEY_GLOSSARY_TERMS if t.lower() not in glossary_text.lower()]
        if missing:
            issues.append(f"GLOSSARY 缺少关键术语: {', '.join(missing)}")

    if not (root / "READING-ROADMAP.md").exists():
        issues.append("READING-ROADMAP.md 缺失")

    if issues:
        print("\n".join(f"  - {item}" for item in issues))
        print(f"\nFAILED: {len(issues)} issue(s)")
        return 1

    print(f"OK: {len(LECTURES)} notes, structure / formulas / links / index / glossary verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
