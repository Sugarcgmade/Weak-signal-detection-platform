"""Build research indexes from method descriptions and approved metric definitions."""
import argparse
import re
from pathlib import Path
from shutil import copyfile, rmtree
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]


def sync_index(page: Path, name: str, rows: list[str], check: bool) -> None:
    start, stop = f"<!-- catalog:{name} -->", f"<!-- /catalog:{name} -->"
    old = page.read_text(encoding="utf-8")
    if old.count(start) != 1 or old.count(stop) != 1:
        raise ValueError(f"缺少唯一索引区间：{page}")
    before, rest = old.split(start)
    _, after = rest.split(stop)
    new = before + start + "\n\n" + "\n".join(rows) + "\n\n" + stop + after
    if old != new:
        if check:
            raise ValueError(f"索引待刷新：{page}")
        page.write_text(new, encoding="utf-8", newline="\n")


def refresh_questions(root: Path, check: bool = False) -> None:
    output = root / "输出与评价"
    groups = []
    for folder in sorted(output.iterdir(), key=lambda p: (p.name == "随手试验", p.name)):
        if folder.name != "随手试验" and not folder.name.startswith("研究问题_"):
            continue
        reports = sorted(folder.glob("EXP_*/*.md"))
        if reports:
            groups.append((folder, reports))
    empty = ["暂无新实验。[查看历史实验](输出与评价/README.md#历史实验)"]
    links, rows = [], []
    for folder, reports in groups:
        title = folder.name.removeprefix("研究问题_")
        links.append(f"- [{title}](<输出与评价/{folder.name}/>) · {len(reports)} 份报告")
        rows.extend([f"### {title}", ""])
        for report in reports:
            rows.append(f"- [{report.parent.name}](<{report.relative_to(output).as_posix()}>)")
        rows.append("")
    sync_index(root / "README.md", "questions", links or empty, check)
    sync_index(output / "README.md", "questions", rows[:-1] or ["新实验会在这里按问题列出。"], check)


def refresh(root: Path, check: bool = False) -> None:
    refresh_questions(root, check)
    library = root / "AlgorithmLibrary"
    methods = ["| 方案 | 用途 |", "| --- | --- |"]
    archives = []
    for directory in sorted(library.iterdir()):
        if not directory.is_dir() or directory.name in ("Common", "方案模板", "__pycache__") or directory.name.startswith("."):
            continue
        for required in ("README.md", "AGENTS.md", "METHOD_RECORD.md"):
            if not (directory / required).is_file():
                raise ValueError(f"{directory.name} 缺少 {required}")
        page = directory / "README.md"
        title, description, *_ = page.read_text(encoding="utf-8").strip().split("\n\n")
        title = title.removeprefix("# ")
        methods.append(f"| [{title}](<{page.relative_to(root).as_posix()}>) | {description} |")
        published = root / "输出与评价" / directory.name
        if published.is_dir():
            archives.append(f"- [{title}](<{directory.name}/>)")
    metrics = ["| 研究问题 | 怎样解读 |", "| --- | --- |"]
    text = (root / "评价体系" / "指标定义.md").read_text(encoding="utf-8")
    entries = re.findall(r"^<!-- index: (.+?) [|] (.+?) -->\n#{2,4} (.+)$", text, re.M)
    if not entries or len(entries) != text.count("<!-- index:"):
        raise ValueError("评价索引项应紧接对应定义标题。")
    for question, meaning, title in entries:
        anchor = title.lower().replace(" ", "-")
        metrics.append(f"| [{question}](指标定义.md#{anchor}) | {meaning} |")
    sync_index(root / "README.md", "methods", methods, check)
    sync_index(root / "输出与评价" / "README.md", "archives", archives, check)
    sync_index(root / "评价体系" / "README.md", "metrics", metrics, check)


def add_method(name: str, title: str, description: str) -> None:
    library = ROOT / "AlgorithmLibrary"
    if not re.fullmatch(r"[\w-]+", name) or name.startswith("_") or not title.strip() or not description.strip():
        raise ValueError("请提供有效的方案目录名、显示名和用途。")
    if any(char in title + description for char in "\n\r|"):
        raise ValueError("方案名称和用途各占一行。")
    target = library / name
    output = ROOT / "输出与评价" / name
    if name == "随手试验" or name.startswith("研究问题_") or target.exists() or output.exists():
        raise FileExistsError(f"方案或输出目录已存在：{name}")
    temp = (library / f".方案登记-{uuid4().hex}").resolve()
    if temp.parent != library.resolve():
        raise ValueError("暂存路径无效。")
    temp.mkdir()
    try:
        build = temp / name
        build.mkdir()
        template = library / "方案模板"
        copyfile(template / "METHOD_RECORD.md", build / "METHOD_RECORD.md")
        copyfile(template / "method.template.yaml", build / "method.yaml")
        (build / "README.md").write_text(f"# {title}\n\n{description}\n\n[方法记录](METHOD_RECORD.md)\n", encoding="utf-8")
        (build / "AGENTS.md").write_text(
            "# 方案执行\n\n按[算法库约定](../AGENTS.md)开发，在[方法记录](METHOD_RECORD.md)写明运行入口与验证方法。"
            "实际参数写入实验配置。按[统一报告规则](../../输出与评价/报告模板/AGENTS.md)发布，"
            "核对样本编号、图像和数值，缺项先查源记录。\n", encoding="utf-8",
        )
        build.rename(target)
        try:
            refresh(ROOT)
        except BaseException:
            target.rename(build)
            refresh(ROOT)
            raise

    finally:
        rmtree(temp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--add-method", nargs=3, metavar=("目录名", "显示名", "一句话用途"))
    args = parser.parse_args()
    if args.add_method:
        add_method(*args.add_method)
    else:
        refresh(ROOT, args.check)
