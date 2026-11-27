import re
from pathlib import Path

NOTES_DIR = Path(__file__).resolve().parents[1] / "读书笔记"
OUT_FILE = NOTES_DIR / "AI药物发现端到端管线_完整技术笔记合订本.md"


def main():
    readme_path = NOTES_DIR / "README.md"
    vol_files = sorted(NOTES_DIR.glob("[0-9][0-9]_*.md"))
    assert len(vol_files) == 17, f"Expected 17 volume files, found {len(vol_files)}: {[p.name for p in vol_files]}"

    parts = [readme_path.read_text(encoding="utf-8").strip(), "\n\n---\n\n"]
    for idx, vf in enumerate(vol_files, 1):
        anchor = f"vol-{idx:02d}"
        content = vf.read_text(encoding="utf-8").strip()
        parts.append(f'<a id="{anchor}"></a>\n\n{content}\n\n---\n\n')

    full_text = "".join(parts)
    OUT_FILE.write_text(full_text, encoding="utf-8")
    print(
        f"Successfully compiled {OUT_FILE.name}: {len(full_text.splitlines()):,} lines, "
        f"{OUT_FILE.stat().st_size / (1024 * 1024):.2f} MB"
    )

    readme_txt = readme_path.read_text(encoding="utf-8")
    md_links = re.findall(r"\[[^\]]+\]\(([^)]+\.md)\)", readme_txt)
    missing = [lk for lk in md_links if not (NOTES_DIR / lk).exists()]
    print(f"README .md links checked: {len(md_links)} | Missing: {missing}")


if __name__ == "__main__":
    main()
