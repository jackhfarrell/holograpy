from pathlib import Path

from mkdocs.structure.files import File


def on_files(files, config):
    readme = (Path(config.docs_dir).parent / "README.md").read_text(encoding="utf-8")
    heading = "## Quick start\n"
    start = readme.index(heading) + len(heading)
    section = readme[start:].split("\n## ", 1)[0]
    quick_start = "# Quick start\n" + section.replace(f"]({config.site_url})", "](README.md)")
    files.append(File.generated(config, "quick-start.md", content=quick_start))
