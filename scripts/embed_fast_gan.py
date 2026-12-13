"""Refresh the fast GAN notebook's self-contained modules from their Python files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def embed():
    path = ROOT / "04_gan_fast.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "fast-gan-implementation")
    body = "".join(cell["source"])
    body = body[body.index("# Embedded data/experiment optimization;"):]
    prefix = "# Embedded revised modules; works with an older CV-1-source.zip in Drive.\nimport sys\nimport types\nFAST_IMPLEMENTATION_SOURCES = {}\n"
    for name in ("fast_models", "fast_training", "fast_diagnostics"):
        source = (ROOT / "hw04_gan" / f"{name}.py").read_text(encoding="utf-8")
        prefix += (f"_source = {source!r}\nFAST_IMPLEMENTATION_SOURCES['{name}.py'] = _source\n_module = types.ModuleType('hw04_gan.{name}')\n"
                   f"_module.__file__ = '<embedded hw04_gan/{name}.py>'\n"
                   "_module.__package__ = 'hw04_gan'\nsys.modules[_module.__name__] = _module\n"
                   "exec(compile(_source, _module.__file__, 'exec'), _module.__dict__)\n")
    cell["source"] = (prefix + "\n" + body).splitlines(keepends=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    embed()
