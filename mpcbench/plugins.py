"""Discover controller entries before loading them, so selection is unambiguous."""

import ast
import importlib.util
import sys
from importlib.machinery import PathFinder, SourceFileLoader

from .baselines import BASELINE, METHODS
from .experiments import ROOT
from .report import digest, hash_source_bytes, source_tree_hash


class _CurrentSource(SourceFileLoader):
    def get_code(self, fullname):
        return self.source_to_code(self.get_data(self.path), self.path)


class _PackageImports:
    """Relative imports of a submitted method must use the source fingerprinted for the run."""
    @staticmethod
    def find_spec(fullname, path, target=None):
        if path is None or not fullname.startswith("mpcbench_plugin_"):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and isinstance(spec.loader, SourceFileLoader):
            spec.loader = _CurrentSource(fullname, spec.origin)
        return spec


def catalog_paths(directory):
    if not directory.is_dir():
        raise ValueError(f"method directory does not exist: {directory}")
    paths = sorted(p for p in directory.iterdir() if not p.name.startswith((".", "_"))
                   and (p.is_dir() or p.suffix == ".py"))
    if not paths:
        raise ValueError(f"no methods in {directory}; add a .py file or a package with __init__.py")
    return paths


def _local_module(directory, name):
    return (directory / (name + ".py")).is_file() or (directory / name / "__init__.py").is_file()


def _legacy_import_roots(files):
    """Keep unambiguous bare sibling imports of old standalone file plugins working."""
    roots = {f.parent for f in files}
    needed = set()
    for file in files:
        try:
            tree = ast.parse(file.read_bytes(), filename=str(file))
        except (ValueError, SyntaxError):
            continue  # the loader will record the error against this specific method
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if _local_module(file.parent, top):
                    if any(d != file.parent and _local_module(d, top) for d in roots):
                        raise ValueError(f"ambiguous sibling import {top!r} in {file}; use 'from .{top} import ...'")
                    needed.add(file.parent)
    return sorted(needed)


def load_plugin(entry, source, fingerprint, hook="create_controller"):
    if _PackageImports not in sys.meta_path:
        sys.meta_path.insert(0, _PackageImports)
    name = "mpcbench_plugin_" + digest(str(entry) + fingerprint)
    spec = importlib.util.spec_from_file_location(name, entry, submodule_search_locations=[str(entry.parent)])
    if spec is None or spec.loader is None:
        raise ValueError(f"expected a Python plugin: {entry}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, str(entry), "exec"), module.__dict__)
    factory = getattr(module, hook, None)
    if not callable(factory):
        if any(callable(getattr(module, key, None)) for key in ("create_controller", "solve_collision") if key != hook):
            return None  # a valid method for the other experiment type
        raise ValueError(f"{entry.name} must export {hook}")
    return factory


def _failed_factory(message):
    def create_controller(*args):
        raise RuntimeError(message)
    return create_controller


def controllers(config, *, builtins=METHODS, baseline=BASELINE, defaults=None, hook="create_controller"):
    paths = list(config.plugins)
    if config.methods_dir is not None:
        paths.extend(catalog_paths(config.methods_dir))
    entries = {}
    for path in paths:
        if not path.exists() and path.resolve() == ROOT / "examples" / "every_other_step.py":
            path = ROOT / "methods" / "every_other_step"
        entry = (path / "__init__.py" if path.is_dir() else path).resolve()
        name = entry.parent.name if entry.name == "__init__.py" else entry.stem
        if name in builtins or name in entries:
            raise ValueError(f"duplicate method name: {name}")
        if not entry.is_file():
            raise ValueError(f"missing method entry point: {entry}")
        entries[name] = entry

    available = builtins.keys() | entries.keys()
    selected = set(config.methods) | {baseline} if config.methods else set(defaults or builtins) | entries.keys()
    if selected - available:
        raise ValueError(f"unknown methods {sorted(selected - available)}; available: {sorted(available)}")
    methods = {name: fn for name, fn in builtins.items() if name in selected}
    entries = {name: path for name, path in entries.items() if name in selected}
    for root in _legacy_import_roots([p for p in entries.values() if p.name != "__init__.py"]):
        if str(root) not in sys.path:
            sys.path.append(str(root))
    metadata = {}
    for name, entry in entries.items():
        source = entry.read_bytes()
        package = entry.name == "__init__.py"
        info = {"entry_file": f"{name}/__init__.py" if package else entry.name, "sha256": hash_source_bytes(source)}
        if package:
            info["package_sha256"] = source_tree_hash(entry.parent)
        try:
            factory = load_plugin(entry, source, info.get("package_sha256", info["sha256"]), hook)
        except (Exception, SystemExit) as exc:
            info["load_error"] = f"plugin load: {type(exc).__name__}: {exc}"
            factory = _failed_factory(info["load_error"])
        if factory is None:
            explicit = {p.resolve() for p in config.plugins}
            if name in config.methods or entry in explicit or entry.parent in explicit:
                raise ValueError(f"{name} belongs to another task; this experiment needs {hook}")
            continue
        methods[name] = factory
        metadata[name] = info
    return methods, metadata
