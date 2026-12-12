"""Discover controller entries before loading them, so selection is unambiguous."""

import ast
import builtins
import hashlib
import importlib.util
import inspect
import sys
from functools import partial
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path

from .baselines import BASELINE, METHODS
from .experiments import ROOT
from .report import digest, hash_source_bytes


HOOK_ARGUMENTS = {"create_controller": ("model", "rng"), "solve_collision": ("case", "emit", "rng")}
_CACHE_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".mypy_cache"}


class _CurrentSource(SourceFileLoader):
    def __init__(self, fullname, path, sources, bare_imports):
        super().__init__(fullname, str(path))
        self.sources = sources
        self.bare_imports = bare_imports

    def get_code(self, fullname):
        return self.source_to_code(self.sources[Path(self.path)], self.path)

    def exec_module(self, module):
        if self.bare_imports:
            module.__dict__["__builtins__"] = dict(vars(builtins), __import__=self.import_sibling)
        super().exec_module(module)

    def import_sibling(self, name, globals=None, locals=None, fromlist=(), level=0):
        top = name.partition(".")[0]
        if level or top not in self.bare_imports:
            return builtins.__import__(name, globals, locals, fromlist, level)
        namespace = self.name.partition(".")[0]
        result = builtins.__import__(namespace + "." + name, globals, locals, fromlist, 0)
        return result if fromlist else sys.modules[namespace + "." + top]


class _PackageImports:
    """Resolve Python modules from the same source snapshot as the method entry."""
    @staticmethod
    def find_spec(fullname, path, target=None):
        if path is None or not fullname.startswith("mpcbench_plugin_"):
            return None
        root, _, child = fullname.partition(".")
        loader = getattr(sys.modules.get(root), "__loader__", None)
        if not isinstance(loader, _CurrentSource):
            return None
        stem = Path(loader.path).parent.joinpath(*child.split("."))
        for file in (stem / "__init__.py", stem.with_suffix(".py")):
            if file in loader.sources:
                child_loader = _CurrentSource(fullname, file, loader.sources, loader.bare_imports)
                return importlib.util.spec_from_file_location(fullname, file, loader=child_loader)
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and isinstance(spec.loader, SourceFileLoader):
            raise ModuleNotFoundError(f"{fullname} is outside the plugin source snapshot")
        return spec  # allow extension modules and namespace packages


def catalog_paths(directory):
    if not directory.is_dir():
        raise ValueError(f"method directory does not exist: {directory}")
    paths = sorted(p for p in directory.iterdir() if not p.name.startswith((".", "_"))
                   and ((p / "__init__.py").is_file() or (p.suffix == ".py" and p.is_file())))
    if not paths:
        raise ValueError(f"no methods in {directory}; add a .py file or a package with __init__.py")
    return paths


def _python_siblings(directory):
    for path in directory.iterdir():
        if path.is_file() and path.suffix == ".py":
            yield path
        elif (path / "__init__.py").is_file():
            yield from path.rglob("*.py")


def _python_imports(file, source, root):
    try:
        tree = ast.parse(source, filename=str(file))
    except (ValueError, SyntaxError):
        return  # compile reports errors when the module is actually used
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names, level = [a.name for a in node.names], 0
        elif isinstance(node, ast.ImportFrom):
            names = [node.module] if node.module else [a.name for a in node.names]
            level = node.level
        else:
            continue
        base = root
        if level:
            if level > len(file.relative_to(root).parts):
                continue
            base = file.parents[level - 1]
        for name in names:
            yield base, name.partition(".")[0], level == 0


def _package_files(directory, excluded, parents=()):
    real = directory.resolve()
    if real in parents:
        raise ValueError(f"circular directory link in method package: {directory}")
    for path in directory.iterdir():
        if path.is_dir():
            if path.name not in _CACHE_DIRS and path.resolve() not in excluded:
                yield from _package_files(path, excluded, (*parents, real))
        elif path.suffix not in {".pyc", ".pyo"} and path.is_file() and path.resolve() not in excluded:
            yield path


def _source_snapshot(entry, source, excluded=()):
    """Capture package code and fingerprint its data, or follow a standalone file's imports."""
    root = entry.parent
    sources = {entry: source}
    if entry.name == "__init__.py":
        resources = {}
        for path in _package_files(root, excluded):
            if path == entry:
                continue
            if path.suffix == ".py":
                sources[path] = path.read_bytes()
            else:
                with path.open("rb") as stream:
                    resources[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
        return sources, set(), set(), resources
    bare, dependencies = set(), set()
    pending = [entry]
    while pending:
        file = pending.pop()
        for base, top, absolute in _python_imports(file, sources[file], root):
            package, module = base / top, base / (top + ".py")
            dynamic = absolute and top == "importlib"
            if dynamic:
                # Dynamic relative imports can name any importable sibling at call time.
                files = _python_siblings(root)
            elif absolute and (top == "mpcbench" or top in sys.stdlib_module_names):
                continue
            elif module.is_file() and not (package / "__init__.py").is_file():
                files = (module,)
            elif package.is_dir():
                files = package.rglob("*.py")
            else:
                continue
            if absolute and not dynamic:
                installed = PathFinder.find_spec(top)
                if installed and installed.origin and Path(installed.origin).resolve() not in (module, package / "__init__.py"):
                    continue
                bare.add(top)
            for dependency in files:
                if not dynamic:
                    dependencies.add(dependency)
                if dependency not in sources:
                    sources[dependency] = dependency.read_bytes()
                    pending.append(dependency)
    return sources, bare, dependencies, {}


def _declared_hooks(source):
    """Recognize module-level hook bindings when an import fails before exports are known."""
    hooks = set()
    try:
        pending = list(ast.parse(source).body)
    except (ValueError, SyntaxError):
        return hooks
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            hooks.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if any(alias.name == "*" for alias in node.names):
                return set()
            hooks.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            hooks.add(node.id)
        elif not isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            pending.extend(ast.iter_child_nodes(node))
    return hooks & HOOK_ARGUMENTS.keys()


class _MissingHook(ValueError):
    pass


def _module_name(entry, fingerprint):
    return "mpcbench_plugin_" + digest(str(entry) + fingerprint)


def _validate_hook(callback, hook):
    arguments = HOOK_ARGUMENTS.get(hook)
    if arguments is None:
        return
    expected = f"{hook}({', '.join(arguments)})"
    target, positional, keywords = callback, arguments, {}
    while isinstance(target, partial) and type(target).__call__ is partial.__call__:
        positional = (*target.args, *positional)
        keywords = {**target.keywords, **keywords}
        target = target.func
    # A synchronous decorator can run its __wrapped__ coroutine or consume its generator.
    implementation = target if inspect.isroutine(target) else type(target).__call__
    if (inspect.iscoroutinefunction(implementation) or inspect.isasyncgenfunction(implementation)
            or inspect.isgeneratorfunction(implementation)):
        raise TypeError(f"{expected} must be synchronous. Coroutine and generator functions cannot serve as hooks.")
    try:
        signature = inspect.signature(target, follow_wrapped=False)
    except (TypeError, ValueError):
        return  # Some native extensions implement a callable without publishing a Python signature.
    try:
        signature.bind(*positional, **keywords)
    except TypeError as exc:
        raise TypeError(f"cannot call {expected} with {len(arguments)} positional arguments: {exc}") from exc


def load_plugin(entry, source, fingerprint, hook="create_controller", *, snapshot=None):
    if _PackageImports not in sys.meta_path:
        sys.meta_path.insert(0, _PackageImports)
    sources, bare_imports, _, _ = snapshot if snapshot is not None else _source_snapshot(entry, source)
    name = _module_name(entry, fingerprint)
    loader = _CurrentSource(name, entry, sources, bare_imports)
    spec = importlib.util.spec_from_file_location(name, entry, loader=loader,
                                                  submodule_search_locations=[str(entry.parent)])
    if spec is None or spec.loader is None:
        raise ValueError(f"expected a Python plugin: {entry}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    factory = getattr(module, hook, None)
    if not callable(factory):
        if any(callable(getattr(module, key, None)) for key in HOOK_ARGUMENTS if key != hook):
            return None  # a valid method for the other experiment type
        raise _MissingHook(f"{entry.name} must export {hook}")
    _validate_hook(factory, hook)
    return factory


def _failed_factory(message):
    def create_controller(*args):
        raise RuntimeError(message)
    return create_controller


def _entry_point(path):
    if not path.exists() and path.resolve() == ROOT / "examples" / "every_other_step.py":
        path = ROOT / "methods" / "every_other_step"
    return (path / "__init__.py" if path.is_dir() else path).resolve()


def plugin_fingerprint(info):
    """Return the digest for the source snapshot used by the loader."""
    return info.get("package_sha256") or info.get("source_tree_sha256") or info["sha256"]


def controllers(config, *, builtins=METHODS, baseline=BASELINE, defaults=None, hook="create_controller",
                all_methods=False, excluded=()):
    explicit = dict.fromkeys(_entry_point(path) for path in config.plugins)
    paths = catalog_paths(config.methods_dir) if config.methods_dir is not None else ()
    catalog = dict.fromkeys(_entry_point(path) for path in paths)
    # Keep normal catalogue order when --plugin also names a discovered entry.
    ordered = [entry for entry in explicit if entry not in catalog] + list(catalog)
    entries = {}
    for entry in ordered:
        name = entry.parent.name if entry.name == "__init__.py" else entry.stem
        if name in builtins or name in entries:
            raise ValueError(f"duplicate method name: {name}")
        if not entry.is_file():
            raise ValueError(f"missing method entry point: {entry}")
        entries[name] = entry

    available = builtins.keys() | entries.keys()
    if all_methods:
        selected = available
    elif config.methods:
        selected = set(config.methods) | {baseline}
    else:
        selected = set(defaults or builtins) | entries.keys()
    if selected - available:
        raise ValueError(f"unknown methods {sorted(selected - available)}; use --list-methods for this experiment")
    methods = {name: fn for name, fn in builtins.items() if name in selected}
    entries = {name: path for name, path in entries.items() if name in selected}
    metadata = {}
    dependencies, missing_hooks = set(), {}
    for name, entry in entries.items():
        source = entry.read_bytes()
        package = entry.name == "__init__.py"
        info = {"entry_file": f"{name}/__init__.py" if package else entry.name, "sha256": hash_source_bytes(source)}
        requested = name in config.methods or entry in explicit
        snapshot = _source_snapshot(entry, source, excluded)
        sources, _, imports, resources = snapshot
        dependencies.update(imports - {entry})
        if package or len(sources) > 1:
            hashes = {p.relative_to(entry.parent).as_posix(): hash_source_bytes(data) for p, data in sources.items()}
            hashes.update(resources)
            info["package_sha256" if package else "source_tree_sha256"] = digest(
                "".join(f"{path}:{value}\n" for path, value in sorted(hashes.items()))
            )
        fingerprint = plugin_fingerprint(info)
        try:
            factory = load_plugin(entry, source, fingerprint, hook, snapshot=snapshot)
        except (Exception, SystemExit) as exc:
            if not requested and _declared_hooks(source) == HOOK_ARGUMENTS.keys() - {hook}:
                continue
            if not requested and isinstance(exc, _MissingHook):
                missing_hooks[name] = entry
            reason = str(exc).replace(_module_name(entry, fingerprint), name)
            info["load_error"] = f"plugin load: {type(exc).__name__}: {reason}"
            factory = _failed_factory(info["load_error"])
        if factory is None:
            if requested:
                raise ValueError(f"{name} belongs to another task; this experiment needs {hook}")
            continue
        methods[name] = factory
        metadata[name] = info
    for name, entry in missing_hooks.items():
        if entry in dependencies:
            del methods[name], metadata[name]
    return methods, metadata


def _track(config):
    if config.task == "control":
        return METHODS, tuple(METHODS), "create_controller"
    from .collision.baselines import DEFAULTS as collision_defaults, METHODS as collision_methods
    return collision_methods, collision_defaults, "solve_collision"


def default_method_names(config):
    """Built-in defaults for this track, with its reference method first."""
    _, defaults, _ = _track(config)
    return defaults


def resolve_methods(config, *, all_methods=False, excluded=()):
    """Load this run's methods, or every compatible candidate for --list-methods."""
    builtins, defaults, hook = _track(config)
    return controllers(config, builtins=builtins, baseline=defaults[0], defaults=defaults, hook=hook,
                       all_methods=all_methods, excluded=excluded)


def require_loadable(plugins):
    """Reject known load failures before starting an expensive recording run."""
    failures = [f"{name}: {info['load_error']}" for name, info in plugins.items() if "load_error" in info]
    if failures:
        raise ValueError("could not load methods:\n" + "\n".join(failures))
