"""Logical runs, flat execution records and byte-preserving legacy redirects."""
from pathlib import Path
import json
from functools import lru_cache

DELIVERY = Path(__file__).resolve().parents[2] / "runs/delivery"


def _read(path):
    try:return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError,ValueError):return {}


@lru_cache(maxsize=4)
def _rules(registry,mtime,size):
    record=_read(registry)
    rows=record.get("redirects",record) if isinstance(record,dict) else record
    if isinstance(rows,dict):rows=[{"from":a,"to":b} for a,b in rows.items()]
    rules={}
    for row in rows or []:
        if not isinstance(row,dict):continue
        source=row.get("from",row.get("old"));target=row.get("to",row.get("new"))
        if not source or not target:continue
        old=Path(source).resolve();target=Path(target).resolve()
        logical=target.parent.name=="runtime" and target.parent.parent==old
        rules.setdefault(old,[]).append((target,logical or (old/"run.json").is_file()))
    return rules


def resolve_path(path, redirects=None):
    """Resolve longest old-path prefix without rewriting immutable evidence records."""
    path=Path(path).resolve();registry=Path(redirects or DELIVERY/"path-redirects.json")
    try:stat=registry.stat()
    except OSError:return path
    rules=_rules(registry,stat.st_mtime_ns,stat.st_size)
    seen=set()
    while path not in seen:
        seen.add(path)
        redirect=None
        for old in (path,*path.parents):
            targets=rules.get(old)
            if targets is None:continue
            relative=path.relative_to(old)
            # Keep the logical root and its canonical children in place.
            first=relative.parts[0] if relative.parts else ""
            canonical=(not first or first in ("runtime","diagnostics","run.json","migration-journal.json") or first.startswith("stage_"))
            redirect=next((target/relative for target,logical in targets if not (logical and canonical)),None)
            if redirect is not None:break
        if redirect is None:break
        path=redirect
    return path


def execution_path(path):
    path=resolve_path(path)
    active=_read(path/"run.json").get("active_execution")
    return resolve_path(active) if active else path


def run_root(path):
    path=resolve_path(path)
    link=_read(path/"run-link.json")
    root=link.get("logical_run",link.get("session_root"))
    if root:return resolve_path(root)
    if path.parent.name=="runtime":return path.parent.parent
    return path


def stage_root(path, level):
    path=resolve_path(path);root=run_root(path)
    return root/f"stage_{level+1}" if root!=path or (root/"run.json").is_file() else path


def boundary_root(path, level, completed):
    return stage_root(path,level)/f"model_{completed}"


def freeze_paths(path):
    """Shared-stage and legacy checkpoints; execution scans include only their own freezes."""
    path=resolve_path(path);link=_read(path/"run-link.json")
    level=link.get("level",_read(path/"manifest.json").get("level"))
    candidates=list(path.glob("model_*/freeze.json"))
    if isinstance(level,int):candidates+=list(stage_root(path,level).glob("model_*/freeze.json"))
    if (path/"run.json").is_file():candidates+=list(path.glob("stage_*/model_*/freeze.json"))
    for freeze in sorted(set(candidates)):
        record=_read(freeze);owner=record.get("run")
        if run_root(path)!=path and owner and resolve_path(owner)!=path:continue
        yield freeze


def checkpoint_file(freeze_path, record):
    freeze_path=resolve_path(freeze_path);name=record.get("checkpoint_name","")
    candidates=[freeze_path.parent/name]
    if record.get("checkpoint_path"):candidates.insert(0,resolve_path(record["checkpoint_path"]))
    if record.get("run"):candidates.append(resolve_path(record["run"])/name)
    candidates.append(freeze_path.parent.parent/name)
    return next((p for p in candidates if p.is_file()),candidates[0])


def certified_checkpoint(request):
    cert=request.get("certified",{});base=resolve_path(cert.get("evidence_dir",request.get("run",".")))
    freeze=base.parent/"freeze.json"
    if freeze.is_file():return checkpoint_file(freeze,_read(freeze))
    return resolve_path(request.get("run","."))/str(cert.get("checkpoint_name",""))


def log_root(path):
    path=resolve_path(path);root=run_root(path)
    return DELIVERY.parents[1]/"logs/learning"/root.name/path.name
