"""Human-facing result tree training/<run>/stage<S>/u<NNNN>-v<TTT>/ (user request 2026-10-11).

The program keeps writing raw evidence under runs/ (stage_<S>/model_<N>, runtime/<execution>); people read only training/.
Each published checkpoint folder holds summary.md, mission-<k>.mp4 (labelled video of formal mission k), model.pt and data/
(every other evidence file, original relative layout, byte for byte). The version v<TTT> is the last trainlog entry written
before the checkpoint was frozen, so a folder name tells run, stage, count and learning method; docs/trainlog explains each number.
"""
import gzip
import hashlib
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TREE = ROOT/"training"
# session_id (runs/delivery/<session_id>) -> run folder; numbered in start order, first trainlog entry of each lineage
RUNS = {"20261001-143859": ("01-delivery-bellydock", 1, "이전 과제: 배 도킹 운송 (delivery, 49→300 입력)"),
        "goal-reach-20261011": ("02-goal-reach", 58, "현재 과제: 목표 도달형 험지 운송 (goal-reach-v1, 701 입력)")}
LABELLED = ("mission-labeled.mp4", "mission_0000.mp4")
STILLS = (".png", ".jpg", ".jpeg")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):h.update(block)
    return h.hexdigest()


def trainlog_entries(root=ROOT):
    """[(time, number, title)] from docs/trainlog/<yymmdd>.md headers '# NNN HH:MM title'."""
    rows = []
    for path in sorted((root/"docs/trainlog").glob("[0-9]"*6+".md")):
        day = datetime.strptime(path.stem, "%y%m%d")
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"#\s+(\d{3})\s+(\d{1,2}):(\d{2})\s+(.*)", line)
            if m:rows.append((day.replace(hour=int(m[2]), minute=int(m[3])), int(m[1]), m[4].strip()))
    return sorted(rows)


def version(frozen_at, first, entries):
    """Last trainlog number written before the freeze, never earlier than the lineage's first entry."""
    stamp = datetime.fromisoformat(frozen_at).replace(tzinfo=None) if isinstance(frozen_at, str) else frozen_at
    numbers = [n for t, n, _ in entries if t <= stamp and n >= first]
    return max(numbers) if numbers else first


def frozen_at(folder):
    """Freeze time of a checkpoint folder: freeze.json, else publication.json, else the policy file time."""
    for name, key in (("freeze.json", "frozen_at"), ("publication.json", "updated_at")):
        p = Path(folder)/name
        if p.is_file():
            value = json.loads(p.read_text(encoding="utf-8")).get(key)
            if value:return value
    pts = sorted(Path(folder).glob("*.pt"))
    return datetime.fromtimestamp(pts[0].stat().st_mtime).isoformat() if pts else datetime.fromtimestamp(Path(folder).stat().st_mtime).isoformat()


def checkpoint_name(source_name, version_number):
    """model_2000 -> u2000-v058; manual-exam_772 -> u0772-exam-v012."""
    m = re.match(r"(model|manual-exam|interrupt)_(\d+)$", source_name)
    if not m:raise ValueError(f"Unknown checkpoint folder {source_name}")
    kind = "" if m[1] == "model" else ("-exam" if m[1] == "manual-exam" else "-interrupt")
    return f"u{int(m[2]):04d}{kind}-v{version_number:03d}"


def mission_videos(folder):
    """{k: path} labelled video of formal mission k from the full sweep (or the older current-stage scope)."""
    folder = Path(folder)
    for scope in ("full-sweep", "current-stage"):
        trials = sorted((folder/scope).glob("trial-*"), key=lambda p: int(p.name.split("-")[1])) if (folder/scope).is_dir() else []
        found = {}
        for trial in trials:
            for name in LABELLED:
                if (trial/name).is_file():found[int(trial.name.split("-")[1])] = trial/name;break
        if found:return found
    return {}


def policy_file(folder):
    pts = [p for p in Path(folder).glob("*.pt") if re.match(r"(model|interrupt)_\d+\.pt$", p.name)]
    return pts[0] if len(pts) == 1 else None


def build(source, target, move=False, gzip_windows=False):
    """Lay out one checkpoint: model.pt, mission-<k>.mp4, data/<everything else>. Returns the file records (old, new, bytes, sha256)."""
    source, target = Path(source), Path(target)
    if target.exists():raise FileExistsError(target)
    picks = {}
    pt = policy_file(source)
    if pt:picks[pt] = target/"model.pt"
    for k, video in mission_videos(source).items():picks[video] = target/f"mission-{k+1}.mp4"
    records = []
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        rel = path.relative_to(source)
        # PNG/JPG frames are review stills of the published videos (20 % of the tree); a copy publish records them and leaves them in runs/ (user 2026-10-29).
        if not move and path.suffix.lower() in STILLS:
            records.append({"from": rel.as_posix(), "to": None, "bytes": path.stat().st_size, "sha256": sha256(path), "stored": "not published: video still, kept in the source"})
            continue
        dest = picks.get(path, target/"data"/rel)
        if gzip_windows and rel.parts[0] == "training-windows" and path.suffix == ".json":dest = dest.with_name(dest.name+".gz")
        before = sha256(path); size = path.stat().st_size
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.suffix == ".gz" and path.suffix == ".json":
            with open(path, "rb") as src, gzip.GzipFile(dest, "wb", compresslevel=6, mtime=0) as dst:shutil.copyfileobj(src, dst, 1 << 22)
            with gzip.open(dest, "rb") as check:
                h = hashlib.sha256()
                for block in iter(lambda: check.read(1 << 22), b""):h.update(block)
            if h.hexdigest() != before:raise RuntimeError(f"gzip mismatch {path}")
        elif move:os.replace(path, dest)
        else:shutil.copy2(path, dest)
        if dest.suffix != ".gz" and (dest.stat().st_size != size or sha256(dest) != before):raise RuntimeError(f"byte mismatch {path} -> {dest}")
        records.append({"from": rel.as_posix(), "to": dest.relative_to(target).as_posix(), "bytes": size, "sha256": before,
                        **({"stored": "gzip of the original bytes"} if dest.suffix == ".gz" and path.suffix == ".json" else {})})
    if move:
        for d in sorted((p for p in source.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):d.rmdir()
        source.rmdir()
    (target/"data").mkdir(parents=True, exist_ok=True)
    (target/"data"/"layout.json").write_text(json.dumps({"source": str(source), "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "files": records}, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    return records


def _read(path):
    try:return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):return {}


def _num(v, unit="", digits=2):
    if isinstance(v, bool):return "있음" if v else "없음"
    return "-" if v is None else (f"{v:.{digits}f}{unit}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))


def outcome(trial):
    """One-word result of a formal mission from whatever fields this evidence version wrote."""
    for key in ("numeric_success", "success", "passed"):
        if isinstance(trial.get(key), bool):return "성공" if trial[key] else "실패"
    if isinstance(trial.get("arrived"), bool):return "도착" if trial["arrived"] else "미도착"
    return "-"


def checkpoint_facts(folder):
    """Facts for summary.md and the run table from a laid-out checkpoint folder (data/ holds the evidence)."""
    folder = Path(folder); data = folder/"data"
    ev = _read(data/"full-sweep/evaluation.json") or _read(data/"current-stage/evaluation.json") or _read(data/"evaluation.json")
    review = data/"operator-review"
    decision = _read(review/"manager-decision.json") or _read(review/"final-receipt.json")
    pub = _read(data/"publication.json")
    visual = {t.get("trial"): t for t in _read(review/"visual-trials.json").get("trials", [])}
    calib = {t.get("trial"): t for t in _read(review/"calibration.json").get("trials", [])}
    trials = ev.get("trials", []) if isinstance(ev.get("trials"), list) else []
    if not decision:decision = _read(data/"heartbeat-decision.json")  # 10-01..10-02 controller decisions
    # A published legacy checkpoint without a decision file was reviewed elsewhere (controller logs); a fresh one is still waiting.
    return {"evaluation": ev, "decision": decision.get("decision") or pub.get("review_status") or ("기록 없음" if pub else "심사 전"), "reason": decision.get("reason"),
            "trials": trials, "visual": visual, "calibration": calib, "freeze": _read(data/"freeze.json"), "publication": pub}


def write_summary(folder, run, stage, name):
    folder = Path(folder); f = checkpoint_facts(folder); ev = f["evaluation"]; fr = f["freeze"]; v = name.split("-v")[-1]
    lines = [f"# {run} / stage{stage} / {name}", "",
             f"- 과제·계약: {ev.get('task') or ev.get('schema') or '-'} / {ev.get('docking_contract') or '-'} / 지형 {ev.get('terrain_contract') or '-'}",
             f"- 업데이트: {ev.get('completed_updates', fr.get('completed_updates', '-'))} | 학습 버전: v{v} (docs/trainlog #{v} 이후의 학습 방법)",
             f"- 정책 SHA-256: {(ev.get('checkpoint_sha256') or fr.get('checkpoint_sha256') or '-')[:16]}… | 동결: {fr.get('frozen_at', '-')}",
             f"- 심사 결정: **{f['decision']}**", ""]
    if f["reason"]:lines += ["> " + str(f["reason"]), ""]
    if f["trials"]:
        lines += ["## 정식 미션", "", "| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for i, t in enumerate(f["trials"]):
            level = t.get("level") if isinstance(t.get("level"), int) else (t.get("scenario") or {}).get("level")
            stage_i = t.get("stage") or ((level + 1) if isinstance(level, int) else (f["calibration"].get(i) or {}).get("stage", "-"))
            video = f"mission-{i+1}.mp4" if (folder/f"mission-{i+1}.mp4").is_file() else "-"
            vis = f["visual"].get(i, {})
            lines.append(f"| {i+1} | {stage_i} | {_num(t.get('mission_distance'), ' m')} | {_num(t.get('cargo_mass') or ev.get('cargo_mass'), ' kg', 1)} | {outcome(t)} | {_num(t.get('arrival_time_s') or t.get('approach_time_s'), ' s', 1)} / {_num(t.get('time_limit_s') or t.get('approach_deadline_s'), ' s', 1)} "
                         f"| {_num(t.get('fall'))} | {_num(t.get('cargo_loss'))} | {vis.get('verdict', '-')} | {video} |")
        notes = [(i, v.get("observation")) for i, v in sorted(f["visual"].items()) if v.get("observation")]
        if notes:lines += ["", "## 영상 관찰", ""]+[f"- 미션 {i+1}: {o}" for i, o in notes]
    else:
        lines += ["정식 미션 기록이 없다(이 시기의 증거 형식에는 평가 파일이 없다). 원본은 data/에 있다."]
    lines += ["", "## 자료", "", "- `model.pt`: 이 체크포인트의 정책.", "- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.", ""]
    (folder/"summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_indexes(root=None):
    """training/README.md (run list) and training/<run>/README.md (version history and checkpoint table)."""
    root = Path(root or TREE);entries = trainlog_entries()
    top = ["# 학습 결과", "", "사람이 보는 곳은 이 폴더뿐이다. 학습 프로그램의 원본(`runs/`)은 볼 필요가 없다.", "",
           "체크포인트 이름: `<run>/stage<S>/u<업데이트>-v<trainlog 번호>`. 예: `02-goal-reach/stage1/u2000-v058`.", "",
           "| run | 내용 | 체크포인트 |", "|---|---|---|"]
    for session, (run, first, title) in RUNS.items():
        folder = root/run
        if not folder.is_dir():continue
        cps = sorted(p for p in folder.glob("stage*/u*") if p.is_dir() and re.fullmatch(r"u\d+(-exam|-interrupt)?-v\d{3}", p.name))
        top.append(f"| [{run}]({run}/README.md) | {title} | {len(cps)} |")
        lines = [f"# {run}", "", title, "", f"원본 세션: `runs/.../{session}` (프로그램 전용).", "", "## 체크포인트", "",
                 "| 단계 | 체크포인트 | 정식 미션 결과 | 결정 |", "|---|---|---|---|"]
        for cp in sorted(cps, key=lambda p: (int(p.parent.name[5:]), int(p.name[1:].split("-")[0]), p.name)):
            f = checkpoint_facts(cp); res = [outcome(t) for t in f["trials"]]
            ok = sum(r in ("성공", "도착") for r in res); known = any(r != "-" for r in res)
            lines.append(f"| {cp.parent.name} | [{cp.name}]({cp.parent.name}/{cp.name}/summary.md) | {f'{ok}/{len(res)}' if known else '-'} | {f['decision']} |")
        used = sorted({int(p.name.split("-v")[-1]) for p in cps})
        lines += ["", "## 학습 버전 (docs/trainlog 번호)", "", "| 버전 | 시각 | 내용 |", "|---|---|---|"]
        lines += [f"| v{n:03d}{' (체크포인트 있음)' if n in used else ''} | {t:%m-%d %H:%M} | {title_} |" for t, n, title_ in entries
                  if n >= first and (run != "01-delivery-bellydock" or n < 58)]
        (folder/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    archive = root/"_archive"
    if archive.is_dir():top += ["", "`_archive/`: 2026-09-30 초기 시험 학습 2개(원래 형식 그대로)."]
    (root/"README.md").write_text("\n".join(top)+"\n", encoding="utf-8")


def install(staging, target):
    """Move a finished staging copy into place file by file; a file another program holds open stays if its bytes are identical.

    A whole-folder delete-and-replace lost 49 files of u2000 when a viewer held its model.pt open (2026-10-11); this never deletes first."""
    staging, target = Path(staging), Path(target)
    # Only a complete copy may replace files: a half-installed staging folder once made a second call delete u2000's evidence (2026-10-11).
    if not (staging/"data/layout.json").is_file():raise RuntimeError(f"incomplete staging copy {staging}; publish again from the source")
    if not target.exists():os.replace(staging, target);return
    fresh = {p.relative_to(staging) for p in staging.rglob("*") if p.is_file()}
    for rel in sorted(fresh):
        src, dest = staging/rel, target/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size == src.stat().st_size and sha256(dest) == sha256(src):
            try:src.unlink()
            except PermissionError:pass  # an identical copy another program holds open; the leftover staging folder is removed later
            continue
        os.replace(src, dest)
    for old in sorted(p for p in target.rglob("*") if p.is_file()):
        rel = old.relative_to(target)
        if rel not in fresh and rel.name != "summary.md":old.unlink()
    for d in sorted((p for p in staging.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts))+[staging]:
        try:d.rmdir()
        except OSError:pass
    for d in sorted((p for p in target.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        if not any(d.iterdir()):d.rmdir()


def publish(model_dir, session, extra_windows=(), entries=None):
    """Copy one frozen checkpoint from runs/ into training/ (training windows gzip-compressed); returns the target folder."""
    model_dir = Path(model_dir); run, first, _ = RUNS[session]
    entries = entries or trainlog_entries()
    stage = int(model_dir.parent.name.split("_")[1])
    name = checkpoint_name(model_dir.name, version(frozen_at(model_dir), first, entries))
    target = TREE/run/f"stage{stage}"/name
    staging = target.with_name(target.name+".partial")
    if staging.exists():shutil.rmtree(staging, ignore_errors=True)
    if staging.exists():staging = target.with_name(target.name+f".partial-{os.getpid()}")
    build(model_dir, staging, move=False)
    for window in extra_windows:
        dest = staging/"data"/"training-windows"/(Path(window).name+".gz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(window, "rb") as src, gzip.GzipFile(dest, "wb", compresslevel=6, mtime=0) as dst:shutil.copyfileobj(src, dst, 1 << 22)
        layout = json.loads((staging/"data/layout.json").read_text(encoding="utf-8"))
        layout["files"].append({"from": str(window), "to": dest.relative_to(staging).as_posix(), "bytes": Path(window).stat().st_size,
                                "sha256": sha256(window), "stored": "gzip of the original bytes"})
        (staging/"data/layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    install(staging, target)
    write_summary(target, run, stage, name)
    write_indexes()
    return target
