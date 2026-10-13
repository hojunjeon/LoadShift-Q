#!/usr/bin/env python3
"""Stop 훅: 마지막 assistant 답변이 영어 위주이면 차단하고 한국어로 다시 쓰게 한다.

입력: stdin JSON (session_id, transcript_path, stop_hook_active 등)
출력: 차단 시 stdout에 {"decision":"block","reason":"..."} 한 줄. 통과 시 무출력.
오류 시 조용히 exit 0 (답변을 막지 않는다).
"""
import json
import os
import re
import sys

LATIN_RATIO_LIMIT = 0.40
LATIN_MIN_CHARS = 60
MAX_BLOCKS = 2
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".korean_only_state")

REASON = (
    "이번 턴에 영어로 쓴 문장이 있다(도구 호출 앞 중간 문장 포함). 사용자 규칙: 모든 답변은 한국어. "
    "영어로 나간 내용을 한국어로 다시 써서 최종 답변에 넣어라(코드·경로·명령어·식별자는 그대로)."
)

RE_FENCE = re.compile(r"```.*?```", re.S)
RE_FENCE_OPEN = re.compile(r"```.*", re.S)  # 닫히지 않은 코드 블록
RE_INLINE = re.compile(r"`[^`\n]*`")
RE_URL = re.compile(r"(?:https?|ftp|file)://\S+|www\.\S+", re.I)
RE_FILE_TOKEN = re.compile(r"^[\w\-.\[\]]+\.[A-Za-z0-9]{1,6}$")
RE_LATIN = re.compile(r"[A-Za-z]")
RE_HANGUL = re.compile(r"[가-힣]")


def is_real_user(entry, msg):
    """사용자가 실제로 쓴 메시지인가. 도구 결과(tool_result)만 담은 user 항목은 턴의 경계가 아니다."""
    content = msg.get("content")
    if isinstance(content, str):
        return True
    if isinstance(content, list):
        return any(isinstance(b, dict) and b.get("type") != "tool_result" for b in content)
    return False


def read_turn_text_blocks(transcript_path):
    """마지막 실제 사용자 메시지 뒤의 모든 assistant text 블록(도구 호출 앞의 중간 문장 포함)을 순서대로 돌려준다."""
    entries = []
    with open(transcript_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
    texts = []
    for entry in reversed(entries):
        etype = entry.get("type")
        msg = entry.get("message") if isinstance(entry.get("message"), dict) else {}
        role = msg.get("role") or etype
        if role == "user" or etype == "user":
            if is_real_user(entry, msg):
                break
            continue
        if role != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for block in reversed(content):
                if isinstance(block, dict) and block.get("type") == "text":
                    texts.append(block.get("text") or "")
    texts.reverse()
    return texts


def strip_code_like(text):
    text = RE_FENCE.sub(" ", text)
    text = RE_FENCE_OPEN.sub(" ", text)
    text = RE_INLINE.sub(" ", text)
    text = RE_URL.sub(" ", text)
    kept = []
    for tok in text.split():
        core = tok.strip("|()[]{}<>,;:\"'*")
        if not core:
            continue
        if "/" in core or "\\" in core:
            continue  # 경로
        if RE_FILE_TOKEN.match(core):
            continue  # 확장자 있는 파일명
        if "_" in core or "::" in core or "=" in core or core.startswith("--"):
            continue  # 식별자, 옵션
        if "(" in core or ")" in core:
            continue  # 함수 호출형
        kept.append(tok)
    return " ".join(kept)


def is_english(text, min_chars=LATIN_MIN_CHARS):
    cleaned = strip_code_like(text)
    latin = len(RE_LATIN.findall(cleaned))
    hangul = len(RE_HANGUL.findall(cleaned))
    total = latin + hangul
    if total == 0:
        return False
    return latin >= min_chars and (latin / total) > LATIN_RATIO_LIMIT


def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_state(state):
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f)
    except Exception:
        pass


def main():
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    payload = json.loads(raw) if raw.strip() else {}
    session = str(payload.get("session_id") or "default")
    blocks = []
    path = payload.get("transcript_path")
    if path and os.path.isfile(path):
        blocks = read_turn_text_blocks(path)
    if not any(b.strip() for b in blocks):
        blocks = [payload.get("last_assistant_message") or ""]
    text = "\n".join(blocks)

    state = load_state()
    count = int(state.get(session, 0))

    # 중간 문장 하나라도 영어면 차단한다(사용자에게 보인 문장이다). 짧은 중간 문장은 30자 기준으로 따로 본다.
    english = is_english(text) or any(is_english(b, min_chars=30) for b in blocks)
    if not text.strip() or not english:
        if count:
            state.pop(session, None)
            save_state(state)
        return

    if count >= MAX_BLOCKS:
        # 이미 2회 차단했다. 이번에는 통과시키고 카운터를 초기화한다.
        state.pop(session, None)
        save_state(state)
        return

    state[session] = count + 1
    save_state(state)
    sys.stdout.write(json.dumps({"decision": "block", "reason": REASON}) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
