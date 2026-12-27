# -*- coding: utf-8 -*-
"""Task capsule of the family.

Form of the opening record, the capsule and the return and escalation records; the validity window, narrowing, the
remaining horizon and the revision rule; the order of the checks of a delegation and of a record. The functions are
pure: the state is held by the registry in infra/handoff/handoff.py, the clock by the Ledger engine. The checks named
*_reason and *_shape return a refusal code or None; the predicates text, integer, task_id_ok, hex64, ordered, open_at,
within, path_ok and criterion return True or False. No model takes part.

Limits: there are no semantics of acceptance criteria here, only the grammar of `spec` (parse_spec); judging them
belongs to an acceptance judge that is not part of this package. The issuer is named by a slot and is not
authenticated."""
import hashlib
import json
import re
from datetime import datetime, timezone

SCHEMA = 1
TEXT_UNITS = 600
MAX_BYTES = 6144  # Coura f14fa8b, courier.py MAX_DATA: the courier accepts no larger data block
TASK_ID_RE = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
TIME_RE = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})Z$")
SLOTS = ("root", "coordinator", "executor")
CRITERIA = ("battery_green", "receipt_valid", "file_digest")
OPENING_FIELDS = {"kind", "schema", "task_id", "horizon", "issued_at", "expires_at", "body"}
CAPSULE_FIELDS = {"kind", "schema", "task_id", "revision", "goal", "bounds", "acceptance", "state_ref", "provenance"}
BOUNDS_FIELDS = {"horizon", "issued_at", "expires_at"}
CRITERION_FIELDS = {"id", "kind", "spec"}
RECORD_FIELDS = {"kind", "schema", "task_id", "capsule", "body"}
OPENING_HORIZON = (3, 64)
CAPSULE_HORIZON = (2, 16)
MAX_CRITERIA = 8
MAX_REVISION = 2 ** 31
# Grammar of spec: the kind's head keys in order, then 0..N repeats of a group of keys.
SEGMENT_RE = re.compile(r"[A-Za-z0-9._-]+")
MAX_SEGMENTS = 16
MAX_PATH = 200
MAX_PINS = 4
MAX_SOURCES = 8
SPEC_HEAD = {"file_digest": ("path", "sha256"), "battery_green": ("path", "sha256"),
             "receipt_valid": ("subject", "breaker", "breaker_sha256")}
SPEC_GROUP = {"file_digest": ((), 0), "battery_green": (("pin", "pin_sha256"), MAX_PINS),
              "receipt_valid": (("source",), MAX_SOURCES)}
HASH_KEYS = {"sha256", "breaker_sha256", "pin_sha256"}


def canonical(obj):
    """Canonical JSON: keys sorted, separators without spaces, UTF-8 (the same as canonical() in
    infra/handoff/handoff.py)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def units(value):
    """Length in UTF-16 code units."""
    return len(value.encode("utf-16-le")) // 2


def text(value):
    return (isinstance(value, str) and bool(value.strip()) and all(ch.isprintable() for ch in value)
            and units(value) <= TEXT_UNITS)


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def task_id_ok(value):
    # fullmatch, not match: the $ anchor in match lets a trailing newline through ("t1\n").
    return isinstance(value, str) and TASK_ID_RE.fullmatch(value) is not None


def hex64(value):
    return isinstance(value, str) and HEX64_RE.fullmatch(value) is not None


def instant(value):
    """UTC ISO 8601 with Z, seconds without fractions -> a timezone-aware datetime or None. The form is held by one regex
    matched against the whole string: the date fields come from its groups, there is no second parse by format."""
    found = TIME_RE.fullmatch(value) if isinstance(value, str) else None
    if found is None:
        return None
    try:
        return datetime(*map(int, found.groups()), tzinfo=timezone.utc)
    except ValueError:
        return None


def ordered(issued_at, expires_at):
    start, end = instant(issued_at), instant(expires_at)
    return start is not None and end is not None and start < end


def bounds_of(record):
    """(start, end, horizon) of an opening record or a capsule, after the form check."""
    source = record["bounds"] if record["kind"] == "task_capsule" else record
    return instant(source["issued_at"]), instant(source["expires_at"]), source["horizon"]


def open_at(record, now):
    """The window contains the moment: start inclusive, end exclusive."""
    start, end, _ = bounds_of(record)
    return start <= now < end


def within(child, parent):
    """The child record's window lies wholly inside the parent's window, start included."""
    child_start, child_end, _ = bounds_of(child)
    parent_start, parent_end, _ = bounds_of(parent)
    return parent_start <= child_start and child_end <= parent_end


def opening_reason(obj):
    """Opening record: TASK_ID or TASK_SHAPE or None."""
    if not isinstance(obj, dict) or not task_id_ok(obj.get("task_id")):
        return "TASK_ID"
    ok = (set(obj) == OPENING_FIELDS and obj["kind"] == "task_opening" and integer(obj["schema"], SCHEMA, SCHEMA)
          and integer(obj["horizon"], *OPENING_HORIZON) and ordered(obj["issued_at"], obj["expires_at"])
          and text(obj["body"]))
    return None if ok else "TASK_SHAPE"


def path_ok(value):
    """Path of a spec: relative, segments [A-Za-z0-9._-]+ joined by "/", without "." and "..", at most 16 segments and
    200 characters. A leading "/", "\\", an empty segment, a space and a newline do not pass the segment regex."""
    if not isinstance(value, str) or not 0 < len(value) <= MAX_PATH:
        return False
    parts = value.split("/")
    return (len(parts) <= MAX_SEGMENTS
            and all(SEGMENT_RE.fullmatch(part) is not None and part not in (".", "..") for part in parts))


def parse_spec(kind, spec):
    """Parse of a spec by the grammar in SPEC_HEAD and SPEC_GROUP: one dict with the head keys in spec order and the
    groups in spec order under "pins" for battery_green or "sources" for receipt_valid (file_digest has no groups); or
    None. Keys in order; ";" separates items and never reaches a value, and "=" inside a value is cut off by the segment
    regex and the hash form; an incomplete group by the check of its keys; paths pairwise distinct.
    The overall text limit (600 UTF-16 units) is checked by criterion. The meaning of the criterion is not here:
    judging it belongs to an acceptance judge that is not part of this package."""
    if kind not in CRITERIA or not isinstance(spec, str):  # a tuple: a list-valued kind does not crash the check, as a dict key would
        return None
    pairs = []
    for item in spec.split(";"):
        key, eq, value = item.partition("=")
        if not eq:
            return None
        pairs.append((key, value))
    head, (group, most) = SPEC_HEAD[kind], SPEC_GROUP[kind]
    if [key for key, _ in pairs[:len(head)]] != list(head):
        return None
    rest = pairs[len(head):]
    if rest and not group:
        return None
    chunks = [rest[i:i + len(group)] for i in range(0, len(rest), len(group))] if group else []
    if len(chunks) > most or any([key for key, _ in chunk] != list(group) for chunk in chunks):
        return None
    for key, value in pairs:
        if not (hex64(value) if key in HASH_KEYS else path_ok(value)):
            return None
    paths = [value for key, value in pairs if key not in HASH_KEYS]
    if len(set(paths)) != len(paths):
        return None
    out = dict(pairs[:len(head)])
    if kind == "battery_green":
        out["pins"] = [{"path": chunk[0][1], "sha256": chunk[1][1]} for chunk in chunks]
    elif kind == "receipt_valid":
        out["sources"] = [chunk[0][1] for chunk in chunks]
    return out


def criterion(value):
    return (isinstance(value, dict) and set(value) == CRITERION_FIELDS and text(value["id"])
            and text(value["spec"]) and parse_spec(value["kind"], value["spec"]) is not None)  # the parse checks the kind


def capsule_shape(obj):
    """CAPSULE_SHAPE or None: the capsule form (CAPSULE_FIELDS, BOUNDS_FIELDS, acceptance criteria) and the limit of
    canonical bytes for Coura."""
    if not isinstance(obj, dict) or set(obj) != CAPSULE_FIELDS:
        return "CAPSULE_SHAPE"
    bounds, criteria, state, origin = obj["bounds"], obj["acceptance"], obj["state_ref"], obj["provenance"]
    ok = (obj["kind"] == "task_capsule" and integer(obj["schema"], SCHEMA, SCHEMA) and task_id_ok(obj["task_id"])
          and integer(obj["revision"], 1, MAX_REVISION) and text(obj["goal"])
          and isinstance(bounds, dict) and set(bounds) == BOUNDS_FIELDS
          and integer(bounds["horizon"], *CAPSULE_HORIZON) and ordered(bounds["issued_at"], bounds["expires_at"])
          and isinstance(criteria, list) and 1 <= len(criteria) <= MAX_CRITERIA and all(map(criterion, criteria))
          and len({item["id"] for item in criteria}) == len(criteria)
          and isinstance(state, dict) and set(state) == {"head"} and hex64(state["head"])
          and isinstance(origin, dict) and set(origin) == {"issuer", "parent"} and origin["issuer"] in SLOTS
          and (origin["parent"] is None or hex64(origin["parent"]))
          and len(canonical(obj)) <= MAX_BYTES)
    return None if ok else "CAPSULE_SHAPE"


def record_shape(obj, kind):
    """RECORD_SHAPE or None: the record form (RECORD_FIELDS). The limit of 6144 bytes for a record follows from the
    form: a text of at most 600 UTF-16 units is at most 1800 UTF-8 bytes, so there is no separate byte check here."""
    ok = (isinstance(obj, dict) and set(obj) == RECORD_FIELDS and obj["kind"] == kind
          and integer(obj["schema"], SCHEMA, SCHEMA) and task_id_ok(obj["task_id"]) and hex64(obj["capsule"])
          and text(obj["body"]))
    return None if ok else "RECORD_SHAPE"


def revision_reason(registered, revision, document, in_flight):
    """CAPSULE_REVISION or None. registered: {revision: hash} of the attempts under the key that were permitted; document:
    the hash of the presented capsule; in_flight: there is an earlier attempt with this document whose record is not
    yet closed by either an engine outcome or an engine refusal."""
    if revision in registered:
        return None if registered[revision] == document and not in_flight else "CAPSULE_REVISION"
    return None if revision > max(registered, default=0) else "CAPSULE_REVISION"


def delegation_reason(cap, *, now, head, task_id, parent, parent_record, parent_used, issuer, holder, registered,
                      in_flight):
    """The first failing check of a delegation, in the order of the checks below, or None.

    head: the task head before the transition; task_id: the intended task from the intent registry; parent: the hash
    of the capsule on top of the stack (None at the first level), parent_record: that capsule or the opening record,
    parent_used: how many hand-offs were charged to it; issuer: the issuer of the key (task_id, parent) by the
    registry; holder: the task holder."""
    reason = capsule_shape(cap)
    if reason:
        return reason
    if not open_at(cap, now):
        return "CAPSULE_WINDOW"
    if cap["state_ref"]["head"] != head:
        return "CAPSULE_STALE_HEAD"
    origin = cap["provenance"]
    if cap["task_id"] != task_id or origin["parent"] != parent or origin["issuer"] != issuer or issuer != holder:
        return "CAPSULE_PROVENANCE"
    remaining = bounds_of(parent_record)[2] - parent_used
    if not within(cap, parent_record) or cap["bounds"]["horizon"] > remaining - 1:
        return "CAPSULE_WIDENS"
    return revision_reason(registered, cap["revision"], digest(cap), in_flight)


def record_reason(record, kind, *, task_id, top):
    """The first failing check of a return or escalation record, or None: the form, then the intended task and the
    capsule on top of the stack (top is its hash, None when the stack is empty)."""
    reason = record_shape(record, kind)
    if reason:
        return reason
    if record["task_id"] != task_id or record["capsule"] != top:  # empty stack: top is None, no hash matches it
        return "RECORD_CAPSULE"
    return None
