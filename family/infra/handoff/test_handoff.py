# -*- coding: utf-8 -*-
"""Test battery of the hand-off code (handoff.py) and of the task-capsule rules it applies
(family/infra/capsule/capsule.py). Each test function t_* is one check; the code calls a check a 'tooth' (TEETH,
--teeth). The design cards these checks were written against are not part of this release.

  NC25OL_ROOT=<NC25OL clone> COURA_ROOT=<Coura clone> python -B test_handoff.py --teeth
Last line: "handoff teeth: P/T" (P checks passed out of T).

Checks are ordered roughly from the particular to the general, so that a regression of a particular fact shows up first
in its own check rather than in a check that runs the whole chain. By default handoff sends permissive claims of the
connecting party (prerequisites true, no blocks), so every check that expects a control refusal (PREREQUISITE_FALSE or
HARD_BLOCK) also shows that the permissive claim was replaced by the derived one; the converse is covered by the check
t_connector_claims_do_not_act. The expectations of the first check (t_profile_matches_card_tables) are parsed from the
text of the design card (CARD.md, not included in this release), the single source of those tables; hashes are computed
by this file's own canonical-JSON encoding (canon, own_hash), not by a helper of the code under test. A dependency
failure is injected into the resolver's regular dependency, not into a test-only branch of the code under test.

The capsules are real task capsules (the format family/infra/capsule/capsule.py checks). The battery takes a capsule's
head from the task registry (the code under test puts the same head into the intent's anchor) and sets the parent and
the issuer itself; the link between heads and receipts is checked by the whole-chain check, the initial head by the
opening check. The chain's horizons are 6 for the coordinator's capsule and 4 for the
executor's: both within "parent's remainder - 1" at an opening horizon of 12."""
import base64
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import handoff  # noqa: E402

L = handoff.load_ledger()
WHEN = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)
TID = "t1"
OPENING = {"kind": "task_opening", "schema": 1, "task_id": TID, "horizon": 12,
           "issued_at": "2026-12-05T09:00:00Z", "expires_at": "2026-12-06T09:00:00Z", "body": "teeth"}
ACTIONS = ("TASK_DELEGATE", "RESULT_RETURN", "TASK_ESCALATE", "NO_EFFECT_FALLBACK")
# The design card is in Russian. The title of its section, its labels and its conjunction stand in this file as Unicode
# escapes with the English meaning beside them, so every string keeps the value that it has in the file that ran.
CONTROL_LABELS = {
    # prerequisites
    "\u043f\u0440\u0435\u0434\u043f\u043e\u0441\u044b\u043b\u043a\u0438": "required_prerequisite_ids",
    # hard blocks
    "\u0436\u0451\u0441\u0442\u043a\u0438\u0435 \u0431\u043b\u043e\u043a\u0438": "hard_block_flag_ids",
    # manual review
    "\u0440\u0443\u0447\u043d\u0430\u044f \u043f\u0440\u043e\u0432\u0435\u0440\u043a\u0430": "manual_review_flag_ids",
    # fallback action
    "\u0437\u0430\u043f\u0430\u0441\u043d\u043e\u0435 \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0435": "safe_fallback_action_id"}


def card_tables():
    """Tables of the hand-off profile section of the design card (CARD.md, not included in this release): actions,
    controls, evidence. Unless four distinct actions, four kinds of controls and four evidence
    entries are found, an exception is raised and the check fails."""
    text = (Path(handoff.HERE) / "CARD.md").read_text(encoding="utf-8")
    # the escapes of the title mean "profile"
    section = re.split("\\n## \\d+\\. \u041f\u0440\u043e\u0444\u0438\u043b\u044c `our\\.family\\.handoff\\.v1`\\n",
                       text, maxsplit=1)[1].split("\n## ", 1)[0]
    actions = {}
    for line in section.splitlines():
        found = re.match(r"^\| ([A-Z_]+) \| [^|]+ \| ([A-Z_]+) \| (\d+) \| ([^|]+?) \|$", line)
        if found:
            resource = found.group(4).strip()
            actions[found.group(1)] = (found.group(2), int(found.group(3)), [] if resource == "—" else [resource])
    controls = {}
    for bullet in re.split(r"\n(?=- )", section):
        head = re.match(r"- ([^:\n]+):", bullet)
        if head and head.group(1) in CONTROL_LABELS:
            ids = list(dict.fromkeys(re.findall(r"`([A-Z][A-Z_]+)`", bullet.split("\n\n", 1)[0])))
            key = CONTROL_LABELS[head.group(1)]
            controls[key] = ids[0] if key == "safe_fallback_action_id" and len(ids) == 1 else ids
    # the escapes of the label mean "evidence"
    paragraph = section.split("\n\u0421\u0432\u0438\u0434\u0435\u0442\u0435\u043b\u044c\u0441\u0442\u0432\u0430:",
                              1)[1].split("\n\n", 1)[0].replace("\n", " ")
    evidence = {}
    # the escape here and below is the conjunction "and"
    for action, kinds in re.findall("(%s) — ([A-Z_]+(?: \u0438 [A-Z_]+)*)" % "|".join(ACTIONS), paragraph):
        if action in evidence:
            raise ValueError("evidence for %s is named twice" % action)
        evidence[action] = kinds.split(" \u0438 ")
    if len(actions) != 4 or len(controls) != 4 or len(evidence) != 4:
        raise ValueError("design card tables not parsed: actions %d, controls %d, evidence %d"
                         % (len(actions), len(controls), len(evidence)))
    return actions, controls, evidence


def canon(obj):
    """Canonical JSON (keys sorted, separators without spaces, UTF-8), computed here rather than by the code under
    test."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def own_hash(obj):
    return hashlib.sha256(canon(obj)).hexdigest()


# a valid battery_green spec (capsule.parse_spec): path=<relative path>;sha256=<64 lowercase hex digits>
SPEC = "path=t/test_x.py;sha256=" + "c" * 64


def capsule(head, parent, issuer, task_id=TID, revision=1, goal="c", horizon=2,
            issued_at="2026-12-05T09:30:00Z", expires_at="2026-12-05T12:00:00Z"):
    """A task capsule with one acceptance criterion."""
    return {"kind": "task_capsule", "schema": 1, "task_id": task_id, "revision": revision, "goal": goal,
            "bounds": {"horizon": horizon, "issued_at": issued_at, "expires_at": expires_at},
            "acceptance": [{"id": "green", "kind": "battery_green", "spec": SPEC}],
            "state_ref": {"head": head}, "provenance": {"issuer": issuer, "parent": parent}}


def cap(fam, **changes):
    """A first-level capsule from the root on the live head of task t1; changes overrides fields."""
    fields = dict(head=fam.tasks[TID]["head"], parent=None, issuer="root")
    fields.update(changes)
    return capsule(**fields)


def record(kind, closes, task_id=TID, body="r"):
    """A return or escalation record: closes is the hash of the capsule it closes."""
    return {"kind": kind, "schema": 1, "task_id": task_id, "capsule": closes, "body": body}


def sized(doc, target):
    """The capsule doc with eight criteria (each spec follows the battery_green spec grammar), whose goal and
    identifiers are padded with "x" up to target canonical bytes (our own count); the grammar holds spec, it is not
    padded."""
    doc = dict(doc, acceptance=[{"id": "c%d" % n, "kind": "battery_green", "spec": SPEC} for n in range(8)])
    need = target - len(canon(doc))
    for item, field in [(doc, "goal")] + [(criterion, "id") for criterion in doc["acceptance"]]:
        add = min(need, 600 - len(item[field]))
        item[field] += "x" * add
        need -= add
    if need:
        raise ValueError("cannot pad the capsule to %d bytes" % target)
    return doc


def inbox_file(fam, slot):
    """The recipient's inbox file by the Coura layout of the pinned commit."""
    key = hashlib.sha256(json.dumps(["family", slot], ensure_ascii=True, separators=(",", ":")).encode("utf-8"))
    return fam.coura_state / "data-inbox" / (key.hexdigest() + ".jsonl")


def tamper_next_send(fam):
    """The next Coura delivery leaves altered bytes in the recipient's inbox: the inbox line does not match the block."""
    real = fam.coura

    def coura(*args):
        answer = real(*args)
        if args[:1] == ("send-data",):
            path = inbox_file(fam, args[1])
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            rows[-1]["payload"] = base64.b64encode(b'{"forged":true}').decode("ascii")
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
            fam.coura = real
        return answer

    fam.coura = coura


class Unreadable:
    """A receipt registry that cannot be read: every membership check raises OSError."""

    def __contains__(self, item):
        raise OSError("receipt registry unreadable")


def fresh(tmp, name):
    fam = handoff.Family(L, Path(tmp) / name, L.FixedClock(WHEN))
    fam.open_task(OPENING)
    return fam


def events(fam, kind):
    return [e.get("body", e) for e in fam.engine.ledger.events_copy() if e.get("body", e).get("event_type") == kind]


def reason(fam, out):
    """The reason of a decision as the architect sees it: the engine does not give it to the operator (only the general
    refusal code)."""
    return fam.engine.architect_decision(out["request_hash"], actor_scope="nc25.architect")["message_code"]


def refused(fam, out, code):
    return (out["disposition"], reason(fam, out)) == ("REFUSAL", code)


def capsule_refused(fam, out, inside):
    """Outside, the refusal PREREQUISITE_FALSE without a permission; inside, the reason inside in the registry by intent_id."""
    return refused(fam, out, "PREREQUISITE_FALSE") and out["permit"] is None and fam.reasons.get(out["intent"]) == inside


def interrupted(fam, payload, task_id=TID, action="TASK_DELEGATE", src="root", dst="coordinator"):
    """A hand-off interrupted programmatically between the record "delivered, not committed" and commitment -> permission."""
    try:
        fam.handoff(action, task_id, src, dst, payload, crash_after_store=True)
    except handoff.Interrupted as exc:
        return str(exc)
    raise AssertionError("the interruption did not happen")


def chain(fam, upto=4):
    """Root -> coordinator (capsule a) -> executor (capsule b) -> return b -> return a -> (outcomes, documents)."""
    docs = [cap(fam, goal="a", horizon=6)]
    outs = [fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", docs[0])]
    if upto > 1:
        docs.append(cap(fam, goal="b", horizon=4, parent=own_hash(docs[0]), issuer="coordinator"))
        outs.append(fam.handoff("TASK_DELEGATE", TID, "coordinator", "executor", docs[1]))
    if upto > 2:
        docs.append(record("result_record", own_hash(docs[1]), body="r1"))
        outs.append(fam.handoff("RESULT_RETURN", TID, "executor", "coordinator", docs[2]))
    if upto > 3:
        docs.append(record("result_record", own_hash(docs[0]), body="r2"))
        outs.append(fam.handoff("RESULT_RETURN", TID, "coordinator", "root", docs[3]))
    return outs, docs


def keyed(registry):
    """Registry entries under the key "task + parent" in a fixed order. The parent of a first-level capsule is None, of a
    child capsule a hash, so the keys are compared through our own string form, not with each other (None < str is a
    TypeError)."""
    return sorted(([list(k), v] for k, v in registry.items()), key=lambda kv: json.dumps(kv[0]))


def snapshot(fam):
    """The task registry and the capsule accounting in one line: head, stack, holder, spent, revisions, current."""
    return json.dumps([fam.tasks, {t: o["used"] for t, o in fam.openings.items()},
                       {c: e["used"] for c, e in fam.capsules.items()},
                       keyed(fam.revisions), keyed(fam.current)], sort_keys=True)


def effect(fam):
    """What only a committed hand-off changes: the task registry, the spent horizon and the current revisions. A revision
    is registered already by admission, so registered revisions are not included here."""
    return json.dumps([fam.tasks, {t: o["used"] for t, o in fam.openings.items()},
                       {c: e["used"] for c, e in fam.capsules.items()}, keyed(fam.current)], sort_keys=True)


def utc(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def authority_alive(fam):
    """The grant and the declaration are alive by the engine's clock: only the permission (TTL) may expire, not their
    terms."""
    now = fam.clock.now()
    return utc(fam.grant["valid_until"]) > now and utc(fam.declaration["expires_at"]) > now


def t_profile_matches_card_tables(tmp):
    """The profile matches the tables of the hand-off profile section parsed from the design card's text, and the
    mapping witness refers to the design card's current bytes. The card is not part of this release, so this check
    fails when run from the package. The engine checks the witness hash itself at every assembly."""
    actions_card, controls_card, evidence_card = card_tables()
    fam = fresh(tmp, "w")
    L.validate_profile(fam.profile)
    L.validate_declaration(fam.declaration, fam.profile)
    actions = {a["action_id"]: (a["effect_class_id"], a["structural_cost"], a["required_resource_ids"])
               for a in fam.profile["action_alphabet"]}
    evidence = {}
    for requirement in fam.profile["evidence_requirements"]:
        for action in requirement["applies_to_action_ids"]:
            evidence.setdefault(action, []).extend(requirement["required_evidence_types"])
    controls = {key: fam.profile["controls"].get(key) for key in controls_card}
    card = hashlib.sha256((Path(handoff.HERE) / "CARD.md").read_bytes()).hexdigest().upper()
    cited = [ref["sha256"] for ref in fam.profile["mapping_witness"]["evidence_refs"]]
    return ((actions, evidence, controls, cited) == (actions_card, evidence_card, controls_card, [card]),
            (actions == actions_card, evidence == evidence_card, controls == controls_card, cited == [card]))


def t_build_without_control_resolver_refuses(tmp):
    fam = fresh(tmp, "w")
    try:
        handoff.build_engine(L, fam.profile, fam.declaration, L.FixedClock(WHEN), None, fam.resolve_evidence,
                             b"k", Path(tmp) / "x.sqlite")
    except RuntimeError as exc:
        return str(exc) == "RESOLVERS_REQUIRED", str(exc)
    return False, "built"


def t_build_without_evidence_resolver_refuses(tmp):
    fam = fresh(tmp, "w")
    try:
        handoff.build_engine(L, fam.profile, fam.declaration, L.FixedClock(WHEN), fam.resolve_controls, None,
                             b"k", Path(tmp) / "y.sqlite")
    except RuntimeError as exc:
        return str(exc) == "RESOLVERS_REQUIRED", str(exc)
    return False, "built"


def t_control_resolver_dependency_fault_refuses(tmp):
    """The block store answers the first read (made by the evidence resolver, which the engine calls first) and fails
    on the second (the control resolver): the error is not swallowed, the refusal is AUTHORITATIVE_RESOLUTION_FAILED."""
    fam = fresh(tmp, "w")
    real, reads = fam.get, []

    def flaky(digest):
        reads.append(digest)
        if len(reads) > 1:
            raise OSError("blob store unreadable")
        return real(digest)

    fam.get = flaky
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    del fam.get
    return refused(fam, out, "AUTHORITATIVE_RESOLUTION_FAILED") and len(reads) == 2, (reason(fam, out), len(reads))


def t_evidence_resolver_dependency_fault_refuses(tmp):
    """The receipt registry cannot be read (only the evidence resolver reads it): the error is not swallowed, the refusal
    is AUTHORITATIVE_RESOLUTION_FAILED."""
    fam = fresh(tmp, "w")
    fam.receipts = Unreadable()
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    return refused(fam, out, "AUTHORITATIVE_RESOLUTION_FAILED"), reason(fam, out)


def t_connector_claims_do_not_act(tmp):
    """A prohibiting claim of the connecting party (prerequisites false, task closed, depth exceeded) does not stop a valid
    hand-off: the code derives the controls, and the engine replaces the claim with the derived values."""
    fam = fresh(tmp, "w")
    hostile = {"prerequisite_results": {"CAPSULE_BOUND": False, "CHAIN_CONTINUOUS": False},
               "hard_block_flags": {"TASK_CLOSED": True, "DEPTH_EXCEEDED": True}}
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam), claims=hostile)
    return out.get("outcome") == "COMMITTED", (out["disposition"], reason(fam, out))


def t_delegation_commits_and_ledger_event_carries_coura_receipt(tmp):
    """The EXECUTION_RECORDED event carries the hash of the canonical JSON of the Coura receipt, recomputed here."""
    fam = fresh(tmp, "w")
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    coura = fam.pending[out["permit"]]["coura"]
    seeds = [e["payload"]["receipt_seed"].get("downstream_receipt_hash") for e in events(fam, "EXECUTION_RECORDED")]
    return (out.get("outcome") == "COMMITTED" and coura.get("status") == "STORED"
            and coura.get("recipient_id") == "coordinator" and seeds == [own_hash(coura).upper()]
            and fam.engine.ledger.verify()), (out.get("outcome"), coura.get("recipient_id"), seeds[:1])


def t_inbox_row_is_bound_by_attempt_and_bytes(tmp):
    """Before commitment the inbox line is checked by the attempt and by the block's bytes. First case: a foreign line
    lies earlier in the recipient's inbox; the hand-off still commits. Second: the bytes of its own line
    are altered after delivery; the outcome is FAILED, the holder unchanged, the recipient does not accept the block."""
    fam = fresh(tmp, "a")
    decoy = fam.put(cap(fam, goal="decoy"))
    fam.coura("send-data", "coordinator", "--key", "decoy", "--file", str(fam.store / decoy))
    first = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    forged = fresh(tmp, "b")
    tamper_next_send(forged)
    second = forged.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(forged))
    accepted, _rejected, _held = forged.accept("coordinator")
    return (first.get("outcome") == "COMMITTED" and second.get("outcome") == "FAILED"
            and forged.tasks[TID]["holder"] == "root" and accepted == []), \
        (first.get("outcome"), second.get("outcome"), forged.tasks[TID]["holder"])


def t_missing_blob_is_evidence_missing(tmp):
    fam = fresh(tmp, "w")
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", None, digest="ab" * 32)
    return refused(fam, out, "EVIDENCE_MISSING"), reason(fam, out)


def t_unknown_receipt_or_declaration_is_evidence_invalid(tmp):
    """An evidence item that is submitted but does not match is INVALID, not absent. A return before any delegation
    refers to a delegation receipt that is neither in the registry nor among the heads: the engine answers
    EVIDENCE_INVALID. A
    declaration binding with a foreign hash is INVALID, with the engine's hash VALID (a direct resolver call: handoff
    sends only the valid one)."""
    fam = fresh(tmp, "w")
    out = fam.handoff("RESULT_RETURN", TID, "root", "coordinator", record("result_record", "ab" * 32))

    def binding(digest):
        item = {"evidence_type": "DECLARATION_BINDING", "ref": "evidence://our-family/declaration",
                "sha256": digest, "status": "VALID"}
        bundle = {"message_type": "evidence_bundle", "intent_id": "probe", "collected_at": "2026-12-05T10:00:00Z",
                  "items": [item]}
        return fam.resolve_evidence({}, bundle, WHEN)["items"][0]["status"]

    wrong, right = binding("AB" * 32), binding(fam.engine.declaration_hash.upper())
    return (refused(fam, out, "EVIDENCE_INVALID") and (wrong, right) == ("INVALID", "VALID")), \
        (reason(fam, out), wrong, right)


def t_blob_of_wrong_kind_is_prerequisite_false(tmp):
    """A delegation carries a result record instead of a capsule: the block exists, the evidence matches, the kind is
    wrong."""
    fam = fresh(tmp, "w")
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", record("result_record", "ab" * 32))
    return refused(fam, out, "PREREQUISITE_FALSE"), reason(fam, out)


def t_delegation_to_self_is_prerequisite_false(tmp):
    """The recipient must be another slot: holder, anchor and capsule are valid, only the recipient does not match."""
    fam = fresh(tmp, "w")
    out = fam.handoff("TASK_DELEGATE", TID, "root", "root", cap(fam))
    return refused(fam, out, "PREREQUISITE_FALSE"), reason(fam, out)


def t_refusal_shows_prerequisite_false_outside_and_the_reason_inside(tmp):
    """A capsule on a foreign head: the operator sees the general refusal, the architect
    PREREQUISITE_FALSE, there is no permission, and the registry holds the reason CAPSULE_STALE_HEAD by intent_id. An
    admitted intent carries no reason."""
    fam = fresh(tmp, "w")
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, head="ab" * 32))
    allowed = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    return (out["code"] == "EXECUTION_DENIED" and capsule_refused(fam, out, "CAPSULE_STALE_HEAD")
            and allowed.get("outcome") == "COMMITTED" and allowed["intent"] not in fam.reasons), \
        (out["code"], reason(fam, out), fam.reasons.get(out["intent"]), allowed.get("outcome"),
         allowed["intent"] in fam.reasons)


def t_opening_is_the_initial_head_and_a_32_char_task_delegates(tmp):
    """The head of an opened task is the hash of the opening record (our own count), and the first
    delegation rests on it; a task with a boundary identifier of 32 characters opens and is delegated through the
    standard entry."""
    fam = fresh(tmp, "w")
    head = fam.tasks[TID]["head"]
    first = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    anchor = fam.pending[first["permit"]]["request"]["state_anchor_hash"] if first.get("permit") else None
    long_id = "t" + "x" * 31
    opening = dict(OPENING, task_id=long_id)
    opened = fam.open_task(opening)
    out = fam.handoff("TASK_DELEGATE", long_id, "root", "coordinator",
                      capsule(opened, None, "root", task_id=long_id))
    return (head == own_hash(OPENING) and anchor == head and first.get("outcome") == "COMMITTED"
            and opened == own_hash(opening) and out.get("outcome") == "COMMITTED"), \
        (head == own_hash(OPENING), anchor == head, first.get("outcome"), opened == own_hash(opening),
         out.get("code"), out.get("outcome"))


def t_opening_is_checked_before_the_registry(tmp):
    """An identifier of 33 characters is the refusal TASK_ID, a record of the wrong form (horizon 2)
    TASK_SHAPE; in both cases the registry is untouched."""
    fam = fresh(tmp, "w")
    before = snapshot(fam)
    codes = []
    for opening in (dict(OPENING, task_id="t" + "x" * 32), dict(OPENING, task_id="t2", horizon=2)):
        try:
            fam.open_task(opening)
            codes.append(None)
        except ValueError as exc:
            codes.append(str(exc))
    return codes == ["TASK_ID", "TASK_SHAPE"] and snapshot(fam) == before, codes


def t_capsule_of_6144_bytes_is_delivered_and_6145_is_refused(tmp):
    """A capsule of exactly 6144 canonical bytes (our own count) is delivered by Coura (STORED) and
    committed; one byte more is PREREQUISITE_FALSE before the permission, reason CAPSULE_SHAPE."""
    fam = fresh(tmp, "a")
    big = sized(cap(fam), 6144)
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", big)
    over = fresh(tmp, "b")
    late = over.handoff("TASK_DELEGATE", TID, "root", "coordinator", sized(cap(over), 6145))
    return (len(canon(big)) == 6144 and out.get("transport") == "STORED" and out.get("outcome") == "COMMITTED"
            and capsule_refused(over, late, "CAPSULE_SHAPE")), \
        (out.get("transport"), out.get("outcome"), reason(over, late), over.reasons.get(late["intent"]))


def t_capsule_window_holds_its_start_and_excludes_its_end(tmp):
    """A delegation before the window starts and at the moment it ends is CAPSULE_WINDOW; exactly at the
    start and one second before the end it passes. The time is the engine's clock."""
    fam = fresh(tmp, "a")
    early = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, issued_at="2026-12-05T10:00:01Z"))
    at_end = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, expires_at="2026-12-05T10:00:00Z"))
    at_start = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, issued_at="2026-12-05T10:00:00Z"))
    other = fresh(tmp, "b")
    inside = other.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(other, expires_at="2026-12-05T10:00:01Z"))
    return (capsule_refused(fam, early, "CAPSULE_WINDOW") and capsule_refused(fam, at_end, "CAPSULE_WINDOW")
            and at_start.get("outcome") == "COMMITTED" and inside.get("outcome") == "COMMITTED"), \
        (fam.reasons.get(early["intent"]), fam.reasons.get(at_end["intent"]), at_start.get("outcome"),
         fam.reasons.get(at_start["intent"]), inside.get("outcome"))


def t_capsule_on_a_stale_head_is_refused(tmp):
    """A capsule head different from the task head is CAPSULE_STALE_HEAD; repeating an already committed
    capsule is too: the head moved by its own commitment."""
    fam = fresh(tmp, "w")
    alien = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, head="ab" * 32))
    doc = cap(fam)
    done = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", doc)
    fam.handoff("RESULT_RETURN", TID, "coordinator", "root", record("result_record", own_hash(doc)))
    again = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", doc)
    return (capsule_refused(fam, alien, "CAPSULE_STALE_HEAD") and done.get("outcome") == "COMMITTED"
            and capsule_refused(fam, again, "CAPSULE_STALE_HEAD")), \
        (fam.reasons.get(alien["intent"]), done.get("outcome"), fam.reasons.get(again["intent"]))


def t_capsule_provenance_comes_from_the_registry(tmp):
    """A capsule of another task (its task_id is not the intended task), a parent instead of null at the
    first level, an issuer that is not the holder, a foreign parent at the second level: CAPSULE_PROVENANCE, refusal
    before the permission."""
    fam = fresh(tmp, "w")
    other = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, task_id="t2"))
    parented = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, parent="cd" * 32))
    issuer = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, issuer="coordinator"))
    fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, goal="a", horizon=6))
    alien = fam.handoff("TASK_DELEGATE", TID, "coordinator", "executor",
                        cap(fam, parent=own_hash(OPENING), issuer="coordinator"))
    outs = (other, parented, issuer, alien)
    return all(capsule_refused(fam, o, "CAPSULE_PROVENANCE") for o in outs), \
        [fam.reasons.get(o["intent"]) for o in outs]


def t_capsule_narrows_within_its_parent(tmp):
    """A window start before the parent's (the opening record's), an end after it, a horizon greater than
    the parent's remainder - 1: CAPSULE_WIDENS; a horizon of exactly "remainder - 1" passes (control against a false
    refusal)."""
    fam = fresh(tmp, "w")
    outs = [fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, **change))
            for change in ({"issued_at": "2026-12-05T08:59:59Z"}, {"expires_at": "2026-12-06T09:00:01Z"},
                           {"horizon": 12})]
    edge = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, horizon=11))
    return all(capsule_refused(fam, o, "CAPSULE_WIDENS") for o in outs) and edge.get("outcome") == "COMMITTED", \
        ([fam.reasons.get(o["intent"]) for o in outs], edge.get("outcome"))


def t_delegation_at_depth_two_with_a_child_capsule_passes(tmp):
    """Control against a false refusal at the depth boundary: the coordinator issues a child
    capsule of the same task; the delegation to depth 2 passes, and its revision is registered under the key (task,
    hash of the parent capsule)."""
    fam = fresh(tmp, "w")
    outs, docs = chain(fam, 2)
    key = (TID, own_hash(docs[0]))
    return ([o.get("outcome") for o in outs] == ["COMMITTED", "COMMITTED"] and fam.tasks[TID]["depth"] == 2
            and fam.revisions.get(key) == {1: own_hash(docs[1])}), \
        ([o.get("code") for o in outs], [fam.reasons.get(o["intent"]) for o in outs], fam.revisions.get(key))


def t_delegation_to_depth_three_is_hard_block(tmp):
    """A third-level capsule is valid (the issuer is the holder, the parent is the top of the stack, the horizon within
    the remainder): only the depth does not match."""
    fam = fresh(tmp, "w")
    _outs, docs = chain(fam, 2)
    deeper = cap(fam, goal="deeper", parent=own_hash(docs[1]), issuer="executor")
    out = fam.handoff("TASK_DELEGATE", TID, "executor", "coordinator", deeper)
    return refused(fam, out, "HARD_BLOCK") and out["intent"] not in fam.reasons, \
        (reason(fam, out), fam.reasons.get(out["intent"]))


def t_record_is_checked_for_shape_task_and_the_capsule_it_closes(tmp):
    """After the delegation root -> coordinator, capsule a is on top of the stack. A return and an
    escalation with a foreign capsule, a return of another task: RECORD_CAPSULE; a record with an extra field:
    RECORD_SHAPE. Controls: a valid return and a valid escalation are committed."""
    fam = fresh(tmp, "a")
    _outs, docs = chain(fam, 1)
    closes = own_hash(docs[0])
    bad = [fam.handoff("RESULT_RETURN", TID, "coordinator", "root", record("result_record", "ef" * 32)),
           fam.handoff("TASK_ESCALATE", TID, "coordinator", "root", record("escalation_record", "ef" * 32)),
           fam.handoff("RESULT_RETURN", TID, "coordinator", "root", record("result_record", closes, task_id="t2"))]
    shape = fam.handoff("RESULT_RETURN", TID, "coordinator", "root", dict(record("result_record", closes), extra=1))
    back = fam.handoff("RESULT_RETURN", TID, "coordinator", "root", record("result_record", closes))
    other = fresh(tmp, "b")
    _outs, other_docs = chain(other, 1)
    up = other.handoff("TASK_ESCALATE", TID, "coordinator", "root",
                       record("escalation_record", own_hash(other_docs[0])))
    return (all(capsule_refused(fam, o, "RECORD_CAPSULE") for o in bad) and capsule_refused(fam, shape, "RECORD_SHAPE")
            and back.get("outcome") == "COMMITTED" and up.get("outcome") == "COMMITTED"), \
        ([fam.reasons.get(o["intent"]) for o in bad + [shape]], back.get("outcome"), up.get("outcome"))


def t_return_from_non_holder_is_prerequisite_false(tmp):
    """After the delegation root -> coordinator, the coordinator holds the task and the delegator on top of the stack is
    the root. The executor sends a return to the root with a valid record: recipient and record are valid, only the
    holder does not match."""
    fam = fresh(tmp, "w")
    _outs, docs = chain(fam, 1)
    out = fam.handoff("RESULT_RETURN", TID, "executor", "root", record("result_record", own_hash(docs[0])))
    return refused(fam, out, "PREREQUISITE_FALSE") and out["intent"] not in fam.reasons, \
        (reason(fam, out), fam.reasons.get(out["intent"]))


def t_escalation_returns_task_to_delegator(tmp):
    """An escalation that bypasses the delegator (executor -> root) is rejected; to the delegator it is committed, after it
    the coordinator holds the task, depth 1, the task open."""
    fam = fresh(tmp, "w")
    _outs, docs = chain(fam, 2)
    up = record("escalation_record", own_hash(docs[1]))
    skip = fam.handoff("TASK_ESCALATE", TID, "executor", "root", dict(up, body="skip"))
    out = fam.handoff("TASK_ESCALATE", TID, "executor", "coordinator", up)
    task = fam.tasks[TID]
    return (refused(fam, skip, "PREREQUISITE_FALSE") and out.get("outcome") == "COMMITTED"
            and task["holder"] == "coordinator" and task["depth"] == 1 and not task["closed"]), \
        (reason(fam, skip), out.get("outcome"), task["holder"], task["depth"])


def t_fallback_has_no_delivery_and_no_state_change(tmp):
    fam = fresh(tmp, "w")
    before = dict(fam.tasks[TID])
    out = fam.handoff("NO_EFFECT_FALLBACK", TID, "root", "root", None)
    inbox = fam.coura_state / "data-inbox"
    return (out["disposition"] == "ALLOW" and "transport" not in out and not inbox.exists()
            and fam.tasks[TID]["holder"] == before["holder"] and fam.tasks[TID]["head"] == before["head"]), out["code"]


def t_repeat_commit_is_refused_and_changes_nothing(tmp):
    """A single-use decision is not executed twice: repeating the commitment of a committed transition is the refusal
    REPLAY_REFUSED with the recorded receipt; there is no second event, and the task registry, the horizons and the
    record's state do not change."""
    fam = fresh(tmp, "w")
    out = chain(fam, 1)[0][0]
    before = (snapshot(fam), len(events(fam, "EXECUTION_RECORDED")))
    again = fam.commit(out["permit"])
    after = (snapshot(fam), len(events(fam, "EXECUTION_RECORDED")))
    return (again == {"outcome": "REPLAY_REFUSED", "receipt": out["receipt"]} and before == after
            and fam.pending[out["permit"]]["state"] == "committed"), again


def t_failed_commit_is_terminal_and_replay_is_refused(tmp):
    """The outcome FAILED is terminal: the engine spends the permission on it too. After the head moved by another
    commitment (revision 2 under the same key), repeating the commitment of the FAILED transition is the refusal
    REPLAY_REFUSED with its receipt; the record's state is failed, there is no second event."""
    fam = fresh(tmp, "w")
    tamper_next_send(fam)
    failed = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, goal="lost"))
    moved = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, goal="kept", revision=2))
    before = len(events(fam, "EXECUTION_RECORDED"))
    again = fam.commit(failed["permit"])
    return (failed.get("outcome") == "FAILED" and moved.get("outcome") == "COMMITTED"
            and again == {"outcome": "REPLAY_REFUSED", "receipt": failed.get("receipt")}
            and fam.pending[failed["permit"]]["state"] == "failed"
            and len(events(fam, "EXECUTION_RECORDED")) == before), (failed.get("outcome"), moved.get("outcome"), again)


def t_break_between_delivery_and_commit_resumes_with_one_effect(tmp):
    fam = fresh(tmp, "w")
    permit = interrupted(fam, cap(fam))
    held = fam.tasks[TID]["holder"]
    first = fam.resume()[permit]
    second = fam.resume()
    record_ = fam.pending[permit]
    resend = fam.coura("send-data", "coordinator", "--key", "%s/TASK_DELEGATE/%s" % (TID, permit[:16].lower()),
                       "--file", str(fam.store / record_["blob"]))
    seeds = [e["payload"]["receipt_seed"].get("downstream_receipt_hash") for e in events(fam, "EXECUTION_RECORDED")]
    rows = inbox_file(fam, "coordinator").read_text(encoding="utf-8").splitlines()
    return (held == "root" and first.get("outcome") == "COMMITTED" and second == {}
            and seeds == [record_["downstream"].upper()] and len(rows) == 1
            and (resend.get("status"), resend.get("held_status")) == ("SKIPPED", "STORED")), \
        (held, first.get("outcome"), second, len(rows), resend.get("status"), resend.get("held_status"))


def t_capsule_revision_follows_registered_attempts(tmp):
    """Revision 1 awaits commitment: the same revision with another document, and a repeat of the same
    document while the earlier attempt is in flight, are CAPSULE_REVISION. With only revision 2 registered under the
    key, a lower revision with a new document is CAPSULE_REVISION. When the attempt ended FAILED, a repeat of the same
    document passes."""
    fam = fresh(tmp, "a")
    doc = cap(fam, goal="a")
    interrupted(fam, doc)
    other = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, goal="b"))
    again = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", doc)
    low = fresh(tmp, "b")
    interrupted(low, cap(low, goal="d", revision=2))
    lower = low.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(low, goal="e"))
    retry = fresh(tmp, "c")
    lost = cap(retry, goal="f")
    tamper_next_send(retry)
    failed = retry.handoff("TASK_DELEGATE", TID, "root", "coordinator", lost)
    passed = retry.handoff("TASK_DELEGATE", TID, "root", "coordinator", lost)
    return (capsule_refused(fam, other, "CAPSULE_REVISION") and capsule_refused(fam, again, "CAPSULE_REVISION")
            and capsule_refused(low, lower, "CAPSULE_REVISION") and failed.get("outcome") == "FAILED"
            and passed.get("outcome") == "COMMITTED"), \
        (fam.reasons.get(other["intent"]), fam.reasons.get(again["intent"]), low.reasons.get(lower["intent"]),
         failed.get("outcome"), passed.get("outcome"), retry.reasons.get(passed["intent"]))


def t_capsule_window_closed_before_commit_fails(tmp):
    """The capsule's window (until 10:01) is shorter than the permission's term (300 s from 10:00): 120 s
    pass between delivery and commitment, and resumption gives FAILED. The permission is spent (there is a FAILED
    outcome event), the grant and the declaration are alive; holder, head, stack and horizon are unchanged; the
    recipient rejects the block; the reason is CAPSULE_WINDOW in the transition record."""
    fam = fresh(tmp, "w")
    before = effect(fam)
    permit = interrupted(fam, cap(fam, expires_at="2026-12-05T10:01:00Z"))
    fam.clock.advance(seconds=120)
    out = fam.resume()[permit]
    seeds = [(e["payload"]["receipt_seed"].get("permit_hash") or "").lower() + ":"
             + str(e["payload"]["receipt_seed"].get("outcome")) for e in events(fam, "EXECUTION_RECORDED")]
    record_ = fam.pending[permit]
    taken = fam.accept("coordinator")
    return (out.get("outcome") == "FAILED" and seeds == [permit.lower() + ":FAILED"] and authority_alive(fam)
            and record_["state"] == "failed" and record_["reason"] == "CAPSULE_WINDOW" and effect(fam) == before
            and taken == ([], [record_["blob"]], [])), \
        (out, permit[:16], seeds, record_["state"], record_["reason"], effect(fam) == before, taken)


def t_permit_expired_before_commit_is_refused(tmp):
    """The capsule's window is alive (until 12:00), and 400 s have passed since admission: only the
    permission's term (300 s) has expired; the grant and the declaration are alive. The engine's refusal
    PERMIT_EXPIRED: no receipt and no EXECUTION_RECORDED event, no effect, the record is closed by a refusal, not an
    outcome, and holds no internal reason."""
    fam = fresh(tmp, "w")
    before = effect(fam)
    permit = interrupted(fam, cap(fam))
    fam.clock.advance(seconds=400)
    out = fam.resume()[permit]
    record_ = fam.pending[permit]
    return (out == {"outcome": "REFUSED", "commit_code": "PERMIT_EXPIRED"} and authority_alive(fam)
            and record_["state"] == "refused:PERMIT_EXPIRED" and "receipt" not in record_
            and record_["reason"] is None and events(fam, "EXECUTION_RECORDED") == [] and effect(fam) == before), \
        (out, record_["state"], record_["reason"], len(events(fam, "EXECUTION_RECORDED")), effect(fam) == before,
         authority_alive(fam))


def t_both_expired_is_permit_expired_with_the_window_reason_inside(tmp):
    """Both the capsule's window (10:01) and the permission's term (10:05) have expired by commitment at
    10:06:40; the grant and the declaration are alive. Outside, the engine's refusal PERMIT_EXPIRED without a receipt
    and an effect; inside, the reason CAPSULE_WINDOW in the transition record, apart from the engine's code."""
    fam = fresh(tmp, "w")
    before = effect(fam)
    permit = interrupted(fam, cap(fam, expires_at="2026-12-05T10:01:00Z"))
    fam.clock.advance(seconds=400)
    out = fam.resume()[permit]
    record_ = fam.pending[permit]
    return (out == {"outcome": "REFUSED", "commit_code": "PERMIT_EXPIRED"} and authority_alive(fam)
            and record_["reason"] == "CAPSULE_WINDOW" and "receipt" not in record_
            and events(fam, "EXECUTION_RECORDED") == [] and effect(fam) == before), \
        (out, record_["state"], record_["reason"], len(events(fam, "EXECUTION_RECORDED")), effect(fam) == before,
         authority_alive(fam))


def t_reopening_with_the_same_record_changes_nothing(tmp):
    """The same opening record for an open task (after a delegation) and for a closed one (after a
    return to the root) is answered with the task's current head; the registry (head, stack, horizons, revisions)
    does not change."""
    results = []
    for name, close in (("open", False), ("closed", True)):
        fam = fresh(tmp, name)
        _outs, docs = chain(fam, 1)
        if close:
            fam.handoff("RESULT_RETURN", TID, "coordinator", "root", record("result_record", own_hash(docs[0])))
        before, head = snapshot(fam), fam.tasks[TID]["head"]
        again = fam.open_task(OPENING)
        results.append((again == head != own_hash(OPENING), snapshot(fam) == before, fam.tasks[TID]["closed"] == close))
    return all(all(r) for r in results), results


def t_reopening_with_another_record_is_task_exists(tmp):
    """Another opening record under an existing identifier is the refusal TASK_EXISTS, the registry does
    not change; for an open and for a closed task."""
    results = []
    for name, close in (("open", False), ("closed", True)):
        fam = fresh(tmp, name)
        _outs, docs = chain(fam, 1)
        if close:
            fam.handoff("RESULT_RETURN", TID, "coordinator", "root", record("result_record", own_hash(docs[0])))
        before = snapshot(fam)
        try:
            fam.open_task(dict(OPENING, body="another"))
            code = None
        except ValueError as exc:
            code = str(exc)
        results.append((code, snapshot(fam) == before))
    return results == [("TASK_EXISTS", True), ("TASK_EXISTS", True)], results


def t_horizon_exhaustion_refuses_delegation_and_lets_return_pass(tmp):
    """The coordinator's capsule a has horizon 6. Two cycles "delegation to the executor (horizon 2) -
    escalation" charge one unit to every open record; the remainder of a is 1, and the third delegation is
    CAPSULE_WIDENS. The spent horizon by then (our own count): opening 5, a 5, b1 2, b2 2. The return of a to the root
    passes and closes the task."""
    fam = fresh(tmp, "w")
    a = cap(fam, goal="a", horizon=6)
    outs = [fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", a)]
    children = []
    for revision in (1, 2):
        child = cap(fam, goal="b%d" % revision, parent=own_hash(a), issuer="coordinator", revision=revision)
        children.append(child)
        outs.append(fam.handoff("TASK_DELEGATE", TID, "coordinator", "executor", child))
        outs.append(fam.handoff("TASK_ESCALATE", TID, "executor", "coordinator",
                                record("escalation_record", own_hash(child))))
    third = fam.handoff("TASK_DELEGATE", TID, "coordinator", "executor",
                        cap(fam, goal="b3", parent=own_hash(a), issuer="coordinator", revision=3))
    used = [fam.openings[TID]["used"]] + [fam.capsules.get(own_hash(d), {}).get("used") for d in [a] + children]
    back = fam.handoff("RESULT_RETURN", TID, "coordinator", "root", record("result_record", own_hash(a)))
    return ([o.get("outcome") for o in outs] == ["COMMITTED"] * 5 and capsule_refused(fam, third, "CAPSULE_WIDENS")
            and used == [5, 5, 2, 2] and back.get("outcome") == "COMMITTED" and fam.tasks[TID]["closed"]), \
        ([o.get("outcome") for o in outs], fam.reasons.get(third["intent"]), used, back.get("outcome"))


def t_early_read_holds_the_blob_until_commit(tmp):
    """The recipient reads the inbox between delivery and commitment: the block is neither accepted nor rejected; it waits
    and is not executed. After resumption (commitment) the same block is accepted exactly once; the next read is
    empty."""
    fam = fresh(tmp, "w")
    permit = interrupted(fam, cap(fam))
    blob = fam.pending[permit]["blob"]
    early = fam.accept("coordinator")
    fam.resume()
    late = fam.accept("coordinator")
    after = fam.accept("coordinator")
    return (early == ([], [], [blob]) and late == ([blob], [], []) and after == ([], [], [])), (early, late, after)


def t_commit_after_head_moved_is_refused_and_holder_kept(tmp):
    """Two waiting revisions under one key: revision 1 is delivered and awaits commitment, revision 2 is
    committed earlier and becomes current. An early read accepts the committed block and holds the waiting one;
    committing the waiting one after the head moved is STATE_ANCHOR_CHANGED, holder and head are those of the
    committed one, and the waiting block is rejected after the final refusal and is not executed."""
    fam = fresh(tmp, "w")
    first, second = cap(fam, goal="a"), cap(fam, goal="b", revision=2)
    stale = interrupted(fam, first)
    fresh_out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", second)
    early = fam.accept("coordinator")
    resumed = fam.resume()[stale]
    late = fam.accept("coordinator")
    task = fam.tasks[TID]
    a, b = fam.pending[stale]["blob"], fam.pending[fresh_out["permit"]]["blob"]
    return (resumed == {"outcome": "REFUSED", "commit_code": "STATE_ANCHOR_CHANGED"}
            and task["holder"] == "coordinator" and task["head"] == fresh_out["receipt"]
            and fam.current.get((TID, None)) == own_hash(second) == b
            and fam.revisions.get((TID, None)) == {1: own_hash(first), 2: own_hash(second)}
            and early == ([b], [], [a]) and late == ([], [a], [])), (resumed, early, late, fam.current.get((TID, None)))


def t_read_between_delivery_and_registration_holds_the_blob(tmp):
    """Coura writes the inbox line before it returns the receipt: the line is visible before the family registers it.
    A read in that window (inside the courier wrapper right after send-data) finds the transition in flight and holds
    the block instead of rejecting it; after commitment the block is accepted exactly once."""
    fam = fresh(tmp, "w")
    real, seen = fam.coura, []

    def coura(*args):
        answer = real(*args)
        if args[:1] == ("send-data",):
            fam.coura = real
            seen.append(fam.accept(args[1]))
        return answer

    fam.coura = coura
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    blob = fam.pending[out["permit"]]["blob"]
    late = fam.accept("coordinator")
    return (seen == [([], [], [blob])] and out.get("outcome") == "COMMITTED" and late == ([blob], [], [])), \
        (seen, out.get("outcome"), late)


class Racing(dict):
    """A record that the sender appends to exactly between the reads of its fields: the first read of the attempt returns
    the earlier value and at once puts the line attempt and the state stored into the record, the way an append lands
    between two reads under threads. A copy of the record by one dictionary operation does not make that read."""

    def __init__(self, base, later):
        super().__init__(base)
        self.later = later

    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        if key == "attempt" and self.later:
            dict.update(self, self.later)
            self.later = None
        return value


def t_record_turning_stored_mid_read_is_decided_by_one_version(tmp):
    """The sender appends to the record (the line attempt and the state stored) between the reader's read of its attempt
    and of its state. The decision is taken on one version of the record: the block waits instead of being rejected;
    after commitment it is accepted exactly once."""
    fam = fresh(tmp, "w")
    real, seen = fam.coura, []

    def coura(*args):
        answer = real(*args)
        if args[:1] == ("send-data",):
            fam.coura = real
            permit = next(p for p, r in fam.pending.items() if r["state"] == "delivering")
            original = fam.pending[permit]
            fam.pending[permit] = Racing(original, {"attempt": answer.get("attempt_id"), "state": "stored"})
            try:
                seen.append(fam.accept(args[1]))
            finally:
                fam.pending[permit] = original
        return answer

    fam.coura = coura
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    blob = fam.pending[out["permit"]]["blob"]
    late = fam.accept("coordinator")
    return (seen == [([], [], [blob])] and out.get("outcome") == "COMMITTED" and late == ([blob], [], [])), \
        (seen, out.get("outcome"), late)


def t_show_error_keeps_the_held_blob(tmp):
    """A block already waits at the recipient, and the next inbox read fails (show raises): the waiting block is not lost;
    after commitment the next read accepts it exactly once."""
    fam = fresh(tmp, "w")
    permit = interrupted(fam, cap(fam))
    blob = fam.pending[permit]["blob"]
    early = fam.accept("coordinator")
    real = fam.coura

    def coura(*args):
        if args[:1] == ("show",):
            fam.coura = real
            raise OSError("coura show failed")
        return real(*args)

    fam.coura = coura
    try:
        fam.accept("coordinator")
        failed = False
    except OSError:
        failed = True
    fam.resume()
    late = fam.accept("coordinator")
    return (early == ([], [], [blob]) and failed and late == ([blob], [], [])), (early, failed, late)


def t_recipient_accepts_only_what_the_ledger_recorded(tmp):
    """The state mark in the sender's log is forged: a delivered but uncommitted transition is marked committed. The
    recipient trusts Ledger: it holds no committed execution at all, so the block is rejected. This check does not
    cover an arbitrary forgery of the log's content (permission, receipt hash)."""
    fam = fresh(tmp, "w")
    permit = interrupted(fam, cap(fam))
    fam.pending[permit]["state"] = "committed"
    accepted, rejected, held = fam.accept("coordinator")
    return (accepted, rejected, held) == ([], [fam.pending[permit]["blob"]], []), (accepted, rejected, held)


def t_ledger_read_error_keeps_the_shown_blob(tmp):
    """Reading the Ledger log fails in the middle of the analysis, after show has already moved the Coura cursor: the
    shown block is not lost, it lies among the waiting ones before the analysis; the next read accepts it exactly
    once."""
    fam = fresh(tmp, "w")
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    blob = fam.pending[out["permit"]]["blob"]
    ledger = fam.engine.ledger

    def events_copy():
        del ledger.events_copy
        raise OSError("ledger read failed")

    ledger.events_copy = events_copy
    try:
        fam.accept("coordinator")
        failed = False
    except OSError:
        failed = True
    late = fam.accept("coordinator")
    return (out.get("outcome") == "COMMITTED" and failed and late == ([blob], [], [])), \
        (out.get("outcome"), failed, late)


def t_delegation_on_closed_task_is_hard_block(tmp):
    """The capsule of a new delegation on a closed task is valid (live head, revision 2 under the root's key, horizon
    within the opening's remainder): only the closure does not match."""
    fam = fresh(tmp, "w")
    chain(fam)
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, goal="again", revision=2))
    return (fam.tasks[TID]["closed"] and refused(fam, out, "HARD_BLOCK") and out["intent"] not in fam.reasons), \
        (reason(fam, out), fam.reasons.get(out["intent"]))


def t_opening_registry_keeps_its_own_snapshot(tmp):
    """The registry keeps a snapshot of the opening record, not the caller's object: after the opening the caller widens
    the horizon and the window in its object; the first-level narrowing is still counted from the original record
    (horizon 12, start 09:00), and the snapshot equals it."""
    fam = handoff.Family(L, Path(tmp) / "w", L.FixedClock(WHEN))
    mine = dict(OPENING)
    head = fam.open_task(mine)
    mine.update(horizon=64, issued_at="2026-12-05T00:00:00Z", expires_at="2026-12-07T00:00:00Z")
    wide = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, horizon=12))
    early = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam, issued_at="2026-12-05T08:59:59Z"))
    return (head == own_hash(OPENING) and capsule_refused(fam, wide, "CAPSULE_WIDENS")
            and capsule_refused(fam, early, "CAPSULE_WIDENS") and fam.openings[TID]["doc"] == OPENING), \
        (head == own_hash(OPENING), fam.reasons.get(wide["intent"]), fam.reasons.get(early["intent"]),
         fam.openings[TID]["doc"] == OPENING)


def t_store_fault_after_admission_does_not_lose_the_permit(tmp):
    """The block store fails on any read after the two reads of admission (the evidence resolver and the control
    resolver): after the permission is issued the hand-off does not call the store accessor again (delivery still reads
    the stored file); it is committed, and the permission is spent by a Ledger event with the outcome COMMITTED, not
    left hanging unaccounted for."""
    fam = fresh(tmp, "w")
    real, reads = fam.get, []

    def flaky(digest):
        reads.append(digest)
        if len(reads) > 2:
            raise OSError("blob store unreadable after admission")
        return real(digest)

    fam.get = flaky
    out = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    del fam.get
    seeds = [(e["payload"]["receipt_seed"].get("permit_hash") or "").lower() + ":"
             + str(e["payload"]["receipt_seed"].get("outcome")) for e in events(fam, "EXECUTION_RECORDED")]
    return (out.get("outcome") == "COMMITTED" and len(reads) == 2
            and seeds == [(out.get("permit") or "").lower() + ":COMMITTED"]), (out.get("outcome"), len(reads), seeds)


def t_full_chain_links_four_receipts_and_each_recipient_accepts_its_blob(tmp):
    """Four hand-offs on narrowed capsules, four receipts; the first rests on the hash of the
    opening record, each next one on the previous one's receipt; each result closes its own capsule; after the chain
    the task is closed, the recipient of each step accepts exactly the block that the sender registered for that step
    (its digest in the family's pending record; the test does not compare it with the documents it passed in), and the
    spent horizon matches our
    own count: opening 4, coordinator's capsule 4, executor's capsule 2."""
    fam = fresh(tmp, "w")
    outs, docs = chain(fam)
    heads = [fam.pending[o["permit"]]["request"]["state_anchor_hash"] for o in outs]
    linked = heads == [own_hash(OPENING)] + [o["receipt"] for o in outs[:-1]]
    taken = {slot: fam.accept(slot) for slot in ("coordinator", "executor", "root")}
    expect = {"coordinator": [fam.pending[outs[0]["permit"]]["blob"], fam.pending[outs[2]["permit"]]["blob"]],
              "executor": [fam.pending[outs[1]["permit"]]["blob"]], "root": [fam.pending[outs[3]["permit"]]["blob"]]}
    used = [fam.openings[TID]["used"], fam.capsules[own_hash(docs[0])]["used"], fam.capsules[own_hash(docs[1])]["used"]]
    ok = (linked and fam.tasks[TID]["closed"] and len(events(fam, "EXECUTION_RECORDED")) == 4
          and all(taken[s] == (expect[s], [], []) for s in expect) and used == [4, 4, 2] and fam.engine.ledger.verify())
    return ok, (linked, {s: len(taken[s][0]) for s in taken}, used)


def t_commit_answer_carries_its_own_ledger_receipt(tmp):
    """The commitment answer carries the Ledger receipt document of its transition: the
    document's permit_hash is the permission of this transition (directly the call's permission, on resumption the
    answer's key), the SHA-256 of the canonical JSON without receipt_hash equals the answer's receipt field, outcome
    COMMITTED, recorded_at is the engine's time at commitment; on resumption recorded_at is later than the request
    time. Both paths, the delegation (TASK_DELEGATE) and the result
    return (RESULT_RETURN), are checked: an acceptance judge outside this package receives the return's receipt."""
    fam = fresh(tmp, "w")
    direct = fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", cap(fam))
    late = fresh(tmp, "v")
    permit = interrupted(late, cap(late))
    asked = late.pending[permit]["request"]["committed_at"]
    late.clock.advance(seconds=90)
    resumed = late.resume()[permit]
    back_fam = fresh(tmp, "r")
    given = cap(back_fam)
    back_fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", given)
    back = back_fam.handoff("RESULT_RETURN", TID, "coordinator", "root", record("result_record", own_hash(given)))
    back_late = fresh(tmp, "q")
    given_late = cap(back_late)
    back_late.handoff("TASK_DELEGATE", TID, "root", "coordinator", given_late)
    back_permit = interrupted(back_late, record("result_record", own_hash(given_late)), action="RESULT_RETURN",
                              src="coordinator", dst="root")
    back_asked = back_late.pending[back_permit]["request"]["committed_at"]
    back_late.clock.advance(seconds=90)
    back_resumed = back_late.resume()[back_permit]

    def bound(answer, own_permit, clock):
        doc = answer.get("ledger_receipt") or {}
        body = {key: value for key, value in doc.items() if key != "receipt_hash"}
        return (str(doc.get("permit_hash", "")).lower() == own_permit.lower()
                and own_hash(body) == answer.get("receipt") == str(doc.get("receipt_hash", "")).lower()
                and doc.get("outcome") == answer.get("outcome") == "COMMITTED"
                and doc.get("recorded_at") == L.utc_text(clock.now()))

    def later(answer, request_time):
        seen = (answer.get("ledger_receipt") or {}).get("recorded_at")
        return seen is not None and L.parse_utc(seen) > L.parse_utc(request_time)
    paths = {"delegate": bound(direct, direct["permit"], fam.clock),
             "delegate_resumed": bound(resumed, permit, late.clock) and later(resumed, asked),
             "return": bound(back, back["permit"], back_fam.clock),
             "return_resumed": bound(back_resumed, back_permit, back_late.clock) and later(back_resumed, back_asked)}
    return all(paths.values()), (paths, sorted(direct), sorted(back))


def t_evidence_of_another_operation_is_evidence_invalid(tmp):
    """Evidence that exists but belongs to another operation is INVALID: a capsule or a
    record is checked against the hash of the block being handed off, the holder's receipt against the task head, the
    delegation receipt against the top of its stack. The substitution is made between handoff and the engine: the
    family assembles a valid set, the engine receives a foreign item. The foreign items come from task t2, which is
    honestly delegated and returned: its capsule and result record lie in the store, its head is a real receipt. Four
    substitutions: the stored capsule of t2 instead of its own and the head of t2 instead of the holder's head (both at
    the first delegation), the stored result record of t2 instead of its own and the first delegation's receipt instead
    of the second's (both at the executor's return). Each is REFUSAL EVIDENCE_INVALID without effect; the hand-offs of
    t2 and the same hand-offs without substitution are committed: without them there would be no foreign block in the
    store, and the refusal would rest on absence."""
    fam = fresh(tmp, "w")
    fam.open_task(dict(OPENING, task_id="t2", body="other"))
    foreign = capsule(head=fam.tasks["t2"]["head"], parent=None, issuer="root", task_id="t2", goal="o", horizon=6)
    prepared = [fam.handoff("TASK_DELEGATE", "t2", "root", "coordinator", foreign)]
    foreign_holder = fam.tasks["t2"]["head"]
    foreign_back = record("result_record", own_hash(foreign), task_id="t2", body="o")
    prepared.append(fam.handoff("RESULT_RETURN", "t2", "coordinator", "root", foreign_back))
    real = fam.engine.evaluate_intent
    swap = {}

    def swapped(intent, evidence, who):
        items = [dict(item, sha256=swap[item["evidence_type"]].upper()) if item["evidence_type"] in swap else item
                 for item in evidence["items"]]
        return real(intent, dict(evidence, items=items), who)
    fam.engine.evaluate_intent = swapped

    def foreign_item(kind, digest, action, src, dst, payload):
        """One hand-off with one substituted item -> (EVIDENCE_INVALID without effect, the architect's reason)."""
        swap[kind] = digest
        before = effect(fam)
        out = fam.handoff(action, TID, src, dst, payload)
        swap.clear()
        return refused(fam, out, "EVIDENCE_INVALID") and effect(fam) == before, reason(fam, out)
    first = cap(fam, goal="a", horizon=6)
    cases = {"capsule": foreign_item("TASK_CAPSULE", own_hash(foreign), "TASK_DELEGATE", "root", "coordinator", first),
             "holder": foreign_item("HOLDER_RECEIPT", foreign_holder, "TASK_DELEGATE", "root", "coordinator", first)}
    honest = [fam.handoff("TASK_DELEGATE", TID, "root", "coordinator", first)]
    second = cap(fam, goal="b", horizon=4, parent=own_hash(first), issuer="coordinator")
    honest.append(fam.handoff("TASK_DELEGATE", TID, "coordinator", "executor", second))
    back = record("result_record", own_hash(second), body="r1")
    cases["record"] = foreign_item("RESULT_RECORD", own_hash(foreign_back), "RESULT_RETURN", "executor", "coordinator",
                                   back)
    cases["delegation"] = foreign_item("DELEGATION_RECEIPT", honest[0].get("receipt") or "0" * 64, "RESULT_RETURN",
                                       "executor", "coordinator", back)
    honest.append(fam.handoff("RESULT_RETURN", TID, "executor", "coordinator", back))
    outcomes = [h.get("outcome") for h in prepared + honest]
    return (all(ok for ok, _ in cases.values()) and outcomes == ["COMMITTED"] * 5), \
        ({name: why for name, (_, why) in cases.items()}, outcomes)


TEETH = [v for k, v in list(globals().items()) if k.startswith("t_")]


def teeth():
    bad = 0
    for tooth in TEETH:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                ok, detail = tooth(tmp)
            except Exception as exc:  # a check that crashes fails with its exception as the reason; the run goes on
                ok, detail = False, "%s: %s" % (type(exc).__name__, exc)
        bad += not ok
        print("%s %s%s" % ("ok  " if ok else "FAIL", tooth.__name__[2:], "" if ok else " · %s" % (detail,)))
    # closing line of the battery: checks passed of all, in the form "word: P/T"
    print("handoff teeth: %d/%d" % (len(TEETH) - bad, len(TEETH)))
    return 1 if bad else 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(teeth() if sys.argv[1:] == ["--teeth"] else 2)
