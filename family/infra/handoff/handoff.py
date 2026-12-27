# -*- coding: utf-8 -*-
"""Task hand-offs inside the family through Ledger.

Every hand-off is an action of the profile our.family.handoff.v1 of the NC25OL engine; a disposition other than ALLOW
in the evaluation of its intent, and the action NO_EFFECT_FALLBACK, end it before delivery. An admitted effectful
hand-off goes on: a single-use permission -> delivery of the block through Coura -> a check of the inbox line -> the
record "delivered, not committed" (or "undelivered", with FAILED requested, when storage is not confirmed) ->
commitment with the hash of the Coura receipt -> the Ledger receipt. The controls and the evidence
statuses are derived by the family's code (the engine's ControlResolver and EvidenceResolver) from the content-addressed
block store, the task and capsule registry, the log of pending transitions and the receipt registry; what the connecting
party declares is replaced by the engine with the derived values. The recipient accepts a block only on an
EXECUTION_RECORDED event with the hash of its Coura receipt. No model takes part.

The task capsule (infra/capsule/capsule.py) is embedded: a task opens with an opening record; a delegation carries a
capsule, a return and an escalation a record with the hash of the capsule it closes; the resolver derives the
prerequisite CAPSULE_BOUND by the checks of capsule.py against the registry (intended task, parent, issuer, remaining
horizon, revisions); commitment rechecks the capsule's window and charges the horizon to every open record.

The registry keeps its own snapshot of the opening record, parsed from its canonical bytes; the capsule document used to
register a revision is the one the resolver checked, so between issuing the permission and recording the
transition the family does not call its store accessor again (Coura still reads the stored file to deliver it).

Dependency roots: NC25OL_ROOT (a clone of NC25OL at the commit in pins.json) and COURA_ROOT (a clone of Coura). The bytes
of the pinned NC25OL modules are checked against pins.json, and exactly the checked buffer is executed; the Coura
courier file is checked against pins.json once, when a Family is created, and is then run from disk in a subprocess.
Limits: the identity of a participant (slot) is not authenticated (one connector_id, the slots are scope fields; the
capsule's issuer is named by a slot); BOUNDS_UNCERTAIN is not derived; the task registry, the capsule accounting and
the log of pending transitions live in the process (the file pending.jsonl is a trace for analysis, resumption does not
read it); the inbox line is read by the Coura layout of the pinned commit; for a refused commit, handoff() returns
the engine's code (commit_code) to its caller, the party whose claims it takes; NC25OL's README says that an
integration holding both the operator and the executor role must not pass such codes back to the connector."""
import base64
import copy
import hashlib
import json
import os
import subprocess
import sys
import threading
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The capsule module: in this package the sibling directory infra/capsule; a capsule.py placed in this directory is
# found first.
sys.path[:0] = [str(HERE), str(HERE.parent / "capsule")]
import capsule as C  # noqa: E402

PINS = json.loads((HERE / "pins.json").read_text(encoding="utf-8"))
SLOTS = ("root", "coordinator", "executor")
MAX_DEPTH = 2
TERMINAL = ("committed", "failed")
FLIGHT = ("delivering", "stored", "undelivered")  # the attempt has no engine outcome and no engine refusal yet
NO_TASK = {"head": None, "holder": None, "stack": []}  # the task is not in the registry: no head, no holder, no stack
NO_PARENT = {"doc": None, "used": 0, "delegatee": None}
UNIT = {"TASK_DELEGATE": "delegation_units", "RESULT_RETURN": "return_units", "TASK_ESCALATE": "escalation_units"}
KIND = {"TASK_DELEGATE": "task_capsule", "RESULT_RETURN": "result_record", "TASK_ESCALATE": "escalation_record"}
EVIDENCE = {"TASK_DELEGATE": ("TASK_CAPSULE", "HOLDER_RECEIPT"), "RESULT_RETURN": ("RESULT_RECORD", "DELEGATION_RECEIPT"),
            "TASK_ESCALATE": ("TASK_CAPSULE", "DELEGATION_RECEIPT"), "NO_EFFECT_FALLBACK": ("DECLARATION_BINDING",)}


class Interrupted(Exception):
    """A planted gap between delivery and commitment."""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def pinned(root, file, digest):
    data = (Path(root) / file).read_bytes()
    if sha(data) != digest:
        raise RuntimeError("PIN_MISMATCH %s: %s" % (file, sha(data)))
    return data


def load_ledger(root=None):
    """NC25OL modules from the checked bytes: first the engine (it imports its own modules lazily), then they."""
    root = root or os.environ["NC25OL_ROOT"]
    for name, pin in PINS["nc25ol"]["modules"].items():
        data = pinned(root, pin["file"], pin["sha256"])
        module = types.ModuleType(name)
        module.__file__ = str(Path(root) / pin["file"])
        sys.modules[name] = module
        exec(compile(data, module.__file__, "exec"), module.__dict__)
    return sys.modules["nc25_universal_ledger"]


def bound_connection(ledger, template=HERE / "handoff-profile.template.json"):
    """Profile, declaration and grant with hashes computed by the engine's functions."""
    bundle = json.loads(Path(template).read_text(encoding="utf-8"))
    profile, declaration, grant = bundle["profile"], bundle["declaration"], bundle["grant"]
    witness = ledger.mapping_witness_hash(profile)
    profile["mapping_witness"]["witness_hash"] = witness
    declaration["mapping_witness_binding"]["witness_hash"] = witness
    profile, declaration, grant, _ = ledger.bind_fixture(profile, declaration, grant, {"binding": {}})
    return profile, declaration, grant


def build_engine(ledger, profile, declaration, clock, control_resolver, evidence_resolver, signing_key, state_path):
    """The standard assembly: if one of the two resolvers were missing, the engine would take the connecting party's
    claims, so both are required.

    Demonstration mode with an SQLite state file, as in the NC25OL test suite. The working mode requires an independent
    state witness outside the Ledger operator's rights (STATE-WITNESS.md in the NC25OL repository), a separate
    infrastructure step."""
    if control_resolver is None or evidence_resolver is None:
        raise RuntimeError("RESOLVERS_REQUIRED")
    return ledger.UniversalConnectionLedger(profile, declaration, signing_key=signing_key, clock=clock,
                                            control_resolver=control_resolver, evidence_resolver=evidence_resolver,
                                            state_path=state_path, runtime_mode="demonstration")


class Family:
    """Block store, task registry, log of pending transitions, resolvers and the hand-off executor."""

    def __init__(self, ledger, workdir, clock, coura_root=None, signing_key=b"our-family-reference-signing-key"):
        self.L = ledger
        self.work = Path(workdir)
        self.store = self.work / "blobs"
        self.store.mkdir(parents=True, exist_ok=False)
        self.journal = self.work / "pending.jsonl"
        self.clock = clock
        self.held = {}
        self.lock = threading.Lock()
        self.coura_root = Path(coura_root or os.environ["COURA_ROOT"])
        pinned(self.coura_root, PINS["coura"]["file"], PINS["coura"]["sha256"])
        self.courier = self.coura_root / PINS["coura"]["file"]
        self.coura_state = self.work / "coura-state"
        config = {"state_dir": str(self.coura_state), "transports": {"family": {"type": "inbox"}},
                  "recipients": {slot: {"client": "family", "id": slot} for slot in SLOTS}}
        self.coura_config = self.work / "coura.json"
        self.coura_config.write_bytes(json.dumps(config).encode("utf-8"))
        self.profile, self.declaration, self.grant = bound_connection(ledger)
        self.tasks, self.receipts, self.pending, self.step = {}, set(), {}, 0
        # Capsule registry: opening records and capsules with the remaining horizon, revisions by key (task, parent),
        # the current revision of a key, the task of each intent, the internal refusal reason and the checked capsule document
        # by intent_id.
        self.openings, self.capsules, self.revisions, self.current = {}, {}, {}, {}
        self.intent_task, self.reasons, self.checked = {}, {}, {}
        self.engine = build_engine(ledger, self.profile, self.declaration, clock, self.resolve_controls,
                                   self.resolve_evidence, signing_key, self.work / "ledger.sqlite")
        self.engine.activate(self.declaration["governance"]["approval_owner_id"], "evidence://our-family/activation",
                             actor_scope="nc25.governance")
        self.engine.issue_grant(self.grant, actor_scope="nc25.governance")

    # --- content-addressed block store
    def put(self, obj):
        data = canonical(obj)
        digest = sha(data)
        (self.store / digest).write_bytes(data)
        return digest

    def get(self, digest):
        path = self.store / digest.lower()
        if not path.is_file():
            return None
        data = path.read_bytes()
        return json.loads(data) if sha(data) == digest.lower() else None

    def open_task(self, opening):
        """Opening record: its hash is the initial head, the root holds the task. The record is
        checked before the registry (TASK_ID, TASK_SHAPE). Reopening with the same record is an idempotent answer with
        the current head; another record under the same identifier is the refusal TASK_EXISTS; the registry does not
        change in either case. The registry keeps its own snapshot, parsed from the same canonical bytes that gave the
        head: the caller's object, changed after the opening, does not change the task's window and horizon."""
        reason = C.opening_reason(opening)
        if reason:
            raise ValueError(reason)
        data = C.canonical(opening)
        opening, digest = json.loads(data), sha(data)
        task_id = opening["task_id"]
        known = self.tasks.get(task_id)
        if known is not None:
            if known["opening"] != digest:
                raise ValueError("TASK_EXISTS")
            return known["head"]
        self.put(opening)
        self.openings[task_id] = {"doc": opening, "used": 0, "delegatee": "root"}
        self.tasks[task_id] = {"holder": "root", "stack": [], "depth": 0, "head": digest, "closed": False,
                               "opening": digest}
        return digest

    # --- controls derived by code (the engine's ControlResolver)
    def resolve_controls(self, intent, now):
        """The resolver does not swallow a dependency error (block store, task registry): the engine turns it into the refusal
        AUTHORITATIVE_RESOLUTION_FAILED."""
        action, scope = intent["action_id"], intent["scope"]
        src, dst = scope.get("from_slot"), scope.get("to_slot")
        task_id = self.intent_task.get(intent["intent_id"])
        task = self.tasks.get(task_id)
        payload = self.get(intent["payload_hash"])
        effectful = action in KIND
        reason = self.capsule_reason(action, task_id, task, payload, intent["payload_hash"].lower(), now) \
            if effectful else None
        if reason:
            self.reasons[intent["intent_id"]] = reason
        if action == "TASK_DELEGATE" and reason is None:
            # the checked document: not re-read from the store before the transition is recorded
            self.checked[intent["intent_id"]] = payload
        bound = (not effectful) or reason is None
        continuous = not effectful
        if effectful and task is not None:
            anchored = intent["state_anchor_hash"].lower() == task["head"] and task["holder"] == src and src != dst
            if action == "TASK_DELEGATE":
                continuous = anchored
            else:
                continuous = anchored and bool(task["stack"]) and task["stack"][-1][0] == dst
        return {
            "prerequisite_results": {"CAPSULE_BOUND": bool(bound), "CHAIN_CONTINUOUS": bool(continuous)},
            "hard_block_flags": {"TASK_CLOSED": bool(effectful and task is not None and task["closed"]),
                                 "DEPTH_EXCEEDED": bool(action == "TASK_DELEGATE" and task is not None
                                                        and task["depth"] + 1 > MAX_DEPTH)},
            "manual_review_flags": {"BOUNDS_UNCERTAIN": False},
            "ambiguity_flags": [],
        }

    def capsule_reason(self, action, task_id, task, payload, digest, now):
        """The first failing check of capsule.py against the registry, or None; the task comes from the intent
        registry. The delegation's parent is the capsule on top of the stack or the opening record; the issuer of the
        key is the slot that received the delegation with the parent (the root for the opening record). A task that is
        not in the registry has no head and an empty stack: a capsule that passes the form and window checks fails at
        the head check, and a record that passes the form check fails at the capsule check."""
        task = NO_TASK if task is None else task
        top = task["stack"][-1][2] if task["stack"] else None
        if action != "TASK_DELEGATE":
            return C.record_reason(payload, KIND[action], task_id=task_id, top=top)
        parent = self.capsules[top] if top else self.openings.get(task_id, NO_PARENT)
        return C.delegation_reason(payload, now=now, head=task["head"], task_id=task_id, parent=top,
                                   parent_record=parent["doc"], parent_used=parent["used"],
                                   issuer=parent["delegatee"], holder=task["holder"],
                                   registered=self.revisions.get((task_id, top), {}),
                                   in_flight=self.in_flight(digest))

    def in_flight(self, blob):
        """There is an attempt to hand off this block that has no engine outcome and no engine refusal yet. The
        records are read from a copy of the list: the sender may be appending to the log at the same time."""
        return any(p["blob"] == blob and p["state"] in FLIGHT for p in list(self.pending.values()))

    # --- evidence statuses derived by code (the engine's EvidenceResolver)
    def resolve_evidence(self, intent, evidence, now):
        """The resolver does not swallow a dependency error (block store, receipt registry): the engine turns it into the
        refusal AUTHORITATIVE_RESOLUTION_FAILED."""
        # A block absent from the store means no evidence: the item leaves the set, and the engine answers
        # EVIDENCE_MISSING. Present but not matching (receipt, declaration): the item stays with INVALID.
        # Present but belonging to another operation (a foreign block, an earlier or a foreign receipt): also INVALID; every
        # item is checked against its own operation (link).
        items = []
        for item in evidence["items"]:
            kind, digest = item["evidence_type"], item["sha256"].lower()
            if kind in ("TASK_CAPSULE", "RESULT_RECORD"):
                if self.get(digest) is None:
                    continue
                ok = True
            elif kind in ("HOLDER_RECEIPT", "DELEGATION_RECEIPT"):
                ok = digest in self.receipts or any(t["head"] == digest for t in self.tasks.values())
            elif kind == "DECLARATION_BINDING":
                ok = digest == self.engine.declaration_hash.lower()
            else:
                ok = False
            ok = ok and (kind == "DECLARATION_BINDING" or digest == self.link(intent, kind))
            items.append(dict(item, status="VALID" if ok else "INVALID"))
        return dict(evidence, items=items)

    def link(self, intent, kind):
        """The only hash an item of this kind may carry for this intent: for a capsule or a record, the block being handed
        off (the hash of the intent's payload); for the holder's receipt, the task head; for the delegation receipt,
        the top of its stack. The task comes from the intent registry. The declaration binding is not about the
        operation: its own branch of the resolver checks it against the engine's declaration hash."""
        if kind in ("TASK_CAPSULE", "RESULT_RECORD"):
            return intent["payload_hash"].lower()
        task = self.tasks[self.intent_task[intent["intent_id"]]]
        if kind == "HOLDER_RECEIPT":
            return task["head"]
        return task["stack"][-1][1] if task["stack"] else None

    # --- Coura: delivery, inbox line, reception
    def coura(self, *args):
        run = subprocess.run([sys.executable, "-B", str(self.courier), "--config", str(self.coura_config), *args],
                             capture_output=True, text=True, encoding="utf-8", timeout=60)
        lines = run.stdout.strip().splitlines()
        return json.loads(lines[-1]) if lines else {}

    def inbox_row(self, slot, attempt):
        key = sha(json.dumps(["family", slot], ensure_ascii=True, separators=(",", ":")).encode("utf-8"))
        path = self.coura_state / "data-inbox" / (key + ".jsonl")
        if not path.is_file():
            return None
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("attempt") == attempt and row.get("recipient") == {"kind": "family", "id": slot}:
                return row
        return None

    def recorded(self, permit, downstream):
        """Ledger holds an EXECUTION_RECORDED event of this permission with the outcome COMMITTED and this Coura receipt hash."""
        for event in self.engine.ledger.events_copy():
            body = event.get("body", event)
            if body.get("event_type") == "EXECUTION_RECORDED":
                seed = body.get("payload", {}).get("receipt_seed", {})
                if ((seed.get("permit_hash") or "").lower() == permit.lower() and seed.get("outcome") == "COMMITTED"
                        and (seed.get("downstream_receipt_hash") or "").upper() == (downstream or "").upper()):
                    return True
        return False

    def accept(self, slot):
        """The recipient takes its inbox and decides one of three for each block -> (accepted, rejected, waiting).

        Accept: the transition is committed, and Ledger holds the event of its permission with the hash of its Coura
        receipt. Wait: the transition is delivered or still being delivered and has no engine outcome and no engine
        refusal yet: the block is not executed and stays with the recipient until the next read, so an early inbox
        read (show moves the Coura cursor) does not lose the block. Reject: a commitment refusal, the outcome FAILED,
        a foreign block or a log
        record without a Ledger event. Everything read goes into waiting before the analysis, and the result of the
        analysis overwrites it. A show that raises keeps the earlier waiting blocks; newly shown blocks are staged only
        after show has returned a decoded reply, so a reply lost after the courier moved its cursor is not kept. A
        refused Ledger read in the middle of the analysis keeps every block already staged. The link "inbox line -> log
        record -> permission and receipt hash" is taken from the family's log in this process, from copies of the
        records at the start of the analysis: each copy is one dictionary operation, and the decision sees one version
        of a record, not an old attempt next to the new state while the sender is appending the record."""
        shown = self.coura("show", slot).get("messages", [])
        messages = self.held.get(slot, []) + shown
        self.held[slot] = messages
        records = [dict(p) for p in list(self.pending.values())]
        accepted, rejected, held = [], [], []
        for message in messages:
            digest = sha(base64.b64decode(message["payload"]))
            same = [p for p in records if p["dst"] == slot and p["blob"] == digest]
            match = [p for p in same if p["attempt"] == message["attempt"]]
            state = match[0]["state"] if match else None
            if state is None and any(p["state"] == "delivering" for p in same):
                state = "delivering"
            if state in ("stored", "delivering"):
                held.append(message)
            elif state == "committed" and self.recorded(match[0]["permit"], match[0]["downstream"]):
                accepted.append(digest)
            else:
                rejected.append(digest)
        if held:
            self.held[slot] = held
        else:
            self.held.pop(slot, None)
        return accepted, rejected, [sha(base64.b64decode(message["payload"])) for message in held]

    # --- one hand-off
    def handoff(self, action, task_id, src, dst, payload, claims=None, digest=None, crash_after_store=False):
        self.step += 1
        task = self.tasks.get(task_id, {"head": "0" * 64, "stack": []})
        digest = digest or (self.put(payload) if payload is not None else "0" * 64)
        now = self.L.utc_text(self.clock.now())
        claims = claims or {}
        intent = {
            "message_type": "intent", "intent_id": "intent-%s-%d" % (task_id, self.step),
            "idempotency_key": "idem-%s-%d" % (task_id, self.step), "connector_id": self.grant["connector_id"],
            "requester_id": self.grant["subject_id"], "authority_grant_id": self.grant["grant_id"],
            "binding": self.grant["binding"], "action_id": action,
            "target_system_id": "local-fallback" if action == "NO_EFFECT_FALLBACK" else "coura-transport",
            "scope": {"from_slot": src, "to_slot": dst},
            "resource_claims": {UNIT[action]: 1} if action in UNIT else {},
            "received_at": now, "payload_hash": digest, "history_summary_hash": task["head"],
            "state_anchor_hash": task["head"],
            "prerequisite_results": claims.get("prerequisite_results", {"CAPSULE_BOUND": True, "CHAIN_CONTINUOUS": True}),
            "hard_block_flags": claims.get("hard_block_flags", {"TASK_CLOSED": False, "DEPTH_EXCEEDED": False}),
            "manual_review_flags": {"BOUNDS_UNCERTAIN": False}, "ambiguity_flags": [],
        }
        self.intent_task[intent["intent_id"]] = task_id  # the intent has no task field: the resolvers take it from here
        refs = {"TASK_CAPSULE": digest, "RESULT_RECORD": digest, "HOLDER_RECEIPT": task["head"],
                "DELEGATION_RECEIPT": task["stack"][-1][1] if task["stack"] else "0" * 64,
                "DECLARATION_BINDING": self.engine.declaration_hash.lower()}
        items = [{"evidence_type": kind, "ref": "evidence://our-family/%s/%s" % (kind.lower(), refs[kind][:16]),
                  "sha256": refs[kind].upper(), "status": "VALID"} for kind in EVIDENCE[action]]
        evidence = {"message_type": "evidence_bundle", "intent_id": intent["intent_id"], "collected_at": now,
                    "items": items}
        result = self.engine.evaluate_intent(intent, evidence, "nc25.operator")
        doc = self.checked.pop(intent["intent_id"], None)
        out = {"disposition": result["disposition"], "code": result["message_code"], "permit": result.get("permit_hash"),
               "request_hash": result["request_hash"], "intent": intent["intent_id"]}
        if result["disposition"] != "ALLOW" or action == "NO_EFFECT_FALLBACK":
            return out
        permit = result["permit_hash"]
        if action == "TASK_DELEGATE":
            # The revision is registered on admission under the key (task, parent); only commitment makes it current.
            # The document is the one the resolver parsed from the store's bytes and checked: between issuing the
            # permission and recording the transition the family does not read the store again (Coura reads the stored
            # file for delivery).
            self.revisions.setdefault((task_id, doc["provenance"]["parent"]), {})[doc["revision"]] = digest
        # The transition is recorded before delivery: Coura writes the inbox line before it returns the receipt, and a read
        # in that window finds the transition in flight (delivering) and holds the block instead of rejecting it as foreign.
        record = {"permit": permit, "task_id": task_id, "action": action, "src": src, "dst": dst, "blob": digest,
                  "attempt": None, "coura": None, "downstream": None, "request": None, "state": "delivering",
                  "doc": doc, "reason": None}
        self.pending[permit] = record
        receipt = self.coura("send-data", dst, "--key", "%s/%s/%s" % (task_id, action, permit[:16].lower()),
                             "--file", str(self.store / digest))
        out["transport"] = receipt.get("status")
        row = self.inbox_row(dst, receipt.get("attempt_id"))
        delivered = (receipt.get("status") == "STORED" and row is not None
                     and sha(base64.b64decode(row["payload"])) == digest)
        downstream = sha(canonical(receipt)) if delivered else None
        request = {"message_type": "execution_request", "permit_hash": permit, "connector_id": intent["connector_id"],
                   "binding": intent["binding"], "state_anchor_hash": intent["state_anchor_hash"],
                   "outcome": "COMMITTED" if delivered else "FAILED", "downstream_receipt_hash": downstream,
                   "committed_at": now}
        record.update({"attempt": receipt.get("attempt_id"), "coura": receipt, "downstream": downstream,
                       "request": request, "state": "stored" if delivered else "undelivered"})
        with self.journal.open("a", encoding="utf-8", newline="\n") as journal:
            journal.write(json.dumps(record, sort_keys=True) + "\n")
        if crash_after_store:
            raise Interrupted(permit)
        out.update(self.commit(permit))
        return out

    def commit(self, permit):
        """Commitment under the registry lock: the request carries the live head of the chain; the registry changes only
        after the receipt.

        The engine spends the permission on any outcome of the record, so both outcomes are terminal: COMMITTED and
        FAILED. A single-use decision is not executed twice (the executor refuses a repeated decision): repeating a
        terminal transition is the refusal REPLAY_REFUSED with the recorded receipt; the engine is not called, the
        registry and the record's state do not change. The answer of a committed hand-off also carries the Ledger
        receipt document (`ledger_receipt`): from it the issuer gives an acceptance judge the commitment time
        `recorded_at` (the request time is not fit for the window).

        Before calling the engine, a delegation rechecks the window of its capsule by the engine's clock
        (capsule.open_at): when the window has expired, FAILED is requested without a Coura receipt, and the reason
        CAPSULE_WINDOW goes into the record; what comes out is decided by the engine's order: the grant and permission
        expiry, the binding and the head come before the outcome record. A committed hand-off charges one unit of
        horizon to every open record: the opening record and each capsule of the stack, and a delegation
        also the capsule it carries."""
        record = self.pending[permit]
        with self.lock:
            if record["state"] in TERMINAL:
                return {"outcome": "REPLAY_REFUSED", "receipt": record["receipt"]}
            task = self.tasks[record["task_id"]]
            request = dict(record["request"], state_anchor_hash=task["head"])
            if record["doc"] is not None and not C.open_at(record["doc"], self.clock.now()):
                record["reason"] = "CAPSULE_WINDOW"
                request.update(outcome="FAILED", downstream_receipt_hash=None)
            try:
                done = self.engine.commit_execution(request, "nc25.executor", route_permit_hash=permit)
            except self.L.ContractViolation as exc:
                record["state"] = "refused:" + exc.code
                return {"outcome": "REFUSED", "commit_code": exc.code}
            receipt_hash = done["receipt_hash"].lower()
            record["receipt"] = receipt_hash
            if done["outcome"] != "COMMITTED":
                record["state"] = "failed"
                return {"outcome": done["outcome"], "receipt": receipt_hash}
            self.receipts.add(receipt_hash)
            for entry in [self.openings[record["task_id"]]] + [self.capsules[blob] for _s, _r, blob in task["stack"]]:
                entry["used"] += 1
            if record["action"] == "TASK_DELEGATE":
                self.capsules[record["blob"]] = {"doc": record["doc"], "used": 1, "delegatee": record["dst"]}
                self.current[(record["task_id"], record["doc"]["provenance"]["parent"])] = record["blob"]
                task["stack"].append((record["src"], receipt_hash, record["blob"]))
                task["depth"] += 1
            else:
                task["stack"].pop()
                task["depth"] -= 1
                task["closed"] = record["action"] == "RESULT_RETURN" and not task["stack"] and record["dst"] == "root"
            task["holder"], task["head"] = record["dst"], receipt_hash
            record["state"] = "committed"
            return {"outcome": done["outcome"], "receipt": receipt_hash, "ledger_receipt": copy.deepcopy(done)}

    def resume(self):
        """Resumption in the same process: commits the transitions that were delivered but not committed.

        Reads the in-memory log of pending transitions (self.pending), not the file pending.jsonl: this
        implementation does not resume from the files that survive the process; when the process dies, its in-memory
        task registry is lost with it."""
        return {permit: self.commit(permit) for permit, record in list(self.pending.items())
                if record["state"] == "stored"}
