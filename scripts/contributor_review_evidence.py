"""Route-neutral review evidence and contributor packets for ``run_external_review``."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from scripts.contributor_session_evidence import bind_session_execution, read_session_runs


def _record_actors(record: dict | None) -> list[tuple[str, dict]]:
    """``(surface, actor)`` per dispatched seat, in the shape receipt binding reads."""
    actors = []
    for row in (record or {}).get("rows") or []:
        if not isinstance(row, dict) or row.get("status") == "not_dispatched":
            continue
        refs = {ref.get("role"): ref.get("ref") for ref in row.get("source_refs") or []
                if isinstance(ref, dict)}
        # One wave, one pool: every seat is a pool seat whatever parts it was asked.
        actors.append(("pool", {
            "slot_id": str(row.get("seat_id") or ""), "status": str(row.get("status") or ""),
            "operation_id": str(row.get("operation_id") or ""),  # whose durable start proves the seat's access
            "model_id": str((row.get("requested") or {}).get("model") or ""), "usd": row.get("usd"),
            "prompt_ref": refs.get("observability_prompt") or {},
            "response_ref": refs.get("observability_response") or {},
        }))
    return actors


def _review_evidence_and_cost(actors: list[tuple[str, dict]]) -> tuple[list[dict], dict]:
    """A neutral seat-level evidence/cost report.

    Reported zero and positive amounts stay known independently of lifecycle;
    missing amounts stay unknown. The report does not establish billing finality.
    """
    evidence: list[dict] = []
    reported_cost = 0.0
    reported_slots: list[str] = []
    unreported_slots: list[str] = []
    for idx, (_surface, actor) in enumerate(actors, start=1):
        slot = actor["slot_id"] or f"actor_{idx}"
        evidence.append({
            "slot": slot,
            "model_id": actor["model_id"],
            "status": actor["status"],
            "prompt_ref": actor["prompt_ref"],
            "response_ref": actor["response_ref"],
        })
        cost = actor.get("usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0:
            reported_cost += float(cost)
            reported_slots.append(slot)
        else:
            unreported_slots.append(slot)
    return evidence, {
        "reported_actor_cost_usd": round(reported_cost, 8),
        "reported_cost_slots": reported_slots,
        "unreported_or_unknown_cost_slots": unreported_slots,
        "note": (
            "Actor-reported cost only; unreported/unknown slots are not treated as $0. "
            "The core usage ledger remains the monetary authority."
        ),
    }


def _seat_records(record: dict | None, drive_root: pathlib.Path) -> list[dict]:
    """Every seat row of the record with its retained answer (else failure or pending note), in full."""
    from ouroboros.observability import read_call_manifest
    from ouroboros.review_ledger import read_source, seat_text_source
    from ouroboros.review_seat_outcome import read_stopped_output
    from ouroboros.tools.review_multi_model import review_request_task_id

    seats, owner = [], review_request_task_id((record or {}).get("task_id"))
    for row in (record or {}).get("rows") or []:
        answer, ref = "", seat_text_source(row)
        if ref is not None and ref.get("status") == "retained":
            try:
                answer = read_source(drive_root, str(record.get("task_id") or ""), ref).decode(
                    "utf-8", errors="replace")
            except Exception as exc:
                answer = f"<retained answer unreadable: {type(exc).__name__}: {exc}>"
        projected = {**row, "answer": answer}
        op = str(row.get("operation_id") or "")
        if op and row.get("status") in {"error", "interrupted", "failed"}:
            try:
                manifest, _ref = read_call_manifest(drive_root, task_id=owner, call_id=f"{op}_error")
                binding = manifest.get("review_operation_binding") or {}
                if ((binding.get("task_id"), binding.get("slot_id"), binding.get("operation_id")) ==
                        (owner, row.get("seat_id"), op) and binding.get("pending_invocation_id")):
                    if partial := read_stopped_output(drive_root, binding):
                        projected["stopped_output"] = partial
            except FileNotFoundError:
                pass  # the original failure source already says what was unavailable
            except (OSError, ValueError, RuntimeError) as exc:
                projected["stopped_output_gap"] = type(exc).__name__
        seats.append(projected)
    return seats


def _git_file_at_ref(repo: pathlib.Path, ref: str, path: str) -> str | None:
    result = subprocess.run(
        ["git", "show", f"{ref}:{path}"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=120,
    )
    return result.stdout if result.returncode == 0 else None


def _release_carrier_projection(repo: pathlib.Path, ref: str) -> dict[str, str]:
    """Extract release-only values without executing code from either revision."""
    projection: dict[str, str] = {}

    version = _git_file_at_ref(repo, ref, "VERSION")
    if version is not None:
        projection["VERSION"] = version.strip()

    pyproject = _git_file_at_ref(repo, ref, "pyproject.toml")
    if pyproject is not None:
        project_match = re.search(
            r"(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)",
            pyproject,
        )
        version_match = re.search(
            r'(?m)^version\s*=\s*"([^"]+)"',
            project_match.group(1) if project_match else "",
        )
        if version_match:
            projection["pyproject.project.version"] = version_match.group(1)

    package = _git_file_at_ref(repo, ref, "web/package.json")
    if package is not None:
        try:
            package_version = str((json.loads(package) or {}).get("version") or "")
        except Exception:
            package_version = "<invalid-json>"
        if package_version:
            projection["web.package.version"] = package_version

    api_types = _git_file_at_ref(repo, ref, "web/modules/api_types.js")
    if api_types is not None:
        match = re.search(
            r"GATEWAY_CONTRACT_VERSION\s*=\s*['\"]([^'\"]+)['\"]",
            api_types,
        )
        if match:
            projection["gateway.contract.version"] = match.group(1)

    readme = _git_file_at_ref(repo, ref, "README.md")
    if readme is not None:
        badge = re.search(r"\[!\[Version\s+([^\]]+)\]", readme)
        if badge:
            projection["readme.badge.version"] = badge.group(1)
        history = readme.split("## Version History", 1)
        if len(history) == 2:
            row = re.search(r"(?m)^\|\s*\d+\.\d+\.\d+[^\n]*$", history[1])
            if row:
                projection["readme.latest_history_row"] = row.group(0).strip()
        download_occurrences: dict[str, int] = {}
        for proof_id, url in re.findall(
            r"(?m)^\[download-([^\]]+)\]:\s*(\S+)\s*$", readme
        ):
            occurrence = download_occurrences.get(proof_id, 0)
            download_occurrences[proof_id] = occurrence + 1
            projection[f"readme.download.{proof_id}.{occurrence}"] = url

    for rel_path, prefix in (
        ("site/install/index.html", "site.install.download"),
        ("docs/install/index.html", "docs.install.download"),
    ):
        html = _git_file_at_ref(repo, ref, rel_path) or ""
        download_occurrences = {}
        for anchor in re.findall(r"(?is)<a\b[^>]*>", html):
            proof = re.search(
                r'data-release-download="([^"]+)"', anchor, re.IGNORECASE
            )
            href = re.search(r'href="([^"]+)"', anchor, re.IGNORECASE)
            if proof and href:
                proof_id = proof.group(1)
                occurrence = download_occurrences.get(proof_id, 0)
                download_occurrences[proof_id] = occurrence + 1
                projection[f"{prefix}.{proof_id}.{occurrence}"] = href.group(1)

    architecture = _git_file_at_ref(repo, ref, "docs/ARCHITECTURE.md")
    if architecture is not None:
        header = re.search(r"(?m)^# Ouroboros v([^\s]+)", architecture)
        if header:
            projection["architecture.header.version"] = header.group(1)

    uv_lock = _git_file_at_ref(repo, ref, "uv.lock")
    if uv_lock is not None:
        for block in re.findall(
            r"(?ms)^\[\[package\]\]\s*(.*?)(?=^\[\[package\]\]|\Z)", uv_lock
        ):
            if not re.search(r'(?m)^name\s*=\s*"ouroboros"\s*$', block):
                continue
            if not re.search(
                r'(?m)^source\s*=\s*\{\s*editable\s*=\s*"\."\s*\}\s*$', block
            ):
                continue
            match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', block)
            if match:
                projection["uv.editable_root.version"] = match.group(1)
            break

    return projection


def release_sensitive_changes(
    repo: pathlib.Path,
    base_sha: str,
    head_sha: str,
    changed_paths: list[str],
    release_machinery_paths: frozenset[str],
) -> dict:
    """Compare release carriers and name touched release machinery."""
    base_projection = _release_carrier_projection(repo, base_sha)
    head_projection = _release_carrier_projection(repo, head_sha)
    fields = sorted(
        key
        for key in set(base_projection) | set(head_projection)
        if base_projection.get(key) != head_projection.get(key)
    )
    machinery = sorted(set(changed_paths) & release_machinery_paths)
    return {
        "changed": bool(fields or machinery),
        "carrier_fields": fields,
        "machinery_paths": machinery,
    }


def _call_payload(call_ref: dict, drive_root: pathlib.Path, task_id: str = "") -> dict:
    from ouroboros.observability import read_blob_ref

    projection = (call_ref or {}).get("redacted_projection_ref") or {}
    if not projection:
        return {}
    payload = read_blob_ref(drive_root, projection, task_id=task_id or None)
    if not isinstance(payload, dict):
        raise ValueError("review call payload is not an object")
    return payload


def _api_model_identity(model: str) -> str:
    from ouroboros.provider_models import normalize_model_identity

    return normalize_model_identity(str(model or ""))  # one identity across route spellings


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def read_review_record(ctx, result: dict) -> tuple[dict | None, str]:
    """Read the operation's own addressed record; an unreadable record is not a verdict."""
    from ouroboros.review_ledger import ledger_root, load_record

    record_id = str(result.get("record_id") or "")
    if not record_id:
        detail = f" ({result['error']})" if result.get("error") else ""
        return None, f"the review operation returned no record_id{detail}"
    try:
        record = load_record(ledger_root(ctx), record_id)
    except (OSError, ValueError) as exc:
        return None, str(exc)
    return (record, "") if record else (None, f"review ledger record {record_id} is absent")


def returned_judgment(result: dict, expected_subject: dict, *, task_id: str) -> dict | None:
    """Render the change operation's own judgment when its exact record cannot supply it.

    The record-shaped view is used to render the returned judgment and its evidence, never written to the
    review ledger or accepted as proof that its final settlement (or even its reservation) was saved.
    """
    from ouroboros.review_ledger import HEAVY_VERDICT_FIELDS

    reference = _object(result.get("review_reference"))
    record_id = result.get("record_id")
    subject = _object(result.get("subject"))
    if (not record_id or result.get("state") != "settled"
            or not result.get("aggregate") or reference.get("record_id") != record_id
            or reference.get("surface") != "change" or reference.get("task_id") != task_id
            or any(subject.get(key) != value for key, value in expected_subject.items())):
        return None
    findings = _object(result.get("findings"))
    verdict = {key: result[key] for key in ("aggregate", "per_question", "degraded_reasons", "wave_failures") if key in result}
    verdict.update({key: list(findings.get(key) or []) for key in HEAVY_VERDICT_FIELDS})
    return {
        "record_id": record_id, "task_id": task_id, "surface": "change", "state": result["state"],
        "subject": subject, "verdict": verdict, "rows": result.get("rows") or [],
        "brief": {"checklist": _object(result.get("checklist"))}, "tests": result.get("tests"),
        "cost": result.get("wave_cost"),
    }


def record_link(record: dict | None, result: dict, drive_root: pathlib.Path, *, returned_only: bool = False) -> dict:
    """The packet's judgment source, with a path only when the saved record itself supplied it."""
    if record is None:
        return {"record_id": str(result.get("record_id") or "") or None, "available": False}
    from ouroboros.review_ledger import HEAVY_VERDICT_FIELDS, record_path

    verdict = record.get("verdict") or {}
    return {
        "record_id": record.get("record_id"), "available": not returned_only, "reused": bool(result.get("reused")),
        "surface": record.get("surface"), "state": record.get("state"),
        "aggregate": verdict.get("aggregate"), "per_question": verdict.get("per_question"),
        **{key: list(verdict.get(key) or []) for key in HEAVY_VERDICT_FIELDS},
        "subject": record.get("subject"),
        "checklist": (record.get("brief") or {}).get("checklist") or result.get("checklist") or {},
        "tests": record.get("tests"), "cost": record.get("cost"),
        **({"source": "operation_result", "durable": result.get("durable")} if returned_only
           else {"path": str(record_path(drive_root, str(record.get("record_id"))))}),
    }


def _receipt_payloads(
    actor: dict,
    *,
    drive_root: pathlib.Path,
    surface: str,
    slot_id: str,
    mismatches: list[str],
    task_id: str = "",
) -> tuple[dict, dict]:
    payloads: list[dict] = []
    for label in ("prompt", "response"):
        try:
            payloads.append(_call_payload(dict(actor.get(f"{label}_ref") or {}), drive_root, task_id))
        except Exception as exc:
            payloads.append({})
            mismatches.append(
                f"unreadable_{label}_receipt:{surface}:{slot_id}:{type(exc).__name__}"
            )
    return payloads[0], payloads[1]


def _compare_dispatch(
    *,
    surface: str,
    slot_id: str,
    row: dict,
    dispatched_slot: dict,
    mismatches: list[str],
) -> dict:
    route = dict(row.get("route") or {})
    kind = str(route.get("kind") or "")
    target = str(route.get("target_id") or "")
    dispatched = {
        "route_kind": str(dispatched_slot.get("route") or "") or None,
        "model": str(dispatched_slot.get("model") or "") or None,
        "session_target": str(dispatched_slot.get("session_target") or "") or None,
        "profile_id": str(dispatched_slot.get("session_profile") or "") or None,
        "effort": str(dispatched_slot.get("effort") or "") or None,
        "subagent_id": str(dispatched_slot.get("subagent_id") or "") or None,
    }
    if not dispatched_slot:
        mismatches.append(f"prompt_receipt_absent:{surface}:{slot_id}")
        return dispatched
    expected = {
        "slot_id": slot_id,
        "route": kind,
        "subagent_id": str(row.get("subagent_id") or ""),
        "model": target,
        "effort": str(row.get("effort") or ""),
        "session_target": target if kind == "agent_session" else "",
        "session_profile": str(route.get("profile_id") or ""),
    }
    if kind == "agent_session":
        expected["engine"] = str(route.get("engine") or "")
        if "access" in row:
            expected["session_access"] = row["access"]
    if row.get("subagent_id"):
        expected["processing_preference"] = row.get("processing_preference", "")
    for key, value in expected.items():
        actual = str(dispatched_slot.get(key) or "")
        if actual != value:
            mismatches.append(
                f"dispatch_{key}_mismatch:{surface}:{slot_id}:"
                f"{value or 'absent'}->{actual or 'absent'}"
            )
    if kind == "api_chat" and row.get("subagent_id") and row.get("delivery"):
        if dispatched_slot.get("native_retrieval_override") is not (row["delivery"] == "native"):
            mismatches.append(f"dispatch_delivery_mismatch:{surface}:{slot_id}")
    dispatched.update({key: dispatched_slot[key] for key in ("engine", "session_access") if dispatched_slot.get(key)})
    if dispatched_slot.get("route") == "api_chat" and dispatched_slot.get("processing_preference"):
        dispatched["processing_preference"] = dispatched_slot["processing_preference"]
    return dispatched


def bind_execution_receipts(
    *,
    actors: list[tuple[str, dict]],
    resolved_config: dict,
    drive_root: pathlib.Path,
    live_plan_sha256: str = "",
    task_id: str = "",
    plan_reread_gap: str = "",
    subject: dict | None = None,
    root_task_id: str = "",
) -> tuple[list[dict], list[str], list[dict]]:
    """Bind configured, dispatched and observed facts for every reviewer slot (``task_id``: the review's task,
    whose call records hold every seat's receipts, the packs reader's cost hint). ``plan_reread_gap`` names why
    the settings could not be reread after the verdict: a gap of that secondary check, disclosed beside the
    receipts, which alone prove what ran; a plan that reads back different is drift."""
    from ouroboros.model_slots import CALL_TIERS
    from ouroboros.review_execution_projection import api_reply_model, review_executions_from_actor_usage
    from ouroboros.tools.review_multi_model import review_request_task_id

    requested = {
        ("pool", str(row.get("slot_id") or "")): row for row in resolved_config.get("pool_slots") or []
    }
    keys = [(surface, str(actor.get("slot_id") or "")) for surface, actor in actors]
    key_set = set(keys)
    mismatches = [f"missing_actor:{s}:{i}" for s, i in sorted(set(requested) - key_set)]
    mismatches += [f"unexpected_actor:{s}:{i}" for s, i in sorted(key_set - set(requested))]
    mismatches += [
        f"duplicate_actor:{surface}:{slot_id}"
        for surface, slot_id in sorted(key_set)
        if keys.count((surface, slot_id)) > 1
    ]
    expected_plan_sha = str(resolved_config.get("slot_plan_sha256") or "")
    if expected_plan_sha and not plan_reread_gap and live_plan_sha256 != expected_plan_sha:
        mismatches.append(
            f"slot_plan_drift:{expected_plan_sha}->{live_plan_sha256 or 'unreadable'}"
        )

    receipts: list[dict] = []
    transcripts: list[dict] = []
    runs = read_session_runs(drive_root) if actors and any(
        _object(row.get("route")).get("kind") == "agent_session" for row in requested.values()
    ) else {}
    owner = task_id or review_request_task_id(None)  # taskless ledger rows use this owner for physical sends
    for surface, actor in actors:
        slot_id = str(actor.get("slot_id") or "")
        row = requested.get((surface, slot_id), {})
        route = dict(row.get("route") or {})
        status = str(actor.get("status") or "")
        prompt, response = _receipt_payloads(
            actor, drive_root=drive_root, surface=surface, slot_id=slot_id,
            mismatches=mismatches, task_id=task_id,
        )
        operation_id = str(actor.get("operation_id") or "")
        producer = _object(response.get("producer_outcome"))
        if operation_id and producer and producer.get("operation_id") != operation_id:
            mismatches.append(f"response_operation_mismatch:{surface}:{slot_id}")
        prompt_slot = _object(prompt.get("slot"))
        dispatched = _compare_dispatch(
            surface=surface, slot_id=slot_id, row=row,
            dispatched_slot=prompt_slot, mismatches=mismatches,
        )
        usage = dict(_object(response.get("usage")))
        expected_kind = str(route.get("kind") or "")
        request = _object(prompt.get("request"))
        delegated_route = str(usage.get("delegated_route") or "")
        provider = str(usage.get("provider") or "")
        executions = review_executions_from_actor_usage([
            {"usage": usage, "operation_state": producer.get("operation_state")}
        ])
        observed_kind = {"harness": "agent_session", "api": "api_chat", "native": "api_chat"}.get(
            executions[0]["kind"] if executions else "", ""
        )
        response_target = str(usage.get("resolved_model") or "")
        observed_model = api_reply_model(usage) if "api_chat" in (expected_kind, observed_kind) else response_target
        settlement = usage.get("settlement")
        settlement = dict(settlement) if isinstance(settlement, dict) else None
        observed = {
            "route_kind": observed_kind or None,
            "provider": provider or None,
            "harness": delegated_route or None,
            "model": observed_model or None,
            "profile_id": str(usage.get("applied_profile") or "") or None,
            "access": str(usage.get("applied_access") or "") or None,
            "effort": usage.get("applied_effort"),
            "delegated_run_id": str(usage.get("delegated_run_id") or "") or None,
            "custody_durable": usage.get("custody_durable"),
            "settlement": settlement,
            "output_conformance": str(usage.get("output_conformance") or "") or None,
            "verdict_method": str(usage.get("verdict_method") or "") or None,
        }
        deltas = usage.get("capability_delta") or []
        if not isinstance(deltas, list) or not all(isinstance(item, dict) for item in deltas):
            mismatches.append(f"capability_deltas_unreadable:{surface}:{slot_id}")
            deltas = []
        receipt = {
            "surface": surface, "slot_id": slot_id, "actor_status": status,
            "configured": row, "dispatched": dispatched, "observed": observed,
            "model_verification": "not_requested", "capability_delta": deltas,
            **({"api_response_target": response_target or None} if expected_kind == "api_chat" else {}),
        }
        # The synthetic prompt binds the paid seat even when the engine received no tier.
        if (prompt_slot.get("route") == "agent_session"
                and (tier := prompt_slot.get("processing_preference")) in ("", *CALL_TIERS)):
            receipt["identity"] = {"processing_preference": tier}
        receipts.append(receipt)

        message = _object(response.get("message"))
        transcript = str(message.get("session_transcript") or "")
        if transcript:
            provenance = _object(usage.get("verdict_provenance"))
            digest = hashlib.sha256(transcript.encode("utf-8", "replace")).hexdigest()
            redaction_rules = _object(_object(actor.get("response_ref")).get("redaction")).get("rules")
            transcript_redacted = any(
                str(item.get("path") or "").startswith("$.message.session_transcript")
                for item in (redaction_rules if isinstance(redaction_rules, list) else ()) if isinstance(item, dict)
            )
            try:
                declared_chars = int(provenance.get("raw_transcript_chars"))
            except (TypeError, ValueError):
                declared_chars = -1
            provenance_matches = declared_chars == len(transcript) and str(
                provenance.get("raw_transcript_sha256") or ""
            ) == digest
            if not provenance_matches and not transcript_redacted:
                mismatches.append(f"session_transcript_mismatch:{surface}:{slot_id}")
            transcripts.append({
                "surface": surface, "slot_id": slot_id,
                "sha256": digest, "chars": len(transcript),
                "source_redacted": transcript_redacted,
                "source_provenance_verified": provenance_matches,
                "transcript": transcript,
            })

        if not response or (status == "responded" and not usage):
            mismatches.append(f"response_receipt_absent:{surface}:{slot_id}")
        if not usage:
            continue
        expected_target = str(route.get("target_id") or "")
        if observed_kind != expected_kind:
            mismatches.append(
                f"route_kind_mismatch:{surface}:{slot_id}:"
                f"{expected_kind}->{observed_kind or 'absent'}"
            )
        if not response_target:
            mismatches.append(f"model_absent:{surface}:{slot_id}")
        if expected_kind == "agent_session":
            bind_session_execution(drive_root, runs, actor=actor, request=request, usage=usage,
                                   transcript=transcript, receipt=receipt, subject=subject or {},
                                   owner=owner, payer=root_task_id, mismatches=mismatches)
        elif expected_kind == "api_chat":
            from ouroboros.provider_models import parse_claudexor_model, provider_for_model

            expected_provider = provider_for_model(expected_target)
            if provider != expected_provider:
                mismatches.append(
                    f"provider_mismatch:{surface}:{slot_id}:"
                    f"{expected_provider}->{provider or 'absent'}"
                )
            # This lane binds the configured and response-receipt targets; a missing answer label is
            # not a routing failure. Keep contradictions about that target even if the reply names a model.
            expected_identity = _api_model_identity(expected_target)
            if expected_provider == "local":
                from ouroboros.local_model_server import LOCAL_WIRE_MODEL

                expected_identity = _api_model_identity(LOCAL_WIRE_MODEL)
            if response_target and expected_identity != _api_model_identity(response_target):
                mismatches.append(
                    f"model_mismatch:{surface}:{slot_id}:{expected_target}->{response_target}"
                )
                receipt["model_verification"] = "mismatch"
            elif response_target:
                reported_target = expected_target
                if expected_provider == "claudexor":
                    with contextlib.suppress(ValueError):  # a malformed historical target gains no alias
                        _, reported_target = parse_claudexor_model(expected_target)
                receipt["model_verification"] = (
                    "not_reported" if not observed_model else
                    "exact" if _api_model_identity(reported_target) == _api_model_identity(observed_model)
                    else "reported_different"
                )
        applied_effort = str(usage.get("applied_effort") or "")
        if applied_effort and applied_effort != str(row.get("effort") or ""):
            mismatches.append(
                f"effort_mismatch:{surface}:{slot_id}:"
                f"{row.get('effort') or 'absent'}->{applied_effort}"
            )
    return receipts, sorted(set(mismatches)), transcripts


def finalize_contributor_outcome(
    *, outcome: dict, exit_code: int, mismatches: list[str],
) -> tuple[int, dict]:
    """Turn execution-receipt drift into the contributor lane's typed outcome.

    Nothing about WHICH files the proposal touches is consulted: the lane always
    executes the installed body's review flow and rules, never the proposal's
    copy (D31), so there is no per-proposal trust downgrade left to apply.

    Drift fails an otherwise-passing run closed. A run that is already blocked
    keeps its own cause, message and exit code as the headline — a stop before
    or during dispatch always leaves seats without receipts, a symptom of that
    cause — and carries the mismatches beside it (#1568).
    """
    if mismatches and outcome.get("status") == "blocked" and str(outcome.get("block_reason") or ""):
        note = (f"{len(mismatches)} execution-receipt mismatch(es) are recorded beside this "
                "result (execution_receipt_mismatches).")
        message = str(outcome.get("message") or "")
        return exit_code or 3, {**outcome, "message": f"{message} {note}" if message else note,
                                "execution_receipt_mismatches": mismatches}
    if mismatches:
        original_block_reason = str(outcome.get("block_reason") or "")
        original_message = str(outcome.get("message") or "")
        exit_code = 3
        outcome = {
            **outcome,
            "status": "blocked",
            "block_reason": "execution_receipt_mismatch",
            "message": (
                "Configured reviewer slots did not match their observed execution "
                "receipts; the run is preserved as incomplete evidence."
            ),
            "execution_receipt_mismatches": mismatches,
            **({"original_block_reason": original_block_reason}
               if original_block_reason else {}),
            **({"original_message": original_message} if original_message else {}),
        }
    return exit_code, outcome


# The wrapper's exit vocabulary and the contributor profile the packet declares
# (``run_external_review`` pins the same literals).
CONTRIBUTOR_PROFILE = "external_pr_readiness"
EXIT_CLASS = {0: "passed", 1: "genuine_review_block", 3: "infrastructure"}


def _json_text(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _write_json(path: pathlib.Path, value) -> None:
    path.write_text(_json_text(value) + "\n", encoding="utf-8")


_NATIVE_SEPARATORS = tuple(sep for sep in (os.sep, os.altsep) if sep)


def _public_text(text: str, replacements: list[tuple[str, str]]) -> str:
    """Machine-local roots become their placeholders. A value that IS a path under
    one of them (one line, the root then a separator) also gets posix separators,
    so the packet reads the same on every OS; other text keeps its characters."""
    is_path = "\n" not in text and any(
        raw and text.startswith(raw) and text[len(raw):len(raw) + 1] in ("", *_NATIVE_SEPARATORS)
        for raw, _replacement in replacements
    )
    for raw, replacement in replacements:
        if raw:
            text = text.replace(raw, replacement)
    if is_path:
        for sep in _NATIVE_SEPARATORS:
            text = text.replace(sep, "/")
    return text


def replace_public_paths(value, replacements: list[tuple[str, str]]):
    if isinstance(value, dict):
        return {
            str(key): replace_public_paths(item, replacements)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [replace_public_paths(item, replacements) for item in value]
    if isinstance(value, str):
        return _public_text(value, replacements)
    return value


def public_projection(value, *, replacements: list[tuple[str, str]]):
    """Apply the runtime secret scrubber and remove machine-local path prefixes."""
    from ouroboros.observability import redact_projection

    redacted = redact_projection(value).value
    return replace_public_paths(redacted, replacements)


def contributor_result(exit_code: int) -> str:
    """The exit code is the whole input: no proposal fact downgrades a result."""
    if exit_code != 0:
        return "BLOCKED" if exit_code == 1 else "INCOMPLETE"
    return "READY_FOR_INTEGRATION"


def review_verdict(review_record: dict, outcome: dict) -> dict:
    """What the review itself concluded, read from its record and reported apart from the packet's readiness."""
    from ouroboros.review_ledger import HEAVY_VERDICT_FIELDS

    keys = ("record_id", "available", "state", "source", "durable")
    if drift := outcome.get("subject_mismatches"):
        return {**{key: review_record[key] for key in keys if key in review_record}, "subject_mismatches": drift}
    return {key: review_record[key] for key in (*keys, "aggregate", "per_question", *HEAVY_VERDICT_FIELDS)
            if key in review_record}


def verdict_summary(verdict: dict, outcome: dict, exit_code: int) -> str:
    """The console's two lines: the review's own verdict, then the readiness of this packet's evidence."""
    return f"{_verdict_line(verdict)}\n{_readiness_line(outcome, exit_code)}"


def _verdict_line(verdict: dict) -> str:
    record = verdict.get("record_id") or ""
    if verdict.get("subject_mismatches"):
        said = "none for this proposal, the record names another subject"
    elif not verdict.get("available") and verdict.get("source") != "operation_result":
        said = "none, no review record is available" + (f" (record {record})" if record else "")
    else:
        questions = ", ".join(f"{part} {answer}" for part, answer in (verdict.get("per_question") or {}).items())
        findings = ", ".join(f"{len(verdict.get(key) or [])} {key.split('_')[0]}"
                             for key in ("critical_findings", "advisory_findings", "additional_findings"))
        if verdict.get("source") == "operation_result":
            gap = "not durably settled" if verdict.get("durable") is False else "ledger could not be reread"
            source = f"operation result for {record}, {gap}"
        else:
            source = f"record {record}, {verdict.get('state') or 'state unknown'}"
        said = (f"{verdict.get('aggregate') or 'none'} ({source}; "
                f"{questions or 'no question answered'}; findings: {findings})")
    return f"Review verdict: {said}."


def _readiness_line(outcome: dict, exit_code: int) -> str:
    reason, gaps = str(outcome.get("block_reason") or ""), len(outcome.get("execution_receipt_mismatches") or [])
    deferred = ", ".join(str(item.get("item") or "") for item in outcome.get("landing_obligations") or [])
    return (f"Readiness: {contributor_result(exit_code)}, exit {exit_code}"
            + (f" ({reason})" if reason else "")
            + (f"; {gaps} execution-receipt gap(s) in review_execution.mismatches" if gaps else "")
            + (f"; deferred to the maintainers' landing: {deferred}" if deferred else "") + ".")


def write_contributor_packet(
    *,
    output_dir: pathlib.Path,
    snapshot: dict,
    resolved_config: dict,
    outcome: dict,
    exit_code: int,
    evidence_refs: list[dict],
    cost_report: dict,
    elapsed_sec: float,
    seats: list[dict],
    review_record: dict,
    execution_receipts: list[dict],
    execution_mismatches: list[str],
    session_transcripts: list[dict],
    degraded_reasons: list[str],
    replacements: list[tuple[str, str]],
    plan_reread_gap: str = "",
) -> pathlib.Path:
    result = contributor_result(exit_code)
    disclosed = {"observed_display_label": "observed_model_is_display_label",
                 "requested_window_unverified": "requested_context_window_unverified"}
    telemetry_limitations = [
        f"{item.get('surface')}:{item.get('slot_id')}:{disclosed[item['model_verification']]}"
        for item in execution_receipts
        if item.get("model_verification") in disclosed
    ]
    if plan_reread_gap:
        telemetry_limitations.append(f"slot_plan_reread_unverified:{plan_reread_gap}")
    public = functools.partial(public_projection, replacements=replacements)
    public_transcripts = public(session_transcripts)
    for item in public_transcripts:
        transcript = str(item.get("transcript") or "")
        item["chars"] = len(transcript)
        item["sha256"] = hashlib.sha256(transcript.encode("utf-8", "replace")).hexdigest()
    evidence = {
        "schema_version": 3,
        "review_profile": CONTRIBUTOR_PROFILE,
        "result": result,
        "complete": exit_code == 0,
        "exit_code": exit_code,
        "exit_class": EXIT_CLASS.get(exit_code, "unknown"),
        "reviewed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot": {key: value for key, value in snapshot.items() if key not in ("patch", "installed_head_sha")},
        "review_config": resolved_config,
        "review_execution": {
            "receipts": execution_receipts,
            "mismatches": execution_mismatches,
            "consistent": not execution_mismatches,
            "telemetry_limitations": telemetry_limitations,
            "session_transcript_artifacts": [
                {key: value for key, value in item.items() if key != "transcript"}
                for item in public_transcripts
            ],
            "effort_note": (
                "Configured effort is recorded under configured slots. Applied effort "
                "is null unless the execution route exposes it."
            ),
        },
        "review_completeness": {
            "contract": "production_pool_quorum_plus_coupling",
            "degraded_reasons": list(degraded_reasons),
        },
        "advisory": {
            "included": False,
            "reason": "excluded_by_external_pr_readiness_profile",
        },
        "release_metadata": {
            "contributor_version_bump_required": False,
            "owner": "maintainer_final_landing",
            "final_production_review_required": True,
        },
        "trust": {
            "execution_receipts_consistent": not execution_mismatches,
            # Diagnostic evidence only, never a gate (D31).
            "review_substrate_changed": snapshot.get("review_substrate_changed", []),
            "installed_body_execution": {
                "statement": (
                    "The installed body's review flow and rules ran this review: the "
                    "wrapper ran from a clean checkout that does not contain the "
                    "proposal, and the review operation froze base..head as a subject "
                    "it only reads (D31)."
                ),
                "executing_checkout_head": snapshot.get("installed_head_sha"),
                "rules_source": (review_record.get("checklist") or {}).get("rules_source"),
            },
            "note": (
                "Contributor evidence is not merge authorization or cryptographic "
                "proof of execution."
            ),
        },
        "production_outcome": outcome,
        "review_record": review_record,
        "raw_evidence_refs": evidence_refs,
        "cost_report": cost_report,
        "budget": {
            "run_cap_usd": (resolved_config.get("data_isolation") or {}).get("run_cap_usd"),
            "authority": "isolated_review_ledger",
            "note": ("The run cap is the whole global limit of a ledger that starts empty and sees no "
                     "host spend or concurrent host work; agent-session seats are recorded at settlement."),
        },
        "elapsed_sec": round(elapsed_sec, 1),
    }
    public_evidence = public(evidence)
    sep = "=" * 80
    full_output = "\n".join([
        sep, "CONTRIBUTOR REVIEW EVIDENCE", sep,
        _json_text(public_evidence),
        sep, "REVIEW POOL SEAT RECORDS (ledger rows with retained answers, full, redacted)", sep,
        _json_text(public(seats)),
        sep, "AGENT SESSION TRANSCRIPTS (full, redacted)", sep,
        _json_text(public_transcripts),
    ])
    staged = pathlib.Path(tempfile.mkdtemp(prefix=".review-packet-", dir=output_dir))
    unrestored = []
    try:
        evidence_path, full_output_path, outcome_path, packet_path = (
            staged / name for name in ("review-evidence.json", "full-output.txt", "outcome.json", "review-packet.zip")
        )
        _write_json(evidence_path, public_evidence)
        full_output_path.write_text(full_output + "\n", encoding="utf-8")
        _write_json(outcome_path, public(_outcome_document(review_record, outcome, exit_code)))
        with zipfile.ZipFile(packet_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in (evidence_path, outcome_path, full_output_path):
                archive.write(path, arcname=path.name)
        # Publish the shareable packet last. Restore changed sidecars on a failed rename;
        # separate file replacements are not a transaction.
        published = []
        try:
            for path in (full_output_path, evidence_path, outcome_path):
                target = output_dir / path.name
                backup = None
                if target.is_symlink() or target.is_file():
                    backup = staged / (path.name + ".previous")
                    shutil.copy2(target, backup, follow_symlinks=False)
                path.replace(target)
                published.append((target, backup))
            packet_path.replace(output_dir / packet_path.name)
        except OSError as exc:
            for target, backup in reversed(published):
                try:
                    if backup is None:
                        target.unlink()
                    else:
                        backup.replace(target)
                except OSError:
                    unrestored.append(target.name)
            if unrestored:
                raise OSError(f"{exc}; could not restore {', '.join(unrestored)}; "
                              f"staging and remaining backups retained at {staged}") from exc
            raise
    finally:
        if not unrestored:
            shutil.rmtree(staged, ignore_errors=True)
    return output_dir / packet_path.name


def _outcome_document(review_record: dict, outcome: dict, exit_code: int) -> dict:
    return {"exit_code": exit_code, "result": contributor_result(exit_code), "outcome": outcome,
            "review_verdict": review_verdict(review_record, outcome)}


def emit_contributor_packet(*, output_dir: pathlib.Path, review_record: dict, outcome: dict, exit_code: int,
                            replacements: list[tuple[str, str]], **evidence) -> int:
    """Report the judgment immediately; report successful readiness only after publication."""
    from ouroboros.utils import write_text_atomic

    public = functools.partial(public_projection, replacements=[(str(output_dir), "$OUTPUT_DIR"), *replacements])
    print(public(_verdict_line(review_verdict(review_record, outcome))), file=sys.stderr)
    try:
        packet_path = write_contributor_packet(output_dir=output_dir, review_record=review_record, outcome=outcome,
                                               exit_code=exit_code, replacements=replacements, **evidence)
    except (OSError, ValueError, RuntimeError) as exc:
        incomplete = {**outcome, "status": "blocked", "block_reason": "packet_write_failed",
                      "message": f"Could not publish the review packet ({type(exc).__name__}: {exc}). "
                                 "Existing artifacts may be from a previous invocation."}
        print(public(_readiness_line(incomplete, 3) + "\n" + incomplete["message"]), file=sys.stderr)
        try:
            write_text_atomic(output_dir / "outcome.json", _json_text(public(_outcome_document(review_record, incomplete, 3))) + "\n")
        except (OSError, ValueError) as receipt_error:
            print(public(f"Could not update outcome.json; do not use it for this invocation ({receipt_error})."),
                  file=sys.stderr)
        return 3
    print(public(_readiness_line(outcome, exit_code)), file=sys.stderr)
    print(f"Artifacts: {output_dir}", file=sys.stderr)
    print(f"Shareable packet: {packet_path}", file=sys.stderr)
    try:
        print((output_dir / "full-output.txt").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(public(f"Could not display full-output.txt ({exc}); the review packet was written."), file=sys.stderr)
    return exit_code
