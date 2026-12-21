"""The usage store's rolling-period reads: bound a tail once, then capture short chunks.

``usage_store.Txn`` supplies the connection and holds its transaction. These reads
own only the selection and projection; the Costs reducer prices and groups outside
that hold. One-shot sessions contribute credit selections, never model-call costs.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from ouroboros.usage_ledger import USAGE_LOCK_TIMEOUT_SEC

# One physical attempt, an older row without a kind included; never a session, unmetered dispatch or folded history.
ATTEMPT_ROW = "COALESCE(kind, 'attempt')='attempt'"
_RESERVED_CALL = f"{ATTEMPT_ROW} AND julianday(ts_reserved)>=julianday(?3)"
_CHUNK = "rowid>=?1 AND rowid<?2"


class PeriodReads:
    """Rolling-period projections on the transaction's already held connection."""

    conn: sqlite3.Connection

    def period_bounds(self, since_epoch: float) -> tuple[int, int]:
        """Every model call reserved at or after ``since_epoch`` stands in ``[first, end)`` rowids.

        A row keeps its place and its last record's time only grows: rows are appended (a live call at its
        reservation, an imported one in the order of its last record), so every row from the period's first call
        on was last written inside the period, give or take the wait of a writer that stamped before it took
        the store's lock. A bisection of point reads on that time therefore never lands past the first call; a
        row revised long after its own time, or one without a parseable time, can only draw it earlier. Membership
        is the caller's filter on the reservation instant, so position decides the cost of a read and never what it
        counts. The ledger's rows are kilobytes each: a period is read from here on, never by walking the ledger.
        """
        end = int(self.conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM attempts").fetchone()[0]) + 1
        floor, low, high = float(since_epoch) - USAGE_LOCK_TIMEOUT_SEC, 1, end
        while low < high:
            middle = (low + high) // 2
            probe = self.conn.execute("SELECT rowid, ts_last_epoch FROM attempts WHERE rowid>=? ORDER BY rowid LIMIT 1",
                                      (middle,)).fetchone()
            if probe is None or probe["ts_last_epoch"] is None or float(probe["ts_last_epoch"]) >= floor:
                high = middle
            else:
                low = int(probe["rowid"]) + 1
        return low, end

    def period_models(self, first: int, end: int, since_iso: str) -> list[dict[str, Any]]:
        """Per model and route: the model calls of rowids ``[first, end)`` reserved since ``since_iso``: how many
        were sent, are still open, settled with or without a price, their settled cost and reported tokens. Input is
        classed only from reported cache counts. Project the legacy write-validity flag before grouping:
        LIMIT -1 keeps SQLite from flattening the subquery and carrying the whole extra through the sorter.
        """
        return [dict(record) for record in self.conn.execute(f"""
            SELECT COALESCE(model, '') AS model, COALESCE(provider, '') AS provider,
                SUM(state IN ('dispatched','settled','unresolved')) AS calls,
                SUM(CASE WHEN state='settled' AND cost_usd IS NOT NULL THEN CAST(cost_usd AS REAL) ELSE 0 END) AS usd,
                SUM(state='settled' AND cost_usd IS NULL) AS unpriced_rows,
                SUM(state='settled' AND cost_usd IS NOT NULL) AS priced_rows,
                SUM(state IN ('reserved','dispatched','unresolved')) AS open_rows,
                SUM(COALESCE(completion_tokens, 0)) AS completion_tokens,
                SUM(COALESCE(cached_tokens, 0)) AS cached_tokens, SUM(COALESCE(cache_write_tokens, 0)) AS cache_write_tokens,
                SUM(CASE WHEN cached_tokens IS NOT NULL AND cache_write_tokens IS NOT NULL
                    THEN MAX(0, COALESCE(prompt_tokens, 0) - cached_tokens - cache_write_tokens) ELSE 0 END) AS uncached_tokens,
                SUM(prompt_tokens IS NOT NULL AND (cached_tokens IS NULL OR cache_write_tokens IS NULL)) AS uncounted_calls,
                SUM(CASE WHEN cached_tokens IS NULL OR cache_write_tokens IS NULL THEN MAX(0, COALESCE(prompt_tokens, 0)
                    - COALESCE(cached_tokens, 0) - COALESCE(cache_write_tokens, 0)) ELSE 0 END) AS uncounted_input_tokens
            FROM (SELECT model, provider, state, cost_usd, prompt_tokens, completion_tokens, cached_tokens,
                CASE WHEN cache_write_tokens IS NULL THEN NULL WHEN json_extract(extra, '$.cache_write_tokens_invalid')
                    THEN NULL ELSE cache_write_tokens END AS cache_write_tokens
                FROM attempts WHERE {_CHUNK} AND {_RESERVED_CALL} LIMIT -1) GROUP BY 1, 2
        """, (int(first), int(end), str(since_iso)))]

    def period_settled_calls(
        self, first: int, end: int, since_iso: str, *, credit_since: float | None = None,
    ) -> list[dict[str, Any]]:
        """One chunk of the settled calls' token, dispatch and tariff evidence. An optional numeric lower bound
        also admits recorded credit selections: raw calls by reservation, single-record sessions by collection.
        Costs validates the evidence and both exact time bounds outside the transaction.
        """
        cost_call = (f"{_RESERVED_CALL} AND state='settled' "
                     "AND (cache_write_tokens>0 OR cost_usd IS NOT NULL OR prompt_tokens IS NOT NULL)")
        credit_evidence = f"""CASE
            WHEN kind='subscription_session' AND ts_last_epoch>=?4 AND instr(extra, '"creditAdmissions"')>0
                THEN json_extract(extra, '$.attempt_execution')
            WHEN ?4 IS NOT NULL AND provider='claudexor' AND {_RESERVED_CALL} AND state!='reserved'
                AND instr(extra, '"credit_admissions"')>0 THEN json_extract(extra, '$.credit_admissions') END"""
        return [dict(record) for record in self.conn.execute(f"""
            SELECT COALESCE(model, '') AS model, COALESCE(provider, '') AS provider,
                COALESCE(prompt_cache_ttl, '') AS prompt_cache_ttl, prompt_tokens, completion_tokens, cached_tokens,
                cache_write_tokens, CAST(cost_usd AS REAL) AS usd, ts_dispatched,
                json_type(extra, '$.cost_evidence.usage') IS NOT NULL AS retained_usage,
                json_extract(extra, '$.cache_write_tokens_invalid') AS cache_write_tokens_invalid,
                json_extract(extra, '$.service_tier') AS service_tier,
                json_type(extra, '$.provider_reported_cost_only')='true' AS provider_reported_cost_only,
                json_extract(extra, '$.manual_tariff') AS manual_tariff,
                json_extract(extra, '$.cost_evidence.cloudru_tariff') AS cloudru_tariff,
                json_extract(extra, '$.cost_evidence.tariff_pricing.unpriced') AS tariff_unpriced,
                json_extract(extra, '$.provider_receipt_binding.endpoint') AS receipt_endpoint,
                CASE WHEN COALESCE(json_type(extra, '$.processing'), 'null')='null' THEN 1 ELSE
                    json_extract(extra, '$.processing.observed')='standard'
                    AND json_array_length(extra, '$.processing.observedNative')=1
                    AND json_extract(extra, '$.processing.observedNative[0]')='default' END AS base_router_processing,
                json_extract(extra, '$.physical_context.prefix') AS prefix,
                json_extract(extra, '$.response_provider') AS response_provider,
                CASE WHEN cache_write_tokens IS NOT NULL THEN
                    NULLIF(json_quote(json_extract(extra, '$.cache_write_tokens_by_ttl')), 'null') END AS write_split,
                ({cost_call}) AS cost_call, kind,
                CASE kind WHEN 'subscription_session' THEN ts_last ELSE ts_reserved END AS credit_stamp,
                {credit_evidence} AS credit_evidence,
                CASE WHEN provider='claudexor' THEN json_extract(extra, '$.credit_operation_id') END AS credit_operation_id
            FROM attempts WHERE {_CHUNK} AND (cost_call OR credit_evidence IS NOT NULL)
        """, (int(first), int(end), str(since_iso), credit_since))]
