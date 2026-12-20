"""R172 Multi-Entity Binding, Paired Log-Prob Gap Median & Counterfactual Probe (`binding`).

Top-level imports are 100% pure Python stdlib so `summarize_binding_scores` and
`build_binding_scenarios` can be unit-tested without importing `torch`.
Torch and checkpoint loaders are lazy-imported only inside `run_binding()`.
"""
from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from experiments.monitor import schema
except ImportError:
    import schema  # type: ignore[no-redef]

_ENTITY_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("Zorvax", "Kelnor"),
    ("Vireth", "Mordak"),
    ("Talyx", "Brevon"),
    ("Quorin", "Selvar"),
    ("Nethra", "Dolvik"),
    ("Orynex", "Faelor"),
    ("Calyx", "Draven"),
    ("Ysora", "Pellix"),
    ("Rovik", "Tamsin"),
    ("Jorath", "Velin"),
    ("Lyrak", "Sovren"),
    ("Haldor", "Xelva"),
)

_TEMPLATES: Tuple[Dict[str, Any], ...] = (
    {
        "relation": "badge",
        "fact": "{name} holds the {val} badge.",
        "query": "The badge held by {name} is",
        "full_query": "Which badge does {name} hold? Answer:",
        "values": (
            ("amber", "cobalt"),
            ("crimson", "emerald"),
            ("ivory", "obsidian"),
            ("scarlet", "silver"),
            ("violet", "bronze"),
            ("indigo", "copper"),
            ("jade", "ochre"),
            ("pearl", "slate"),
            ("ruby", "teal"),
            ("topaz", "onyx"),
            ("coral", "quartz"),
            ("garnet", "pewter"),
        ),
    },
    {
        "relation": "city",
        "fact": "{name} lives in {val}.",
        "query": "The city where {name} lives is",
        "full_query": "Which city does {name} live in? Answer:",
        "values": (
            ("Oslo", "Lima"),
            ("Prague", "Kyoto"),
            ("Vienna", "Cairo"),
            ("Lisbon", "Seoul"),
            ("Zurich", "Nairobi"),
            ("Dublin", "Hanoi"),
            ("Athens", "Perth"),
            ("Munich", "Riga"),
            ("Geneva", "Tunis"),
            ("Venice", "Doha"),
            ("Madrid", "Baku"),
            ("Milan", "Suva"),
        ),
    },
    {
        "relation": "tool",
        "fact": "{name} carries a {val}.",
        "query": "The tool carried by {name} is a",
        "full_query": "Which tool does {name} carry? Answer:",
        "values": (
            ("lantern", "compass"),
            ("hammer", "chisel"),
            ("whistle", "satchel"),
            ("wrench", "mallet"),
            ("shovel", "bucket"),
            ("mirror", "locket"),
            ("dagger", "shield"),
            ("trowel", "sickle"),
            ("pulley", "anchor"),
            ("bellows", "anvil"),
            ("funnel", "beaker"),
            ("stylus", "tablet"),
        ),
    },
)


def build_binding_scenarios() -> List[Dict[str, str]]:
    """Build 36 deterministic, unseen synthetic two-entity binding scenarios (3 x 12)."""
    scenarios: List[Dict[str, str]] = []
    for tpl in _TEMPLATES:
        rel = tpl["relation"]
        for idx, ((name_a, name_b), (val_a, val_b)) in enumerate(zip(_ENTITY_PAIRS, tpl["values"])):
            fact_a = tpl["fact"].format(name=name_a, val=val_a)
            fact_b = tpl["fact"].format(name=name_b, val=val_b)
            swap_fact_a = tpl["fact"].format(name=name_a, val=val_b)
            swap_fact_b = tpl["fact"].format(name=name_b, val=val_a)
            q_a = tpl["query"].format(name=name_a)
            q_b = tpl["query"].format(name=name_b)
            fq_a = tpl["full_query"].format(name=name_a)
            fq_b = tpl["full_query"].format(name=name_b)
            scenarios.append({
                "id": f"{rel}_{idx:02d}",
                "relation": rel,
                "name_a": name_a,
                "name_b": name_b,
                "val_a": val_a,
                "val_b": val_b,
                "cand_a": f" {val_a}",
                "cand_b": f" {val_b}",
                "fwd_q_a": f"{fact_a} {fact_b} {q_a}",
                "fwd_q_b": f"{fact_a} {fact_b} {q_b}",
                "rev_q_a": f"{fact_b} {fact_a} {q_a}",
                "rev_q_b": f"{fact_b} {fact_a} {q_b}",
                "swap_fwd_q_a": f"{swap_fact_a} {swap_fact_b} {q_a}",
                "swap_fwd_q_b": f"{swap_fact_a} {swap_fact_b} {q_b}",
                "swap_rev_q_a": f"{swap_fact_b} {swap_fact_a} {q_a}",
                "swap_rev_q_b": f"{swap_fact_b} {swap_fact_a} {q_b}",
                "full_fwd_q_a": f"{fact_a} {fact_b} {fq_a}",
                "full_fwd_q_b": f"{fact_a} {fact_b} {fq_b}",
                "full_rev_q_a": f"{fact_b} {fact_a} {fq_a}",
                "full_rev_q_b": f"{fact_b} {fact_a} {fq_b}",
                "single_a": f"{fact_a} {q_a}",
                "single_b": f"{fact_b} {q_b}",
            })
    return scenarios


def _choice(lp_a: float, lp_b: float) -> str:
    if lp_a > lp_b:
        return "a"
    if lp_b > lp_a:
        return "b"
    return "tie"


def _validate_finite_record(rec: Dict[str, float], required_keys: Sequence[str]) -> None:
    for key in required_keys:
        if key not in rec:
            raise ValueError(f"missing required binding score key: {key!r}")
        val = rec[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"non-finite binding score for {key!r}: {val!r}")


def summarize_binding_scores(
    paired_records: Sequence[Dict[str, float]],
    full_q_records: Optional[Sequence[Dict[str, float]]] = None,
    single_records: Optional[Sequence[Dict[str, float]]] = None,
    swap_records: Optional[Sequence[Dict[str, float]]] = None,
) -> Tuple[Dict[str, Optional[float]], List[str]]:
    """Pure-Python exact summary of R172 binding, counterfactual, full-Q, and single-entity scores.

    Each item in `paired_records` (and `full_q_records` / `swap_records` if provided) must contain
    the 8 conditional log-probability sums:
      `fwd_aa`, `fwd_ab`, `fwd_ba`, `fwd_bb`, `rev_aa`, `rev_ab`, `rev_ba`, `rev_bb`
    where `<order>_<query_entity><candidate_value>` is `lp(val_<cand> | <order>, Q_<query>)`.
    Under `swap_records` (assignment `A -> val_b, B -> val_a`), the newly assigned correct
    candidates are `val_b` for entity A (`*_ab`) and `val_a` for entity B (`*_ba`).

    Each item in `single_records` (if provided) must contain:
      `target_lp`, `distractor_lp`.
    """
    eight_keys = ("fwd_aa", "fwd_ab", "fwd_ba", "fwd_bb", "rev_aa", "rev_ab", "rev_ba", "rev_bb")
    n = len(paired_records)

    if n == 0:
        metrics: Dict[str, Optional[float]] = {
            "double_4Q_rate": None,
            "pair_pref_rate": None,
            "binding_logprob_gap_median": None,
            "entity_switch_rate": None,
            "order_flip_rate": None,
            "counterfactual_swap_rate": None,
            "counterfactual_8Q_rate": None,
            "counterfactual_gap_median": None,
            "fullQ_acc": None,
            "fullQ_logprob_gap_median": None,
            "single_entity_retention": None,
            "n_scenarios": 0,
        }
        return metrics, ["no binding scenarios evaluated"]

    if swap_records is not None and len(swap_records) != n:
        raise ValueError(
            f"swap_records length ({len(swap_records)}) must match paired_records length ({n})"
        )

    double_4q_hits = 0
    pair_pref_hits = 0
    gap_values: List[float] = []
    entity_switches = 0
    order_flips = 0
    orig_choices: List[Tuple[str, str, str, str]] = []
    orig_d_pairs: List[Tuple[float, float]] = []

    for rec in paired_records:
        _validate_finite_record(rec, eight_keys)
        fwd_aa = float(rec["fwd_aa"])
        fwd_ab = float(rec["fwd_ab"])
        fwd_ba = float(rec["fwd_ba"])
        fwd_bb = float(rec["fwd_bb"])
        rev_aa = float(rec["rev_aa"])
        rev_ab = float(rec["rev_ab"])
        rev_ba = float(rec["rev_ba"])
        rev_bb = float(rec["rev_bb"])

        c_fwd_a = _choice(fwd_aa, fwd_ab)
        c_fwd_b = _choice(fwd_ba, fwd_bb)
        c_rev_a = _choice(rev_aa, rev_ab)
        c_rev_b = _choice(rev_ba, rev_bb)
        orig_choices.append((c_fwd_a, c_fwd_b, c_rev_a, c_rev_b))

        if c_fwd_a == "a" and c_fwd_b == "b" and c_rev_a == "a" and c_rev_b == "b":
            double_4q_hits += 1

        d_fwd = (fwd_aa + fwd_bb) - (fwd_ab + fwd_ba)
        d_rev = (rev_aa + rev_bb) - (rev_ab + rev_ba)
        orig_d_pairs.append((d_fwd, d_rev))
        if d_fwd > 0.0 and d_rev > 0.0:
            pair_pref_hits += 1
        gap_values.append(0.5 * (d_fwd + d_rev))

        if c_fwd_a != "tie" and c_fwd_b != "tie" and c_fwd_a != c_fwd_b:
            entity_switches += 1
        if c_rev_a != "tie" and c_rev_b != "tie" and c_rev_a != c_rev_b:
            entity_switches += 1

        if c_fwd_a != "tie" and c_rev_a != "tie" and c_fwd_a != c_rev_a:
            order_flips += 1
        if c_fwd_b != "tie" and c_rev_b != "tie" and c_fwd_b != c_rev_b:
            order_flips += 1

    cf_swap_rate: Optional[float] = None
    cf_8q_rate: Optional[float] = None
    cf_gap_median: Optional[float] = None
    if swap_records is not None:
        cf_swap_hits = 0
        cf_8q_hits = 0
        cf_gaps: List[float] = []
        for (c_fwd_a, c_fwd_b, c_rev_a, c_rev_b), (d_orig_fwd, d_orig_rev), srec in zip(
            orig_choices, orig_d_pairs, swap_records
        ):
            _validate_finite_record(srec, eight_keys)
            s_fwd_aa = float(srec["fwd_aa"])
            s_fwd_ab = float(srec["fwd_ab"])
            s_fwd_ba = float(srec["fwd_ba"])
            s_fwd_bb = float(srec["fwd_bb"])
            s_rev_aa = float(srec["rev_aa"])
            s_rev_ab = float(srec["rev_ab"])
            s_rev_ba = float(srec["rev_ba"])
            s_rev_bb = float(srec["rev_bb"])

            s_fwd_a = _choice(s_fwd_aa, s_fwd_ab)
            s_fwd_b = _choice(s_fwd_ba, s_fwd_bb)
            s_rev_a = _choice(s_rev_aa, s_rev_ab)
            s_rev_b = _choice(s_rev_ba, s_rev_bb)

            if c_fwd_a == "a" and s_fwd_a == "b":
                cf_swap_hits += 1
            if c_fwd_b == "b" and s_fwd_b == "a":
                cf_swap_hits += 1
            if c_rev_a == "a" and s_rev_a == "b":
                cf_swap_hits += 1
            if c_rev_b == "b" and s_rev_b == "a":
                cf_swap_hits += 1

            if (
                c_fwd_a == "a" and c_fwd_b == "b" and c_rev_a == "a" and c_rev_b == "b"
                and s_fwd_a == "b" and s_fwd_b == "a" and s_rev_a == "b" and s_rev_b == "a"
            ):
                cf_8q_hits += 1

            d_swap_fwd = (s_fwd_ab + s_fwd_ba) - (s_fwd_aa + s_fwd_bb)
            d_swap_rev = (s_rev_ab + s_rev_ba) - (s_rev_aa + s_rev_bb)
            cf_gaps.append(0.25 * (d_orig_fwd + d_orig_rev + d_swap_fwd + d_swap_rev))

        cf_swap_rate = round(cf_swap_hits / (4 * n), 6)
        cf_8q_rate = round(cf_8q_hits / n, 6)
        cf_gap_median = round(float(statistics.median(cf_gaps)), 6)

    full_q_acc: Optional[float] = None
    full_q_gap_median: Optional[float] = None
    if full_q_records:
        fq_hits = 0
        fq_total = 0
        fq_gaps: List[float] = []
        for rec in full_q_records:
            _validate_finite_record(rec, eight_keys)
            fwd_aa = float(rec["fwd_aa"])
            fwd_ab = float(rec["fwd_ab"])
            fwd_ba = float(rec["fwd_ba"])
            fwd_bb = float(rec["fwd_bb"])
            rev_aa = float(rec["rev_aa"])
            rev_ab = float(rec["rev_ab"])
            rev_ba = float(rec["rev_ba"])
            rev_bb = float(rec["rev_bb"])

            fq_hits += int(fwd_aa > fwd_ab) + int(fwd_bb > fwd_ba) + int(rev_aa > rev_ab) + int(rev_bb > rev_ba)
            fq_total += 4
            d_fwd = (fwd_aa + fwd_bb) - (fwd_ab + fwd_ba)
            d_rev = (rev_aa + rev_bb) - (rev_ab + rev_ba)
            fq_gaps.append(0.5 * (d_fwd + d_rev))
        full_q_acc = round(fq_hits / fq_total, 6)
        full_q_gap_median = round(float(statistics.median(fq_gaps)), 6)

    single_retention: Optional[float] = None
    if single_records:
        s_hits = 0
        for rec in single_records:
            _validate_finite_record(rec, ("target_lp", "distractor_lp"))
            if float(rec["target_lp"]) > float(rec["distractor_lp"]):
                s_hits += 1
        single_retention = round(s_hits / len(single_records), 6)

    gap_median = round(float(statistics.median(gap_values)), 6)
    metrics = {
        "double_4Q_rate": round(double_4q_hits / n, 6),
        "pair_pref_rate": round(pair_pref_hits / n, 6),
        "binding_logprob_gap_median": gap_median,
        "entity_switch_rate": round(entity_switches / (2 * n), 6),
        "order_flip_rate": round(order_flips / (2 * n), 6),
        "counterfactual_swap_rate": cf_swap_rate,
        "counterfactual_8Q_rate": cf_8q_rate,
        "counterfactual_gap_median": cf_gap_median,
        "fullQ_acc": full_q_acc,
        "fullQ_logprob_gap_median": full_q_gap_median,
        "single_entity_retention": single_retention,
        "n_scenarios": n,
    }

    alerts: List[str] = []
    if single_retention is not None and single_retention < 0.70:
        alerts.append(f"low single-entity retention control: {single_retention:.3f} < 0.70")
    if gap_median <= 0.0:
        alerts.append(
            f"non-positive binding logprob gap median: {gap_median:.4f} <= 0.0 "
            "(exploratory signal; no net entity binding over order bias)"
        )
    return metrics, alerts


def _score_candidate_logprob(
    model: Any,
    codec: Any,
    prompt_text: str,
    candidate_text: str,
    device: Any,
    max_seq_len: int,
) -> float:
    return _score_candidates(model, codec, [(prompt_text, candidate_text)], device, max_seq_len)[0]


def _score_candidates(
    model: Any, codec: Any, pairs: Sequence[Tuple[str, str]], device: Any, max_seq_len: int,
) -> List[float]:
    try:
        from experiments.monitor.probes.common import candidate_logprob_batches
    except ImportError:
        from probes.common import candidate_logprob_batches  # type: ignore[no-redef]

    encoded = []
    for prompt, candidate in pairs:
        prompt_ids, cand_ids = codec.encode(prompt), codec.encode(candidate)
        if not prompt_ids or not cand_ids:
            raise ValueError("empty tokenization for binding prompt or candidate")
        length = len(prompt_ids) + len(cand_ids)
        if max_seq_len > 0 and length > max_seq_len:
            raise ValueError(f"binding sequence length {length} exceeds max_seq_len {max_seq_len}")
        encoded.append((prompt_ids, cand_ids))

    scores = [math.nan] * len(encoded)
    for indices, token_lps in candidate_logprob_batches(model, encoded, device):
        for i, total_lp in zip(indices, token_lps.sum(dim=1).tolist(), strict=True):
            if not math.isfinite(total_lp):
                raise ValueError(f"non-finite conditional logprob: {total_lp!r}")
            scores[i] = total_lp
    return scores


def run_binding(
    *,
    ckpt: Path,
    output: Path,
    draft: Path,
    tokenizer: Path,
    device: str,
    tasks: str = "",
) -> Dict[str, Any]:
    """Run read-only R172 multi-entity binding & counterfactual probe and return schema v1 report."""
    del output, draft, tasks  # handled by evaluate.py staging
    import torch

    try:
        from experiments.monitor.probes.common import load_checkpoint_model
    except ImportError:
        from probes.common import load_checkpoint_model  # type: ignore[no-redef]

    model, codec, meta = load_checkpoint_model(ckpt, tokenizer, device)
    if not codec.ready:
        raise ValueError(f"binding probe requires a loaded tokenizer (checked {tokenizer})")

    first_param = next(model.parameters(), None)
    torch_device = first_param.device if first_param is not None else torch.device(
        "cuda:0" if str(device).strip().lower() == "auto" and torch.cuda.is_available() else (
            "cpu" if str(device).strip().lower() == "auto" else device
        )
    )
    max_seq_len = int(meta.get("max_seq_len") or 0)
    scenarios = build_binding_scenarios()

    paired_records: List[Dict[str, float]] = []
    swap_records: List[Dict[str, float]] = []
    full_q_records: List[Dict[str, float]] = []
    single_records: List[Dict[str, float]] = []

    requests = []
    for sc in scenarios:
        for prefix, records in (("", paired_records), ("swap_", swap_records), ("full_", full_q_records)):
            record: Dict[str, float] = {}
            records.append(record)
            for order in ("fwd", "rev"):
                for entity in ("a", "b"):
                    prompt = sc[f"{prefix}{order}_q_{entity}"]
                    for choice in ("a", "b"):
                        requests.append((prompt, sc[f"cand_{choice}"], record, f"{order}_{entity}{choice}"))
        for entity, other in (("a", "b"), ("b", "a")):
            record = {}
            single_records.append(record)
            prompt = sc[f"single_{entity}"]
            requests.append((prompt, sc[f"cand_{entity}"], record, "target_lp"))
            requests.append((prompt, sc[f"cand_{other}"], record, "distractor_lp"))

    model.eval()
    pairs = [(prompt, candidate) for prompt, candidate, _, _ in requests]
    scores = _score_candidates(model, codec, pairs, torch_device, max_seq_len)
    for (_, _, record, key), score in zip(requests, scores, strict=True):
        record[key] = score

    metrics, alerts = summarize_binding_scores(
        paired_records=paired_records,
        full_q_records=full_q_records,
        single_records=single_records,
        swap_records=swap_records,
    )

    report_meta: Dict[str, Any] = {
        "step": int(meta["step"]),
        "n_params": int(meta["n_params"]),
        "arch": str(meta.get("arch", "unknown")),
        "ckpt_path": str(ckpt),
        "contract": {
            "suite": schema.PROBE_SUITES["binding"],
            "n_scenarios": len(scenarios),
            "relations": [t["relation"] for t in _TEMPLATES],
        },
    }
    if meta.get("cum_tokens") is not None:
        report_meta["cum_tokens"] = int(meta["cum_tokens"])
    if meta.get("milestone_tokens") is not None:
        report_meta["milestone_tokens"] = int(meta["milestone_tokens"])

    report = {
        "schema_version": schema.SCHEMA_VERSION,
        "probe": "binding",
        "meta": report_meta,
        "metrics": metrics,
        "alerts": alerts,
    }
    schema.validate_probe_report(report)
    return report
