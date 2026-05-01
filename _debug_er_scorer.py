"""One-shot reproducer to test ER scorer asymmetry hypothesis (H1)."""
import json, time, os, sys

# #region agent log
LOG_PATH = "/Users/anmol/Projects/CS298/lightrag-assistant/.cursor/debug-6b660c.log"
def _log(location, message, data, hypothesis):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    entry = {
        "sessionId": "6b660c",
        "id": f"log_{int(time.time()*1000)}_{hypothesis}",
        "timestamp": int(time.time() * 1000),
        "location": location,
        "message": message,
        "data": data,
        "runId": "er-scorer-repro",
        "hypothesisId": hypothesis,
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
# #endregion

sys.path.insert(0, "/Users/anmol/Projects/CS298/lightrag-assistant")
from duplicate_node_benchmark import _compute_er_metrics, _normalize_pair
from benchmark_data_loader import load_item_by_id

LATE_JSON = "benchmarks/mythology/multi_pass/duplicate_node_metrics_mythology_013_relaxed_20260417_211742.json"
with open(LATE_JSON) as f:
    late = json.load(f)

item = load_item_by_id("mythology_013")
expected = item.expected_alias_pairs
merged = late["details"]["merged_aliases"]

predicted_norm = {tuple(sorted(_normalize_pair(m["kept_node"], m["merged_alias"]))) for m in merged}
expected_lower = {tuple(sorted({s.lower() for s in p})) for p in expected}
expected_stripped = {tuple(sorted(_normalize_pair(*list(p)))) for p in expected}

_log("duplicate_node_benchmark.py:85", "expected_norm uses lower() only (current code)",
     {"expected_norm_only_lowered": sorted(list(expected_lower))}, "H1")
_log("duplicate_node_benchmark.py:68", "_normalize_pair strips leading articles (predicted)",
     {"predicted_after_norm": sorted(list(predicted_norm))}, "H1")

actual = _compute_er_metrics(merged, expected)
_log("duplicate_node_benchmark.py:_compute_er_metrics", "ER metrics with ASYMMETRIC normalization (current code)",
     {"tp": actual["tp"], "fp": actual["fp"], "fn": actual["fn"],
      "missed_pairs": actual["missed_pairs"][:10],
      "spurious_merges": actual["spurious_merges"][:10]}, "H1")

sym_tp = len(predicted_norm & expected_stripped)
sym_fp = len(predicted_norm - expected_stripped)
sym_fn = len(expected_stripped - predicted_norm)
_log("duplicate_node_benchmark.py:_compute_er_metrics", "ER metrics if SYMMETRIC normalization applied to expected too",
     {"tp": sym_tp, "fp": sym_fp, "fn": sym_fn,
      "missed_after_sym": sorted(list(expected_stripped - predicted_norm)),
      "tp_pairs_after_sym": sorted(list(predicted_norm & expected_stripped))}, "H1")

print(f"asymmetric (current): TP={actual['tp']} FP={actual['fp']} FN={actual['fn']}")
print(f"symmetric (proposed): TP={sym_tp} FP={sym_fp} FN={sym_fn}")
