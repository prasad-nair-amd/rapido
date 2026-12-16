#!/usr/bin/env python3
"""Published AMD Instinct datasheet figures, and the observed-vs-datasheet comparison.

Everything here is computed from a collected rapido JSON at report time, so the
comparison also works on files collected before this module existed.

The datasheet values are AMD's *peak theoretical* numbers. A real kernel never reaches
them, which is why every row carries a status threshold (SPEC_THRESHOLDS) calibrated to
what a healthy part achieves, and a note explaining the usual gap. The thresholds are
heuristics, not AMD guarantees.
"""
import re
from typing import Any, Dict, List, Optional

# Per-SKU published figures. None means "no published value known": the report says so
# rather than guessing. Compute rates are dense TFLOPS (TOPS for INT8); sparse is 2x.
#   matrix/vector: peak TFLOPS by precision      hbm_gib / hbm_gbps: capacity, bandwidth
#   xgmi_link_gbps: one Infinity Fabric link, one direction (datasheet quotes it bidirectional)
#   xgmi_links: links per GPU in the 8-GPU platform    pcie_gbps: PCIe Gen5 x16, one direction
GPU_DATASHEET_SPECS: Dict[str, Dict[str, Any]] = {
    "MI300X": {
        "arch": "CDNA 3",
        "vector": {"FP64": 81.7, "FP32": 163.4},
        "matrix": {"FP64": 163.4, "FP32": 163.4, "TF32": 653.7, "FP16": 1307.4,
                   "BF16": 1307.4, "FP8": 2614.9, "INT8": 2614.9},
        "hbm_type": "HBM3", "hbm_gib": 192, "hbm_gbps": 5300,
        "xgmi_link_gbps": 64, "xgmi_links": 7, "pcie_gbps": 64,
        "source": "AMD Instinct MI300X data sheet",
    },
    "MI325X": {
        "arch": "CDNA 3",
        "vector": {"FP64": 81.7, "FP32": 163.4},
        "matrix": {"FP64": 163.4, "FP32": 163.4, "TF32": 653.7, "FP16": 1307.4,
                   "BF16": 1307.4, "FP8": 2614.9, "INT8": 2614.9},
        "hbm_type": "HBM3E", "hbm_gib": 256, "hbm_gbps": 6000,
        "xgmi_link_gbps": 64, "xgmi_links": 7, "pcie_gbps": 64,
        "source": "AMD Instinct MI325X data sheet",
    },
    "MI350X": {
        "arch": "CDNA 4",
        "vector": {"FP64": 72.1, "FP32": 144.2},
        "matrix": {"FP64": 72.1, "FP32": 144.2, "FP16": 2306.8, "BF16": 2306.8,
                   "FP8": 4613.6, "INT8": 4613.6},
        "hbm_type": "HBM3E", "hbm_gib": 288, "hbm_gbps": 8000,
        "xgmi_link_gbps": None, "xgmi_links": 7, "pcie_gbps": 64,
        "source": "AMD Instinct MI350 Series data sheet (verify)",
    },
    # PCIe card: 128 CUs at 2.2 GHz, no Infinity Fabric between cards (xgmi_links 0), so the
    # fabric rows are measured against PCIe instead.
    "MI350P": {
        "arch": "CDNA 4",
        "vector": {"FP64": 36.0, "FP32": 72.1},
        "matrix": {"FP64": 36.0, "FP32": 72.1, "FP16": 1153.4, "BF16": 1153.4,
                   "FP8": 2306.8, "INT8": 2306.8},
        "hbm_type": "HBM3E", "hbm_gib": 144, "hbm_gbps": 4000,
        "xgmi_link_gbps": None, "xgmi_links": 0, "pcie_gbps": 64,
        "source": "AMD Instinct MI350P product brochure (verify)",
    },
    "MI355X": {
        "arch": "CDNA 4",
        "vector": {"FP64": 78.6, "FP32": 157.3},
        "matrix": {"FP64": 78.6, "FP32": 157.3, "FP16": 2516.6, "BF16": 2516.6,
                   "FP8": 5033.2, "INT8": 5033.2},
        "hbm_type": "HBM3E", "hbm_gib": 288, "hbm_gbps": 8000,
        "xgmi_link_gbps": None, "xgmi_links": 7, "pcie_gbps": 64,
        "source": "AMD Instinct MI350 Series data sheet (verify)",
    },
}

# (pass_at, warn_at) in percent of datasheet. Below warn_at is FAIL.
SPEC_THRESHOLDS: Dict[str, Any] = {
    "compute": (60.0, 40.0),   # rocBLAS GEMM: power/clock limits cap healthy parts near 60-80%
    "memory": (70.0, 50.0),    # a simple copy kernel reaches roughly 70-85% of rated HBM bandwidth
    "host": (75.0, 55.0),      # pinned PCIe copies typically reach 80-90% of the link rate
    "fabric": (65.0, 45.0),    # P2P copies and collectives lose to protocol overhead
    "capacity": (95.0, 85.0),  # usable HBM after firmware/driver reservations
}

_SKU_RE = re.compile(r"MI\s?-?(\d{3})\s?([AXP])?", re.IGNORECASE)


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value == value and abs(value) != float("inf") else None
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value)
        return float(m.group(0)) if m else None
    return None


def _median(values: List[float]) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def _raws(items: List[Any], section_contains: str) -> List[Dict[str, Any]]:
    return [i["_raw"] for i in items
            if isinstance(i, dict) and isinstance(i.get("_raw"), dict)
            and section_contains in str(i.get("Section", ""))]


def detect_sku(items: List[Any]) -> Optional[str]:
    """Find the SKU ("MI300X") from the GPU cards, falling back to the peak-card titles."""
    for item in items:
        if not isinstance(item, dict):
            continue
        for field in ("GPU Name", "Board Name", "Section"):
            m = _SKU_RE.search(str(item.get(field, "")))
            if m:
                return f"MI{m.group(1)}{(m.group(2) or '').upper()}"
    return None


def _status(pct: Optional[float], kind: str) -> str:
    if pct is None:
        return "NOT RUN"
    ok, warn = SPEC_THRESHOLDS[kind]
    return "PASS" if pct >= ok else "WARN" if pct >= warn else "FAIL"


def _row(group: str, metric: str, unit: str, kind: str, observed: Optional[float],
         datasheet: Optional[float], note: str, worst: Optional[float] = None,
         worst_gpu: Any = None, model_peak: Optional[float] = None,
         scored: bool = True, hint: str = "") -> Dict[str, Any]:
    pct = (observed / datasheet * 100.0) if observed is not None and datasheet else None
    if datasheet is None:
        status = "NO SPEC"
    elif observed is None:
        status = "NOT RUN"
    elif not scored:
        status = "INFO"
    else:
        status = _status(pct, kind)
    return {
        "group": group, "metric": metric, "unit": unit, "kind": kind,
        "observed": observed, "datasheet": datasheet, "model_peak": model_peak,
        "pct": pct, "worst": worst, "worst_gpu": worst_gpu,
        "status": status, "note": note, "hint": hint,
        "thresholds": SPEC_THRESHOLDS[kind] if scored else None,
    }


def _per_gpu(raws: List[Dict[str, Any]], key: str):
    """(median, min, gpu id of min) of a per-GPU metric."""
    vals = [(_num(r.get(key)), r.get("gpu_id")) for r in raws]
    vals = [(v, g) for v, g in vals if v is not None]
    if not vals:
        return None, None, None
    low = min(vals, key=lambda t: t[0])
    return _median([v for v, _ in vals]), low[0], low[1]


def build_spec_compliance(gpu_items: List[Any], micro_items: List[Any],
                          telemetry_items: List[Any]) -> Optional[Dict[str, Any]]:
    """Compare observed results to the datasheet. None when there is nothing to compare."""
    sku = detect_sku(gpu_items) or detect_sku(micro_items)
    has_bench = any(isinstance(i, dict) and "_raw" in i for i in micro_items)
    if not sku and not has_bench:
        return None

    spec = GPU_DATASHEET_SPECS.get(sku or "")
    result: Dict[str, Any] = {"sku": sku, "spec": spec, "rows": [], "notes": []}
    if not spec:
        result["notes"].append(
            f"No datasheet values are built in for {sku or 'this GPU'}; "
            "add it to GPU_DATASHEET_SPECS in rapido_specs.py.")
        return result

    rows: List[Dict[str, Any]] = result["rows"]
    kernel = _raws(micro_items, "Kernel Benchmarks")
    libgemm = _raws(micro_items, "Library GEMM")
    host = _raws(micro_items, "Host Transfer Bandwidth")
    p2p = _raws(micro_items, "GPU P2P Bandwidth Matrix")
    rccl = _raws(micro_items, "RCCL Collective Bandwidth")
    full_hint = "Collect with -m --full"
    p2p_hint = "Collect with -m -p"

    model = {}
    for raw in _raws(micro_items, "Dense Peak Performance"):
        if isinstance(raw.get("peak_matrix_tflops"), dict):
            model = raw
            break
    model_matrix = model.get("peak_matrix_tflops", {}) if model else {}
    model_vector = model.get("peak_vector_tflops", {}) if model else {}

    # --- Compute ---------------------------------------------------------------
    gemm_note = ("rocBLAS on the matrix cores. Real GEMMs are limited by the power cap, "
                 "clock droop and tile/occupancy efficiency, so 60-80% of peak is normal.")
    for prec in ("FP16", "BF16", "FP32"):
        med, low, gid = _per_gpu(libgemm, f"gemm_{prec.lower()}_tflops")
        rows.append(_row("Compute", f"GEMM {prec} (matrix)", "TFLOPS", "compute", med,
                         spec["matrix"].get(prec), gemm_note, low, gid,
                         model_matrix.get(prec), hint=full_hint))
    med, low, gid = _per_gpu(kernel, "fma_tflops")
    rows.append(_row("Compute", "FMA FP32 (vector)", "TFLOPS", "compute", med,
                     spec["vector"].get("FP32"),
                     "Scalar FMA loop, not packed FP32, so it cannot reach the 2x-packed datasheet "
                     "rate. Shown for reference and not scored.", low, gid,
                     model_vector.get("FP32"), scored=False))

    # --- Memory ----------------------------------------------------------------
    med, low, gid = _per_gpu(kernel, "memory_bandwidth_gbps")
    rows.append(_row("Memory", "HBM bandwidth", "GB/s", "memory", med, spec["hbm_gbps"],
                     "Simple device-to-device copy kernel. Rated bandwidth counts every stack at "
                     "full pin rate; tuned kernels reach roughly 70-85%.", low, gid))

    sizes = []
    for item in gpu_items:
        if isinstance(item, dict) and "VRAM Size" in item:
            mb = _num(item.get("VRAM Size"))
            if mb:
                sizes.append(mb / 1024.0)
    rows.append(_row("Memory", "HBM capacity", "GiB", "capacity", _median(sizes),
                     float(spec["hbm_gib"]),
                     "Usable VRAM as reported by the driver, after firmware reservations. "
                     "Lower than rated can mean a partitioned device or a failed stack.",
                     min(sizes) if sizes else None))

    # --- Host link -------------------------------------------------------------
    for key, label in (("h2d_pinned_gbps", "Host to device (pinned)"),
                       ("d2h_pinned_gbps", "Device to host (pinned)")):
        med, low, gid = _per_gpu(host, key)
        rows.append(_row("Host link", label, "GB/s", "host", med, float(spec["pcie_gbps"]),
                         "Pinned copy over PCIe Gen5 x16 (64 GB/s per direction nominal). "
                         "Encoding and packet overhead leave about 50-58 GB/s usable.",
                         low, gid, hint=p2p_hint))

    # PCIe training: every GPU should be at its maximum width and speed.
    trained = [r for r in _raws(telemetry_items, "Telemetry") if "pcie_degraded" in r]
    if trained:
        ok = sum(1 for r in trained if not r.get("pcie_degraded"))
        rows.append(_row("Host link", "PCIe link trained at maximum", "GPUs", "capacity",
                         float(ok), float(len(trained)),
                         "Every GPU should train at its maximum PCIe width and speed. "
                         "A degraded link caps host bandwidth for that GPU."))

    # --- GPU fabric ------------------------------------------------------------
    link_rate = spec.get("xgmi_link_gbps")
    xgmi_links = spec.get("xgmi_links") or 0
    kinds: Dict[str, int] = {}
    mean_bw = None
    if p2p:
        raw = p2p[0]
        for i, row in enumerate(raw.get("link_types") or []):
            if isinstance(row, list):
                for j, kind in enumerate(row):
                    if i != j and isinstance(kind, str) and kind:
                        kinds[kind.upper()] = kinds.get(kind.upper(), 0) + 1
        mean_bw = _num(raw.get("mean_gbps"))
    pcie_only = xgmi_links == 0
    if kinds and not pcie_only:
        total = sum(kinds.values())
        xg = kinds.get("XGMI", 0)
        rows.append(_row("GPU fabric", "GPU pairs linked by XGMI", "pairs", "capacity",
                         float(xg), float(total),
                         "Every GPU pair in an Instinct OAM node should be on Infinity Fabric. "
                         "A PCIe hop means a missing link or a platform/firmware fault."))
    if pcie_only:
        rows.append(_row("GPU fabric", "P2P bandwidth (PCIe, one way)", "GB/s", "fabric",
                         mean_bw, float(spec["pcie_gbps"]),
                         "This card has no Infinity Fabric: peers talk over PCIe Gen5 x16 "
                         "(64 GB/s per direction nominal), often through a host switch.",
                         hint=p2p_hint))
    else:
        rows.append(_row("GPU fabric", "P2P bandwidth (per link, one way)", "GB/s", "fabric",
                         mean_bw, float(link_rate) if link_rate else None,
                         "Mean of the measured GPU pairs against one XGMI link's one-way rate "
                         "(datasheet quotes 128 GB/s bidirectional per link).", hint=p2p_hint))
    best_rccl = None
    for raw in rccl:
        vals = [_num(v) for k, v in raw.items() if k.endswith("_bus_gbps")]
        vals = [v for v in vals if v is not None]
        best_rccl = max(vals) if vals else None
    if pcie_only:
        rows.append(_row("GPU fabric", "RCCL collective bus bandwidth", "GB/s", "fabric",
                         best_rccl, float(spec["pcie_gbps"]),
                         "Each card has a single PCIe x16 link, which bounds collective bus "
                         "bandwidth. Switch topology and host-bridge sharing lower it further.",
                         hint=full_hint))
        result["scored"] = [r for r in rows if r["status"] in ("PASS", "WARN", "FAIL")]
        return result
    best_rccl = None
    for raw in rccl:
        vals = [_num(v) for k, v in raw.items() if k.endswith("_bus_gbps")]
        vals = [v for v in vals if v is not None]
        best_rccl = max(vals) if vals else None
    rows.append(_row("GPU fabric", "RCCL collective bus bandwidth", "GB/s", "fabric", best_rccl,
                     float(link_rate * xgmi_links) if link_rate and xgmi_links else None,
                     f"Best collective at its best message size against {xgmi_links} links x "
                     "one-way link rate. Collectives lose to synchronisation and ring/tree overhead.",
                     hint=full_hint))

    result["scored"] = [r for r in rows if r["status"] in ("PASS", "WARN", "FAIL")]
    return result
