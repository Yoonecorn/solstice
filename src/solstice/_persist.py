"""Zero-pickle, versioned, bit-exact persistence for fitted SOLSTICE models (.solstice ZIP archive)."""
from __future__ import annotations

import io
import json
import os
import zipfile
import zlib
from typing import Any

import numpy as np

from .consensus import Consensus, Map
from .domains import DomainModel
from .fine import FineStep, _Border
from .moments import Products
from .units import GeneUnits, OfTotals

_FORMAT_SCHEMA = "solstice-model/v1"
_FORMAT_SCHEMA_SCALED = "solstice-model/v2"                 # genes or cells were scaled back before the fit: versions before 0.27 would pass that over, so they must refuse


class _ArrayStore:
    def __init__(self) -> None:
        self.arrays: dict[str, np.ndarray] = {}
        self._seq = 0

    def put(self, arr: np.ndarray | None) -> str | None:
        if arr is None:
            return None
        key = f"a{self._seq}"
        self._seq += 1
        a = np.asarray(arr)
        if a.dtype == object:
            a = a.astype(str)
        self.arrays[key] = a
        return key


def _pack_border(b: _Border, st: _ArrayStore) -> dict[str, Any]:
    return {
        "T": st.put(b.T),
        "m": st.put(b.m),
        "step": st.put(b.step),
        "d2": st.put(b.d2),
        "rise": st.put(b.rise),
        "slope": st.put(b.slope),
        "share": float(b.share),
        "pull": None if not hasattr(b, "pull") else float(b.pull),
        "trust": None if not hasattr(b, "trust") else float(b.trust),
    }


def _unpack_border(d: dict[str, Any], arrs: Any) -> _Border:
    b = _Border.__new__(_Border)
    for k in ("T", "m", "step", "d2", "rise", "slope"):
        setattr(b, k, np.array(arrs[d[k]], copy=True))
    b.share = float(d["share"])
    if d.get("pull") is not None:
        b.pull = float(d["pull"])
    if d.get("trust") is not None:
        b.trust = float(d["trust"])
    return b


def _pack_tuple_model(tup: tuple | None, st: _ArrayStore) -> list[str | None] | None:
    if tup is None:
        return None
    return [st.put(x) for x in tup]


def _unpack_tuple_model(keys: list[str | None] | None, arrs: Any) -> tuple | None:
    if keys is None:
        return None
    return tuple(np.array(arrs[k], copy=True) if k is not None else None for k in keys)


def _pack_fine(fine: FineStep | None, st: _ArrayStore) -> dict[str, Any] | None:
    if fine is None:
        return None
    steps_out = []
    for step in fine.steps:
        kind = step[0]
        if kind == "border":
            steps_out.append({"kind": "border", "borders": [_pack_border(b, st) for b in step[1]]})
        elif kind == "less":
            steps_out.append({"kind": "less", "model": _pack_tuple_model(step[1], st), "k": int(step[2])})
        elif kind == "small":
            steps_out.append({
                "kind": "small",
                "model": _pack_tuple_model(step[1], st),
                "profile": st.put(step[2]),
                "g_min": float(step[3]),
                "gone": None if step[4] is None else int(step[4]),
                "model2": _pack_tuple_model(step[5], st),
            })
        else:
            raise ValueError(f"Unsupported FineStep kind {kind!r} during serialization.")
    return {
        "pull": float(getattr(fine, "pull", 0.0)),
        "first": _pack_tuple_model(fine.first, st),
        "last": _pack_tuple_model(fine.last, st),
        "steps": steps_out,
    }


def _unpack_fine(d: dict[str, Any] | None, arrs: Any) -> FineStep | None:
    if d is None:
        return None
    if not isinstance(d, dict):
        raise ValueError(f"Invalid manifest['domain_model']['fine'] structure: {type(d).__name__}")
    fine = FineStep()
    fine.pull = float(d.get("pull", 0.0))
    fine.first = _unpack_tuple_model(d["first"], arrs)
    fine.last = _unpack_tuple_model(d["last"], arrs)
    fine.steps = []
    for s in d["steps"]:
        kind = s["kind"]
        if kind == "border":
            fine.steps.append(("border", [_unpack_border(b, arrs) for b in s["borders"]]))
        elif kind == "less":
            fine.steps.append(("less", _unpack_tuple_model(s["model"], arrs), int(s["k"])))
        elif kind == "small":
            fine.steps.append((
                "small",
                _unpack_tuple_model(s["model"], arrs),
                np.array(arrs[s["profile"]], copy=True),
                float(s["g_min"]),
                None if s["gone"] is None else int(s["gone"]),
                _unpack_tuple_model(s["model2"], arrs),
            ))
        else:
            raise ValueError(f"Unsupported FineStep kind {kind!r} in saved model.")
    return fine


def _pack_consensus(c: Consensus | None, st: _ArrayStore) -> dict[str, Any] | None:
    if c is None:
        return None
    return {
        "k": int(c.k),
        "say": st.put(np.asarray(c.say)),
        "table": st.put(c.table),
        "scales": [[st.put(mean), st.put(W)] for mean, W in c.scales],
        "maps": [
            [{"slope": st.put(m.slope), "level": st.put(m.level), "beta": float(m.beta)} for m in ml]
            for ml in c.maps
        ],
    }


def _unpack_consensus(d: dict[str, Any] | None, arrs: Any) -> Consensus | None:
    if d is None:
        return None
    c = Consensus()
    c.k = int(d["k"])
    c.say = np.array(arrs[d["say"]], copy=True) if d["say"] is not None else np.array([])
    c.table = np.array(arrs[d["table"]], copy=True) if d["table"] is not None else None
    c.scales = [(np.array(arrs[m], copy=True), np.array(arrs[w], copy=True)) for m, w in d["scales"]]
    c.maps = [
        [Map(np.array(arrs[m["slope"]], copy=True), np.array(arrs[m["level"]], copy=True), float(m["beta"])) for m in ml]
        for ml in d["maps"]
    ]
    return c


def _pack_products(p: Products | None, st: _ArrayStore) -> dict[str, Any] | None:
    if p is None:
        return None
    return {
        "centre": st.put(p.centre),
        "spread": st.put(p.spread),
        "typical": float(p.typical),
        "pairs_a": st.put(p.pairs[0]),
        "pairs_b": st.put(p.pairs[1]),
        "edges": st.put(p.edges),
        "level": st.put(p.level),
    }


def _unpack_products(d: dict[str, Any] | None, arrs: Any) -> Products | None:
    if d is None:
        return None
    p = Products.__new__(Products)
    p.centre = np.array(arrs[d["centre"]], copy=True)
    p.spread = np.array(arrs[d["spread"]], copy=True)
    p.typical = float(d["typical"])
    p.pairs = (np.array(arrs[d["pairs_a"]], copy=True), np.array(arrs[d["pairs_b"]], copy=True))
    p.edges = np.array(arrs[d["edges"]], copy=True)
    p.level = np.array(arrs[d["level"]], copy=True)
    return p


def _pack_depth_law(dl: Any, st: _ArrayStore) -> dict[str, Any] | None:
    if dl is None:
        return None
    if isinstance(dl, tuple):
        return {"kind": "tuple", "items": [float(x) if np.isscalar(x) else {"arr": st.put(np.asarray(x))} for x in dl]}
    return {"kind": "arr", "arr": st.put(np.asarray(dl))}


def _unpack_depth_law(d: dict[str, Any] | None, arrs: Any) -> Any:
    if d is None:
        return None
    if d["kind"] == "tuple":
        return tuple(np.array(arrs[it["arr"]], copy=True) if isinstance(it, dict) else float(it) for it in d["items"])
    return np.array(arrs[d["arr"]], copy=True)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))


def _is_bend(x: Any) -> bool:
    """Of the natural logarithm that of a base."""
    return _is_number(x) and 0.0 < x < 700.0 and bool(np.exp(x) > 1.0)


def _unpack_gene_units(d: Any, arrs: Any, genes: int) -> GeneUnits | None:
    if d is None:
        return None
    if not isinstance(d, dict) or set(d) != {"zero", "unit", "bend", "least", "most", "unsure"}:
        raise ValueError("Invalid '_gene_units' in manifest: expected zero, unit, bend, least, most and unsure.")
    names = [d[k] for k in ("zero", "unit", "unsure")]
    if not all(isinstance(name, str) and name in arrs for name in names):
        raise ValueError("Invalid '_gene_units' in manifest: an array is missing.")
    zero, unit, unsure = (np.array(arrs[name], copy=True) for name in names)
    if any(a.shape != (genes,) or a.dtype.kind != "f" for a in (zero, unit, unsure)):
        raise ValueError(f"Invalid '_gene_units' in archive: expected one number for each of {genes} genes.")
    if not (np.isfinite(zero).all() and (unit > 0.0).all() and np.isfinite(unsure).all() and (unsure >= 0.0).all()):      # the unit of a gene that was never seen is infinite
        raise ValueError("Invalid '_gene_units' in archive: a value is out of range.")
    if not (_is_bend(d["bend"]) and all(d[k] is None or _is_number(d[k]) for k in ("least", "most"))):
        raise ValueError("Invalid '_gene_units' in manifest: bend has to be that of a logarithm, and least and most numbers or null.")
    least, most = -np.inf if d["least"] is None else float(d["least"]), np.inf if d["most"] is None else float(d["most"])
    if least > most:
        raise ValueError("Invalid '_gene_units' in manifest: least is above most.")
    return GeneUnits(zero, unit, float(d["bend"]), least, most, unsure)


def _unpack_of_totals(d: Any) -> OfTotals | None:
    if d is None:
        return None
    if not (isinstance(d, list) and len(d) == 2 and all(map(_is_number, d)) and (d[0] == 0.0 or _is_bend(d[0])) and d[1] > 0.0):
        raise ValueError("Invalid '_of_totals' in manifest: expected 0 or what a logarithm was multiplied by, and a number above 0.")
    return OfTotals(float(d[0]), float(d[1]))


def save_solstice_model(model: Any, path: str | os.PathLike) -> str:
    """Serialize a fitted SOLSTICE estimator to a portable, pickle-free .solstice ZIP file."""
    if model.domain_model_ is None or not model.domain_model_.fitted:
        raise RuntimeError("Fit the SOLSTICE model before calling save().")
    from . import __version__

    dm: DomainModel = model.domain_model_
    st = _ArrayStore()

    dm_arrays = {attr: st.put(getattr(dm, attr, None)) for attr in _DM_ARRAY_ATTRS}

    manifest = {
        "schema": _FORMAT_SCHEMA if dm._gene_units is None and dm._of_totals is None else _FORMAT_SCHEMA_SCALED,
        "solstice_version": __version__,
        "estimator": {
            "device": str(model.device),
            "operator": str(model.operator),
            "seed": int(model.seed),
            "n_threads": None if getattr(model, "n_threads", None) is None else int(model.n_threads),
            "gene_names": st.put(model.gene_names_),
            "_anndata_normalized_": bool(getattr(model, "_anndata_normalized_", False)),
            "_anndata_count_model_": bool(getattr(model, "_anndata_count_model_", False)),
            "_anndata_count_source_": getattr(model, "_anndata_count_source_", None),
            "_anndata_depth_model_": getattr(model, "_anndata_depth_model_", None),
        },
        "domain_model": {
            "seed": int(dm.seed),
            "fitted": bool(dm.fitted),
            "n_domains": int(dm.n_domains),
            "_fit_exact_k": bool(getattr(dm, "_fit_exact_k", False)),
            "_rms": None if getattr(dm, "_rms", None) is None else float(dm._rms),
            "_count_model_L_med": None if getattr(dm, "_count_model_L_med", None) is None else float(dm._count_model_L_med),
            "cv_pval_": None if getattr(dm, "cv_pval_", None) is None else float(dm.cv_pval_),
            "_gene_units": None if dm._gene_units is None else {
                "zero": st.put(dm._gene_units.zero), "unit": st.put(dm._gene_units.unit), "bend": float(dm._gene_units.bend),
                "least": None if np.isinf(dm._gene_units.least) else float(dm._gene_units.least), "most": None if np.isinf(dm._gene_units.most) else float(dm._gene_units.most), "unsure": st.put(dm._gene_units.unsure),
            },
            "_of_totals": None if dm._of_totals is None else [float(dm._of_totals.bend), float(dm._of_totals.typical)],
            "arrays": dm_arrays,
            "products": _pack_products(getattr(dm, "products", None), st),
            "maps": _pack_consensus(getattr(dm, "maps", None), st),
            "fine": _pack_fine(getattr(dm, "fine", None), st),
            "_depth_law": _pack_depth_law(getattr(dm, "_depth_law", None), st),
        },
    }

    npz_buf = io.BytesIO()
    np.savez(npz_buf, **st.arrays)
    out_path = os.fspath(path)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, separators=(",", ":")).encode("utf-8"))
        zf.writestr("arrays.npz", npz_buf.getvalue())
    return out_path


_MAX_MANIFEST_BYTES = 64 * 1024 * 1024
_MAX_ARRAYS_BYTES = 2 * 1024 * 1024 * 1024

_DM_ARRAY_ATTRS: tuple[str, ...] = (
    "_genes", "mu", "keep_sp", "w_g", "V", "V_states", "V_fine",
    "_shown", "_dom_ids", "_number", "_apart", "_sample_mu",
    "_section_log_eff", "_section_names", "_section_origin",
    "_count_model_pg", "_count_model_ag", "_count_model_L_grid", "_count_model_E_grid",
    "_binary_model_pg", "_binary_model_ag", "_binary_model_bg",
)
_ALLOWED_DM_ARRAY_ATTRS: frozenset[str] = frozenset(_DM_ARRAY_ATTRS)


def _read_bounded(zf: zipfile.ZipFile, name: str, limit: int) -> bytes:
    """Read a ZIP member with a hard decompressed-byte ceiling (never trusting ZipInfo.file_size alone)."""
    info = zf.getinfo(name)
    if info.file_size > limit:
        raise ValueError(f"Archive member {name!r} header size {info.file_size} exceeds limit {limit}")
    with zf.open(info, "r") as fp:
        data = fp.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Archive member {name!r} decompressed payload exceeds limit {limit}")
    return data


def _validate_inner_npz(npz_bytes: bytes, limit: int) -> None:
    """Verify inner arrays.npz ZIP member names, header sums, and decompressed bytes stay within hard limits."""
    with zipfile.ZipFile(io.BytesIO(npz_bytes), "r") as inner:
        total_hdr = 0
        total_read = 0
        for zi in inner.infolist():
            if not zi.filename.endswith(".npy") or "/" in zi.filename or "\\" in zi.filename or ".." in zi.filename:
                raise ValueError(f"Unexpected member inside arrays.npz: {zi.filename!r}")
            total_hdr += zi.file_size
            if total_hdr > limit:
                raise ValueError(f"Inner arrays.npz uncompressed header sum exceeds {limit} bytes")
            rem = limit - total_read
            with inner.open(zi, "r") as fp:
                chunk = fp.read(rem + 1)
            total_read += len(chunk)
            if total_read > limit:
                raise ValueError(f"Inner arrays.npz decompressed payload exceeds {limit} bytes")


def load_solstice_model(cls: type, path: str | os.PathLike) -> Any:
    """Reload a fitted SOLSTICE estimator saved by SOLSTICE.save() (zero pickle, strict archive validation, 0-ULP parity)."""
    try:
        with zipfile.ZipFile(os.fspath(path), "r") as zf:
            names = set(zf.namelist())
            if names != {"manifest.json", "arrays.npz"}:
                raise ValueError(f"Invalid SOLSTICE archive members: expected manifest.json & arrays.npz, got {sorted(names)}")
            manifest_raw = _read_bounded(zf, "manifest.json", _MAX_MANIFEST_BYTES)
            manifest = json.loads(manifest_raw.decode("utf-8"))
            if not isinstance(manifest, dict) or manifest.get("schema") not in (_FORMAT_SCHEMA, _FORMAT_SCHEMA_SCALED):
                raise ValueError(f"Unsupported SOLSTICE model schema: {manifest.get('schema') if isinstance(manifest, dict) else type(manifest).__name__!r}")
            npz_bytes = _read_bounded(zf, "arrays.npz", _MAX_ARRAYS_BYTES)
        _validate_inner_npz(npz_bytes, _MAX_ARRAYS_BYTES)

        with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as arrs:
            est = manifest["estimator"]
            if not isinstance(est, dict):
                raise ValueError("Invalid manifest['estimator'] structure")
            model = cls(
                device=est["device"],
                operator=est["operator"],
                seed=int(est["seed"]),
                n_threads=est.get("n_threads"),
            )
            model.gene_names_ = np.array(arrs[est["gene_names"]], copy=True) if est["gene_names"] is not None else None
            model._anndata_normalized_ = bool(est["_anndata_normalized_"])
            model._anndata_count_model_ = bool(est["_anndata_count_model_"])
            model._anndata_count_source_ = est.get("_anndata_count_source_")
            model._anndata_depth_model_ = est.get("_anndata_depth_model_")

            dmd = manifest["domain_model"]
            if not isinstance(dmd, dict) or not isinstance(dmd.get("arrays"), dict):
                raise ValueError("Invalid manifest['domain_model'] structure")
            unknown_attrs = set(dmd["arrays"].keys()) - _ALLOWED_DM_ARRAY_ATTRS
            if unknown_attrs:
                raise ValueError(f"Disallowed DomainModel array attributes in archive: {sorted(unknown_attrs)}")

            dm = DomainModel(seed=int(dmd["seed"]))
            dm.fitted = bool(dmd["fitted"])
            dm.n_domains = int(dmd["n_domains"])
            dm._fit_exact_k = bool(dmd["_fit_exact_k"])
            dm._rms = dmd["_rms"]
            dm._count_model_L_med = dmd["_count_model_L_med"]
            dm.cv_pval_ = dmd["cv_pval_"]
            dm.count_info_ = None
            dm.hot_ = None
            for attr, key in dmd["arrays"].items():
                setattr(dm, attr, np.array(arrs[key], copy=True) if key is not None else None)
            if not isinstance(getattr(dm, "mu", None), np.ndarray):
                raise ValueError("Invalid manifest['domain_model'] structure: the means of the genes are missing.")
            dm._gene_units = _unpack_gene_units(dmd.get("_gene_units"), arrs, len(dm.mu))      # archives of versions before 0.27 have neither
            dm._of_totals = _unpack_of_totals(dmd.get("_of_totals"))
            dm.products = _unpack_products(dmd["products"], arrs)
            dm.maps = _unpack_consensus(dmd["maps"], arrs)
            dm.fine = _unpack_fine(dmd["fine"], arrs)
            dm._depth_law = _unpack_depth_law(dmd["_depth_law"], arrs)
            model.domain_model_ = dm
        return model
    except ValueError:
        raise
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError, json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Corrupt or invalid SOLSTICE model archive: {exc}") from exc
