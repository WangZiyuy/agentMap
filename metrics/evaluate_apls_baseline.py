"""Shared GeoJSON preparation, result type and library compatibility for A2."""

from __future__ import annotations

import re
import sys
import types
import warnings
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import GeometryCollection, LineString, MultiLineString, box

warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS.*")
warnings.filterwarnings("ignore", category=UserWarning, module="pyogrio")


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
METRICS_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(METRICS_ROOT) not in sys.path:
    sys.path.insert(0, str(METRICS_ROOT))


def _ensure_scipy_compat() -> None:
    """Provide the tiny SciPy surface used by bundled APLS if SciPy is absent."""
    try:
        import scipy  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    scipy_mod = types.ModuleType("scipy")
    spatial_mod = types.ModuleType("scipy.spatial")
    distance_mod = types.ModuleType("scipy.spatial.distance")
    stats_mod = types.ModuleType("scipy.stats")

    def euclidean(u, v):
        u_arr = np.asarray(u, dtype=float)
        v_arr = np.asarray(v, dtype=float)
        return float(np.linalg.norm(u_arr - v_arr))

    class KDTree:
        def __init__(self, data):
            self.data = np.asarray(data, dtype=float)
            self.n = len(self.data)

        def query(self, point, k=1, distance_upper_bound=np.inf):
            point_arr = np.asarray(point, dtype=float)
            dists = np.linalg.norm(self.data - point_arr, axis=1)
            order = np.argsort(dists)
            valid = [idx for idx in order if dists[idx] <= distance_upper_bound]
            if k == 1:
                if valid:
                    idx = int(valid[0])
                    return float(dists[idx]), idx
                return float("inf"), self.n

            out_dists = np.full(k, np.inf, dtype=float)
            out_idxs = np.full(k, self.n, dtype=int)
            for out_i, idx in enumerate(valid[:k]):
                out_dists[out_i] = float(dists[idx])
                out_idxs[out_i] = int(idx)
            return out_dists, out_idxs

    def hmean(values):
        arr = np.asarray(values, dtype=float)
        if np.any(arr <= 0):
            return 0.0
        return float(len(arr) / np.sum(1.0 / arr))

    distance_mod.euclidean = euclidean
    spatial_mod.distance = distance_mod
    spatial_mod.KDTree = KDTree
    stats_mod.hmean = hmean
    scipy_mod.spatial = spatial_mod
    scipy_mod.stats = stats_mod

    sys.modules.setdefault("scipy", scipy_mod)
    sys.modules.setdefault("scipy.spatial", spatial_mod)
    sys.modules.setdefault("scipy.spatial.distance", distance_mod)
    sys.modules.setdefault("scipy.stats", stats_mod)


def _ensure_utm_compat() -> None:
    try:
        import utm  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    from pyproj import CRS, Transformer

    utm_mod = types.ModuleType("utm")

    def _zone_letter(lat: float) -> str:
        letters = "CDEFGHJKLMNPQRSTUVWX"
        idx = int((lat + 80) // 8)
        idx = min(max(idx, 0), len(letters) - 1)
        return letters[idx]

    def from_latlon(lat, lon):
        zone = int((float(lon) + 180) // 6) + 1
        north = float(lat) >= 0
        crs = CRS.from_dict({"proj": "utm", "zone": zone, "datum": "WGS84", "south": not north})
        transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        east, northing = transformer.transform(float(lon), float(lat))
        return east, northing, zone, _zone_letter(float(lat))

    def to_latlon(easting, northing, zone_number, zone_letter):
        north = str(zone_letter).upper() >= "N"
        crs = CRS.from_dict({"proj": "utm", "zone": int(zone_number), "datum": "WGS84", "south": not north})
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(float(easting), float(northing))
        return lat, lon

    utm_mod.from_latlon = from_latlon
    utm_mod.to_latlon = to_latlon
    sys.modules.setdefault("utm", utm_mod)


def _ensure_osgeo_compat() -> None:
    try:
        import osgeo  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    osgeo_mod = types.ModuleType("osgeo")
    gdal_mod = types.ModuleType("osgeo.gdal")
    ogr_mod = types.ModuleType("osgeo.ogr")
    osr_mod = types.ModuleType("osgeo.osr")

    def _missing(*_args, **_kwargs):
        raise ModuleNotFoundError("osgeo/gdal is not installed; raster-dependent APLS utilities are unavailable")

    gdal_mod.Open = _missing
    gdal_mod.GetDriverByName = _missing
    gdal_mod.GDT_Byte = 1
    ogr_mod.CreateGeometryFromWkt = _missing

    osgeo_mod.gdal = gdal_mod
    osgeo_mod.ogr = ogr_mod
    osgeo_mod.osr = osr_mod
    sys.modules.setdefault("osgeo", osgeo_mod)
    sys.modules.setdefault("osgeo.gdal", gdal_mod)
    sys.modules.setdefault("osgeo.ogr", ogr_mod)
    sys.modules.setdefault("osgeo.osr", osr_mod)


def _ensure_raster_compat() -> None:
    def _missing(*_args, **_kwargs):
        raise ModuleNotFoundError("raster dependencies are not installed; raster-dependent APLS utilities are unavailable")

    if "rasterio" not in sys.modules:
        try:
            import rasterio  # noqa: F401
        except ModuleNotFoundError:
            rasterio_mod = types.ModuleType("rasterio")
            rasterio_mod.open = _missing
            sys.modules.setdefault("rasterio", rasterio_mod)

    if "affine" not in sys.modules:
        try:
            import affine  # noqa: F401
        except ModuleNotFoundError:
            affine_mod = types.ModuleType("affine")

            class Affine:
                @classmethod
                def from_gdal(cls, *_args, **_kwargs):
                    return _missing()

            affine_mod.Affine = Affine
            sys.modules.setdefault("affine", affine_mod)

    for optional_name in ("cv2",):
        if optional_name in sys.modules:
            continue
        try:
            __import__(optional_name)
        except ModuleNotFoundError:
            sys.modules.setdefault(optional_name, types.ModuleType(optional_name))

    if "skimage" not in sys.modules:
        try:
            import skimage  # noqa: F401
        except ModuleNotFoundError:
            skimage_mod = types.ModuleType("skimage")
            skimage_mod.__path__ = []
            skimage_io_mod = types.ModuleType("skimage.io")
            skimage_io_mod.imread = _missing
            skimage_io_mod.imsave = _missing
            skimage_mod.io = skimage_io_mod
            sys.modules.setdefault("skimage", skimage_mod)
            sys.modules.setdefault("skimage.io", skimage_io_mod)


def _ensure_fiona_compat() -> None:
    try:
        import fiona  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    from shapely.geometry import mapping

    fiona_mod = types.ModuleType("fiona")

    class _FionaCollection:
        def __init__(self, path):
            gdf = gpd.read_file(path)
            self._features = []
            for _, row in gdf.iterrows():
                geom = row.geometry
                if geom is None or geom.is_empty:
                    continue
                props = row.drop(labels=["geometry"]).to_dict()
                self._features.append({"geometry": mapping(geom), "properties": props})

        def __iter__(self):
            return iter(self._features)

        def __len__(self):
            return len(self._features)

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()
            return False

    def open(path, *_args, **_kwargs):
        return _FionaCollection(path)

    fiona_mod.open = open
    sys.modules.setdefault("fiona", fiona_mod)


_ensure_scipy_compat()
_ensure_utm_compat()
_ensure_osgeo_compat()
_ensure_raster_compat()
_ensure_fiona_compat()
from APLS import apls as apls_impl


@dataclass(frozen=True)
class APLSResult:
    apls: float
    apls_gt_onto_prop: float
    apls_prop_onto_gt: float
    gt_nodes: int
    gt_edges: int
    pred_nodes: int
    pred_edges: int
    gt_control_points: int
    pred_control_points: int
    gt_cp_nodes: int
    pred_cp_nodes: int
    gt_total_len_m: float
    pred_total_len_m: float
    mode: str
    status: str = "ok"


def _repo_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(WORKSPACE_ROOT))
    except ValueError:
        return str(path)


def _safe_apls_root(*parts: object) -> str:
    text = "_".join(str(part) for part in parts if str(part))
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", text)
    safe = re.sub(r"_+", "_", safe).strip("._-")
    return safe or "apls_case"


def _iter_line_parts(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        if geom.length > 0:
            yield geom
        return
    if isinstance(geom, MultiLineString):
        for part in geom.geoms:
            if part.length > 0:
                yield part
        return
    if isinstance(geom, GeometryCollection):
        for part in geom.geoms:
            yield from _iter_line_parts(part)


def _read_clip_lines(path: Path, bounds: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    min_lat, min_lng, max_lat, max_lng = bounds
    clip_geom = box(min_lng, min_lat, max_lng, max_lat)

    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif not gdf.crs.is_geographic:
        gdf = gdf.to_crs(epsg=4326)

    rows = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        clipped = geom.intersection(clip_geom)
        for part in _iter_line_parts(clipped):
            values = row.drop(labels=["geometry"]).to_dict()
            values["geometry"] = part
            rows.append(values)

    if not rows:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def _write_geojson_pair(gt_shp: Path, pred_shp: Path, bounds, work_dir: Path, root: str) -> tuple[Path, Path]:
    gt_dir = work_dir / "ground_truth"
    pred_dir = work_dir / "prediction"
    gt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    gt_gdf = _read_clip_lines(gt_shp, bounds)
    pred_gdf = _read_clip_lines(pred_shp, bounds)
    if gt_gdf.empty:
        raise ValueError("GT is empty after region clipping.")
    if pred_gdf.empty:
        raise ValueError("prediction is empty after region clipping.")

    gt_gdf.to_file(gt_dir / f"{root}.geojson", driver="GeoJSON")
    pred_gdf.to_file(pred_dir / f"{root}.geojson", driver="GeoJSON")
    return gt_dir, pred_dir


def _graph_total_len(graph) -> float:
    total = 0.0
    for _, _, data in graph.edges(data=True):
        try:
            total += float(data.get("length", 0.0))
        except AttributeError:
            total += 0.0
    return total
