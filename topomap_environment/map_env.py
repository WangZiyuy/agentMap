import logging
import os
import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import LineString, MultiLineString
from typing import Any, Dict, Tuple, List
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from utils.make_url import make_image_url, ensure_timedelta
from utils.utils import latlon_to_pixel
from rtree import index as Rtree
from tptk.common.spatial_func import SPoint, distance
from tptk.common.mbr import MBR
from tptk.common.road_network import UndirRoadNetwork

_log = logging.getLogger(__name__)


class MapEnvironment:
    def __init__(self):
        """Initialize an empty map environment."""
        self.vector_map = None
        self.road_graph = None
        self.trajectory_data = None
        self.sim_step = 0

    def _load_map(self, path: str):

        self.map_path = path
        self.vector_map = gpd.read_file(path)
        self.vector_map = self.vector_map[self.vector_map.geometry.notnull()].copy()
        _log.debug(f"[Load] Loaded {len(self.vector_map)} rows.")

        def get_edge_key(geom):
            if hasattr(geom, 'coords'):
                coords = list(geom.coords)
                u, v = coords[0], coords[-1]
                # Ignore edge orientation when comparing endpoints.
                return tuple(sorted((u, v)))
            return None
        self.vector_map['topo_key'] = self.vector_map.geometry.apply(get_edge_key)
        # Keep the first occurrence of each edge.
        self.vector_map = self.vector_map.drop_duplicates(subset=['topo_key'])
        self.vector_map = self.vector_map.drop(columns=['topo_key']).reset_index(drop=True)
        _log.debug(f"[Load] {len(self.vector_map)} rows after deduplication.")

        # Round coordinates before building the graph.
        def normalize_linestring(geom):
            coords = [(round(x, 6), round(y, 6)) for x, y in geom.coords]
            return LineString(coords)
        self.vector_map["geometry"] = self.vector_map.geometry.apply(normalize_linestring)

        self.vector_map = self.vector_map.explode(index_parts=False).reset_index(drop=True)
        _log.debug(f"[Load] {len(self.vector_map)} rows after exploding multipart features.")

        self.road_graph = self._build_topology_graph(self.vector_map)

    def convert_coordinates_to_pixels(self, geom, img_width, img_height, lat_min, lon_min, lat_max, lon_max):
        """Convert geographic line coordinates to image pixels."""
        if geom.geom_type == "LineString":
            new_coords = [latlon_to_pixel(lat, lon, lat_min, lon_min, lat_max, lon_max, img_width, img_height) for
                          lon, lat in geom.coords]
            return LineString(new_coords)
        elif geom.geom_type == "MultiLineString":
            new_geoms = []
            for line in geom.geoms:
                new_coords = [latlon_to_pixel(lat, lon, lat_min, lon_min, lat_max, lon_max, img_width, img_height) for
                              lon, lat in line.coords]
                new_geoms.append(LineString(new_coords))
            return MultiLineString(new_geoms)
        else:
            return geom

    def _build_topology_graph(self, gdf: gpd.GeoDataFrame) -> UndirRoadNetwork:
        """Build an indexed road graph for LinkGenerator, keeping the source row on each segment."""
        edge_spatial_idx = Rtree.Index()
        edge_idx = {}
        g = nx.Graph()
        eid_counter = 0
        node_cache = {}
        _log.debug("[Build] Building LinkGenerator-compatible graph...")

        def get_node(coord):
            """Reuse one graph node for each coordinate pair."""
            if coord not in node_cache:
                sp = SPoint(coord[1], coord[0])
                node_cache[coord] = sp
                g.add_node(coord, pt=sp)
            return coord

        for idx, row in gdf.iterrows():
            geom = row.geometry
            if geom is None:
                continue

            coords = list(geom.coords)

            # Split polylines into segments for spatial queries.
            for i in range(len(coords) - 1):
                start = coords[i]
                end = coords[i + 1]
                if start == end:
                    continue

                u = get_node(start)
                v = get_node(end)

                sp_start = g.nodes[u]['pt']
                sp_end = g.nodes[v]['pt']

                edge_coords = [sp_start, sp_end]

                length = distance(edge_coords[0], edge_coords[1])
                edge_type = row.get('type', 'normal')
                if pd.isna(edge_type):
                    edge_type = 'normal'
                edge_id = row.get('id', None)
                if pd.isna(edge_id):
                    edge_id = None

                # The feature ID links each segment to its source row.
                g.add_edge(start, end,
                           coords=edge_coords,
                           length=length,
                           eid=eid_counter,
                           fid=idx,
                           type=str(edge_type),
                           id=None if edge_id is None else str(edge_id))

                mbr = MBR.cal_mbr(edge_coords)
                edge_spatial_idx.insert(eid_counter,
                                        (mbr.min_lng, mbr.min_lat, mbr.max_lng, mbr.max_lat))
                edge_idx[eid_counter] = (start, end)

                eid_counter += 1

        print(f"[Build] Graph built: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")

        deg1 = sum(1 for _, d in g.degree() if d == 1)
        deg2 = sum(1 for _, d in g.degree() if d == 2)
        deg3 = sum(1 for _, d in g.degree() if d >= 3)

        _log.debug(f"[TopoCheck] deg1={deg1} deg2={deg2} deg3+={deg3}")

        return UndirRoadNetwork(g, edge_spatial_idx, edge_idx)

    def save_map_to_file(self, output_path: str):
        """Export the current map, propagating optimized graph edges to their source features."""
        # Export a copy to avoid changing subsequent edits.
        gdf = self.vector_map.copy()

        if 'type' not in gdf.columns:
            gdf['type'] = 'original'

        # Fill missing values before export.
        gdf['type'] = gdf['type'].fillna('original')

        # Propagate optimized segments back to their source rows.
        sync_count = 0

        for u, v, data in self.road_graph.edges(data=True):
            edge_type = data.get('type')
            fid = data.get('fid')

            if edge_type == 'optimized' and fid is not None:
                if fid in gdf.index:
                    gdf.at[fid, 'type'] = 'optimized'
                    sync_count += 1

        optimized_row_count = int((gdf['type'].astype(str) == 'optimized').sum())
        _log.debug(f"[Export] Synchronized {sync_count} segments. The output contains {optimized_row_count} optimized segments.")

        # Preserve the input CRS when available.
        if self.vector_map.crs is not None:
            gdf.set_crs(self.vector_map.crs, allow_override=True, inplace=True)
        else:
            gdf.set_crs(epsg=4326, inplace=True)

        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Normalize attributes to strings for shapefile export.
            for col in gdf.columns:
                if col != 'geometry':
                    gdf[col] = gdf[col].astype(str)

            gdf.to_file(output_path, driver='ESRI Shapefile', encoding='utf-8')
            print(f"[Export] Map saved to {output_path}")
            return True

        except Exception as e:
            print(f"[Error] Could not save the map. {e}")
            import traceback
            traceback.print_exc()
            return False

    def preview_connect_and_draw(
            self,
            base_node,  # (lon, lat)
            candidate_node,  # (lon, lat)
            out_path: str,
            bbox,
    ):
        """Draw a hypothetical connection over the local road network without editing the map."""

        lon_b, lat_b = base_node
        lon_c, lat_c = candidate_node

        min_lon, min_lat, max_lon, max_lat = bbox
        # Use the vector layer CRS for the preview bounds.
        local_gdf = self.vector_map.cx[min_lon:max_lon, min_lat:max_lat]

        fig, ax = plt.subplots(figsize=(5, 5))

        if not local_gdf.empty:
            local_gdf.plot(ax=ax, linewidth=1)
        else:
            pass

        ax.scatter([lon_b], [lat_b], s=30)
        ax.scatter([lon_c], [lat_c], s=30)

        preview_line = LineString([base_node, candidate_node])
        xs, ys = preview_line.xy
        ax.plot(xs, ys, linewidth=2)

        ax.set_xlim(min_lon, max_lon)
        ax.set_ylim(min_lat, max_lat)
        ax.set_aspect("equal")
        ax.set_title("Preview connection (base → candidate)")

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        return out_path

    def load_connect_option(self, path):
        """Return the local path, dimensions and model input URL for a rendered option."""
        image_path = path
        img = Image.open(image_path).convert("RGB")
        expires = ensure_timedelta(3600)
        url = make_image_url(image_path, expires)

        return {
            "image_path": image_path,
            "pixels": img.size,
            "image_url": url,
        }

    def reset(self) -> Dict[str, Any]:
        """Reset the simulation and reload the map when a path is available."""
        if self.map_path:
            self._load_map(self.map_path)
        self.sim_step = 0
        return self.get_observation()

    def step(self, action: Dict[str, Any]) -> Tuple[Dict, float, Dict, bool]:
        """Apply a map action and return the observation, reward, termination flag and metadata."""
        if action["type"] == "connect":
            self._connect_segments(action["from"], action["to"])
        elif action["type"] == "delete":
            decimal = action.get("decimal", 6)
            self.delete_segment_by_coords(action["from"], action["to"], decimal=decimal)
        self.road_graph = self._build_topology_graph(self.vector_map)
        self.sim_step += 1

        obs = self.get_observation()
        reward = self.get_reward()
        info = self.get_info()
        done = self._check_done()

        return obs, reward, info, done

    def _connect_segments(self, from_pt, to_pt):
        """Add a line segment between the supplied coordinates."""
        new_line = LineString([from_pt, to_pt])
        new_row = gpd.GeoDataFrame({"geometry": [new_line], "id": [-1]}, crs=self.vector_map.crs)
        self.vector_map = pd.concat([self.vector_map, new_row], ignore_index=True)

    def delete_segment_by_coords(self, from_pt, to_pt, decimal=6) -> int:
        from shapely.geometry import LineString
        line = LineString([from_pt, to_pt])
        reversed_line = LineString([to_pt, from_pt])
        match = self.vector_map.geometry.apply(
            lambda g: g.almost_equals(line, decimal=decimal) or g.almost_equals(reversed_line, decimal=decimal)
        )
        deleted = match.sum()
        self.vector_map = self.vector_map[~match].reset_index(drop=True)
        return deleted

    def get_observation(self) -> Dict[str, Any]:
        """Return the current map statistics for the agent."""
        return {
            "num_segments": len(self.vector_map),
            "num_nodes": len(self.road_graph.nodes),
            "step": self.sim_step
        }

    def get_reward(self) -> float:
        """Return the negative count of dangling nodes."""
        # This heuristic counts only dangling nodes.
        dangling = sum(1 for n in self.road_graph.nodes if self.road_graph.degree[n] == 1)
        return -dangling

    def get_info(self) -> Dict[str, Any]:
        return {
            "step": self.sim_step,
            "total_nodes": len(self.road_graph.nodes),
            "total_edges": len(self.road_graph.edges)
        }

    def _check_done(self) -> bool:
        """Check whether the simulation has reached its step limit."""
        return self.sim_step >= 20
