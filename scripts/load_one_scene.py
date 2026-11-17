#!/usr/bin/env python
"""Load one nuScenes mini agent and print its history and a map hit.

World-frame positions are kept (no trajdata standardization) so the map query
uses the same coordinates as the vector map.
"""

import os
import sys
from pathlib import Path

import matplotlib.path as mpath
import numpy as np
from torch.utils.data import DataLoader

from trajdata import UnifiedDataset
from trajdata.data_structures.agent import AgentType
from trajdata.maps.vec_map_elements import MapElementType
from trajdata.utils.arr_utils import PadDirection


def _valid_history(batch):
    history = batch.agent_hist[0].detach().cpu().numpy()
    length = int(batch.agent_hist_len[0])
    if batch.history_pad_dir == PadDirection.BEFORE:
        return history[-length:]
    return history[:length]


def _area_contains(area, xy):
    exterior = mpath.Path(area.exterior_polygon.xy)
    if not exterior.contains_point(xy, radius=1e-6):
        return False
    return not any(
        mpath.Path(hole.xy).contains_point(xy, radius=1e-6)
        for hole in area.interior_holes
    )


def _map_hit(vector_map, xy, heading):
    xyzh = np.array([xy[0], xy[1], 0.0, heading], dtype=np.float64)
    current_lanes = vector_map.get_current_lane(xyzh)
    if current_lanes:
        return "lane", current_lanes[0].id

    areas = vector_map.elements.get(MapElementType.ROAD_AREA, {})
    for area_id, area in areas.items():
        if _area_contains(area, xy):
            return "drivable_area", area_id

    closest = vector_map.get_closest_lane(xyzh[:3])
    return "closest_lane", closest.id


def main():
    repo_root = Path(__file__).resolve().parents[1]
    dataroot = Path(
        os.environ.get("NUSCENES_DATAROOT", repo_root / "data" / "nuscenes")
    ).expanduser()
    if not (dataroot / "v1.0-mini").is_dir() or not (dataroot / "maps").is_dir():
        print(f"nuScenes mini data not found at {dataroot}", file=sys.stderr)
        return 1

    dataset = UnifiedDataset(
        desired_data=["nusc_mini"],
        centric="agent",
        history_sec=(2.0, 2.0),
        future_sec=(0.0, 0.0),
        incl_vector_map=True,
        vector_map_params={
            "incl_road_lanes": True,
            "incl_road_areas": True,
            # trajdata drops the map from the batch unless this is set.
            "collate": True,
        },
        standardize_data=False,
        state_format="x,y,h",
        obs_format="x,y,h",
        data_dirs={"nusc_mini": str(dataroot)},
        cache_location=str(repo_root / "data" / "cache"),
        num_workers=0,
        verbose=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=dataset.get_collate_fn(),
    )
    batch = None
    history = None
    kind = None
    map_id = None
    # Skip agents that are stopped or off the drivable map. The nearest lane
    # is always defined, even when the agent is nowhere near it.
    for candidate in loader:
        candidate_history = _valid_history(candidate)
        if candidate_history.shape[0] < 2:
            continue
        displacement = np.linalg.norm(
            candidate_history[-1, :2] - candidate_history[0, :2]
        )
        if displacement <= 0.5 or candidate.vector_maps[0] is None:
            continue
        kind, map_id = _map_hit(
            candidate.vector_maps[0],
            candidate_history[-1, :2],
            candidate_history[-1, 2],
        )
        if kind == "closest_lane":
            continue
        batch = candidate
        history = candidate_history
        break
    if history is None or history.size == 0:
        print("no moving agent on a lane or drivable area was found", file=sys.stderr)
        return 1

    category = AgentType(int(batch.agent_type[0])).name

    print(f"scene_id: {batch.scene_ids[0]}")
    print(f"agent_id: {batch.agent_name[0]}")
    print(f"category: {category}")
    print("history_x_y_heading:")
    for x, y, heading in history:
        print(f"  {x:.3f} {y:.3f} {heading:.3f}")
    print(f"map_hit: {kind} {map_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
