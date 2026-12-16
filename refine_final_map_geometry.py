import argparse
import json
import os

from utils.read_config import load_from_config
from utils.road_geometry_refinement import refine_final_map_geometry


def _default_input_path():
    exp_out_dir = load_from_config("EXP_OUTPUT_DIR", "./topomap_environment/output")
    return os.path.join(exp_out_dir, "04_final_maps", "map_ours_reflexion.shp")


def main():
    parser = argparse.ArgumentParser(
        description="Refine final road geometry with short degree-2 kink collapse and conservative junction-star regularization."
    )
    parser.add_argument("--input", default=None, help="Input final map shapefile. Defaults to current run map_ours_reflexion.shp.")
    parser.add_argument("--output", default=None, help="Output refined shapefile.")
    parser.add_argument("--visual", default=None, help="Output before/after overlay PNG.")
    parser.add_argument("--max-kink-chain-len", type=float, default=8.0)
    parser.add_argument("--kink-lateral-tol", type=float, default=2.0)
    parser.add_argument("--kink-angle-gate", type=float, default=35.0)
    parser.add_argument("--star-radius", type=float, default=4.0)
    parser.add_argument("--star-max-move", type=float, default=4.0)
    args = parser.parse_args()

    input_shp = args.input or _default_input_path()
    if args.output is None:
        base, _ = os.path.splitext(input_shp)
        output_shp = f"{base}_geometry_refined.shp"
    else:
        output_shp = args.output

    if args.visual is None:
        base, _ = os.path.splitext(output_shp)
        visual_path = f"{base}_overlay.png"
    else:
        visual_path = args.visual

    result = refine_final_map_geometry(
        input_shp=input_shp,
        output_shp=output_shp,
        visual_path=visual_path,
        max_kink_chain_len_m=args.max_kink_chain_len,
        kink_lateral_tol_m=args.kink_lateral_tol,
        kink_angle_gate_deg=args.kink_angle_gate,
        star_radius_m=args.star_radius,
        star_max_move_m=args.star_max_move,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
