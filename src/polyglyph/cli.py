"""CLI entry point for PolyGlyph v4.3 (22-LOD High-DPI Desktop + Web)."""

import argparse
import os
from pathlib import Path
import sys
import webbrowser

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from polyglyph import __version__
from polyglyph.core_engine import build_pyramid, render_face_heatmap_image, render_lod_image
from polyglyph.desktop_viewer import launch_desktop_viewer
from polyglyph.web_exporter import export_html_viewer


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(
        prog="polyglyph",
        description="PolyGlyph v4.3 - High-DPI Geometric Face & Multi-Script Modeler",
    )
    parser.add_argument("images", nargs="+", help="One or more input image paths")
    parser.add_argument("--levels", type=int, default=22, help="Precomputed scroll LOD levels (default: 22)")
    parser.add_argument("--min-cols", type=int, default=12, help="Coarsest GIANT LOD column count (default: 12)")
    parser.add_argument("--max-cols", type=int, default=240, help="Finest MICRO LOD column count (default: 240)")
    parser.add_argument("--sym-share", type=float, default=0.30, help="Global target fraction of SYM (default: 0.30)")
    parser.add_argument("--diversity-boost", type=float, default=0.40, help="Target diversity boost (default: 0.40)")
    parser.add_argument("-o", "--out", default="output", help="Output folder")
    parser.add_argument("--no-desktop", action="store_true", help="Skip desktop window")
    parser.add_argument("--open-web", action="store_true", help="Open HTML5 viewer in browser")
    parser.add_argument("--version", action="version", version=f"PolyGlyph {__version__}")

    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    last_pyramid, last_html = None, None
    for raw_img in args.images:
        pyramid = build_pyramid(
            image_path=raw_img, num_levels=args.levels,
            min_cols=args.min_cols, max_cols=args.max_cols,
            sym_share=args.sym_share, diversity_boost=args.diversity_boost,
        )
        safe_name = pyramid.source_name.replace(" ", "_")
        html_path = out_dir / f"{safe_name}_interactive.html"
        export_html_viewer(pyramid, html_path)
        print(f"  [WEB]  {html_path.name} ({html_path.stat().st_size / (1024*1024):.2f} MB)")

        finest = len(pyramid.levels) - 1
        render_lod_image(pyramid, finest, color_mode="pure_dark").save(out_dir / f"{safe_name}_pure_dark.png", format="PNG", optimize=True)
        render_lod_image(pyramid, finest, color_mode="pure_paper").save(out_dir / f"{safe_name}_pure_paper.png", format="PNG", optimize=True)
        render_face_heatmap_image(pyramid, max_side=1080).save(out_dir / f"{safe_name}_face_geometry.png", format="PNG", optimize=True)

        if args.open_web and len(args.images) == 1:
            webbrowser.open(html_path.resolve().as_uri())
        last_pyramid, last_html = pyramid, html_path

    if args.open_web and len(args.images) > 1 and last_html:
        webbrowser.open(last_html.resolve().as_uri())

    if not args.no_desktop and last_pyramid is not None:
        print(f"\n[APP] Launching High-DPI Desktop Viewer for '{last_pyramid.source_name}'...")
        launch_desktop_viewer(last_pyramid, out_dir=out_dir, html_path=last_html)


if __name__ == "__main__":
    main()