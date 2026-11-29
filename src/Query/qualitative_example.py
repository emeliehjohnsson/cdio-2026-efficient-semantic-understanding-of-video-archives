"""Make a qualitative figure for the report: the top-k shots for one query.

For each of the top-k shots, the middle frame is cut out of the original video
and saved as a PNG, together with a preview grid and a LaTeX snippet that shows
the thumbnails with their similarity score and time span.

Uses the database and videos in config.py (json_database_path, database_path),
so point those at the database built with the SBD method you want to show.

Usage:
    python src/Query/qualitative_example.py "a cat" --k 3 --out report_figures/cat
"""

import argparse
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from Utils.database_utils import convert_database, database_paths, read_database
from Utils.read_video_frames import read_video_metadata
from coarse_search import coarse_search
from text_embed import text_embed_init


def format_time(seconds: float) -> str:
    minutes, seconds = divmod(seconds, 60)
    return f"{int(minutes)}:{seconds:04.1f}"


def grab_frame(video_path: Path, seconds: float, out_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-y",
            "-ss", f"{seconds:.3f}", "-i", str(video_path),
            "-frames:v", "1", str(out_path),
        ],
        check=True,
    )


def top_shots(query: str, k: int):
    """Return [(filename, shot index, (start, stop), score)] best first."""
    json_path = config["json_database_path"]
    matrix_path, index_path = database_paths(json_path)
    if not matrix_path.exists() or not index_path.exists():
        print(f"No .npy database next to {json_path}, converting it first")
        convert_database(json_path)

    matrix, data, ranges = read_database(json_path)
    assert k <= len(matrix), f"k={k} but the database only has {len(matrix)} shots"

    text_embedding = text_embed_init().encode_query(query)
    candidates, scores = coarse_search(matrix, text_embedding, k)

    shots = []
    for row, score in zip(candidates, scores):
        row = int(row)
        start, stop, filename = next(r for r in ranges if r[0] <= row < r[1])
        shot_index = row - start
        bounds = tuple(map(int, data[filename][0][shot_index]))
        shots.append((filename, shot_index, bounds, float(score)))
    return shots


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", default="report_figures/qualitative")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = Path(config["database_path"])
    method = config["SBD"]["method"]

    shots = top_shots(args.query, args.k)

    thumbnails = []
    captions = []
    for rank, (filename, shot_index, (start, stop), score) in enumerate(shots, start=1):
        video_path = video_dir / filename
        fps = read_video_metadata(str(video_path)).fps
        middle = (start + stop) / 2 / fps
        png = out_dir / f"rank{rank}.png"
        grab_frame(video_path, middle, png)

        span = f"{format_time(start / fps)}--{format_time((stop + 1) / fps)}"
        print(
            f"#{rank}: {filename} shot {shot_index}, frames {start}-{stop} "
            f"({span.replace('--', ' to ')}), similarity {score:.3f} -> {png}"
        )
        thumbnails.append(png)
        captions.append((rank, score, span))

    # Preview grid, only for checking. The report should use the separate PNGs.
    images = [Image.open(p).convert("RGB") for p in thumbnails]
    height = min(im.height for im in images)
    images = [im.resize((round(im.width * height / im.height), height)) for im in images]
    label_h = 24
    grid = Image.new("RGB", (sum(im.width for im in images), height + label_h), "white")
    x = 0
    draw = ImageDraw.Draw(grid)
    for im, (rank, score, span) in zip(images, captions):
        grid.paste(im, (x, 0))
        draw.text((x + 4, height + 5), f"#{rank}  s={score:.3f}  {span.replace('--', '-')}", fill="black")
        x += im.width
    grid.save(out_dir / "preview.png")

    # LaTeX snippet. Paths are relative to the out folder, move it next to the .tex.
    width = f"{0.98 / len(thumbnails):.3f}"
    cells = "\n    \\hfill\n".join(
        f"    \\begin{{minipage}}[t]{{{width}\\columnwidth}}\\centering\n"
        f"        \\includegraphics[width=\\linewidth]{{{out_dir.name}/{p.name}}}\\\\\n"
        f"        \\footnotesize \\#{rank}, $s={score:.3f}$\\\\ {span}\n"
        f"    \\end{{minipage}}"
        for p, (rank, score, span) in zip(thumbnails, captions)
    )
    tex = (
        "\\begin{figure}[!htb]\n    \\centering\n"
        f"{cells}\n"
        f"    \\caption{{Top-{len(thumbnails)} shots for the query \\enquote{{{args.query}}} "
        f"with {method} shots. Each thumbnail is the middle frame of the shot, "
        "with its cosine similarity $s$ and time span (min:s).}\n"
        f"    \\label{{fig:qualitative_{out_dir.name}}}\n"
        "\\end{figure}\n"
    )
    (out_dir / "figure.tex").write_text(tex, encoding="utf-8")
    print(f"Wrote {out_dir / 'preview.png'} and {out_dir / 'figure.tex'}")


if __name__ == "__main__":
    main()
