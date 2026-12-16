"""Encode the optional synthetic six-view example from its rendered WebP frames."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from demo.make_diffusion_demo import STEPS, contact_sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/synthetic-demo"),
                        help="Directory containing frames/ and receiving trajectory.mp4")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable with libx264")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.directory) as temp:
        work = Path(temp)
        for step in range(STEPS + 1):
            contact_sheet(args.directory, step, video=True).save(work / f"step-{step:03}.png")
        movie = work / "trajectory.mp4"
        subprocess.run([
            args.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-framerate", "4", "-i", str(work / "step-%03d.png"), "-frames:v", str(STEPS + 1),
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "12",
            "-g", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie),
        ], check=True)
        movie.replace(args.directory / "trajectory.mp4")


if __name__ == "__main__":
    main()
