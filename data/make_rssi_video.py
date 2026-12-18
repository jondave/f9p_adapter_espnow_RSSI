#!/usr/bin/env python3
"""Render a chronological RSSI track video from a five-column GPS/RSSI CSV.

Input rows are: RSSI, latitude, longitude, altitude, heading. The logs in this
repository do not carry timestamps, so the animation uses row order and labels
progress as a sample number. An optional georeferenced-for-this-track raster
can be supplied as a background image; without one, the output uses a clean
coordinate grid so it does not imply that the grid is satellite imagery.

Example:
    python3 data/make_rssi_video.py \
      --csv data/20251121-1_fixed.csv \
      --out data/20251121-1_rssi_range.mp4
"""

import argparse
import csv
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np


WIDTH, HEIGHT = 1280, 720
FPS = 15
MARGIN = 72
MAP_BOX = (82, 138, 1110, 610)  # left, top, right, bottom


def read_track(path):
    points = []
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            try:
                rssi, lat, lon = (float(row[i].strip()) for i in range(3))
            except ValueError:
                continue
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                points.append((rssi, lat, lon))
    if len(points) < 2:
        raise ValueError("CSV needs at least two valid RSSI, latitude, longitude rows")
    return points


def rssi_color(value, low, high):
    """White/yellow/orange/red/dark red, with weak signals shown in white."""
    t = float(np.clip((value - low) / max(1e-9, high - low), 0, 1))
    stops = [(0.00, (248, 248, 242)), (0.25, (40, 245, 255)),
             (0.50, (20, 145, 255)), (0.76, (20, 25, 238)),
             (1.00, (35, 20, 62))]  # BGR
    for j in range(1, len(stops)):
        if t <= stops[j][0]:
            p0, c0 = stops[j - 1]
            p1, c1 = stops[j]
            u = (t - p0) / (p1 - p0)
            return tuple(int(a + (b - a) * u) for a, b in zip(c0, c1))
    return stops[-1][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/20251121-1_fixed.csv")
    parser.add_argument("--out", default="data/20251121-1_rssi_range.mp4")
    parser.add_argument("--background", help="Optional image showing this exact GPS area")
    parser.add_argument("--background-bbox",
                        help="Image extent as south,west,north,east; crop it locally to this track")
    parser.add_argument("--satellite", action="store_true",
                        help="Fetch a matching Esri World Imagery image for this track")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--step", type=int, default=3,
                        help="Samples advanced per frame; use 1 for the smoothest/slower video")
    args = parser.parse_args()
    if args.fps < 1 or args.step < 1:
        parser.error("--fps and --step must be positive")
    if args.background and args.satellite:
        parser.error("Use either --background or --satellite")
    if args.background_bbox and not args.background:
        parser.error("--background-bbox requires --background")

    points = read_track(args.csv)
    values = [p[0] for p in points]
    lats, lons = [p[1] for p in points], [p[2] for p in points]
    rssi_low, rssi_high = -100.0, -20.0
    lat_mid = (min(lats) + max(lats)) / 2
    # Scale longitude into approximate metres so the route is not distorted.
    xy = [(lon * math.cos(math.radians(lat_mid)), lat) for lat, lon in zip(lats, lons)]
    xvals, yvals = [p[0] for p in xy], [p[1] for p in xy]
    x0, y0, x1, y1 = MAP_BOX
    xmin, xmax = min(xvals), max(xvals)
    ymin, ymax = min(yvals), max(yvals)
    target_aspect = (x1 - x0) / (y1 - y0)
    data_aspect = (xmax - xmin) / (ymax - ymin)
    if data_aspect > target_aspect:
        extra_y = ((xmax - xmin) / target_aspect - (ymax - ymin)) / 2
        ymin, ymax = ymin - extra_y, ymax + extra_y
    else:
        extra_x = ((ymax - ymin) * target_aspect - (xmax - xmin)) / 2
        xmin, xmax = xmin - extra_x, xmax + extra_x
    # Match these bounds and padding to the requested background raster.
    xpad, ypad = (xmax - xmin) * 0.04, (ymax - ymin) * 0.04
    xmin, xmax = xmin - xpad, xmax + xpad
    ymin, ymax = ymin - ypad, ymax + ypad

    track_bbox = (ymin, xmin / math.cos(math.radians(lat_mid)),
                  ymax, xmax / math.cos(math.radians(lat_mid)))
    if args.satellite:
        # Bound the export to the same aspect-corrected extent used by the video.
        query = urlencode({
            "bbox": ",".join(f"{v:.8f}" for v in track_bbox),
            "bboxSR": 4326,
            "imageSR": 4326,
            "size": "2200,1010",
            "format": "jpg",
            "f": "image",
        })
        url = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?" + query
        request = Request(url, headers={"User-Agent": "rssi-range-video/1.0"})
        satellite_file = Path(args.out).with_suffix(".satellite.jpg")
        with urlopen(request, timeout=45) as response:
            satellite_file.write_bytes(response.read())
        args.background = str(satellite_file)
        print(f"Fetched Esri World Imagery for this track: {satellite_file}")

    def pixel(i):
        x, y = xy[i]
        px = int(x0 + (x - xmin) / (xmax - xmin) * (x1 - x0))
        py = int(y1 - (y - ymin) / (ymax - ymin) * (y1 - y0))
        return px, py

    background = None
    if args.background:
        background = cv2.imread(args.background)
        if background is None:
            raise ValueError(f"Could not read background image: {args.background}")
        if args.background_bbox:
            try:
                south, west, north, east = map(float, args.background_bbox.split(","))
            except Exception as exc:
                raise ValueError("--background-bbox must be south,west,north,east") from exc
            track_south, track_west, track_north, track_east = track_bbox
            source_h, source_w = background.shape[:2]
            ix0 = int(math.floor((track_west - west) / (east - west) * source_w))
            ix1 = int(math.ceil((track_east - west) / (east - west) * source_w))
            iy0 = int(math.floor((north - track_north) / (north - south) * source_h))
            iy1 = int(math.ceil((north - track_south) / (north - south) * source_h))
            if ix0 < 0 or iy0 < 0 or ix1 > source_w or iy1 > source_h:
                raise ValueError("Track bounds fall outside the supplied background image")
            background = background[iy0:iy1, ix0:ix1]
        background = cv2.resize(background, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)

    if background is None:
        trail = np.full((y1 - y0, x1 - x0, 3), (236, 240, 235), dtype=np.uint8)
        for frac in np.linspace(0, 1, 6):
            gx = int(frac * (x1 - x0))
            gy = int(frac * (y1 - y0))
            cv2.line(trail, (gx, 0), (gx, y1 - y0), (220, 225, 221), 1)
            cv2.line(trail, (0, gy), (x1 - x0, gy), (220, 225, 221), 1)
    else:
        trail = cv2.addWeighted(background, 0.90, np.zeros_like(background), 0.10, 0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                             (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("Could not create MP4; check that OpenCV has an MPEG-4 encoder")

    sequence = list(range(0, len(points), args.step))
    if sequence[-1] != len(points) - 1:
        sequence.append(len(points) - 1)
    sequence.append(len(points) - 1)  # hold the completed track for a beat

    last_drawn = 0
    for end in sequence:
        for i in range(max(1, last_drawn + 1), end + 1):
            a_abs, b_abs = pixel(i - 1), pixel(i)
            a = (a_abs[0] - x0, a_abs[1] - y0)
            b = (b_abs[0] - x0, b_abs[1] - y0)
            color = rssi_color((values[i - 1] + values[i]) / 2, rssi_low, rssi_high)
            cv2.line(trail, a, b, color, 15, cv2.LINE_AA)
            cv2.line(trail, a, b, color, 7, cv2.LINE_AA)
        last_drawn = max(last_drawn, end)
        frame = np.full((HEIGHT, WIDTH, 3), (248, 249, 247), dtype=np.uint8)
        cv2.putText(frame, "ESP-NOW RSSI RANGE", (82, 58), cv2.FONT_HERSHEY_SIMPLEX,
                    1.05, (22, 24, 30), 2, cv2.LINE_AA)
        cv2.putText(frame, "GPS track - signal strength over recorded samples", (82, 91),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (90, 96, 101), 1, cv2.LINE_AA)

        frame[y0:y1, x0:x1] = trail
        cv2.rectangle(frame, (x0, y0), (x1, y1), (155, 160, 157), 1)

        # Start and current position markers.
        cv2.circle(frame, pixel(0), 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pixel(0), 8, (30, 130, 55), 2, cv2.LINE_AA)
        cv2.circle(frame, pixel(end), 11, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pixel(end), 8, rssi_color(values[end], rssi_low, rssi_high), -1,
                   cv2.LINE_AA)

        # Legend and progress details.
        bar_x, bar_y, bar_w = 1170, 145, 22
        for k in range(240):
            v = rssi_low + (239 - k) / 239 * (rssi_high - rssi_low)
            cv2.line(frame, (bar_x, bar_y + k), (bar_x + bar_w, bar_y + k),
                     rssi_color(v, rssi_low, rssi_high), 1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 240), (90, 90, 90), 1)
        cv2.putText(frame, "RSSI", (1151, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (55, 58, 62), 1, cv2.LINE_AA)
        for label, yy in [("-20", bar_y + 5), ("-60", bar_y + 125), ("-100", bar_y + 238)]:
            cv2.putText(frame, label, (1198, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                        (55, 58, 62), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{values[end]:.0f} dBm", (1128, 420),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, (35, 38, 43), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Sample {end + 1:,} / {len(points):,}", (82, 654),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (28, 32, 36), 2, cv2.LINE_AA)
        cv2.putText(frame, "Recorded row order (no timestamps in source log)", (82, 684),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 104, 106), 1, cv2.LINE_AA)
        if background is not None:
            cv2.putText(frame, "Esri World Imagery", (x1 - 158, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        if background is None:
            cv2.putText(frame, "GPS coordinate view", (x0 + 12, y0 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (83, 90, 85), 1, cv2.LINE_AA)
        writer.write(frame)

    writer.release()
    print(f"Wrote {out} ({len(sequence)} frames, {len(points)} samples)")


if __name__ == "__main__":
    main()
