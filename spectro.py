#!/usr/bin/env python3
"""
spectro.py - frame capture, spectrum extraction and wavelength calibration
for the DVD-grating + ESP32-CAM spectrometer.

Pipeline
--------
  1.  grab     capture and average N frames from the ESP32-CAM MJPEG stream
  2.  band     find the spectrum band and check alignment (do this first!)
  3.  extract  collapse the band to a 1-D spectrum, optional dark subtraction
  4.  calib    fit pixel -> wavelength from known lamp lines
  5.  plot     apply the calibration and plot / export the spectrum

Typical session
---------------
    # dark frame, slit covered
    python spectro.py grab --url http://192.168.1.50 -n 64 -o dark.npy

    # calibration lamp (CFL)
    python spectro.py grab --url http://192.168.1.50 -n 64 -o cfl.npy
    python spectro.py band cfl.npy
    python spectro.py extract cfl.npy --dark dark.npy --rows 300 420 -o cfl.csv
    python spectro.py calib cfl.csv --auto -o calib.json

    # the Sun, via white paper or blue sky
    python spectro.py grab --url http://192.168.1.50 -n 64 -o sun.npy
    python spectro.py extract sun.npy --dark dark.npy --rows 300 420 -o sun.csv
    python spectro.py plot sun.csv --calib calib.json --solar -o sun_spectrum.png

Dependencies: numpy, matplotlib, scipy, requests, pillow
    pip install numpy matplotlib scipy requests pillow
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# reference line lists
# --------------------------------------------------------------------------

# Compact fluorescent lamp: Hg emission plus rare-earth phosphor bands.
# These are the lines you can reliably pick out on a low-resolution instrument.
CFL_LINES = [
    (435.83, "Hg violet"),
    (487.70, "Hg blue-green"),
    (546.07, "Hg green"),
    (577.00, "Hg yellow"),
    (587.60, "Tb/Hg yellow-orange"),
    (611.60, "Eu(III) red"),
]

# Solar Fraunhofer absorption features worth marking on a plot.
SOLAR_LINES = [
    (430.79, "G"),
    (434.05, "H-gamma"),
    (486.13, "H-beta (F)"),
    (517.30, "Mg b"),
    (527.04, "Fe (E)"),
    (589.30, "Na D"),
    (656.28, "H-alpha (C)"),
]


# --------------------------------------------------------------------------
# 1. grab
# --------------------------------------------------------------------------

def cmd_grab(args):
    """Capture N frames from the MJPEG stream and average them."""
    import requests
    from PIL import Image
    import io

    url = args.url.rstrip("/")
    stream_url = url if url.endswith(".jpg") or ":81" in url else f"{url}:81/stream"

    print(f"connecting to {stream_url}")
    print("reminder: AEC, AGC and AWB must be OFF in the camera web panel,")
    print("          and the brightest part of the spectrum below saturation.\n")

    acc = None
    count = 0
    buf = b""

    with requests.get(stream_url, stream=True, timeout=15) as r:
        r.raise_for_status()
        for chunk in r.iter_content(chunk_size=4096):
            buf += chunk
            # JPEG frames delimited by SOI ffd8 / EOI ffd9
            start = buf.find(b"\xff\xd8")
            end = buf.find(b"\xff\xd9", start + 2)
            if start != -1 and end != -1:
                jpg = buf[start:end + 2]
                buf = buf[end + 2:]

                img = Image.open(io.BytesIO(jpg)).convert("RGB")
                arr = np.asarray(img, dtype=np.float64)

                acc = arr if acc is None else acc + arr
                count += 1
                print(f"\r  frame {count}/{args.n}", end="", flush=True)
                if count >= args.n:
                    break

    if acc is None:
        sys.exit("no frames captured - check the URL and that the stream is running")

    mean = acc / count
    print(f"\naveraged {count} frames, shape {mean.shape}")

    peak = mean.max()
    print(f"peak pixel value {peak:.1f} / 255")
    if peak > 250:
        print("  WARNING: saturated. Reduce exposure - clipped pixels carry no data.")
    elif peak < 100:
        print("  note: quite dim. Raising exposure would improve signal-to-noise.")

    np.save(args.out, mean)
    print(f"saved {args.out}")


# --------------------------------------------------------------------------
# 2. band
# --------------------------------------------------------------------------

def _load(path):
    """Load a frame as a float (H, W, 3) array.

    Accepts .npy (as written by `grab`) or any ordinary image file, so a single
    saved frame or an averaged stack exported as PNG can be reduced directly.
    """
    p = str(path).lower()
    if p.endswith(".npy"):
        a = np.load(path)
    else:
        from PIL import Image
        a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    if a.ndim != 3 or a.shape[2] != 3:
        sys.exit(f"{path}: expected an (H, W, 3) array, got shape {a.shape}")
    return a.astype(np.float64)


def cmd_band(args):
    """Locate the spectrum band and diagnose tilt."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = _load(args.frame)
    lum = frame.mean(axis=2)
    h, w = lum.shape

    row_signal = lum.mean(axis=1)
    thresh = row_signal.min() + 0.30 * (row_signal.max() - row_signal.min())
    rows = np.where(row_signal > thresh)[0]
    if rows.size == 0:
        sys.exit("no spectrum band found - is the instrument pointed at a source?")
    r0, r1 = int(rows.min()), int(rows.max())

    # tilt: track the brightest row in each of several column slices
    # Centroid only within a window around the band, and subtract a robust
    # background first: including the whole column drags every centroid toward
    # the image centre and badly underestimates the tilt.
    pad = max(10, (r1 - r0) // 2)
    w0, w1 = max(0, r0 - pad), min(h, r1 + pad + 1)
    win = np.arange(w0, w1)

    ncol = 12
    edges = np.linspace(0, w, ncol + 1, dtype=int)
    centres, xs = [], []
    for i in range(ncol):
        sl = lum[w0:w1, edges[i]:edges[i + 1]].mean(axis=1)
        bg = float(np.percentile(sl, 10))
        weights = np.clip(sl - bg, 0, None)
        if weights.sum() <= 0 or (sl.max() - bg) < 3:
            continue
        centres.append(float((weights * win).sum() / weights.sum()))
        xs.append(0.5 * (edges[i] + edges[i + 1]))

    tilt_deg = float("nan")
    if len(xs) >= 3:
        slope = np.polyfit(xs, centres, 1)[0]
        tilt_deg = float(np.degrees(np.arctan(slope)))

    print(f"frame           {w} x {h}")
    print(f"spectrum band   rows {r0} to {r1}  (height {r1 - r0} px)")
    print(f"band tilt       {tilt_deg:+.2f} deg")
    if abs(tilt_deg) > 1.0:
        print("  -> ROTATE THE GRATING. Above about 1 degree the tilt smears")
        print("     the lines and costs you resolution.")
    else:
        print("  -> alignment good.")
    print(f"\nsuggested:  --rows {r0} {r1}")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.5),
                                 gridspec_kw={"height_ratios": [2, 1]})
    a1.imshow(frame.astype(np.uint8), aspect="auto")
    a1.axhline(r0, color="cyan", lw=0.9)
    a1.axhline(r1, color="cyan", lw=0.9)
    if xs:
        a1.plot(xs, centres, "r.-", lw=0.8, ms=4, label=f"band centre, tilt {tilt_deg:+.2f} deg")
        a1.legend(fontsize=8, loc="upper right")
    a1.set_title("frame with detected band")

    a2.plot(row_signal, np.arange(h), lw=0.8)
    a2.axhline(r0, color="cyan", lw=0.9)
    a2.axhline(r1, color="cyan", lw=0.9)
    a2.set_xlabel("mean row intensity")
    a2.set_ylabel("row")
    a2.invert_yaxis()

    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"\nwrote {args.out}")


# --------------------------------------------------------------------------
# 3. extract
# --------------------------------------------------------------------------

def cmd_extract(args):
    """Collapse the 2-D band into a 1-D spectrum."""
    frame = _load(args.frame)

    if args.dark:
        dark = _load(args.dark)
        if dark.shape != frame.shape:
            sys.exit("dark frame shape does not match the science frame")
        frame = frame - dark
        print(f"subtracted dark {args.dark}")

    h, w, _ = frame.shape
    if args.rows:
        r0, r1 = args.rows
    else:
        lum = frame.mean(axis=2)
        sig = lum.mean(axis=1)
        t = sig.min() + 0.30 * (sig.max() - sig.min())
        idx = np.where(sig > t)[0]
        r0, r1 = int(idx.min()), int(idx.max())
        print(f"auto band: rows {r0} to {r1}")

    band = frame[r0:r1 + 1, :, :]

    # Channel choice. The OV2640 has a Bayer array, so the channels have very
    # different spectral responses. Green has the most pixels and the widest
    # useful range, so it is the sensible default - but the choice MUST be the
    # same for calibration and science frames or the comparison is meaningless.
    ch = {"green": 1, "red": 0, "blue": 2}
    if args.channel == "lum":
        prof = band.mean(axis=2).sum(axis=0)
    else:
        prof = band[:, :, ch[args.channel]].sum(axis=0)

    prof = prof.astype(np.float64)
    if prof.max() > 0:
        prof = prof / prof.max()

    px = np.arange(w)
    out = Path(args.out)
    np.savetxt(out, np.column_stack([px, prof]),
               delimiter=",", header="pixel,intensity", comments="", fmt="%.6f")
    print(f"extracted {w} columns from rows {r0}-{r1} using the "
          f"{args.channel} channel -> {out}")


# --------------------------------------------------------------------------
# 4. calib
# --------------------------------------------------------------------------

def _read_spec(path):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1]


def _gauss_centroid(px, y, i0, halfwin=12):
    """Refine a peak position by fitting a Gaussian to its neighbourhood."""
    from scipy.optimize import curve_fit

    lo, hi = max(0, i0 - halfwin), min(len(px), i0 + halfwin + 1)
    x, s = px[lo:hi], y[lo:hi]
    base = float(np.median(s))
    amp = float(s.max() - base)
    if amp <= 0:
        return float(px[i0])

    def g(xx, a, mu, sg, c):
        return a * np.exp(-0.5 * ((xx - mu) / sg) ** 2) + c

    try:
        p, _ = curve_fit(g, x, s, p0=[amp, float(px[i0]), 3.0, base], maxfev=8000)
        mu = float(p[1])
        return mu if x.min() <= mu <= x.max() else float(px[i0])
    except Exception:
        return float(px[i0])


def cmd_calib(args):
    """Fit pixel -> wavelength from identified lamp lines."""
    from scipy.signal import find_peaks

    px, y = _read_spec(args.spec)

    if args.auto:
        peaks, props = find_peaks(y, prominence=args.prominence, distance=8)
        if peaks.size == 0:
            sys.exit("no peaks found - lower --prominence or check the spectrum")
        order = np.argsort(props["prominences"])[::-1]
        peaks = peaks[order][:len(CFL_LINES)]
        peaks = np.sort(peaks)

        print(f"found {peaks.size} strong peaks; pairing with the CFL line list "
              f"in wavelength order.\n")
        if peaks.size != len(CFL_LINES):
            print("WARNING: peak count does not match the reference list.")
            print("         Check the pairing below and use --pairs if it is wrong.\n")

        cents = [_gauss_centroid(px, y, int(p)) for p in peaks]
        n = min(len(cents), len(CFL_LINES))
        pairs = [(cents[i], CFL_LINES[i][0], CFL_LINES[i][1]) for i in range(n)]

    else:
        if not args.pairs:
            sys.exit("give --auto, or --pairs PIXEL:WAVELENGTH [...]")
        pairs = []
        for item in args.pairs:
            p_s, l_s = item.split(":")
            i0 = int(np.argmin(np.abs(px - float(p_s))))
            pairs.append((_gauss_centroid(px, y, i0), float(l_s), ""))

    if len(pairs) < 2:
        sys.exit("need at least two lines to fit")

    P = np.array([p for p, _, _ in pairs])
    L = np.array([l for _, l, _ in pairs])

    deg = 2 if (args.quadratic and len(pairs) >= 3) else 1
    coef = np.polyfit(P, L, deg)
    fit = np.polyval(coef, P)
    res = L - fit
    rms = float(np.sqrt(np.mean(res ** 2)))

    print(f"{'centroid px':>12} {'lambda ref':>11} {'fit':>9} {'O-C':>7}   line")
    for (p, l, name), f, r in zip(pairs, fit, res):
        print(f"{p:12.1f} {l:11.2f} {f:9.2f} {r:+7.2f}   {name}")

    disp = coef[-2] if deg == 1 else np.polyval(np.polyder(coef), P.mean())
    print(f"\nmodel      degree {deg}")
    print(f"dispersion {disp:.5f} nm/px")
    print(f"RMS        {rms:.3f} nm")
    if rms > 1.0:
        print("  high residual - a line is probably misidentified. Check the pairing.")

    json.dump({"coeffs": list(map(float, coef)), "degree": deg,
               "rms_nm": rms, "n_lines": len(pairs)},
              open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


# --------------------------------------------------------------------------
# 5. plot
# --------------------------------------------------------------------------

def cmd_plot(args):
    """Apply a calibration and plot the spectrum."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    px, y = _read_spec(args.spec)

    if args.calib:
        c = json.load(open(args.calib))
        lam = np.polyval(c["coeffs"], px)
        xlabel = "wavelength (nm)"
    else:
        lam = px
        xlabel = "pixel"
        print("no calibration given - plotting against pixel column")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(lam, y, lw=0.8, color="#1c1e21")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("relative intensity")
    ax.set_ylim(0, 1.10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    if args.calib:
        marks = SOLAR_LINES if args.solar else (CFL_LINES if args.cfl else [])
        for wl, name in marks:
            if lam.min() < wl < lam.max():
                i = int(np.argmin(np.abs(lam - wl)))
                ax.annotate(name, xy=(wl, y[i]), xytext=(wl, y[i] + 0.12),
                            ha="center", fontsize=7.5, rotation=0,
                            arrowprops=dict(arrowstyle="-", lw=0.5, color="#888"))
        if args.xlim:
            ax.set_xlim(*args.xlim)

    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")

    if args.export:
        np.savetxt(args.export, np.column_stack([lam, y]), delimiter=",",
                   header="wavelength_nm,intensity", comments="", fmt="%.6f")
        print(f"wrote {args.export}")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="ESP32-CAM spectrometer toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("grab", help="capture and average frames")
    p.add_argument("--url", required=True, help="e.g. http://192.168.1.50")
    p.add_argument("-n", type=int, default=64, help="frames to average (default 64)")
    p.add_argument("-o", "--out", default="frame.npy")
    p.set_defaults(func=cmd_grab)

    p = sub.add_parser("band", help="locate the band and check tilt")
    p.add_argument("frame")
    p.add_argument("-o", "--out", default="band_check.png")
    p.set_defaults(func=cmd_band)

    p = sub.add_parser("extract", help="collapse the band to 1-D")
    p.add_argument("frame")
    p.add_argument("--dark", help="dark frame .npy, slit covered")
    p.add_argument("--rows", nargs=2, type=int, metavar=("R0", "R1"))
    p.add_argument("--channel", default="green",
                   choices=["green", "red", "blue", "lum"])
    p.add_argument("-o", "--out", default="spectrum.csv")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("calib", help="fit pixel -> wavelength")
    p.add_argument("spec")
    p.add_argument("--auto", action="store_true",
                   help="auto-detect peaks and pair with the CFL line list")
    p.add_argument("--prominence", type=float, default=0.05)
    p.add_argument("--pairs", nargs="+", metavar="PX:NM",
                   help="manual pairs, e.g. 176:435.83 742:546.07")
    p.add_argument("--quadratic", action="store_true")
    p.add_argument("-o", "--out", default="calib.json")
    p.set_defaults(func=cmd_calib)

    p = sub.add_parser("plot", help="apply calibration and plot")
    p.add_argument("spec")
    p.add_argument("--calib")
    p.add_argument("--solar", action="store_true", help="mark Fraunhofer lines")
    p.add_argument("--cfl", action="store_true", help="mark CFL lamp lines")
    p.add_argument("--xlim", nargs=2, type=float)
    p.add_argument("--export", help="also write a wavelength,intensity CSV")
    p.add_argument("-o", "--out", default="spectrum.png")
    p.set_defaults(func=cmd_plot)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
