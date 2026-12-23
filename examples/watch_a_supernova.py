"""Watch a star explode, and its light curve being measured on the same images: SN 2021hpr in the spiral galaxy NGC 3147.

    python examples/watch_a_supernova.py [--out DIR]

Downloads about 300 small files of the Zwicky Transient Facility from IRSA (22 MB, one request at a time: 5 to 25 minutes the
first time, half a minute after that, because replies are cached) and the ZTF alert photometry from ALeRCE for
comparison.  Needs matplotlib and Pillow, and no account.

Real: every image, every difference image and every point.  Display choices: images of all nights are brought to one sky level,
one flux scale and one sharpness (3 arcsec), several images of one night are averaged, the picture between two nights is a
blend of both (so is the thin line in the plot), and changes too small to see are not redrawn.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sncandler import dossier, lcparams, lightcurves, ztfimg

NAME, GALAXY = "SN 2021hpr", "NGC 3147"
GALLERY = Path(__file__).resolve().parents[1] / "assets" / "gallery"
BEFORE, AFTER = 13.5, 63.0                                                 # days shown around the first detection
MJY = 16.4                                                                 # AB magnitude of 1 mJy
MAX_SEEING = 3.5                                                           # arcsec: blurrier exposures are left out everywhere


def science():
    """The light curve, and the difference images it was measured on."""
    sn = dossier.sesame(NAME)["SIMBAD"]                                    # position and redshift from the name
    oid = dossier.alerce_objects(ra=sn["ra"], dec=sn["dec"])[0]["oid"]
    alerts, _ = dossier.alert_fluxes(dossier.alerce_lightcurve(oid))       # ZTF's own photometry, for comparison
    first = alerts.mjd.min()

    images = []                                                            # receives every difference image that is measured
    lc = ztfimg.light_curve(sn["ra"], sn["dec"], sn_window=(first - BEFORE, first + 450), start=first - BEFORE, end=first + AFTER, group="main",
                            size_pix=61, max_files=300, max_seeing=MAX_SEEING, images=images)
    lc_report, lc = lc.attrs["report"], lc[~lc.is_baseline]
    images = [i for i in images if first - BEFORE <= i["epoch"]["mjd"] <= first + AFTER]
    g = lc[lc.band == "ztfg"]
    top = lcparams.peak(g.mjd, g.flux, g.flux_err, z_hel=sn["z"], zp=30.0)

    both = lc.assign(key=lc.mjd.round(4)).merge(alerts.assign(key=alerts.mjd.round(4)).drop_duplicates(["key", "band"]), on=["key", "band"])
    both = both[both.flux_x > 20 * both.flux_err_x]
    d = -2.5 * np.log10(both.flux_x / both.flux_y) + both.zp_x - both.zp_y
    print(f"{NAME} = {oid}: {len(lc)} exposures measured; g maximum at MJD {top['t_max_mjd']:.2f} +- {top['t_max_err']:.2f}, "
          f"g = {top['peak_mag']:.3f} mag")
    for b, x in d.groupby(both.band):
        print(f"  {b}: sncandler minus ZTF alerts, median {x.median():+.4f} mag, robust scatter "
              f"{1.4826 * (x - x.median()).abs().median():.4f} mag, {len(x)} exposures")
    return SimpleNamespace(sn=sn, lc=lc, night=lightcurves.nightly(lc), t0=top["t_max_mjd"], images=images, ref_mjd=lc_report["groups"][0]["ref_start"])


# ------------------------------------------------------------------ the same sharpness, flux scale, orientation for every image
def round_star(radius, fwhm):
    """The shape every star gets (a Moffat profile, as the atmosphere makes it), sum 1."""
    p = (1 + radius ** 2 * 4 * (2 ** (1 / 3) - 1) / fwhm ** 2) ** -3.0
    return p / p.sum()


def on_grid(data, header, psf, ra, dec, size, n, fwhm=3.0):
    """An image in mJy per pixel, blurred to one round star shape, on n x n pixels of size arcsec (north up, east left)."""
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates
    d = np.nan_to_num(data - np.nanmedian(data)) * 10 ** (0.4 * (MJY - header["MAGZP"]))
    y, x = [np.fft.ifftshift(np.arange(k) - k // 2) for k in d.shape]
    goal = round_star(np.hypot(y[:, None], x[None]), fwhm / ztfimg.PIXSCALE)
    star = np.zeros(d.shape)
    star[:psf.shape[0], :psf.shape[1]] = psf
    star = np.roll(star, (-(psf.shape[0] // 2), -(psf.shape[1] // 2)), (0, 1))
    T, S = np.fft.fft2(goal), np.fft.fft2(star)
    d = np.fft.ifft2(np.fft.fft2(d) * T * S.conj() / (np.abs(S) ** 2 + 1e-4)).real
    a = (np.arange(n) + 0.5) / n * size - size / 2
    north, east = np.meshgrid(-a, -a, indexing="ij")
    px, py = WCS(header).all_world2pix(ra + east / 3600 / np.cos(np.radians(dec)), dec + north / 3600, 0)
    return map_coordinates(d, [py, px], order=3, mode="nearest")


def film(images, t0, make):
    """{band: (days from maximum, pictures)}: one picture per night and band, from make(image)."""
    out = {}
    for b in ("ztfg", "ztfr"):
        nights = {}
        for i in (i for i in images if i["epoch"]["band"] == b):
            nights.setdefault(round(i["epoch"]["mjd"]), []).append((i["epoch"]["mjd"] - t0, make(i)))
        out[b] = (np.array([np.mean([t for t, _ in v]) for v in nights.values()]), [np.mean([p for _, p in v], axis=0) for v in nights.values()])
    return out


def at(series, t):
    """The picture (or flux) at time t: that of the night, or a blend of the nights before and after."""
    times, pictures = series
    t = np.clip(t, times[0], times[-1])
    k = min(np.searchsorted(times, t, side="right") - 1, len(times) - 2)
    w = (t - times[k]) / (times[k + 1] - times[k])
    return (1 - w) * pictures[k] + w * pictures[k + 1]


def pictures(r, size=198.0, n=500, box=44.0, small=150):
    """Per band: large pictures (science images around the galaxy), small ones (difference images around the supernova), and the
    old image that was subtracted (small).  Also the corner and side of the small field in the large picture, in pixels."""
    from scipy.ndimage import map_coordinates
    ra, dec = r.sn["ra"], r.sn["dec"]
    hub = dossier.sesame(GALAXY)["SIMBAD"]
    east, north = 46.0, 6.0                                                # arcsec from the supernova to the middle of the picture
    mid = ra + east / 3600 / np.cos(np.radians(dec)), dec + north / 3600

    def cut(i, kind):
        return ztfimg.cutout(i["epoch"], hub["ra"], hub["dec"], size_pix=260, kind=kind)

    sci = film(r.images, r.t0, lambda i: on_grid(*cut(i, "sci"), *mid, size, n))
    diff = film(r.images, r.t0, lambda i: on_grid(ztfimg.mask_edges(i["data"]), i["header"], i["psf"], ra, dec, box, small))
    side = box / size * n
    x, y = n / 2 + east / size * n, n / 2 + north / size * n               # the supernova in the large picture, from the top left
    yy, xx = np.mgrid[:n, :n]
    away = np.hypot(xx - x, yy - y) > side / 2
    old = {}
    for b, (_, p) in sci.items():
        d, h, _ = cut(next(i for i in r.images if i["epoch"]["band"] == b), "ref")
        o = on_grid(d, h, round_star(np.hypot(*np.mgrid[-12:13, -12:13]), h["MEDFWHM"]), *mid, size, n)
        floor = np.percentile(o, 4)
        p[:] = [q - np.median((q - o)[away]) - floor for q in p]           # one sky level for all nights
        a = (np.arange(small) + 0.5) / small * side - side / 2 - 0.5
        old[b] = map_coordinates(o - floor, np.meshgrid(y + a, x + a, indexing="ij"), order=3)
    return SimpleNamespace(sci=sci, diff=diff, old=old, corner=(x - side / 2, y - side / 2), side=side, size=size, n=n)


def colour(g, r, white=0.15, knee=0.003, black=0.0007, vivid=1.3):
    """A colour picture from a green and a red image (mJy per pixel): blue = g, red = r, green = their mean."""
    r, g = 0.80 * r - black, 1.25 * g - black
    rgb = np.stack([r, (r + g) / 2, g], -1)
    light = np.clip(rgb.mean(-1, keepdims=True), 1e-9, None)
    rgb = np.clip(light + vivid * light / (light + 0.001) * (rgb - light), 0, None)    # noise in the dark sky has no colour
    rgb = rgb * np.arcsinh(light / knee) / np.arcsinh(white / knee) / light
    over = np.clip(rgb - 1, 0, None).sum(-1, keepdims=True)                # too bright for the screen: towards white, as on a photograph
    return np.clip(rgb + 0.6 * over, 0, 1)


# ------------------------------------------------------------------ drawing
W, H = 1200, 630                                                           # pixels


def words(days):
    d = int(round(abs(days)))
    return "maximum light" if d == 0 else f"{d} day{'s' * (d != 1)} {'before' if days < 0 else 'after'} maximum"


class Figure:
    """The whole picture at time t.  Everything that moves is an artist that at(t) updates."""

    def __init__(self, r, p, c):
        import matplotlib.pyplot as plt
        from astropy.time import Time

        from sncandler import _style
        self.r, self.p, self.Time = r, p, Time
        self.fig = fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)

        def panel(x, y, w, h, **k):                                        # pixels from the top left
            return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **k)

        def text(x, y, s, size, **k):
            return fig.text(x / W, 1 - y / H, s, fontsize=size * 0.72, **{"va": "top", "color": c.ink, **k})

        def photo(x, y, side):
            ax = panel(x, y, side, side)
            ax.axis("off")
            return ax, ax.imshow(np.zeros((2, 2, 3)), extent=(0, side, side, 0), interpolation="lanczos")
        text(20, 14, f"A star explodes in the galaxy {GALAXY}", 32, fontweight="bold")
        text(20, 57, f"{NAME}, a Type Ia supernova: public ZTF images, and its brightness measured on them by sncandler", 19, color=c.muted)

        ax, self.big = photo(20, 98, p.n)
        self.box = ax.add_patch(plt.Rectangle(p.corner, p.side, p.side, fill=False, ec="white", lw=1.2, alpha=0.75))
        self.date = ax.text(16, 14, "", color="white", fontsize=16, fontweight="bold", va="top")
        self.days = ax.text(16, 44, "", color="white", fontsize=13, va="top")
        self.name = ax.text(p.corner[0] + p.side / 2, p.corner[1] - 8, "", color="white", fontsize=13, fontweight="bold", ha="center", va="bottom")
        bar = 60 / p.size * p.n
        ax.plot([16, 16 + bar], [p.n - 16] * 2, color="white", lw=2, solid_capstyle="butt")
        ax.text(16 + bar / 2, p.n - 22, "1 arcminute", color="white", fontsize=11, ha="center", va="bottom")
        ax.set(xlim=(0, p.n), ylim=(p.n, 0))
        text(20, 604, "Each dot is a real night; between two nights the picture is a blend.", 15, color=c.muted)

        x0, s, gap = 566, 150, 82
        year = Time(r.ref_mjd, format="mjd").strftime("%Y")
        self.small = [photo(x0 + k * (s + gap), 98, s)[1] for k in range(3)]
        self.found = [text(x0 + k * (s + gap) + s / 2, 254, label, 17, ha="center")
                      for k, label in enumerate(("new image", f"image of {year}", ""))][2]
        for k, sign in enumerate("\u2212="):
            text(x0 + s + gap / 2 + k * (s + gap), 98 + s / 2, sign, 40, ha="center", va="center")

        self.ax = ax = panel(620, 324, 560, 236)
        n = r.night
        self.flux = {b: ((x := n[n.band == b]).mjd.to_numpy() - r.t0, x.flux.to_numpy() * 10 ** (0.4 * (MJY - 30))) for b in p.sci}
        self.span = -27.0, max(t[-1] for t, _ in self.flux.values())
        ax.axhline(0, color=c.edge, lw=1)
        self.now = ax.axvline(0, color=c.muted, lw=1.2)
        self.line, self.dots = {}, {}
        for b, name in (("ztfg", "green light (g)"), ("ztfr", "red light (r)")):
            col, mark = _style.band(b, c)
            self.line[b], = ax.plot([], [], color=col, lw=1.5, alpha=0.6)
            self.dots[b], = ax.plot([], [], mark, color=col, ms=7.5, mec=c.surface, mew=1)
            x = 620 + 180 * (b == "ztfr")
            fig.add_artist(plt.Line2D([(x + 6) / W], [1 - 303 / H], marker=mark, color=col, ms=8, ls=""))
            text(x + 20, 303, name, 17, va="center")
        top = max(f.max() for _, f in self.flux.values())
        ax.set(xlim=(self.span[0] - 1, self.span[1] + 1.5), ylim=(-0.06 * top, 1.1 * top))
        ax.set_xlabel("days from maximum light", fontsize=12.5)
        ax.set_ylabel("brightness (mJy)", fontsize=12.5)
        ax.tick_params(labelsize=12)

    def at(self, t, fade=0.0, whole=False):
        """Everything up to day t (whole: the light curve to its end); fade 0 -> 1 dissolves the last picture into the first."""
        p, (first, last) = self.p, self.span

        def mix(f):
            return (1 - fade) * f(t) + fade * f(first) if fade else f(t)
        big = mix(lambda u: colour(at(p.sci["ztfg"], u), at(p.sci["ztfr"], u)))
        x, y, s = p.corner[0], p.corner[1], p.side
        self.big.set_data(big)
        self.small[0].set_data(big[int(round(y)):int(round(y + s)), int(round(x)):int(round(x + s))])
        self.small[1].set_data(colour(p.old["ztfg"], p.old["ztfr"]))
        self.small[2].set_data(mix(lambda u: colour(at(p.diff["ztfg"], u), at(p.diff["ztfr"], u))))
        self.date.set_text(self.Time(self.r.t0 + t, format="mjd").to_datetime().strftime("%d %B %Y").lstrip("0"))
        self.days.set_text(words(t))
        seen = any(((x <= t) & (f > 0.02 * f.max())).any() for x, f in self.flux.values())
        self.name.set_text(NAME if seen else "")
        self.found.set_text("the supernova" if seen and fade < 0.5 else "nothing new")
        for a in (self.date, self.days, self.name):
            a.set_alpha(1 - fade)
        self.now.set_xdata([t, t])
        self.now.set_alpha(1 - fade)
        t = last if whole else t
        for b, (x, f) in self.flux.items():
            grid = np.unique(np.concatenate([x[x <= t], [first, min(t, x[-1])]]))
            self.line[b].set_data(grid, np.interp(grid, x, f))
            self.line[b].set_alpha(0.6 * (1 - fade))
            self.dots[b].set_data(x[x <= t], f[x <= t])
            self.dots[b].set_alpha(1 - fade)

    def pixels(self):
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def save_gif(frames, ms, path, quiet, tol=11, colours=250, grain=5.0):
    """A GIF with one palette for all frames.  Inside `quiet` (a mask) a pixel is redrawn only when it changes by more than tol of
    255: noise in the sky then neither flickers nor fills the file."""
    from PIL import Image
    from scipy.spatial import cKDTree
    some = np.concatenate([f[::2, ::2].reshape(-1, 3) for f in frames[:: max(1, len(frames) // 12)]])
    pal = Image.fromarray(some.reshape(1, -1, 3)).quantize(colours, method=Image.Quantize.MEDIANCUT, kmeans=2).getpalette()[: 3 * colours]
    tree = cKDTree(np.array(pal, float).reshape(-1, 3))
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 15 - 0.5
    h, w = quiet.shape
    screen = (grain * np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w] * quiet)[..., None]     # a fixed dot pattern instead of colour steps
    out, shown = [], None
    for f in frames:
        f = f.astype(np.int16)
        if shown is None:
            shown, move = f.copy(), np.ones(f.shape[:2], bool)
        else:
            move = np.abs(f - shown).max(-1) > np.where(quiet, tol, 0)
            shown[move] = f[move]
        index = np.full(move.shape, 255, np.uint8)                         # 255: transparent, the pixel stays as it is
        index[move] = tree.query(shown[move] + screen[move])[1]
        im = Image.fromarray(index, "P")
        im.putpalette(pal + [255, 0, 255] * (256 - len(pal) // 3))
        out.append(im)
    out[0].save(path, save_all=True, append_images=out[1:], duration=ms, loop=0, disposal=1, transparency=255, optimize=False,
                   palette=bytes(out[0].getpalette()))


def movie(r, p, out, step=0.5, ms=60):
    import matplotlib
    matplotlib.use("agg")                                                  # exact pixels, whatever the screen
    import matplotlib.pyplot as plt
    from PIL import Image

    from sncandler import _style
    out.mkdir(parents=True, exist_ok=True)
    with _style.theme("dark", size=13) as c:
        f = Figure(r, p, c)
        first, last = f.span
        times = np.append(np.arange(first, last, step), last)
        frames, wait = [], []
        for t, fade, w in [(t, 0, ms) for t in times[:-1]] + [(last, 0, 1200)] + [(last, k / 8, ms) for k in range(1, 8)]:
            f.at(t, fade)
            frames.append(f.pixels())
            wait.append(w)
        quiet = np.zeros(frames[0].shape[:2], bool)
        quiet[98:98 + p.n, 20:20 + p.n] = True
        for x in (566, 798, 1030):
            quiet[98:248, x:x + 150] = True
        save_gif(frames, wait, out / "watch-a-supernova.gif", quiet)
        f.at(1.0, whole=True)
        f.fig.savefig(out / "still.png", dpi=100 * 1676 / W)
        Image.open(out / "still.png").convert("RGB").save(out / "watch-a-supernova.webp", quality=88, method=6)
        (out / "still.png").unlink()
        plt.close(f.fig)
    print(f"{len(frames)} frames, {sum(wait) / 1000:.1f} s, {(out / 'watch-a-supernova.gif').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=GALLERY)
    args = ap.parse_args()
    result = science()
    movie(result, pictures(result), args.out)
