[Home](../README.md) · [All pages](README.md)

# Limits

What the tests showed the tool does badly, or does not do. The tests themselves are in [VALIDATION.md](VALIDATION.md).

## Before you run

- **Positions leave your computer.** Online calls send sky positions to public archives. For an unannounced transient, use tables on disk and `hosts.decide`.
- **`service_failed` is not "nothing there".** The archive did not answer. Try again later.
- **`doubtful` means that a person must look at the image** (`look.montage`). Near a large galaxy look at the runner-up too: a faint companion can be absorbed into its bright neighbour.
- **Choose hosts from position and redshift only.** Never from the supernova's brightness, colour, width or Hubble residual.
- **ATLAS and IPAC forced photometry run under your own account.** Start with `dry_run=True`. A request that timed out is never sent twice by itself.
- **Be kind to the image servers.** ZTF images come one at a time (about 80 files, 1–7 min per supernova). Run at most five large galaxies in parallel.

## Host identification

- Away from the Legacy Surveys, near the Milky Way's plane, 90 % of `firm` hosts are right instead of 99 %.
- When the true host is too faint for every catalogue, a neighbour is called `firm` in about 6 % of cases.

## Mass, star formation and age

- **Catalogue-row masses** (`--quick`, `measure.mass_from_tractor`) fail on large nearby galaxies: M101 comes out at log M = 9.1. The default route measures the images and gives 10.3, against 10.38 in z0MGS.
- **Dusty starbursts** get a star-formation rate that is too low (M82: 0.8 dex). With both FUV and 22 μm data the tool also gives `host_log_sfr_uvir`, and grades the first rate `weak` when the two differ by more than 0.5 dex.
- **Galaxies ruled by young stars** get a mass 0.25–0.45 dex too low. This is flagged and included in the error.
- **Ages from photometry only rank galaxies.** Another family of star-formation histories moves them by 0.4–1.0 dex, and by about 0.25 dex with spectral indices. Do not combine GALEX fluxes with a fixed Calzetti law.
- `p_passive_colour` is unreliable below z = 0.1, and `sfr_w3` is only an upper limit.

## Images

- **`bigphot` offsets:** W3 is about 0.3 mag fainter than in z0MGS and DustPedia, for a reason not found: do not use it for star formation. The southern i band is about 0.1 mag fainter, UV and W1 are 0.03–0.13 mag fainter, and the northern sky scatters twice as much as the southern.
- **Small galaxies** (half-light radius below half the seeing) come out 0.015 dex too large against HST, with 0.07 dex scatter; the error includes 0.10 dex for it (`re_sys_dex`). Keep `marginal` and `unresolved` ones as upper limits. `morph.fit_bulge_disc` is untested.
- **`ztfimg` on bright supernovae** (about 14 mag): the `chi2` quality flag marks most good exposures, so do not keep only rows without a flag. Repeats of one night differ by 0.5–3 %, against a quoted error of 0.2 %. On sharp images the r band came out about 0.03 mag brighter than the ZTF alerts (SN 2021hpr).
- **ZTF difference images over a bright galaxy core** scatter about 1.6 times more than their quoted errors, up to 3 times.

## Spectra

- **Of the supernova lines only Si II λ6355 gives a reliable velocity.** Ca II jumps between its high-velocity and photospheric parts. Check `flags` too: a value with `mc_unstable` can be wrong by thousands of km/s.
- **Na I D is not a dust measurement.** `snspec` does not subtract the host's starlight, which has the same line.
- **A Balmer decrement needs the starlight removed first** (`hostspec.ssp_continuum` or `stellar_continuum`). A straight continuum makes Hα/Hβ about 0.14 dex too high.
- **Star formation of the whole galaxy from a fibre** is calibrated for 3″ SDSS fibres only, with a scatter of 0.22 dex. It is too low when the fibre holds less than 7 % of the light, and is not given below 4 %.
- **Metallicities from IFU cubes** differ by 0.23 dex between repeated observations, against a formal error of 0.06. Always pass `floor="muse_1kpc"`.
- **Ages and [Z/H] compare only within one template library.** GALAXEV against E-MILES shifts [Z/H] by +0.13 dex and age by −0.18 dex.
- **Not tested on real files:** CALIFA cubes, and the download of MUSE, SAMI and NED long-slit spectra. DESI raw coadds were tested on one target.

## Light curves and statistics

- **`sncandler sn` finds a light curve only in the ZTF alerts.** For a supernova before 2018, or in the far south, pass your own with `--lc`.
- **`sncandler sn` fits SALT to any light curve.** For a supernova of another type it says so under *Watch out*, and the fit means nothing.
- **ZTF alert photometry in `sncandler sn`** is a quick look: about 0.5 scatter in x1 against ZTF DR2.
- **`t_gamma` of one supernova** is noisy. Use it to compare groups.
- **Errors of `compare.cv_gain`** are about twice too large when there is no gain.
- **`cosmoshift` gives shifts, not tensions.** Its short form of the Planck data puts w about 0.02 too high.
- **Magnitude-limited selection is not modelled.** `fit_tripp(c_window=...)` handles a colour window; for the rest use SNANA simulations (`snana`).
- **WISeREP types mostly copy TNS.** They are not a second opinion.

## Not here

| You need | Use |
|---|---|
| Star-formation histories turned into delay times | [`hostsfh`](https://github.com/trivialTZ/hostsfh) |
| Colour-stretch s_BV | [SNooPy](https://csp.obs.carnegiescience.edu/data/snpy) |
| CIGALE or HostPhot | Those packages. Bagpipes works through `hostsed.fit_bagpipes` when installed (about 5 min per galaxy) |
| Prost | Run it, and pass its answer as one more vote: `hosts.Vote("PROST", ...)` |
