[Home](../README.md) · [Hosts](host-galaxy.md) · [Limits](limits.md)

# Local Legacy Surveys catalogues

For an unpublished target, use local cutouts. `query.local_tables`, `query.decide_tables` and
`hostsed.assemble(tractor=...)` never ask an archive. Before fitting, install the [stellar templates](install.md)
and set `SNCANDLER_NO_DOWNLOAD=1` to disallow their download. This environment variable alone leaves
ordinary sky queries enabled.

### Resuming a list

Use a separate table for manual review. New `query.find_hosts` checkpoints
carry checksums for the inputs and results. A changed row or an older
checkpoint without a checksum needs a fresh lookup. In `dossier.run_list`,
an edited measurement in a checked JSON is kept in place. A new file
records the recalculation. Follow `list_file` in the current summary,
especially for repeated names. Changes to top-level notes or JSON
formatting alone allow reuse. Keep notes separately if they should
persist when you request a refresh or change the inputs. These checks
detect accidental edits. They cannot establish the accuracy of a
catalogue or prove who performed a measurement.

### Incomplete archive replies

Some services can append an error to a stream that began with a valid
header and rows. The client checks the full response, including cached
replies. Repeat earlier host searches if the archive failed mid-query.
Older exported results and hand-saved tables are unchanged.

For an interrupted NED CSV, `query.ned_redshifts` can retry in four
parts, requesting only G, AGN and QSO records. Each part must pass
validation. The combined object names must be unique and match a
separate count for the cone. These requests can take longer in crowded
fields. Complete cached parts can be used again. An ordinary empty
result or a service outage does not trigger this recovery. A missing
part, a count mismatch or a failed recovery leaves the source down.
As with other catalogues, a well-formed response silently cut at a
complete row without a status marker may still be incomplete.

## Identify the galaxy

Use the transient position and the heliocentric redshift with its uncertainty. Keep the same coordinates,
in degrees, throughout the search. `tractor` below is a pandas DataFrame, structured array or Astropy table
for a single imaging layer. Load scalar columns including `ra`, `dec`, `type`, `brick_primary`, `release`,
`brickid`, `objid`, `shape_r`, `shape_e1`, `shape_e2`, the fluxes, inverse variances, numbers of exposures,
Milky Way transmissions and blend diagnostics. Retain the original integer types through every step.
Choose one reduction of a field. Do not concatenate overlapping layers as independent galaxies.

```python
from sncandler import query, hostsed

# User-supplied inputs include a complete cutout out to radius_arcsec.
radii = query.radii(z_hel)
tables = query.local_tables(sn_ra, sn_dec, z_hel, tractor, z_err=z_err,
                            ls_radius=radius_arcsec, tables=other_tables)
decision = query.decide_tables(sn_ra, sn_dec, z_hel, tables)
print(decision.klass, decision.review_flags, tables["down"])
```

Use `other_tables={}` for imaging alone. Add local spectra and large galaxies under `sdss`, `desi` and
`sga` in the same format as `query.gather`. Cover the corresponding search radii. `None` or an omitted
archive means unavailable. Pass an empty table only after a search with no detections. Keep `down` beside
the decision even if there is a candidate. With missing archives the match can differ from a full search.
`doubtful` needs human review.

Call `local_tables` again for each redshift. The usual imaging radius is 60 arcsec and rises to 120 arcsec
below 0.02. Supply any additional cutouts of nearby galaxy centres in the same set of rows, once per source.
List these extra areas with `ls_centres=[(ra_deg, dec_deg, radius_arcsec), ...]`. A galaxy centre outside
the covered area can require review. A file that contains only the nearest profile cannot support a search
for competitors.

For nearby galaxies use a J2000 major-axis angle in `pa_deg` (degrees
east of north). [VII/237, note 3](https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/VII/237?format=html&tex=true)
gives a B1950 angle alongside a J2000 centre. The online
`query.nearby_galaxies` converts it once and saves the original as
`pa_b1950_deg`. When reading the raw table yourself use
`frames.b1950_axis(ra, dec, PA)` with J2000 centre coordinates.
Do not apply this to normalized `pa_deg`. Rebuild old cached PGC cones
from their raw rows before repeating the nearby review.

For user-supplied ellipses, give the semi-major radius in arcseconds
and the minor-to-major ratio `q` in (0, 1]. Omit the angle or use NaN when
it is unknown. Convert numeric missing-value codes first, since a signed
angle can be valid. A missing angle or invalid ratio gives a circle at
the supplied radius in both the atlas vote and nearby review.

For a 2MRS match, save `mrs_id`, `mrs_code` and `mrs_ref` as text.
The [source codes in Table 3](https://arxiv.org/pdf/1108.0669#page=9)
distinguish the programme spectra (C, D, F) from SDSS (S), 6dFGS
(6), NED (N or M) and other ZCAT entries (O). `mrs_cz` and
`mrs_e_cz` are in km/s. A selected single spectrum carries the
original code in `host_zspec_src`, such as `2MRS/F`. Its
`host_zspec_err` is a dimensionless redshift uncertainty.
Check the original catalogue before using an error at the maximum
of the three-digit field. It is left out of the derived error.

A 6dFGS copy lacks the native quality bits. The 2MRS velocity and
reference stay in the nearby table. An unverified measurement has
`z_kind="review"` when no other redshift is available and can appear in
`nearby_spectra`. A verified direct spectrum can still be adopted. For
local replays include native 6dFGS rows to apply their quality checks.
An earlier saved 2MRS table may lack provenance. Refresh it before
interpreting a repeated redshift as independent evidence.

## Keep the same source for its mass

After accepting an LS host, prepare a fresh cutout about its **galaxy centre** including neighbours
out to at least 30 arcsec. A different release or a floating-point identifier can change the galaxy.
Use the selected source ID even when another source lies closer to the supplied coordinates.

```python
h = decision.host
if h is None or h.catalog != "LS" or decision.klass == "doubtful" or h.source_id is None:
    raise ValueError("Review the host and its source ID first")
p = hostsed.assemble(h.ra, h.dec, z_hel, tractor=rows_at_host, ls_id=h.source_id)
if p.checks.get("bad") or not p.host:
    raise ValueError(p.checks)
print(p.checks["warnings"])
# For a compact galaxy after aperture checks, using an adopted distance redshift.
result = hostsed.fit(p, z_hel, z_cmb=z_cmb)
print(result["grade_logm"], result["flags"])
```

With `tractor=` alone, the offline measurement uses Tractor totals only. Check the aperture of any large nearby galaxy separately.
There is no image lookup or external dust query. Supply `ebv_sfd` if both the
released transmission and the Tractor reddening are missing. The default matching radius is 2 arcsec.
A pinned source must have exactly one non-DUP match within this radius. Failure leaves a flagged, empty
measurement. No unverified neighbour is fitted instead.

Keep the full inverse variance, central exposure count and transmission columns when
exporting rows. The photometry path checks for finite positive weights and rejects
known failures of central coverage. A missing transmission can use reddening.
A supplied transmission outside (0, 1] makes that band unusable. The signed flux
still belongs in a fit when measured, even below zero. A brightness ratio for an
automatic change of centre needs positive flux on both sides. When
`neighbour_r_missing_2re` is positive the reported neighbour fraction uses only
the measured subset, or is missing if none can be measured.

[DR9](https://www.legacysurvey.org/dr9/catalogs/) and
[DR10](https://www.legacysurvey.org/dr10/catalogs/) use `REF_CAT=L3` for atlas galaxies.
[DR11](https://www.legacysurvey.org/dr11/catalogs/) uses `L4`.
Either one prompts an aperture check, even for small fitted radii. The
`sga2020_measurements` reader still requires the matching L3 row in SGA-2020.

To compare geometry near a large galaxy, take a spatial cut from extension 1
of one of the [released DR11 mask files](https://www.legacysurvey.org/dr11/external/).
Use the same layer as the chosen DR11 Tractor measurement.

```python
from sncandler import hosts, query

galaxies = query.dr11_mask_galaxies(mask_cutout, hemisphere="south")
geometry = hosts.isophote_vote(ra, dec, galaxies, reach=1.)
```

The input is a pandas table, FITS record array or Astropy table with
`ra dec ref_id ref_cat type fitmode diam ba pa`. Preserve the native integer
or text identifiers. The function selects usable L4 galaxy masks, excluding
point sources, resolved groups, invalid shapes and neighbours fitted in
the same field. It converts diameter in arcminutes to semi-major radius
in arcseconds, using the [DR11 pipeline convention](https://github.com/legacysurvey/legacypipe/blob/main/py/legacypipe/reference.py).
Choose a cutout large enough to include the centres of surrounding masks.
Use the result for a separate check. Keep the north and south layers
separate. Counting these masks as an independent vote alongside the
previous atlas would double count related imaging. Mask geometry alone
provides no redshift or integrated light.

A `bad` mass is unusable. For `weak` use the full uncertainty. The grade describes the measurement
conditional on the choice of host. For sample splits propagate uncertainty in both. Save the photometry,
host ID, redshift, distance prescription, model scale, options and package version alongside the fit.

## Lists and close companions

Read `host_source_id` (decisions) and `source_id` (candidate lists) as strings from CSV. Recreate older
lists if any digits were lost. For a galaxy list, pass `at_host=True` and supply the optional
`host_ls_id` column as digits. For a single galaxy use `hostcard.host(..., at_host=True, host_ls_id=...)`.
The input ID is recorded as `host_requested_ls_id`. `host_ls_id`, `host_phot_ra` and `host_phot_dec`
describe the actual catalogue measurement when available. An ID constraint applies to Legacy Surveys
photometry and photo-z. Check fibre positions separately in a close pair.

`hosts.candidate_table` reports the quoted error of a single top-ranked
spectrum in `zspec_err`. The working `z_err` follows the adopted redshift.
A transient keeps its own uncertainty even if the host value is numerically
identical. A median of several spectra has no single quoted uncertainty.
Missing spectral errors remain missing. This field excludes peculiar velocity.
Use the `z=` and `z_err=` arrays together to replace the transient inputs.
`hostcard.candidate_masses` tries a spectrum at
the centre before using a host photometric redshift. It never supplies that estimate as a measured
redshift. Set `photo_z=False` to disable the distribution fit. Check `logm_from`, `logm_z`,
`logm_grade` and `logm_scale` before combining rows. When `logm_limit_only`
is true, the point, its error and step probabilities stay missing. Keep the
upper percentiles `logm_upper` and `logm_upper_tot` separately. Below unit
signal-to-noise, `logm_norm_unresolved` suppresses these as well.
`logm_grid_upper` is a distinct Gaussian bound across templates at fixed
distance. It carries no allowance for distance or population systematics. Record the
unmeasured candidate weight when using host alternatives. `logm_z` for a photo-z records its input median.
Quick mode has no photo-z mass. Retain all candidate rows, including those without a usable estimate.

Keep `z_source`, `catalog` and `source_id` in a join. Whitespace and case in
the first two fields are ignored. If a populated `z` has a missing or
unrecognised source in a table with `z_source`, check `logm_from` before
trying again. A manual table without the source column can still supply
a measured redshift alone. If a valid `zphot` is also present, provide
the origin of `z` explicitly. A `host_zspec` must agree with `zspec`
when both columns are supplied (absolute tolerance 0.000001).
Only an explicit, independent `transient` can override a held spectrum.

The returned `logm_ls_id`, `logm_ls_layer` and `logm_ps1_id` identify the
measured profile when available. A single-redshift estimate also reports
`logm_dl_mpc`, `logm_distance_kind`, `logm_photometry` and
`logm_photometry_hash`. The distance
fields stay empty when marginalising over a photo-z. Compare the
recorded IDs and redshift with the original table before adopting a mass.

Check `host_zspec_review` separately from the position class. For example, a
firm galaxy can have a single 6dFGS spectrum below z=0.002 (`nearby_6df`).
This is a project safeguard on redshift adoption. It is not a survey stellar
classification or a verdict on which measurement is correct. The catalogue
measurement, including a genuine blueshift, stays visible for follow-up.
Verify very nearby distances independently. The card will not adopt that
value automatically. DESI or SDSS measurements at the same redshift remain
eligible subject to the usual quality checks.

The candidate table keeps `zspec_src`, `zspec_state` and `zspec_review` for
the selected host and the alternatives. Spectra tagged `sn_*` in the
pedigree may use a transient's own redshift. They cannot veto a host as
independent spectra. A subsequent galaxy-centre spectrum can supersede
such a value, which is preserved as `host_zspec_site`. If review is needed
and there is no separate transient redshift, the candidate's working
redshift and mass stay missing. Assigning a positional probability with
`p_review` does not waive the spectral check. Rebuild older lists whose
alternative candidates lack the original spectrum provenance.

## Selecting an online reduction

For public fields, `query.find_host(..., ls_layer="ls-dr11")` requests DR11 for both the field and
the centres of any large galaxies. `query.gather`, `query.find_hosts`, `dossier.build`, `hostcard.host`
and the catalogue route of `hostsed.assemble` take the same option. On the command line, add
`--ls-layer ls-dr11` to `sncandler host` or `sncandler hosts`. A DR9, DR10 or DR11 ID selects
its catalogue for photometry and for the photometric redshift at a supplied galaxy centre.
Keep identifiers as integers or digit strings. A conflicting explicit layer raises an error.

The default search starts with `ls-dr10` (DR10 south and DR9 north). It tries `ls-dr9-south`
and `ls-dr9-north` on service failure, preserving that order even when an earlier request
cached only one of the alternatives. An empty cone is an answer. Record the actual layer in
`tables["ls_layer"]`, which may differ from the release number on the measured row.
For the same field, the DR11 reduction can change source profiles as well as coverage.
See the [release description](https://www.legacysurvey.org/dr11/description/) for its
northern and southern inputs. Inspect a disagreement between reductions before using a mass.
The layer option applies to the Tractor catalogue. The large-galaxy image route has its
own data sources. For private targets continue to use local tables without any layer option.

### Compare two saved reductions offline

Use a unique transient key and the same positions, redshifts, uncertainties and host rules.
Read integer identifiers as strings or nullable integers from the original file.
Converting a rounded float column to text later cannot recover the missing digits.
The first unsafe positive ID is 2,048 for float16, 16,777,216 for float32,
and 9,007,199,254,740,992 for float64.
Keep failed lookups as rows. `find_hosts` records the selected viewer layer in `ls_layer`. The DR10
viewer can return DR9 northern imaging. Check each release-specific profile ID as well.

```python
import pandas as pd
from sncandler import hosts

types = {"name": "string", "host_source_id": "string", "alt_source_id": "string"}
a = pd.read_csv("primary.csv", dtype=types)
b = pd.read_csv("alternate.csv", dtype=types)
check = hosts.compare_reductions(a, b, key="name")
review = check[check.comparison_flags.ne("") | check.primary_review.ne("") |
               check.alternate_review.ne("") | check.primary_class.eq("doubtful") |
               check.alternate_class.eq("doubtful")]
```

The table aligns rows by key. `centre` reports whether the centres are close (within 1.5 arcsec by
default), separated, present on one side only, or absent on both. Read the two status columns to
distinguish coverage gaps from a completed search. A displacement can be a change of centroid
within an extended galaxy. Inspect the images and the chosen neighbours.

For close LS profiles, `delta_r_mag` and `delta_gr_mag` are primary minus alternate. Values are
missing for proxy r light, nonpositive fluxes, or unrecorded proxy information. `factor_three`
refers to r light. Inspect the full aperture, blending and band coverage before interpreting a
change in stellar mass. A raw `delta_zspec` can include a redshift held for review.
The flags use 0.5 mag and a redshift difference greater than 0.001 as inspection thresholds.
Set `match_arcsec`, `mag_limit` and `z_limit` to change the diagnostics. The two catalogue fits
share observations. Keep the original probabilities and avoid treating agreement as another vote.

For two close LS positions with distinct numeric profile IDs, compare the
reported Tractor `host_r_half` values. Zero padding on a numeric LS ID does
not make it a separate profile. `primary_r_half` and `alternate_r_half`
are in arcsec. The `r_half_ratio` is primary divided by alternate. A ratio
above `size_limit` or below its reciprocal gives `size_difference` (default
factor 2). Use measured radii of extended profiles (EXP, DEV, REX or SER).
Missing radii and point sources have no ratio. A switch between PSF and
an extended profile gives `resolution_change`. Inspect whether both fits
include the same light even if both centres and r magnitudes agree. A
change in fitted profile can also reflect the depth and resolution of
the imaging.

`query.decide_tables` also saves the selected profile's WISE measurements
after identifying the host. In its `row()` and in `find_hosts` output,
`host_flux_w1`, `host_flux_w2` and their `_err` fields are signed,
extinction-corrected AB nanomaggies and statistical uncertainties. They
require a unique LS profile ID, a measurement with central coverage and
a valid transmission. A negative forced flux still constrains a fit.

For two distinct identified LS profiles at nearby centres, read
`w1_pull`, `w2_pull` and `wise_bands`. The denominator is the quadrature
sum of both reported errors and 5% of each flux, with the floor applied
once. The default `wise_limit=3` adds `wise_difference` when an absolute
pull exceeds three. This number is a diagnostic with shared exposures
and possible neighbour contamination. A missing comparison gives NaN
and zero comparable bands. An available `wise_overlap` checks for a
reported FRACFLUX above 0.5 in those bands. Inspect both optical models
and the summed light near the host. Assess mass sensitivity to W1 and W2
before deciding whether to trust a fit. A flag alone does not justify
deleting a band.

## Missing r in a Tractor profile

For a Legacy Surveys image vote, `flux_r` gives relative brightness in nanomaggies. `r_proxy`
records the bands of an estimate when r is unavailable. `host_r_proxy` and `alt_r_proxy` carry
this information through a saved decision. Older tables may have no record of the proxy.
Regenerate them before interpreting a colour. Keep the original catalogue rows for fitting.

Use a finite measured flux even if zero or negative. When provided, its inverse variance
must be finite and positive, and its Milky Way transmission in (0, 1]. A missing transmission
column assumes the fluxes were already corrected. A zero `nobs_r` counts missing central
pixels and does not by itself rule out a constrained profile
([Tractor definitions](https://www.legacysurvey.org/dr10/catalogs/)).

For missing r only, approximate the dereddened AB magnitude by 0.32 g + 0.68 i, then by
0.45 g + 0.55 z − 0.04 when i is unavailable. These are rounded low-redshift approximations
for relative light, checked against masked measurements and against another reduction of
GAMA fields. With only one usable band take 0.8 times i, 0.5 times z or 1.6 times g in **flux**
units, in that order. A contributing measurement needs signal-to-noise ≥ 3 and central
coverage if reported. The approximate colours deteriorate at high redshift and when the
source is blended. Recheck important associations in a second image.

An inferred r is excluded from the standalone colour mass and the magnitude-based
chance estimate on the dossier. It can affect the spatial decision, local source counts
and the candidate light shares. It never populates a photometric band in a fit.

## Optional SDSS photometry

Supply `sdss=local_photoobj` alongside `tractor=...` to add a local SDSS table. This path stays offline.
Use the column names and flux units of `hostsed.sdss_photometry`. The table should cover the selected
galaxy, including all candidate galaxies in the overlap radius. Keep `objID` as an integer or digits,
positions as `ra` and `dec` in degrees, and the `type`, `clean` and per-band `calibStatus_*` columns.
Only one source may be in range. The code recomputes distances at the chosen centre and requires
a clean type-3 galaxy within the smaller of two arcseconds and `match_arcsec`.
Check [SDSS photometric flags](https://www.sdss4.org/dr17/algorithms/photo_flags_recommend/).
The fitter checks the calibration bit when the local table supplies it. The online query requests it.

The default uses u. For a Tractor r total, model colours use that aperture and preserve shared errors
in the `flags` column. Otherwise the flux comes from cModel. Keep the conversion ledger and rejection
reasons. A rejected match cannot supply a colour, a total, or a comparison of r apertures. Check
the apertures before adding more bands with `sdss_bands=`. More bands can reinforce a bad match.

### Checking a large r magnitude difference

For positive fluxes, `Photometry.checks` records the observed r
magnitude difference between Tractor and SDSS cModel or PS1 Kron.
Inspect the same keys with `_mag` replaced by `_min_snr` (the lower
statistical signal-to-noise ratio) and `_pull`. This pull uses the two
reported statistical errors in quadrature. It compares the measured
fluxes before extinction correction, scaling the comparison flux and its
error by `10**(-0.4 * offset)`. The nominal Tractor minus comparison
offset is 0 mag for SDSS and −0.1 mag for PS1. Correlated errors and
aperture systematics are outside this check.

A difference from that offset above 0.75 mag (SDSS) or 0.9 mag (PS1)
rejects the SED by default, including when the ratio is highly uncertain.
For an explicit diagnostic, call `hostsed.fit(phot, z_hel, z_cmb, aperture_review=True)`
and keep the original result. If the lower S/N is at most 3 **and** the
absolute pull is at most 3, the diagnostic caps grades at `weak`, records
`aperture_review=True` in the result and keeps the `aperture_mismatch`
flag. Other vetoes still apply. Saved checks without the additional
precision information keep their original grading. The option never
changes the input fluxes or their likelihood. A true aperture discrepancy
can be hidden by noise. Keep the diagnostic separate from analysis
samples and inspect the images for fragments, blends or lost outer light.
Zero and negative r fluxes remain eligible for fitting but do not
define a magnitude ratio.

### Adding colours when the Tractor r measurement is missing or weak

For a comparison on a sparse optical profile, opt into
`sdss_anchor="detected"`. This uses the first fitted Tractor band above
3 sigma, in r, i, g, z order, including the requested error floors.
Set `sdss_bands="ui"` to try both u/r and i/r. The denominator is
always the measured SDSS model r. This option requires both catalogues.

```python
from sncandler import hostsed

base = hostsed.assemble(ra, dec, z_hel, tractor=local_tractor, ls_id=ls_id)
extra = hostsed.assemble(ra, dec, z_hel, tractor=local_tractor, ls_id=ls_id,
                         sdss=local_photoobj, sdss_anchor="detected", sdss_bands="ui")
if "sdss_anchor" in extra.checks:
    print(extra.checks["sdss_anchor"], extra.checks["sdss_model_r_snr"])
    fits = [hostsed.fit(p, z_hel, z_cmb, colour_response=True, prior="flat", ir="off")
            for p in (base, extra)]
    for result in fits:
        print(result["grade_logm"], result["flags"])
else:
    print(extra.table.loc[extra.table.band.str.startswith("sdss_"), ["band", "status", "flags"]])
```

Use the same identified galaxy, full neighbourhood and reddening in both
tables. Require a measured extended profile (REX, EXP, DEV, SER), a
positive half-light radius at most 20 arcsec, one clean SDSS galaxy,
SDSS model r signal-to-noise above 10, and the photometric calibration
bit for r and every requested colour. Request distinct bands from
`ugiz`. A missing calibration or unusable measurement rejects the colour
set together. There is no fallback to cModel in this mode. Negative
numerator fluxes remain signed measurements.

The statistical errors of the products share the same total and
denominator. Keep the complete `Photometry` and use `colour_response=True`
in both fits. The SDSS comparison can also reveal an aperture mismatch.
Inspect the photometry and both sets of flags before interpreting a shift.
Avoid adopting a result solely for its smaller reported uncertainty.

### Fitting transferred colours

On loading or joining tables, keep the `flags` column with each row.
The covariance calculation checks shared anchor and denominator
metadata, including the measured anchor's flux and statistical error
when available. A conflict can change the fit with row order. Reassemble
the affected photometry from the original observations. These checks
cannot establish source identity from missing metadata.

For a sensitivity check, pass `colour_response=True` to `hostsed.fit` or `hostsed.fit_pz`.
The default keeps the original filter approximation. A transferred SDSS band X is measured
from its ratio to the SDSS model r flux, scaled by a Legacy Surveys r total. The two r filters
are different. The optional calculation integrates each composite stellar population through
both filters. For a total A and denominator R the predicted flux is
`F_X * (F_A / F_R) * (T_A / T_R) * 10**(0.4 * (offset_A - offset_R))`.
Here F denotes an intrinsic AB flux, T is Milky Way transmission and the offsets convert
catalogue magnitudes to AB. The ratio is taken after mixing stellar ages. Keep the statistical
covariance, the error floor for colour transfer and the correction ledger. Reassemble old tables
that lack the transfer metadata before asking for this calculation.

Compare the observed fluxes with `model_flux_best` and the `flux_<band>` draws. When a transfer
is applied, `model_flux_native` and `native_flux_<band>` give the unscaled stellar predictions,
including the synthetic r channels. `colour_factors` records the ratios for the best model.
This correction cannot fix a colour gradient or deblending difference between surveys. Check
held-out photometry and external mass estimates on the relevant sample before adopting it.

If you explicitly supply a different total, for example a g measurement
when r is missing, the product of that g flux and an SDSS u/r ratio
can differ substantially from a u flux. The grid requires
`colour_response=True` to use or predict such a measurement. Keep the
anchor and all colour metadata together. The source label and the
anchor recorded in `flags` must agree. The Bagpipes wrapper does not
implement this cross-band response. The usual r-based collection and
the cModel fallback are unchanged.

## Large galaxies and common apertures

First inspect the galaxy, its companions and the sky background. In the **merged**
[SGA-2020.fits](https://www.legacysurvey.org/sga/sga2020/) file, select the ELLIPSE and
TRACTOR rows for the very same SGA_ID. See [Moustakas et al. 2023, Appendix C](https://arxiv.org/abs/2307.04888)
for the problem with the original single-galaxy photometry. Preserve the uppercase column names,
including the release, reference identifiers, masks and isophote reference. Use `sga2020_measurements`
for this file. The older `sga_measurements` expects the separate FLUX_AP04 schema.

```python
measurements, info = hostsed.sga2020_measurements(ellipse_row, tractor_row)
if measurements:
    table, ledger = hostsed.combine(measurements, ebv_sfd=None)
    aperture_fit = hostsed.fit(table, z_hel, z_cmb)
else:
    print(info["why"])
```

The result measures the light inside the r-band 26 mag per square arcsecond isophote in grz.
Label this as an aperture measurement. Check the fit grade. Inspect any group and avoid
adding light from other objects. WISE photometry in a different aperture can bias the colours.
The reader checks for a DR9 L3 match at the catalogue centre within two arcseconds, clear
ellipse flags, the measured isophote, all three magnitudes, errors and foreground transmissions.
If a transmission is missing, supply a known `ebv_sfd` to the reader for a coefficient-based
correction in that band. A rejected or incomplete aperture returns an empty list and a reason.

Only consider extrapolating a verified growth curve. Pass `norm_mag_err` to the reader if you
have independently estimated the **additional** error in its r-band aperture correction in mag.
This scales the matched colours by a single factor between one and two. Invalid extrapolations
return no total. The reported isophotal errors do not determine this additional uncertainty.
For fluxes sharing the same factor, propagate it once with
`hostsed.fit(table, z_hel, z_cmb, mass_norm_logsd=0.4 * info["norm_mag_err"])`.
This convolves the inferred log mass, log formed mass, log SFR and log dust luminosity with
a common Gaussian after model selection. It preserves colour constraints and specific SFR.
`fit_pz` also accepts this keyword. Posterior draws retain the shift in `log_norm_shift`.
Keep any distance uncertainty separate. Avoid repeating an error already in the observations.

### Separate Bagpipes runs

`hostsed.fit_bagpipes` creates a fresh subdirectory of `workdir`
on every call, even with the same `run_id`. Keep the returned
`summary["run_folder"]` with your results. The filters and sampler
products are under `Path(workdir) / summary["run_folder"]`.
Repeated calls consume additional storage. Use separate processes
for concurrent work because Bagpipes changes the working directory.

In earlier versions, two calls with the same working directory and
object name could load the first posterior for the second fit. If
those inputs differed, rerun the affected fits in separate folders
before comparing masses. The fast `hostsed.fit` grid has a separate
implementation.

The wrapper reports the redshift and distance method and uses the
`n_posterior` rows selected by Bagpipes for all summaries and returned
draws. The seed controls the draw selection and the optional common
mass scatter. Bagpipes 1.3.6 calls Nautilus without passing it this
seed. Expect sampling variation between repeated fits.

## Redshift and distance

For Legacy Surveys, the median and the outer 95 percent limits must come from the
same profile and release. The limits must bracket a positive median. A lower
limit just below zero is allowed. An incomplete, reversed or sentinel-contaminated
triplet has `zphot_invalid=True` in the candidate table and casts no vote.
An absent triplet or three -99 values mean no measurement. A separate valid
spectrum can still be used. The generic `candidates_from_profiles` adapter also
accepts two ordered limits without a median, or one median without a vote.

Use the measured heliocentric redshift for wavelengths. For luminosity, give a distance redshift with
`z_cmb=` or a luminosity distance in Mpc with `dl_mpc=`. Choose one. If both are omitted, the fitter
uses the CMB transformation at the object's position when possible. A bare table without a position
falls back to the heliocentric value and reports `z_cmb_not_given`. Check `distance_method`, `dl_mpc`,
`z_hel` and `z_cmb` in the result. The equivalent redshift `z_cmb_equiv` reproduces the chosen distance
in the package cosmology. Keep it separate from a measured redshift. With a supplied distance and
wavelength redshift use [distance duality](https://arxiv.org/abs/astro-ph/9905116) for sizes,
`da_mpc = dl_mpc / (1 + z_hel)**2`. Pass the distance and its uncertainty to `bigphot.fit` to widen the
mass and SFR intervals together.

### Probability of crossing a mass threshold

Name the stellar mass scale and adopt a cut on that scale. For a single galaxy with
a measured distance and uncertainty, use the same distance dict as for its mass.

```python
from sncandler import bigphot

fit = bigphot.fit(phot, z_hel, dist=distance, thresholds=(10.,))
if fit["grade_logm"] == "ok":
    print(fit["p_logm_above"][10.], fit["p_logm_above_nodist"][10.])
    print(fit["p_logm_above_sys"][10.])
```

The first number is the posterior probability of a mass **strictly above** the
cut. It integrates the independent distance error in dex over every draw. The
second keeps the same distance fixed. The third adds `logm_sys` in quadrature
as independent Gaussian scatter, a sensitivity check. Shared calibration or
template offsets require a coherent shift of the whole sample. These probabilities
do not account for a wrong host, missed light or an inaccurate redshift prior.
Keep weak fits separate with their full uncertainties. Use bad fits for diagnosis only.

`hostsed.fit(..., thresholds=(10.,))` conditions on a fixed distance. Both fits
already include any requested `mass_norm_logsd` in their draws. In `hostsed.fit_pz`
the probability averages conditional results using redshift weights before
resampling. Its systematic check uses the modal node's `logm_sys` throughout.
With `systematics=False` the systematic check is absent. A missing fit has no
probability. For stored log mass draws, use `measure.posterior_above` with optional
probability weights and any **additional** independent `extra_logsd`. For a new
distance, revisit distance-dependent priors before rescaling draws.

### Integrating the fitted grid

At a fixed mass cut, compare the draw-based default with this optional calculation.

```python
fit = bigphot.fit(phot, z_hel, dist=distance, thresholds=(10.,),
                  threshold_method="grid")
if fit.get("grade_logm") == "ok" and not fit.get("limit_only"):
    probability = fit["p_logm_above"][10.]
```

`hostsed.fit`, `hostsed.fit_pz` and `bigphot.fit` accept the same option. The
grid calculation integrates the conditional Gaussian amplitude of each retained
template. It reproduces the sampler's replacement of a nonpositive amplitude by
the model mode, including strict inequality at that mode. It integrates independent
scatter in log mass by quadrature. Normalization, distance and the optional
systematic term each enter once. The total additional probability discarded
from a normalized template grid is at most 1e-13.

The fitting weights and posterior draws are unchanged. Redshift mixtures replay
one grid at a time and take longer. The statistical probability at fixed inputs
uses the prior fractions and redshift weights before random resampling. Fitted
percentiles, grades and the model-dependent systematic term can still vary
between seeds. These numbers describe the fitted model. Use neither bad grades
nor upper limits for a mass step. If only draws were saved,
`mass_at_distance` and `posterior_above` still integrate those draws.

### Statistical mass quantiles from the fitted grid

Request this optional check when finite posterior draws near a mass
threshold matter. The three fit functions accept the same probabilities.

```python
result = bigphot.fit(phot, z_hel, dist=distance, grid_quantiles=(.16, .5, .84),
                     thresholds=(10.,), threshold_method="grid")
if "logm_grid_quantiles" in result:
    print(result["logm_grid_quantiles_nodist"])
    print(result["logm_grid_quantiles"])
    print(result["logm_grid_ambiguous"])
```

Pass distinct probabilities between 1e-8 and 1−1e-8 inclusive. These
are statistical quantiles of log stellar mass, in dex. Common flux scale
scatter enters once. When a distance uncertainty is available, the
`_nodist` dictionary retains the nominal result. For the broadened
distribution, the median itself may move. Systematic sensitivity terms
remain separate. With no distance supplied or inferred the fit may only
have the nominal dictionary named `logm_grid_quantiles`.

The solver inverts the survival function of the weighted components.
It respects the probability at the amplitude used to replace a
nonpositive draw. If changing the probability by 1e-10 could change
a quantile by more than 1e-4 dex, the value is `None`. The numerical
bounds in `logm_grid_ambiguous` then describe sensitivity to inversion
near a flat CDF. They have no interpretation as a credible interval.

The sampled fields such as `logm_p50`, grades and random streams are
preserved. Bad and limit-only masses have no grid quantiles. Use the
full uncertainty for weak fits. For `fit_pz`, quantiles require the
retained grids of all redshift nodes in memory during inversion. A
fixed threshold is cheaper if only the probability of being above a
cut is needed. Requesting quantiles alone leaves threshold calculations
at their default setting.

### Numerical changes to mass-dependent priors

The fitter evaluates `logz_prior` and `mean_av` at each model's own
log stellar mass. Earlier versions rounded the mass to 0.005 dex for
the [stellar metallicity relation](https://arxiv.org/pdf/astro-ph/0506539#page=11)
and 0.1 dex for the [dust scale](https://arxiv.org/pdf/1007.1145#page=9).
The prior formulas, stellar mass definitions and the population histogram
are unchanged. The exponential dust prior is normalized over the actual
extinction grid at that mass, including repeated or unevenly spaced nodes.

A fresh run can change weights, model selection and individual posterior
draws even at fixed seed. Keep code revisions with the catalogue. Refit
both sides of a comparison before drawing conclusions about small changes
in a mass, variance, evidence or tail probability. Other discrete parts of
the model, such as the empirical population bins, still have boundaries.

### Mixed stellar population priors

With `prior="auto"`, intermediate red-band coverage can give posterior
draws from both the flat and optical priors. For a mixed fit, compare
`prior_components` and `flat_share`. The reported `chi2_min` and
`chi2_p` refer to the same component, named in `chi2_prior`. The
posterior mode and its residuals still use the dominant component
in `model_prior`. These two components can differ. The chi-square
tail probability is a diagnostic under the fitter's degrees of freedom.

Use `prior_bad` and `prior_weak` to inspect the fractions of each grade
before drawing a finite sample. The mass, age and star formation rate
receive separate grades. At least 2.5% in a bad component makes that
quantity bad. At least 2.5% in weak and bad components together caps
the grade at weak. Low-weight warnings remain available. This extends
the existing rule for mixtures over redshift. At several redshift
nodes the model diagnostics describe the modal node. Inspect `pz_bad`
and `pz_weak` separately for the redshift mixture.

### A different distance at the same wavelength redshift

For a sensitivity check, keep the full unrounded posterior and its summary
together. At fixed population weights, each draw shifts by
`2 * log10(new_dl_mpc / original_dl_mpc)`. The old distance error is removed
draw by draw. A new independent Gaussian uncertainty in distance modulus
is integrated once, with standard deviation `0.4 * mu_err` in dex.
Common photometric normalisation scatter stays in the draws.

```python
from sncandler import bigphot, hostsed

result = bigphot.fit(phot, z_hel, dist, return_draws=True)
if isinstance(result, tuple) and result[0]["grade_logm"] in ("ok", "weak"):
    summary, draws = result
    at_fixed_d = hostsed.mass_at_distance(summary, draws, 100.)
    with_error = hostsed.mass_at_distance(summary, draws, 100., mu_err=.20)
    if not with_error["limit_only"]:
        probability = with_error["p_logm_above"][10.]
```

Use `mu_err=0` (the default)
to condition on an exact distance. The new percentiles use the Gaussian
convolution of all draws, so a skewed posterior can have a different median
from the quadrature summary in `bigphot.fit`. When `logm_sys` is available,
`logm_p50_tot` and the other `_tot` percentiles include this term along with
the new distance error. The systematic variant is a sensitivity check.

Stored `bigphot.fit` draws include the individual distances and the nominal
`logm_nodist` for exact threshold ties. Older draws with individual distances
can be recovered to floating point precision. The function checks the nominal
mass percentiles, rejects bad fits and redshift mixtures, and never upgrades
a weak grade. Keep the actual fit settings and object identifiers with the
draws. This calculation leaves model weights fixed. Refit for changes to
the wavelength redshift, photometry or distance-dependent model priors.
Avoid using the measured distance of a supernova to correct its own host.

The existing card field `host_p_logm_above_10` uses `measure.prob_above` with
the reported uncertainty and its empirical outlier mixture. Keep that distinct
from the draw-based probabilities. Comparing them on the same objects is
useful when the posterior has more than one peak.

Cards and their CSV summaries also expose the posterior quantities directly.

| Assumption for a given host | Card with measured z | Card with photo-z |
| --- | --- | --- |
| SED including the distance error or the redshift mixture | `host_p_logm_above_10_sed` | `host_p_logm_above_10_pz` |
| Add Gaussian model scatter for a sensitivity check | `host_p_logm_above_10_sed_sys` | `host_p_logm_above_10_pz_sys` |

`hostcard.candidate_masses` carries this pair into `p_logm_above_10_sed` and
`p_logm_above_10_sed_sys` for the adopted fit. Check `logm_from` for its redshift source
and `logm_grade` for quality. Quick colour masses, folded companions and unseen hosts
have no such posterior. These fields condition on each individual candidate.
Leave a missing probability blank. Never interpret it as zero or multiply two
estimates of the same threshold probability together.

For a distribution of redshifts use `fit_pz(..., return_draws=True)`. Each row keeps the redshift and
distance used to estimate that mass. Keep the node weights, `pz_unfit` and `pz_pruned`. The mixture is
conditional on the retained support. Changing redshift can change rest wavelengths and the fitted
mass-to-light ratio. Even at fixed wavelength, mass-dependent priors can change the fit. A simple
`2 * log10(new_distance / old_distance)` shift describes only the luminosity normalization.

A sampled density and probabilities of discrete solutions have different units. For a sampled density
the default integrates over node spacing. Pass `discrete=True` to `fit_pz` for weights already integrated
over each bin. Pass `same_fluxes=True` if the redshift already uses the measured galaxy fluxes. For
approximate equal-tail percentiles of a skewed distribution, a grid with an explicit probability per
node preserves the median even when the two sides have very different widths.

```python
z, w = hostsed.pz_from_quantiles([.025, .16, .5, .84, .975],
                                 [.03, .046, .052, .065, .12], discrete=True)
result = hostsed.fit_pz(p, z, w, same_fluxes=True, discrete=True)
```

For an independent redshift prior, use `same_fluxes=False`. The fitted evidence can make
an initially rare solution dominate. The default keeps all positive prior cells, even
in the tails, combines log probabilities with log evidence and requires common band
coverage. This can take more fits and can exclude a filter if even a rare redshift
extends beyond the model wavelengths. Check `outside_grid`. Set `step=0` to compare
every node individually. An explicit positive `min_share` can prune prior cells before
fitting. If prior support is lost, the result is conditional and at best `weak`.
The reported `pz_pruned` and `pz_unfit` describe input probability. The posterior
contribution that was lost cannot be inferred from them. With shared fluxes the
default still omits cells below 0.001 times the largest cell weight.

For independent priors, `outside_grid` checks the full wavelength span of retained
redshift cells, including their endpoints before compression. A WISE W3 dust
constraint can disappear above z=0.2, W4 above z=0.5. Comparing a fit that uses
this constraint to another that omits it can shift the redshift weights. If the
preferred band or its applicability changes, the fit uses a common detection
or a common upper limit, otherwise it omits that term for the whole comparison.
Look for `pz_ir_common` in the flags. With `ir="wise_w4"` or `ir="wise_w3"`
you can request one specific band subject to its usual eligibility cuts.
An explicitly supplied luminosity and error are still used as provided.

The card uses the Legacy Surveys median and 95 % limits. It also uses valid 68 % limits from that
same profile where available. This assumes central, equal-tail intervals. It cannot reconstruct a
second mode. Use the full distribution when available. If the 95 % interval reaches zero, the
fit conditions on positive redshift and the reported quantities are at most `weak`. The card records
the input quantiles, including a signed lower 68 % bound when strictly nested
inside the original 95 % limits. The separate `host_pz_nonpositive` key reports
the fraction excluded at or below zero from the finite approximation. This is
distinct from `host_pz_unfit` and `host_pz_pruned`, whose denominator is the
positive part. To see the same diagnostic directly, add `return_info=True`
to `pz_from_quantiles` and read `info["nonpositive"]` from its third result.
A clipped interval alone cannot recover the excluded probability.

Use `step=0` to fit every retained redshift node. At the default step, cells of substantial weight
span at most a factor 1.05 in luminosity distance. A redshift increment of 0.01 would otherwise
combine very different distances close to zero. Inspect `pz_bad` as well as the grade for each
quantity. If a bad fit accounts for at least one 2.5 % tail of the 95 % interval, that quantity
is marked bad for the mixture. It can still be inspected when diagnosing the redshift distribution.

Keep full-precision host values from dossier JSON or CSV for numerical work. The card is rounded
for display. Older saved values can lie exactly at a mass or probability boundary after rounding.

## Migrating older catalogues

Through 0.12.0 the ID reconstruction applied DR9 bit positions to later releases. In DR10 this can return a
valid, empty photo-z table. Regenerate the IDs **from the original components** using `query.tractor_rows`.
Repeat affected joins and host decisions before reusing them. Never guess a new ID by changing an old
integer with unknown provenance. Cross-check the profile at its recorded position. If only a rounded
identifier survives, recover the original table.

| Catalogue | NOIRLab key | Release shift | Brick shift | Object bits |
|---|---|---:|---:|---:|
| DR9 | `ls_id` | 40 | 16 | 16 |
| DR10 | `ls_id` | 40 | 20 | 20 |
| DR11 | `ls_id_dr11` | 42 | 22 | 22 |

The offline tests check examples of each layout against component triples from the
[NOIRLab catalogue service](https://datalab.noirlab.edu/) and the
[DR11 source schema](https://www.legacysurvey.org/dr11/catalogs/). For photo-z joins the client now
also checks the returned triple. Read [the release codes](https://www.legacysurvey.org/release/) from the rows.

In the [photo-z tables](https://www.legacysurvey.org/dr11/files/) the column `Z_SPEC` can also hold a
reference redshift from [COSMOS2015](https://arxiv.org/abs/1604.02350). Retain `SURVEY` when importing these
tables so those photometric redshifts can be excluded from spectroscopic evidence.

## Checking a revised mass table

An unchanged mass can be genuine even after independent remeasurement.
Use the original fit inputs and object identification to investigate flags.

For an adopted mass at a single redshift, retain `host_logm_z_hel` (rest
frame), `host_logm_dl_mpc` (luminosity distance in Mpc),
`host_logm_distance_kind` and `host_logm_photometry`. These describe the
mass in `host_logm`, including a fallback colour estimate. The distance
considered for an unsuccessful fit can differ from the one actually
used for the colour mass. Keep `host_logm_pz` and its redshift distribution
separate. Keep weak grades with their full uncertainties and withhold
bad grades.

Keep `host_logm_photometry_hash` with a single-redshift mass and
`host_logm_pz_photometry_hash` with a photo-z mass. The candidate table
copies the hash of the adopted measurement. To verify an archived input,
use `hostsed.photometry_hash(phot)` on the assembled Photometry object or
table. It includes measured fluxes, errors, limits, sources, aperture,
selected flags and band availability, including the IR checks. For a quick
colour mass use `measure.tractor_photometry_hash(row)` on the original
Tractor row. This covers the optical filter system and corrected fluxes
and errors. W1 is used for a separate check.

When present, the original SDSS model r denominator flux now enters the
photometry hash. Recompute the digest on both tables with the same
version when comparing archived colour transfers.

Keep the exact hash as text. A digest can change with a single bit in an
input float. Save the original JSON or use round-trip float parsing for
CSV. Reordering bands and editing free text have no effect. A match does
not check the target identity, distance, redshift, software, templates,
fitting options or goodness of fit. A cached result cannot discover that
a remote archive changed without a fresh measurement.

Compare exports before accepting a revised table. The required columns
are a unique identifier, `host_ra` and `host_dec` in degrees and
`host_logm` in dex. Use NaN for missing values. Values outside the open
interval (0, 20) are treated as missing. Optional `z` is the adopted
heliocentric redshift. Only map a field into `z` if its convention is
known. If a table has several rows per event, make a unique key first.

```python
import pandas as pd
from sncandler import hostcard

ids = {k: "string" for k in ("name", "host_ls_id", "host_ps1_id",
                             "host_requested_ls_id", "host_requested_ps1_id")}
before = pd.read_csv("previous.csv", dtype=ids, float_precision="round_trip")
after = pd.read_csv("revised.csv", dtype=ids, float_precision="round_trip")
checks = hostcard.compare_mass_tables(before, after, key="name")
checks.loc[checks.needs_review].to_csv("review.csv", index=False)
```

The current rows keep their order. Removed rows appear last. The default
`possible_stale` check finds a repeated value within 0.001 dex after a
change in measured profile, imaging layer, mass scale, method or photometry
hash, a shift over 2 arcsec, a redshift change over 0.001 (input or
fitted) or a fractional distance change
over 1 percent. Adjust `mass_atol`, `match_arcsec`, `z_limit` and
`distance_rtol` to match the precision and conventions of the exports.
A printed number can legitimately repeat. Check the original photometry,
aperture, frame and fit inputs before replacing any measurement.

| Output | Meaning |
| --- | --- |
| `delta_z` | New minus previous catalogue `z` |
| `delta_z_used` | New minus previous `host_logm_z_hel`, the heliocentric redshift used for each adopted mass |
| `old_fit_delta_z`, `fit_delta_z` | Fitted minus catalogue redshift within the previous and current table respectively |
| `distance_term_dex` | Twice the base-10 logarithm of the ratio of new to previous `host_logm_dl_mpc` |

Each comparison needs both named inputs. A missing fitted redshift
stays unknown even when a spectroscopic redshift is present in another
column. A change in the fitted redshift can trigger `fit_redshift_changed`
even when the catalogue value is unchanged. The distance term describes
the luminosity scaling at fixed wavelength redshift and fixed population
weights. A refit can also change the weights, prior, rest-frame response
or adopted profile. Use the term to investigate differences, without
applying it again to a mass that already includes the distance change.
When comparing near a mass cut always request `mass_threshold`. A small
shift can cross the cut without triggering any input-change warning.

`photometry_hash_status` reports `same`, `changed`, `missing`, `unpaired`,
`invalid` or `incompatible`. A hash comparison needs the same format on
both sides. Incompatible versions and damaged strings prompt a review.
A missing hash on an older card cannot establish a change.

`comparison_flags` also lists current-row inconsistencies, including a
measured centre far from the requested one or a disagreement between
`host_logm_z_hel` and `z`. Missing optional fields limit what can be checked.
The function leaves both inputs intact. It never rescales a mass or
combines measurements made on different mass scales.

To audit a mass split, start with both original, unrounded exports on the
same scale. For example, check a split at 10 dex and a proposed export
with four significant digits.

```python
audit = hostcard.compare_mass_tables(before, after, mass_threshold=10., export_digits=4)
changes = audit.loc[audit.crosses_threshold.fillna(False)]
rounding = audit.loc[audit.old_rounding_flip.fillna(False) | audit.new_rounding_flip.fillna(False)]
```

`old_logm_above` and `new_logm_above` use strict `>`. The corresponding
`*_logm_at_threshold` fields identify exact ties. `crosses_threshold`
checks whether the strict split changed and `crosses_inclusive` checks
`>=`. Neither uses the tolerance for repeated values. With `export_digits`
(1 to 17), `crosses_after_rounding` repeats the strict check after formatting
both mass columns with Python's general format and reading them back.
The threshold stays fixed. A previously rounded file may have lost information.

Missing masses, limits, unresolved normalizations and grades other than
`ok`, `weak` or blank have unknown sides. Weak measurements prompt review.
A crossing is also unknown if both mass scales are specified and differ.
Missing scale or grade metadata cannot establish comparability. Verify it
before interpreting any split. The flags describe point estimates. Use
mass uncertainties and common systematic errors for scientific inference.

## Foreground stars

For positive `star_snr`, require positive parallax with sufficient significance, proper motion
in either direction, or a measured Gaia magnitude in the range 0 < G < 18 to reject a
Gaia-associated Tractor point source. With an incomplete local table only the available
measurements count. The stricter historical setting `star_snr=0` still rejects all such matches.
Tycho point sources remain excluded. An assigned PSF can still require review.

Legacy Surveys can [retain Gaia coordinates without an optical fit](https://www.legacysurvey.org/dr10/description/).
The catalogue fluxes for these positions come from stellar colour transformations.
For DR9–DR11, `unfitted_gaia` identifies Gaia PSFs with explicit zero weights
in all expected optical bands (grz for DR9 and the north, griz in DR10/11 south).
Preserve all these weight columns in local tables. A missing weight leaves the
test inconclusive. Neither positive exposure counts nor a frozen model flag
can replace this check.

These rows stay in the raw field for inspection. The image vote skips them.
The calibrated rule flags an unclassified position within the PSF search
radius (2.5 arcsec by default) for review. The decision with no other vote is
`incomplete` in this case. When measuring a specified position or identity,
this entry cannot redirect the measurement to a different Tractor profile.
Check an independent image and pass the appropriate identifier explicitly.

Use signed parallax in image masks, both routes to the Gaia catalogue and the host-centre
check. The cuts have different purposes and thresholds. A large negative parallax may signal
a spurious astrometric solution. It cannot establish a positive distance. See
[Fabricius et al. 2021, section 3.2](https://doi.org/10.1051/0004-6361/202039834)
and the [Tractor column definitions](https://www.legacysurvey.org/dr10/catalogs/).
Proper-motion significance in the catalogue check is the quadrature sum of the available
components in units of their individual errors. This heuristic ignores covariance.
The small-image mask retains its individual-component cut. Rebuild cached decisions and
regenerate masks for affected sources.

## Diagnosing a conflicting band

Keep the original fit. Compare each measured band to the prediction from the others.
Use the same photometry, wavelength redshift, distance and model settings in both calls.
Use a reusable table and band list for separate calls. Within a call, a one-pass
iterator is read once and its selection is kept for all refits, including all
`fit_pz` nodes. Re-run old fits that supplied generators for `bands` or
`predict_bands`. A later node could previously include a held measurement.
Band checks accept numeric redshifts read as text. Missing wavelength redshifts
leave the fluxes in the diagnostic table with unavailable predictions. Inspect
`flags` in detailed mode before interpreting an empty set of suspects.

```python
from sncandler import hostsed

settings = dict(dl_mpc=distance_mpc, prior="flat")
original = hostsed.fit(phot, z_hel, **settings)
audit = hostsed.check_bands(phot, z_hel, detailed=True, pull_max=float("inf"), **settings)
print(audit[["band", "pull", "dependents", "baseline_grade_logm", "grade_logm", "logm_shift"]])
```

Use either `dl_mpc` or `z_cmb`. With neither, the same position or fallback as in
`fit` applies. A positive pull means more observed flux than predicted. Correlations,
prior changes, choice of aperture and dust can all affect this comparison. At the default
threshold, check each round using `iteration` and `removed`. A comparison band outside
the fitted set cannot justify removing another band from a four-band fit. When withholding
a total that anchors transferred colours, those colours leave together with it.

In detailed mode, compare the held-out **measurement** with
`conditional_mean` and `predictive_sd`. For each refit draw, condition a
joint Gaussian measurement error on the residuals in the retained
bands. With the held-out band h and retained bands R, the conditional
shift is `C[h,R] @ solve(C[R,R], y[R] - model[R])`. Add this shift to
the model in h. The remaining noise has variance
`C[h,h] - C[h,R] @ solve(C[R,R], C[R,h])`. Its standard deviation is
`conditional_noise_sd`. The reported predictive variance includes both
this noise and the variance of the shifted model draws. The observed
minus conditional mean divided by the total predictive standard
deviation gives `conditional_pull`.

`predictive_cdf` is the probability at or below the observed flux.
`predictive_p` and `log_predictive_p` give twice the smaller tail and
its natural log. The calculation averages the two tails separately
over posterior draws by default. Its precision can depend on the seed
and number of draws. To remove this Monte Carlo error, integrate over
the weighted stellar templates and their amplitude distributions.

```python
audit = hostsed.check_bands(phot, z_hel, z_cmb, detailed=True,
                            predictive_grid=True, pull_max=float("inf"))
print(audit[["band", "conditional_covariance", "predictive_p", "log_predictive_p"]])
```

The `predictive_method` column marks `draws` or `grid`. The grid method
also works with `fit` and `fit_pz` using `predict_bands`. Read
`result["flux_prediction"][band]` for each measured holdout. With
several bands withheld together, the calculation leaves them all out
and predicts each one separately. Combine redshift nodes and prior
components by averaging each tail before folding the two. The total
variance includes differences in the component means. The noise
standard deviation is the root mean square of the conditional noise
terms. The calculation follows the fitted amplitude rule, including
the point mass at the mode for nonpositive normal draws. It does
not include an extra model discrepancy or the optional finite-range
mass integral. Predictions can still depend on the supplied grid,
the likelihood approximation and any priors.

When at least two held-out bands have usable measurements,
`flux_prediction_joint` reports their `bands`, `observed_flux`,
`conditional_mean`, `conditional_noise_cov` and `predictive_cov`.
Read the vectors in microJy and the covariance matrices in microJy²,
in the listed order. Check `conditional_covariance` before reading
the moments. They require one consistent measurement covariance for
the fitted bands and all measured holdouts. Limits are separate.
The predictive matrix includes the remaining noise and uncertainty
shared through the fitted amplitudes, shapes, priors and redshift nodes.
For a flux difference use `C[0, 0] + C[1, 1] - 2*C[0, 1]` as its
variance, with `C = np.asarray(result["flux_prediction_joint"]["predictive_cov"])`
for a two-band check. Correlations can be substantial. Multiplying
individual tail probabilities assumes independence. A Gaussian
chi-square calibration can fail for a mixture.

Both methods hold the measured covariance fixed, even when
band floors or transferred colours depend on the observed flux.
These are model diagnostics. Inspect the grades and flags, and allow
for model errors and multiple comparisons before interpreting a tail.
The original `pull`, `suspect` and clipping sequence are unchanged.

`conditional_covariance` reports `assembled` or `supplied` when evaluated.
It may instead report `no_model`, `incomplete` (an extra band lies outside
the supplied matrix), `inconsistent` (different retained covariance) or
`invalid` (the joint calculation failed). Missing predictions do not
establish agreement with the measured flux.

`baseline_flags` and `flags` record the codes from the full fit and individual refit.
`photometry_flags` records input checks. Read the original photometry ledger for each
conversion. A large pull, or a better grade without a band, is a reason to inspect the
source. The procedure never promotes a failed mass. Both the mass and its comparison
must pass the quality cuts for `logm_shift` to be available. Keep full uncertainties for
weak grades and avoid assigning a hard mass bin to an uncertain object.

For WISE dust constraints keep one usable measurement or limit per band. An unavailable
or rejected row can accompany that measurement, in either order. Supplying two usable rows
requires an explicit choice of photometric source.

## Pan-STARRS1 stack data

Prepare one complete PS1 DR2 Stack cone per sky position. Supply all geometric primaries.
Read `objID` as a signed 64-bit integer or text, including when other rows have missing IDs.
Keep `raStack`, `decStack`, `primaryDetection`, `rKronRad` in arcsec and
`{grizy}KronMag`, `{grizy}KronMagErr`, `{grizy}PSFMag` in AB magnitudes before
extinction correction. The [MAST documentation](https://outerspace.stsci.edu/spaces/PANSTARRS/pages/298812431/PS1%2BStackObjectThin%2Btable%2Bfields)
warns about DR2 `bestDetection`. This reader uses `primaryDetection` when present.
Keep the survey [radius and flux definitions](https://outerspace.stsci.edu/spaces/PANSTARRS/pages/298812430/PS1%2BStackObjectAttributes%2Btable%2Bfields)
with your local data. Magnitudes must be in (0, 40), errors in (0, 10) and the
Kron radius for a profile positive and finite. These are broad input checks.

```python
from sncandler import hosts, hostsed

candidates = hosts.candidates_from_ps1(stack)
phot = hostsed.assemble(ra, dec, z_hel, ps1=stack, ps1_id=obj_id, ebv_sfd=ebv)
```

With `ps1_id` this measures only PS1 and requires a unique exact match within
`match_arcsec`. The presence of other nearby IDs is recorded. An ambiguous target
cannot yield a second galaxy's mass. Inspect large hosts individually for pieces
and missing outer light. Each band can use a different aperture. No global shift
to total light is applied. For a comparison to local Legacy Surveys totals use
`assemble(ra, dec, z_hel, tractor=rows, ls_id=ls_id, ps1=stack, ebv_sfd=ebv)`.
This requires a unique PS1 counterpart at the selected Tractor centre.

By default the search collapses repeated records with identical ID and fields used here.
It withholds votes for conflicting primary rows. Keep the `ps1_conflict` and
`ps1_truncated` columns in intermediate tables, even when taking smaller cones.
The online reader requests a larger page if the first fills. A still incomplete
list cannot establish an isolated photometric counterpart. `query.decide_tables`
records conflicts that could have affected the nearby vote. Review any affected
identifications and refresh cached searches after updating.

Host cards pass the chosen PS1 ID to the photometry routine. A card for a known
galaxy accepts `at_host=True, host_ps1_id=obj_id`. The command line takes
`sncandler host RA DEC --at-host --ps1-id OBJID --z Z` or `--ls-id LS_ID`
for a Legacy Surveys entry. In an input CSV include one of `host_ps1_id` and
`host_ls_id` per row. Leave the other field blank. The online card sends the
coordinates to public archives. For private data use local tables instead.

Check the requested ID against `host_ps1_id` on the returned card. If a PS1
primary lacks a redshift the procedure cannot use a neighbour's Legacy Surveys
photo-z. Quick colour masses require Legacy Surveys photometry. Choose standard
mode to measure a PS1 primary. Review the Kron aperture and nearby detections
even for an exact match.

## DESI DR1 FastSpecFit

For a verified galaxy in the [DESI DR1 Iron FastSpecFit VAC](https://data.desi.lbl.gov/doc/releases/dr1/vac/fastspecfit/)
v3.0, use one `METADATA` record. Keep the original integer `TARGETID` and `LS_ID` or
read them as decimal strings. Verify the target position, the match to the galaxy
and the redshift quality separately. Another catalogue or edition needs its own
unit checks. Follow the [DESI and FastSpecFit acknowledgements](https://fastspecfit.readthedocs.io/en/latest/acknowledgments.html).

```python
import numpy as np
from sncandler import hostsed

# row is a single METADATA row. The two redshifts come from your own checks.
measurements = hostsed.fastspecfit_measurements(row, bands=["g", "r", "z", "w1", "w2"])
table, ledger = hostsed.combine(measurements, np.nan)
result = hostsed.fit(table, z_hel, z_cmb=z_cmb, ir="off")
print(result["grade_logm"], result["flags"])
```

The [data model](https://fastspecfit.readthedocs.io/en/latest/fastspec.html)
defines `FLUX_*` and `FLUX_IVAR_*` as corrected for Milky Way extinction.
The reader transfers the corrected nanomaggies and inverse variances to AB microJy
and errors with unit transmission. The original factors remain in the flags for
inspection. Never divide by the stored transmission again. The input is based on
Legacy Surveys imaging, so combining it with the same Tractor fluxes counts
the measurements twice. No fibre or synthetic model flux enters the fit.

If you also have a matched DR9 Tractor record in the DESI catalogue, supply
`tractor=imaging_row` to `fastspecfit_measurements`. Both exact identifiers
must agree. RELEASE, BRICKID and OBJID, if present, must reconstruct the relevant
parts of the DR9 LS_ID. This option reads only the per-band neighbour diagnostics.

For either reader, a fitted W1 or W2 detection with
[FRACFLUX](https://www.legacysurvey.org/dr9/catalogs/) above 0.5 triggers a
`wise_overlap` check. The value measures profile-weighted neighbour light
relative to the source. It can exceed one. The threshold is a review heuristic.
A missing value provides no evidence of isolation. Inspect the images and the
`fracflux` column of `check_bands(..., detailed=True)` before interpreting
a disagreement. The check has no effect on weights, grades or probabilities.
A band withheld for prediction does not contribute its overlap to the refit.

`PHOTSYS` N selects BASS/MzLS and S selects DECam, with WISE shared between
systems. The code checks against DR9 release 9011 for N and 9010 or
[9012](https://www.legacysurvey.org/dr9/issues/) for S. Preserve the systematic and
distance uncertainties. The full fit uses its own mass convention. The external
`SPECPHOT.LOGMSTAR` column is tabulated for h = 1 and a Chabrier IMF.
Read the [known issues for your release](https://fastspecfit.readthedocs.io/en/latest/iron.html)
before comparing stellar ages, model predictions or emission lines.

## VizieR mirrors and identifiers

The client tries cached answers first, then the IDIA, CfA, Strasbourg and
NAOJ services over HTTPS. Consult the [CDS status page](https://cds.unistra.fr/)
for interruptions and availability by catalogue. Each reply needs a single
table with usable coordinate metadata. A complete empty cone may contain
only column descriptions. A broken table should be retried. Treat an outage
as missing coverage. A warning about a row limit also requires investigation.
A lost final row cannot be detected by format alone if the preceding one
ended cleanly and the server supplied no length or status indication.

Pass `id_columns=("SeqNum",)` to `query.vizier` for a serial number with
leading zeros. The named column is returned as text with blank cells retained
as missing. The same option works for long integer identifiers. As with other
remote queries, supply only positions you can share with the service.

## Direct spectra from local files

Set the `src` column to `SDSS` or `DESI` in a mixed `hosts.SpecZ` table. The keys
`sdss` and `desi` set that source in `query.decide_tables`. Supply `ra`, `dec`
and `z` for every row. Use fibre positions for the coordinates.

- The [SDSS DR17 file](https://www.sdss4.org/dr17/spectro/catalogs/)
  includes repeat observations. Preserve `SPECPRIMARY` or the database
  spelling `sciencePrimary`, `ZWARNING`, `CLASS` and `Z_ERR`.
- For [DESI DR1](https://data.desi.lbl.gov/doc/releases/dr1/), retain
  `ZCAT_PRIMARY`, `ZWARN`, `OBJTYPE`, `DELTACHI2`, `SPECTYPE` and `ZERR`.
  Require a primary TGT spectrum with zero warning and finite DELTACHI2
  above 40. The last cut is the package's host selection.

A supplied native quality flag with no value fails the cut for its own
survey. A preselected table can omit those columns entirely. If combining
raw and preselected rows from the same survey, check each table before
combining it or populate all applicable columns. Keep the actual class when
available. A QSO can supply a redshift but cannot support a switch of galaxy
nucleus. Error aliases become `z_err`. A host-centre search that replaces a
spectrum also replaces its uncertainty in the saved host decision.

## Southern host spectroscopy

Opt in with `southern_spectra=True` in `query.find_host`, `query.find_hosts`,
`query.surroundings`, `query.gather`, `hostcard.host` or `dossier.build`.
The `host`, `hosts` and `sn` commands accept `--southern-spectra`.
This requests two further VizieR tables. For a supplied galaxy centre,
the card consults these sources when a redshift is needed. A redshift
you explicitly supply at that centre still takes precedence.
For local work, read VizieR TSV identifiers as text, keep the supplied
`_RAJ2000` and `_DEJ2000` in degrees and include all the quality columns
specified by `sixdf_rows` and `twodf_rows`. Pass full tables with the original
column names when building a cutout, for example

```python
from sncandler import query

spectra = {"sixdf": query.sixdf_rows(sixdf_cutout),
           "twodf": query.twodf_rows(twodf_cutout)}
tables = query.local_tables(ra, dec, z, tractor, tables=spectra)
decision = query.decide_tables(ra, dec, z, tables)
```

The `sixdf` and `twodf` tables include rejected rows for audit. Use the
`is_spec` column before interpreting a measurement. A Q3 measurement
that passes the other catalogue cuts has `review_only=True` and
`is_spec=False`. It cannot supply or veto a host redshift through these
two inputs. A separate compilation may contain the same measurement.
Duplicate identifiers
within one catalogue are withheld. Each accepted spectrum must be within
1.5 arcsec of the adopted position under the standard rules. Conflicting
direct redshifts beyond 0.001 call for review. The trust order starts
with DESI and SDSS, then 2dFGRS and 6dFGS before GLADE+ and NED. The
new spectra do not add independent position votes or drive the separate
high-resolution nucleus test. Inspect close pairs, especially with 6dFGS's
large fibres. They can collect light from other objects even if centred
on the selected galaxy. Set `exclude={"6dFGS", "2dFGRS"}` at decision time
for an ablation of these two inputs. Other compilations may share their
spectra. The scoring model was trained without the extra inputs.

- Final Release of 6dFGS, VizieR VII/259/6dfgs, Jones et al. (2004, MNRAS
  355, 747) and [Jones et al. (2009)](https://arxiv.org/abs/0903.5451).
  Keep [origin code](https://heasarc.gsfc.nasa.gov/W3Browse/all/sixdfgs.html)
  126 and quality 4 with a contributing measurement and a positive
  error. Withhold disagreement flags (the low four bits of f_cz). Convert
  both combined cz and its quoted error from km/s by dividing by c.
- 2dFGRS Team (1998–2003), VizieR VII/250/2dfgrs, best observations,
  [Colless et al. (2001)](https://arxiv.org/abs/astro-ph/0106498).
  Keep the original text SeqNum and require quality 4 or 5. Use
  heliocentric z. Leave the individual error missing. This release includes
  stars. Reserve z below 0.002 for separate inspection in this reader only,
  a conservative [stellar contamination](https://academic.oup.com/mnras/article/349/2/576/957710)
  screen that also removes some nearby galaxies.

Acknowledge VizieR, CDS, Strasbourg, France and the survey releases if
you use the catalogues.

## 2MASS when optical coverage is missing

`query.twomass_xsc` tries the NOIRLab table and VizieR VII/233, with preference for a
checked cache entry. Keep the original cone including `cc_flg` and `vc`. In
`hosts.candidates_from_xsc` the [XSC flags](https://irsa.ipac.caltech.edu/data/2MASS/docs/releases/allsky/doc/sec1_6c.html)
are case sensitive. Lowercase `z` marks a fragment and `a` marks an unreliable entry.
Uppercase `Z` is a real large galaxy. A [visual classification](https://irsa.ipac.caltech.edu/2MASS/download/allsky/format_xsc.html)
of 2 excludes a non-extended source. Unknown and unexamined sources remain candidates.
Old offline cutouts lack these checks unless both flags are supplied. A K magnitude
and both radii missing together are insufficient for an image candidate.

A local XSC frame can use native field names, including `DECL`. The candidate table
retains the text `designation` when provided. Its sign and leading zeros matter.
Match the selected row by position within that catalogue before taking photometry.
The label `r_proxy="2mass_ks"` marks a K-based brightness estimate for ranking.
Never fit that estimate. The J half-light radius, K20 isophotal semi-major axis,
and total aperture radius have different definitions.

`hostsed.twomass_measurements(row)` accepts VizieR extrapolated totals or the
native `J_M_EXT`, `J_MSIG_EXT` and corresponding H and K fields from one identified
XSC source. Carry the native quality flags into this row. An unreliable counterpart
returns rejected measurements. The reader keeps the Vega offset for `combine`.
Fitting 2MASS remains opt-in.

For a catalogue measurement, pass a complete local XSC DataFrame as
`hostsed.assemble(ra, dec, xsc=table, ebv_sfd=ebv)`. A local Tractor table
can be supplied alongside it. The default local source list then includes
both tables. With an explicit `sources`, use `"2mass"` for the XSC. No
online lookups are made when supplying local data. Provide foreground
reddening if there is no local Tractor E(B−V). Add `use_2mass=True` to
fit the accepted totals or select individual bands with `fit`.

Include positions in degrees (`ra`, `dec` or native `decl`), `designation`
or `2MASX` as text, `cc_flg` or `cc`, `vc`, the extrapolated magnitudes
and their errors. Preserve the sign, leading zeros and any suffix on the
[designation](https://irsa.ipac.caltech.edu/2MASS/download/allsky/format_xsc.html).
A table returned by `query.twomass_xsc` for association alone lacks the
extrapolated totals. An empty local table represents a completed search.

Check the entire cone about the selected galaxy, including after any
move to a larger galaxy. The radius is the largest of 5 arcsec, half
the Tractor `shape_r` and `match_arcsec`. Keep flagged rows in this cone.
[Close entries can be duplicates or fragments](https://irsa.ipac.caltech.edu/data/2MASS/docs/releases/allsky/doc/sec1_6c.html).
Multiple entries, an offset beyond `match_arcsec` or unknown flag codes
prompt review and leave the bands out. The accepted ID is recorded in
`host["xsc_designation"]` and in each usable band's flags. Check
`checks["xsc_nearby"]` and, for a single matched row, `checks["xsc_sep_arcsec"]`.
A unique positional match still requires a check for blends or missed light.

## NOIRLab Source Catalog fallback

For [NSC DR2](https://datalab.noirlab.edu/data/nsc), `host_r_proxy` and
`alt_r_proxy` record `i` for i + 0.3 or `g` for g − 0.5. These estimates help
rank candidates. Leave them out of stellar mass fits. A blank proxy
can accompany either a measured r or a missing flux, so check both fields.
Local input in `hosts.candidates_from_nsc` may omit bands. For a missing
axis or position angle the fallback uses a circle. Inspect extended objects
in the image, as the catalogue may split one galaxy into multiple sources.

## Trusted and supplementary positions

`query.find_host` and `query.decide_tables` place `extra_votes` before the image
and built-in catalogue votes. Put lower-priority positions in `supplementary_votes`
instead. Ordering decides the reference position in an unresolved group. A
supplementary vote still participates in a tie, a redshift check and the family
count. Multiple catalogues in the CAT family never count as independent families.

```python
from sncandler import hosts, query

opinion = hosts.Vote("external", galaxy_ra, galaxy_dec, family="CAT")
decision = query.decide_tables(sn_ra, sn_dec, z, tables,
                               supplementary_votes=[opinion])
```

A preferred coordinate can be within the default 5 arcsec vote group yet lack
a match within 1.5 arcsec in any available image. If another vote names a fitted
profile, the calibrated rule keeps the preferred coordinate with its own evidence,
lists the profile as the alternative and sets `unresolved_vote` for manual review.
Both centres retain their own spectrum checks. Inspect the image and fibre
placement before using either galaxy. The original uncalibrated rule is unchanged.

### GALEX online measurements

`hostsed.galex_catalog` reads all MAST pages and verifies the reported counts.
An incomplete or inconsistent response raises `query.SourceDown`. A valid empty
search is distinct from a service failure. A malformed position cannot set a
flux limit. The target and the neighbouring exposure used to infer a limit
must both lie within the usable field. See `target_fov_deg` and
`coverage_method` in the flags. With older rows lacking both centre columns,
the proximity approximation is labelled `neighbour`. A real detection with a
rejected artifact flag is kept out of the fit.

For large galaxies, `bigphot.galex_tile` considers direct observations by
coverage and then exposure time. It skips grism products and incomplete count
and response pairs. The `obsid` and `skipped_observations` fields identify the
selected observation and how many higher-ranked observations lacked a usable
pair. The two images must share a sky grid. An unreadable image or incompatible
grid raises `query.SourceDown`. No pair among eligible observations returns
`None`. A binned pixel is usable only if all its input pixels are finite, in
the usable field and above the response cut, with non-negative counts.

### Local GALEX GCAT

For nearby GALEX [GCAT primary sources](https://archive.stsci.edu/prepds/gcat/gcat_dataproducts.html)
in a local FITS cutout, pass `gcat=rows` to `hostsed.assemble`. Use the
`galex` source if specifying sources explicitly. As with local Tractor
cutouts, no sky service is contacted. Supply `ebv_sfd` unless the selected
Tractor galaxy has a usable reddening. Check large galaxies separately.
The online GR6/7 source and the GR6 GCAT primary catalogue have different
field names, flags and non-detection codes.

```python
from astropy.table import Table
from sncandler import hostsed

rows = Table.read("nearby_primaries.fits")
phot = hostsed.assemble(ra, dec, z, tractor=local_tractor, gcat=rows, ebv_sfd=ebv)
print(phot.table[["band", "status", "fit", "source"]])
```

Provide the native columns `GGOID` (exact text or integer), `TILENUM`,
`NAME` (or `survey` equal to asc or msc), `RA`, `DEC`, `FOV_RADIUS`,
`EXTENDED` and the NUV and FUV variants of `FLUX_*`, `FLUXERR_*`,
`EFF_EXPTIME_*`, `ARTIFACT_*`, `FLAGS_*`. Include `TILE` and
`FLUX_3UL_FUV` to retain them for inspection. Keep neighbouring primaries
in the cutout, normally at least 90 arcsec around the optical position.

The default selection requires clean extraction flags, no marked large galaxy,
artifact flags 0 or 1, positive finite effective exposure and uncertainty,
and field radius at most 0.55 degrees. A usable NUV detection determines the
aperture in both bands. Choose the closest profile within 3 arcsec on each
image, then compare the effective exposure times of those matches. When
necessary, extend the search to half the optical half-light radius. The selected profile can have a negative FUV measurement.
Values at or below −99 are missing. No primary match means no measurement.
The catalogue upper limit never enters as an additional data point.
A forced FUV flux still enters the likelihood below three times its total
uncertainty. On its own, such a flux cannot enable the flexible UV dust law.
`hostsed.gcat_measurements(rows, ra, dec, strict=False)` includes otherwise
usable profiles flagged by SExtractor or EXTENDED for diagnostics. Inspect
`flags`, nearby components and coverage before interpreting a fit.

## Joint photometry of neighbours

When the total light stays stable across reductions but different fractions
go to two optical profiles, inspect the image in its native pixel grid.
The following is a synthetic illustration. Supply calibrated images and a
centred effective PSF measured in the same band as the image.

```python
import numpy as np
from sncandler import forced, morph

# Zero-based x, y. The host has a resolved profile and the neighbour is a point.
sources = [(18.2, 19.5, 1.1, 1., .68, .3), (20.6, 19.1)]
psf = morph.moffat_psf(2.3, half=12)
profiles = forced.templates((41, 41), psf, sources)
image = 10. * profiles[0] + 25. * profiles[1] + 0.3
variance = np.ones_like(image) * .01
fit = forced.solve(image, 1. / variance, profiles, sky="plane")
print(fit["identifiable"], fit["inflation"])
print(fit["flux"], fit["err"], fit["cov"])
print(fit["total_flux"], fit["total_err"])
```

- The four extra fields of a resolved profile are the half-light semi-major
  axis in pixels, Sérsic index, minor/major axis ratio and angle from +x
  toward +y in radians. Project the optical ellipse through the image WCS.
  Check the relative registration against isolated stars in the same image.
- `forced.solve` also accepts a stack of externally computed templates at
  unit total flux. Do not renormalize after cropping or masking. A positive
  inverse variance marks a measured pixel. Keep negative image values.
- A negative fitted flux can be noise. A missing value indicates that the
  individual flux cannot be determined. Perfectly coincident equal profiles
  can still have a finite sum. Use `contrasts={"pair": [1., 1., 0.]}` to
  inspect a sum in a larger scene. A large error inflation means a better
  resolved measurement may be needed even when a value is finite.
- Inspect `image - fit["model"]` and repeat with different PSFs, backgrounds,
  stamp sizes and optical templates. Use `noise_kernel` for spatially correlated
  errors, matched to the input variance map. The errors condition on a fixed
  scene. In particular, incorrect shapes and missing neighbours can bias the
  result while leaving small formal errors.

The solver preserves the image's flux units. Check the zero point, effective
PSF normalization and aperture correction separately. A group total cannot
replace the flux of one host. No result here changes the adopted photometry.

### Comparing two assignments of light on the same pixels

Repeat the preceding example after changing the assumed PSF width by
one percent. The same pixels enter both fits, so their statistical errors
can nearly cancel in a difference.

```python
other = forced.templates(image.shape, morph.scale_psf(psf, 1.01), sources)
tests = {"host": ([1., 0.], [1., 0.]), "group": ([1., 1.], [1., 1.])}
comparison = forced.compare(image, 1. / variance, profiles, other, tests, sky="plane")
host = comparison["contrasts"]["host"]
if host["identifiable"]:
    print(host["delta"], host["err"])
    print(host["per_before"] * np.array([10., 25.]))
```

Each pair of weights follows the order of the corresponding template
stack. The number of sources can change. Check that the group represents
the same objects on both sides. The sign is always after minus before.
For this synthetic image the two printed source contributions should sum
to `delta`. In real data the true fluxes and shapes are uncertain. Inspect
both `per_before` and `per_after`, the signed change per unit source flux
assuming either model describes the scene. A bright source can dominate
a much fainter neighbour's budget even for a small coefficient.

`err` uses the difference of the two linear response maps, with the same
masks and optional noise kernel. `delta_cov` follows the order in `names`.
These numbers condition on fixed models. Fitting or choosing a PSF from
these same pixels adds uncertainty. Do not interpret the imposed width
change as a variance or use this calculation to compare two separate
exposures. Repeat on independently calibrated stars and inspect residuals.

### PSF conventions for synthetic comparisons

Use an odd-sized PSF centred on the middle sample, with a positive integral.
Small signed sidelobes of a resampled effective PSF carry information.
`morph.render`, `scale_psf` and `degrade` now preserve them. Simulated images and
PSF-width error estimates can therefore change. Rerun injections if they
are used to calibrate uncertainties. An empirical PSF with a residual
background must be corrected before use. Check that the wings fit on the
input stamp. Ringing from an undersampled PSF can produce negative pixels
in a noise-free rendering. Increasing the numerical integration order alone
cannot recover the missing spatial frequencies.

Use `psf_has_pixel=True` with a pixel-integrated effective PSF. For an
optical response without a detector pixel set it to `False`, including
when calling `Band.set_psf` to replace an existing response. Supply custom
degradation kernels as finite centred stamps with odd side lengths and a
positive integral.

With a close bright neighbour the point-source template can dominate
the error. In particular, a sub-pixel shift of a coarse native PSF can
fail even when its integer-pixel samples look right. If a measured or
instrumental PSF on a finer grid is available, pass it to
`forced.templates` with its integer `psf_oversample` factor and the
appropriate `psf_has_pixel` choice. For example, for an optical PSF
sampled three times per image pixel without detector integration use
`psf_oversample=3, psf_has_pixel=False`. Interpolating the same coarse
stamp onto a finer grid cannot supply the missing information.

### Enclosed light and finite image size

The Sérsic mixture used for morphology and fixed templates fits analytic
enclosed light over radius and uses a single Gaussian at index 0.5. The
fitter evaluates broad, well sampled wings at their actual image offsets
before applying the PSF. This limits periodic copies that can otherwise
bias a compact cutout. Earlier size, shape and uncertainty calibrations
can change. Retest with injections for your survey.

For an extended source, repeat the fit on a larger cutout and check sky
and PSF support. An accurate forward model cannot tell a nearly constant
low surface brightness component from an unknown background using a tiny
cutout. Very thin or poorly resolved sources can still require higher
sampling. The existing size checks and marginal status still apply.

### Sampling a PSF fitted to stars

Keep the object whose size you want to measure out of the calibration
sample. `morph.from_legacy` excludes sources within `max_sep` arcsec of
the target in both the first field and the wider retry. This includes
compact galaxies classified as point sources. For standalone work,
pass `exclude_arcsec` to `morph.psf_from_stars`, or
`exclude=(ra_deg, dec_deg, radius_arcsec)` to `morph.psf_stars`.
The excluded objects can still disqualify nearby stars. A distinct
bright neighbour even a fraction of a pixel away may bias the shape.

When supplying a local `catalogue` to `morph.from_legacy`, include
`ra`, `dec` and `type` for one imaging solution. Cover the full field
used to find stars and mask neighbours. The fit recomputes angular
separations about the requested coordinates. The nearest primary
non-DUP row inside `max_sep` supplies the initial size and reported
Tractor parameters. Missing shape measurements stay missing. With
no `ref_cat`, the fit flags the missing Gaia mask and still uses
segmentation and the other catalogue sources when masking is enabled.

For a locally stable response, use several isolated stars at distinct
fractional pixel positions. Fit the response directly to their measured
pixels. For example, with integer pixel centres and each position in
`(x, y)` order,

```python
from sncandler import morph, forced

cal = morph.star_psf(image, ivar, star_positions, psf_oversample=3)
if cal is not None:
    models = forced.templates(
        image.shape, cal["psf"], sources,
        psf_oversample=cal["psf_oversample"], psf_has_pixel=cal["psf_has_pixel"],
    )
```

`star_psf` returns an effective response, including the detector pixel.
`fwhm_pix` and `stamp_half` are in detector pixels. The returned PSF stamp
has `2 * stamp_half * psf_oversample + 1` samples per side. The two
`phase_resultant` values are the mean resultant lengths of the fitted
centres modulo one pixel along x and y. A value close to one means
nearly the same phase. A low value alone cannot certify a good PSF.
Check isolated stars left out of calibration, their width spread, residuals
and any spatial variation. Sampling the fitted model more finely does
not add observations or recover arbitrary structure.

For PSF calibration use isolated, positive stars. A detector pixel
counts once. If fits from different stamps converge within half a
pixel, the fit closest to its starting position is kept. A masked
core at a fitted position or an unsuccessful individual width fit
can remove a star. Check `star_indices` and `n_stars` again after
upgrading. The positive-flux check applies only to calibrators.
Forced measurements of science targets retain signed fluxes.

For an independent check, use isolated stars excluded from calibration.

```python
if cal is not None:
    ratio, err = morph.psf_scale_from_stars(
        image, ivar, cal["psf"], check_positions, return_err=True,
        psf_oversample=cal["psf_oversample"], psf_has_pixel=cal["psf_has_pixel"],
    )
```

Supply positions and `half` in detector pixels. With `psf_has_pixel=True`
the ratio describes the assigned effective PSF, including its pixel response.
For a finely sampled optical PSF, use `psf_has_pixel=False` to integrate
each trial profile over the detector after stretching it. These are different
physical width ratios. A native stamp may miss structure below one pixel.
Supply at least three increasing positive trial ratios in `scales`. The scan fits the centre,
flux and local sky. It returns one width ratio and curvature error per
input position. Missing values can indicate a masked or incomplete stamp,
nonpositive calibration flux, fit failure or a minimum on the edge of
the trial grid. Count them when assessing coverage.

To try a position-dependent width in a small scene, keep the fitted
`star_xy`, `scales` and `star_indices` together. The indices refer to
the original input order, including any rejected stars in that numbering.

```python
if cal is not None:
    p = morph.local_psf(cal, target_x, target_y)
    print(p["status"], p["scale"], p["loo_range"])
```

The target and calibration stars must be in the same zero-based image
coordinates. With six or more distinct retained stars this estimates a
linear gradient of log width. The returned stamp changes only inside
their convex hull, when omitting each star in turn improves the RMS over
both constant models in aggregate and the direction of the predicted
correction stays stable. Other cases return the common PSF with a reason.
Use the returned sampling metadata as above. This operation stretches the
whole effective response, including the pixel. It is an approximation.
Check separate stars at the target position and propagate residual shape
uncertainty. Do not fit the gradient to positions on a montage of stamps.
Restore the original image coordinates first. Nearby blends can be much
more sensitive to small PSF errors than their combined flux.

With `morph.from_legacy`, the usual stellar and viewer PSFs already include
the detector response. At native sampling the viewer is still the fallback
for missing stellar PSFs. If finer sampling is requested, bands without an
adequate stellar model are explicitly flagged and omitted. Inspect
`bands_used`, `psf_info`, `flags` and `status`. A supplied optical model
can use `psfs=...`, `psf_has_pixel=False` and its actual sampling factor.
The same conventions must hold in every band.

### Comparing mass thresholds across redshift

Use `hostsed.same_footing(fits, threshold=10.)` to check rest-frame
coverage for a single-redshift sample. Preserve the unrounded mass,
`grade_logm`, limits, `prior`, `family`, `flat_share`, wavelength limits
and redshift for each result. Request `thresholds=(10.,)` at fit time to
retain posterior probabilities. The table now distinguishes several samples.

|Column|Meaning|
|---|---|
|`n`, `n_weak`|Coverage count and the weak fits among those rows|
|`n_split`, `share_above`|Count used in the illustrative hard split and fraction whose unrounded median exceeds the threshold|
|`n_prob`, `share_prob`|Count and mean of reported statistical probabilities above that exact cut|
|`n_prob_sys`, `share_prob_sys`|Count and mean after the optional model-scatter sensitivity calculation|
|`n_blue`, `share_uv`|Count with a known positive blue limit and fraction reaching the UV|
|`n_ungraded`|Legacy rows supplied without any mass grade information|

Weak measurements are left out of the hard split and the step-retention
calculation. Use their full uncertainties. Limits, unresolved normalization,
rejected fits, unsupported priors and redshift mixtures are excluded. The
latter need joint averaging over redshift and mass, since the bands probe
different rest wavelengths at each node. Legacy tables without grades
cannot be screened retrospectively. Preserve grades before combining
tables. A missing probability is never replaced by a median-based class.

Automatic redshift bins respect ties and the minimum count. Supply explicit
edges for an exploratory smaller sample. Inspect the notes and counts
before comparing proportions. `ok` refers only to the expected **change in
wavelength bias** across the retained bins. This diagnostic does not
calibrate a mass scale, estimate an outlier rate or determine a physical
luminosity step.

### Pixel covariance of fibre indices

An SDSS-like spectrum and the imaging used here must cover the same aperture.
The red continuum of Dn4000 shares pixels with HδA. Smoothing can introduce
additional correlations. Keep the original flux density and variance and
pass the smoothing operator once.

```python
from sncandler import hostsed, hostspec

wave, flux, var, good = hostspec.rest_frame(spectrum, z_hel)
# Only for spectra sharper than the 3 A target in the rest frame.
op = hostspec.smoothing_operator(wave, fwhm_in=2.0, fwhm_out=3.0)
indices, cov = hostsed.spectral_indices(
    wave, flux, var, good, op=op, return_covariance=True,
)
centre = hostsed.fit(fibre_photometry, z_hel, z_cmb,
                     indices=indices, index_cov=cov, balmer="drop")
```

Use `op=None` for native resolution. Pixels already broader than the target
are marked unusable by the smoothing operator. With `balmer="drop"` the fit
takes the marginal covariance of the retained indices. For emission-free or
emission-corrected measurements choose `balmer="corrected"` to keep all usable
lines. Any supplied infill is fixed in this propagation. Uncertainty in the
emission model, correlated input pixels and calibration require an external
covariance estimate with the measurement errors adjusted consistently.

Both axes of `index_cov` name exactly the supplied indices. Its diagonal
contains the squared measurement errors. The likelihood adds the per-index
model floors and the common uncertainty in stellar dispersion. The fitted
model reports `index_cov_order`, `index_cov_best` and `index_chi2_best`.
A marginal pull for one line can disagree with the joint discrepancy.
Interpret age and mass here as fibre quantities only.

**Repeated observations.** A fit to duplicate spectra can reveal extra
scatter beyond the formal pixel errors. Estimate the calibration with
spectra from the same instrument, aperture, reduction and resolution,
and check it on different objects. For two epochs use the quadrature
sum of the two adjusted errors when comparing their difference.

```python
# Illustrative coefficients only. Keep the original (indices, cov) pair.
calibration = {"Dn4000": (1.2, 0.01)} if "Dn4000" in indices else {}
adj, adj_cov = hostsed.index_repeatability(indices, cov, calibration)
check = hostsed.fit(fibre_photometry, z_hel, z_cmb, indices=adj,
                    index_cov=adj_cov, balmer="drop")
```

For each pair `(a, b)` the new error is `hypot(a * error, b)`. The
factor is at least one. The extra term is nonnegative and in the same
units as the index. By default the extra variance is independent between
indices, so off-diagonal terms are preserved. Use
`scale_covariance=True` only when the scale factors also apply to the
shared pixel errors. This multiplies covariance entry i,j by
`a_i * a_j` before adding the extra diagonal term. Supply the full named
measurement covariance. Apply the adjustment once and pass both outputs
to the fit. Repeat differences can include aperture variations and do
not measure a common bias. Keep model floors separate.

For measurements produced by `hostspectra.measure`, the native-resolution
`hda_raw` already includes the reported infill. Its error propagates the
shared continuum and the Hα/Hβ covariance, with fixed emission detection,
stellar model and reddening law. A clipped or missing decrement is held at
zero for propagation. `dn4000_hda_raw_cov` is the cross term used by the
host card. `hda_infill_status` is `corrected`, `no_detection`, `unreliable`
or `unconstrained`. The last two keep the measured value for inspection
and remove it from the automatic age fit, which requires at least two
usable indices. Undetected emission can still bias a weak absorption line.

A measured dispersion can be supplied as `sigma_kms=130., sigma_kms_err=20.`
for a standard error of 20 km/s. The calculation integrates one common
Gaussian distribution over the index library's dispersion range, splitting
at each interpolation knot. `index_sigma_support` reports the probability in
the library before normalization. A share below 97.5% triggers
`sigma_grid_edge`. An uncertain measurement centred outside the grid needs
review. A fixed value outside the upper edge retains the clipped legacy
prediction with a warning. For an unknown dispersion the original linear
150 ± 75 km/s approximation still applies. The fit treats a measured
dispersion as independent of the line indices. Check this assumption if
both came from a fit to the same pixels.

`index_loglike_best` includes the dispersion integral relative to the common
measurement normalization. The reported covariance and joint discrepancy
summarize the predictive moments. A mixture can have a different likelihood
from a single Gaussian with those moments.

### Weak Mg b and iron absorption

The conventional [MgFe]′ is the square root of Mg b times a weighted iron
index ([Thomas, Maraston & Bender 2003](https://arxiv.org/abs/astro-ph/0209250),
equation 12). Retaining only objects with positive absorption in both
factors can bias a noisy sample. To preserve the signs use

```python
r = {k: hostspec.lick(wave, flux, var, k, good, return_gradient=True)
     for k in ("Mgb", "Fe5270", "Fe5335")}
metal = hostspec.mgfe_interval(r, var, confidence=0.95)
```

`mgb` and `fe` are signed, in Å. The second is 0.72 Fe5270 + 0.28 Fe5335.
`cov` includes the shared pixel noise. `product_debiased` subtracts that
cross covariance from the product in Å². It is a diagnostic for averaging
with additive index errors. It can be negative. Avoid taking its square root.
`value` and `err` keep the conventional positive-only result.

`lower` and `upper` project the joint error ellipse into nonnegative
absorption space. `status` is `two_sided`, `upper_limit`, `incompatible` if
the ellipse misses that region, or `missing` for lost wavelength coverage
or a failed measurement. Interpretation as a conservative confidence
interval assumes Gaussian index errors with known covariance. Weak continua,
emission, smoothing before input and nuisance corrections can violate this
assumption. For a locally smoothed spectrum pass the same operator to each
`lick` call and supply the original variances. Retain the unmeasured cases
in any coverage or completeness assessment.

`hostspectra.measure` stores the interval at native resolution in
`mgfe_raw_lower95` and `mgfe_raw_upper95` with `mgfe_raw_status`. The
signed measurements are `mgb_raw`, `fe_weighted_raw`, `mgb_fe_raw_cov` and
`mgfe_raw_product_debiased`. These intervals describe measurement noise
before any stellar velocity correction.

When an interval classification is present, `hostspectra.combine` and the
automatic fibre-age fit require a two-sided native detection to use [MgFe]′
as a Gaussian measurement. A censored coadd can still have usable epochs.
A host card keeps the individual upper limits in `hostspec_mgfe_raw_limits`
with their region, spectrum and aperture. In a region without a detection
the summary quotes the highest-S/N spectrum with an upper limit. This is
a single measurement. For population work retain the signed measurements
from **all** spectra. Selecting detections alone distorts the distribution.

### Consistency of measured fluxes and upper limits

In a stellar fit a row of status `limit` supplies the **one-sigma flux
depth**. The actual non-detection threshold is `n_sigma_limit * limit`,
with a default multiplier of three. Keep a measured signed flux as an
`ok` row, even when it is negative. A masked pixel, missing observation,
unknown coverage or failed match supplies no limit.

`chi2_min` and `chi2_p` describe the measured fluxes. When limits are
present the additional `chi2_censored_min` tests whether the measured and
unreported fluxes could come from a common template. Each missing flux is
allowed to take any value up to its threshold. Its smallest possible
chi-square contribution at nonnegative amplitude A is

```text
max(A * template_flux / limit - n_sigma_limit, 0)^2
```

The code re-optimizes A for the sum, considers every stellar template and
retains the smallest discrepancy. `chi2_censored_p_bound` uses the full
number of measurements plus non-detections as the degrees of freedom.
Under a true template in the grid, Gaussian measurement errors of known
covariance, independent limit errors and fixed coverage, the minimized
discrepancy is bounded above by the sum of the true squared standardized
errors. The resulting tail diagnostic is conservative over repeated full
experiments. Conditional guarantees after selecting a particular detection
pattern do not follow. Check aperture consistency, catalogue completeness
and the meaning of the reported depth.

A joint tail bound below 10⁻⁶ makes the fit bad. Below 10⁻³ the fit needs
review. `chi2_censored_delta` is the increase in minimum discrepancy when
the limits are added. It has no assumed chi-square distribution. For a
mixture the two minima are each taken over all component grids. A limit
warning for a particular grid requires crossing the corresponding threshold
when both minima are evaluated with the full number of bands. A poor fit
to the measured fluxes alone retains its own `chi2_high` warning.
`limit_excess_best` gives the positive discrepancy in sigma for each
limit at the posterior mode. A bad mode alone does not establish that all
templates fail. This check leaves the statistical posterior calculation
unchanged. The independent dust-emission term and absorption indices are
outside the check.

### Which limit needs review?

```python
from sncandler import hostsed

report = hostsed.check_limits(phot, z_hel, z_cmb, prob_min=0.001)
review = report.loc[report.suspect | report.status.ne("ok")]
```

This optional diagnostic withholds each selected upper limit in turn,
including dependent colours and checks. A row with `status="ok"` reports
the probability of an independent Gaussian measurement below `threshold`
in microJy. The noise standard deviation is the one-sigma depth `limit`.
The calculation integrates over the final template weights and the same
conditional amplitude law as the stellar draws, including replacement of
nonpositive draws by their conditional mean. The `predicted` column is
the mode template's flux. It is distinct from the integrated probability.

`suspect` means the probability was below `prob_min`. A bad refit, unresolved
normalization, invalid depth, unsupported wavelength or unavailable prediction
gives no probability and no decision. Inspect `grade_logm` and `flags` even
for successful predictions. These probabilities depend on the fitted model,
prior, any effective-sample-size adjustment and reported noise. They do not
include unknown calibration or blending errors. Multiple limits can share a
failure. The diagnostic does not change the input table or drop flagged rows.

To request a single prediction, call `fit` with `predict_bands=["decam_i"]`
and a unique valid limit row for that band. The result then includes
`p_nondetection["decam_i"]`. The held depth enters only this prediction,
never the stellar likelihood. A prior or redshift mixture uses the component
probabilities with the same mixture weights as the fitted posterior.

### How much do the stellar fluxes alone constrain the mass?

```python
fit = hostsed.fit(phot, z_hel, z_cmb, flux_confidence=0.95)
region = fit["mass_region"]
if fit["grade_logm"] != "bad" and region["status"] == "finite":
    print(region["logm_min"], region["logm_max"])
```

At one fixed distance the optional calculation keeps every template and
nonnegative amplitude for which the squared whitened flux residual is at
most `chi2_max`. The cutoff is the requested quantile with one degree of
freedom per measured stellar flux or fitted stellar limit. The calculation
allows any hidden measured flux below its observed limit. For each
template the resulting discrepancy is convex and piecewise quadratic in
amplitude. The code solves its inequality in each piece and reports the
outer endpoints of the union in log₁₀ living solar masses. Gaps are
possible. A mixture of priors includes both libraries regardless of
their relative posterior weights.

| `status` | Meaning |
|---|---|
| `finite` | Both `logm_min` and `logm_max` are finite |
| `includes_zero` | Zero light is compatible and only the upper endpoint has a logarithm |
| `zero_only` | Only zero light passes at this cutoff |
| `unbounded` | At least one compatible template allows arbitrarily large masses |
| `empty` | No supplied shape and scale pass |
| `unavailable` | The calculation could not be performed reliably |

A missing endpoint is `None`. `n_feasible` counts compatible shapes among
`n_templates`, including any repeated grid entries. This count is not a
posterior weight. No likelihood weights, independent dust-emission data
or spectral indices enter. Rejected inputs remain rejected. Report the
status even if there is no positive-amplitude posterior.

The Gaussian coverage argument requires a true shape on a fixed grid,
a fixed covered band set, known covariance for measured fluxes, independent
limit errors and exact distance. At the true shape and amplitude, the
full measurement residual has a chi-square distribution. Hiding a flux
below threshold can only enlarge this confidence set. The outer envelope
can be wide and has at least the requested coverage under these assumptions.
Conditioning on detections, fitting a grid chosen from the same data,
missing shapes, distance errors, aperture losses and calibration errors
can invalidate this interpretation. Use the envelope for sensitivity
checks alongside posterior probabilities and quality flags. The calculation
does not change grades, the fitted posterior or the draw stream.
`fit_pz` rejects this option because one distance cannot represent the
redshift mixture. For a redshift sensitivity check rerun at fixed nodes.

### Fractional circular aperture areas

`hostspec.circle_weights` and `measure.aperture_weights` integrate the area
of the disc inside each square pixel. Coordinates refer to pixel centres,
starting at zero. This removes the dependence on a fixed subpixel lattice.
Local colours use the whole finite smoothing kernel. Geometric accuracy on
a pixel assumes uniform intensity inside that pixel and cannot undo the
instrument's resolution or distinguish two unresolved sources.

To reproduce the old IFU aperture approximation, pass `ss=10` for radii
below 15 pixels, `ss=6` below 40 and `ss=4` otherwise to `circle_weights`.
Such sampled coverage fractions may exceed one. Keep the default for
geometric checks. Recompute old local measurements when comparing methods.

### Aperture coverage of an IFU spectrum

After `hostspec.extract_aperture`, `t.attrs["coverage_geometric"]` gives
the fraction of the aperture inside the cube before smoothing.
`t.attrs["coverage"]` refers to the aperture after the requested Gaussian
matching operation. Convolve the whole aperture first, then crop its
weights to the image. This accounts for light lost across an edge and
for flux from outside the nominal aperture that enters the sum.
`psf_sigma_arcsec` specifies the width of the additional Gaussian.

`t["completeness"]` is the fraction of **in-frame** aperture weight left
at each wavelength after invalid and masked spatial samples are excluded.
`t["fraction_retained"]` multiplies it by the effective spatial coverage.
No missing flux is filled or renormalized. The inverse variance is zero
where completeness is below 0.95. Keep checking spatial coverage separately
at 0.99. Check the astrometric registration before interpreting site light.

### Small and elongated elliptical apertures

Use `imphot.ellipse_weights(shape, x, y, a, q, theta, sub=None)` to compute
fractional pixel areas using the actual ellipse, including axes smaller
than a pixel. Give the semi-major axis in pixels and the position angle
in radians counterclockwise from +x. Use the pixel frame for all three
shape parameters. The exact path requires 0 < q ≤ 1 and uses the stated
axis ratio even below 0.05. Zero radius gives an empty aperture.
Use `sub=None` in `imphot.curve_of_growth` for the same definition at
each radius. Masked and non-finite pixels there contribute no flux.

An integer `sub` (default 5) retains the earlier sampled method, including
the axis ratio floor of 0.05. It can miss thin or tiny apertures entirely.
For long growth curves integer sampling shares work across all radii.
Choose the method explicitly when comparing measurements. Exact areas
do not account for structure within each pixel or deblend neighbours.

### Non-square and tilted IFU pixels

Give the ICRS site coordinates in degrees. For a celestial WCS the
[Astropy high-level interface](https://docs.astropy.org/en/stable/wcs/wcsapi.html)
accounts for the native sky frame and axis order. A symmetric step about
the site estimates the local transformation into angular offsets, including
the local distortion. `pixel_area_arcsec2` is its absolute determinant.
A simple linear adapter with `all_world2pix` and `pixel_scale_matrix`
must use degrees and supply axes in RA, Dec order.

A sky circle becomes an ellipse on a rectangular or skew grid. Smoothing
matches both angular second moments and the cross term of an isotropic
Gaussian on that grid. An unattainable moment match raises an error.
This is a local approximation. Require the scale and orientation to vary
negligibly over the aperture and PSF. An undersampled kernel with matching
moments does not recover the original shape of an unresolved source.
Use integrated flux per spatial pixel. A surface brightness map first
requires the appropriate pixel solid angle.

For strongly tilted pixels a sky neighbour may be several rows or
columns away. If the original rectangular smoothing stencil cannot
achieve the specified angular covariance, the solver retries in a
shorter basis of integer steps. Every weight still refers to an actual
pixel of the same cube. The alternate dense stencil is bounded at
4,194,304 elements. If the fit cannot be represented or solved, review
the WCS and resolution before extracting a matched spectrum.

### Support for IFU registration

`starpop.register_cube` uses the finite channels inside the requested
band. A mask, or nonpositive or invalid variance where supplied, excludes
a channel at that spatial pixel. At least half of the in-band channels
must remain. The reference may be a masked image and WCS pair.
`hostspectra.site` also applies the Legacy Surveys inverse variance mask.
Smoothing and interpolation divide by the valid pixel weights.

After alignment inspect `n_cube`, `n_overlap` and `frac_overlap`. The
default `min_overlap=.5` requires at least half the usable cube spaxels
and at least 50 spaxels in common with the reference. This is a support
check, not a probability of correct identification. Set a different
`min_overlap` explicitly for a known partial pointing. No qualifying
comparison or a featureless image gives a missing correlation. A rejected
alignment leaves the archive WCS in use. Inspect the centre, field edges
and nearby sources before using the site spectrum.

New registrations store `dx_pix` and `dy_pix`. Subtract these from
the location predicted by the archive WCS. `dx_as` and `dy_as` are the
components in arcseconds along the local image axes, which need not be
perpendicular. `shift_as` includes the angle between them. Existing
records without pixel shifts still use their original area-equivalent
pixel scale. A linear approximation for the two undistorted sky grids
must agree with the full transformation within 10⁻⁶ pixel on a 5 by 5
grid spanning the search, otherwise registration uses the full transform.
The Gaussian smoothing scale is evaluated near the centre of each image.

### Spatial covariance from MaNGA DR17 cubes

For a MaNGA LOGCUBE with the four DRP correlation tables use

```python
cube = hostspec.read_cube(path, "MaNGA")
try:
    t = hostspec.extract_aperture(cube, ra, dec, 1.5, covariance="drp")
finally:
    cube["hdul"].close()
```

The same `covariance="drp"` option is available in
`starpop.site_spectrum` and `hostspectra.site`. See the
[SDSS DR17 covariance and indexing guide](https://www.sdss4.org/dr17/manga/manga-data/working-with-manga-data/).
The default `"approx"` retains the scalar Law et al. prescription
for MaNGA. For MUSE and CALIFA the default uses the diagonal only.

In DRP mode, at each observed wavelength form the vector of the actual
aperture weights times the standard deviation, with invalid pixels set
to zero. Compute its quadratic form with the spatial correlation matrix.
Interpolate linearly in wavelength between the g, r, i, z correlation
tables, using that wavelength's own spaxel variances. The value beyond
either end is the adjacent anchor, flagged by `covariance_edge`. The
returned fluxes and spatial coverage are unchanged. This handles spatial
noise only. It does not model wavelength correlations, calibration,
intrinsic scatter or PSF errors.

Check `covariance_supported`, `completeness`, the geometric and effective
coverage, and the inverse variance at the wavelengths used. A missing
diagonal for a contributing pixel means no support for that channel and
zero inverse variance. Entirely missing or inconsistent tables raise an
error. No scalar approximation is substituted. The `cov_factor` **column**
is the standard-deviation multiplier relative to independent pixels at
each wavelength. The scalar attribute is `None`. Do not add another
`cov_factor`. The high-level site rows record `spatial_covariance`,
`n_missing_spatial_covariance` among otherwise sufficiently complete
channels, and `n_edge_spatial_covariance` over all wavelengths.

### Upper limits and transferred colours

A total inferred by multiplying an SDSS model colour by another
survey's measured anchor shares noise with that anchor and the SDSS
denominator. Keep its signed flux, uncertainty and transfer metadata.
Do not turn that row into a `status="limit"` depth or use it as an
independent non-detection in `check_limits`. If the anchor is only an
upper limit, rebuild the photometry without the dependent colour. A
native survey limit remains eligible when it represents an independent
depth in the modelled band and aperture.

### Integrating through a photometric upper limit

```python
summary = hostsed.fit(phot, z_hel, z_cmb, thresholds=(10.,),
                      amplitude_bounds=(6., 13.))
check = summary["amplitude_check"]
if check["status"] == "finite":
    with_limits = check["log"]["joint"]["p_above"][10.]
    measured_alone = check["log"]["measured"]["p_above"][10.]
```

Specify the lower and upper log₁₀ living mass in solar units. The numbers
above illustrate a sensitivity test. Choose the bounds for the population
and repeat with other plausible bounds. This check may cost substantially
more than a fit. It leaves all usual estimates, draws and flags alone.

The two entries `log` and `linear` use a uniform prior in log mass or
mass over the **same finite range**. Each equally weights the supplied
stellar grid nodes before applying the likelihood. The `joint` case
multiplies the measured Gaussian likelihood at each trial mass by the
probability of every independent non-detection at that mass. The
`measured` case drops those factors and keeps the same signed fluxes.
Both report the mean and standard deviation of log mass and the
probabilities above the requested cutoffs. `log_p_limits` is the natural
log probability of the recorded non-detections given the measured data
under that mass prior. See [Sawicki 2012](https://arxiv.org/pdf/1210.0285)
for the censored likelihood. The check can include shapes with a
nonpositive best signed normalization.

For a finite result, `n_models` counts all stellar shapes.
`models_measured` and `models_joint` count the shapes retained for
quadrature after separate likelihood bounds for each case. Before any
quadrature, the combined omitted weight in each case is bounded by
exp(−32) of the integral for either prior. This is a bound on this
screening step alone. It does not certify the quadrature error or the
accuracy of the model. The two counts can differ even with identical
priors. Shapes disfavoured by measured fluxes alone can be important
after including limits.

Integration compares two Gauss rules on intervals split at each cutoff.
An upper bound on the contribution of each template triggers further
subdivision around narrow peaks. Convergence is a numerical check. An
`unresolved` or `unavailable` result supplies no probabilities.
For `separate_grids` inspect `flat` and `optical` individually. Their
template sets can differ. No averaging across them is implied.

The calculation is conditional on the stellar templates, measured
covariance, supplied depth convention, fixed redshift, distance and
nominal flux scale. It omits demographic, metallicity and dust
reweighting, additional infrared and spectral-index constraints,
the minimum effective model count adjustment, and systematic errors.
The shape grid and dust law themselves still matter. A difference from
the standard result can reflect any of these choices. Use the two
entries under **one** mass prior to isolate the likelihood contribution
from the upper limits. A finite integral cannot validate a bad fit or
turn weak photometry into a hard mass class.

### Signed stellar fluxes with correlated errors

Use `flux_cov` when you have an external estimate of the **total**
measurement covariance. The following round trip sends the same
matrix that the fitter normally constructs for an assembled table.

```python
import pandas as pd

t = phot.table
det = t[t.fit & t.status.eq("ok")]
cov = pd.DataFrame(hostsed.flux_covariance(det), index=det.band, columns=det.band)
summary = hostsed.fit(phot, z_hel, z_cmb, ir="off", flux_cov=cov)
```

Supply a symmetric positive definite DataFrame in squared microJy.
Use band names on both axes. Order does not matter. Each diagonal
entry must match the corresponding `err_total` squared. Include all
measured stellar bands used for fitting. A larger set of measured
bands is allowed when fitting subsets. The fit takes the principal
submatrix for the bands it uses. A non-detection with a published
depth uses a separate one-sided likelihood and cannot appear in this
matrix. A signed flux consistent with zero belongs in the matrix if
it has a valid error and `status="ok"`.

This replaces the entire automatic covariance. Include any shared
errors of transferred colours and the quoted band floors exactly once.
If adding a known noise source, update the diagonal **and** the errors
in a copy of the input table. Avoid counting a common normalization
uncertainty again in `mass_norm_logsd`. Check separately that the IR
dust and index likelihoods can be treated as independent. Keep the
supplied matrix with the photometry and the settings. The input table
hash alone cannot identify a separate matrix. For a completed fit,
`flux_cov_order` and `flux_cov` record the block used in the likelihood.
`flux_cov_source="supplied"` marks an external matrix.

An off-diagonal error changes the uncertainty of a colour and the
relative weight of different bands. It can affect fit quality even
when the per-band errors are unchanged. A per-band residual divided
by its own marginal error still does not test independence.

### Stellar band averages and filter support

The stellar grid averages fν with weight R(λ) dλ/λ for a photon
response R. It uses both the redshifted stellar nodes and the retained
filter nodes. Between them it interpolates fν and throughput linearly
in observed wavelength. This preserves a constant fν even in a band
narrower than one template pixel. A filter must fit inside the
redshifted template grid, including any rising and falling segments
next to zero throughput. Extra exterior zeros do not count. A fit at
several redshifts needs coverage at the extremes of the retained
distribution before redshift compression. Look for `outside_grid`.

For `hostsed.add_band`, supply finite positive wavelengths in increasing
order and a non-negative photon response. Include measured edges and
use the correct unit. The existing relative response threshold of
0.001 applies before interpolation. The reported pivot now uses the
same piecewise-linear curve. The stored BC03 grid has R ≈ 200 and
puts nebular lines into individual pixels. Accurate integration alone
cannot resolve a narrow feature or provide a reliable line flux
through a sharp edge. Check such applications at higher spectral
resolution. Rerun stellar fits and rest-frame r luminosities when
comparing with earlier versions. W3 and W4 retain their separate
infrared treatment.

### Choosing between measurements in joined tables

Start with one suitable measurement per band. When an input table has
alternative rows and the default selection uses its `fit` switches,
a single enabled measurement or upper limit takes precedence over
disabled alternatives for that band. Selection happens before shared
colour metadata, covariance, infrared constraints, held-out predictions
and redshift refits are interpreted. A nonfinite active measurement
can be dropped and flagged. It does not activate the fallback. A lone
auxiliary measurement such as W3 or W4 can still be used by the infrared
model. Use `ir="off"` to exclude that constraint.

An explicit `bands` list selects by name regardless of the switches.
Remove ambiguous alternatives before providing it. Multiple active
measurements or multiple unresolved measurements of a requested check
band raise an error. The optical colour mass check uses the stellar
detections entering that fit. Retain the original input table for
audit and select one row per band before `photometry_hash`. Changes to
the choices can also change fit grades.

### Optional projected stellar library

`sedgrids.build_projected` builds a separate, experimental photometry
grid from the same four verified Bagpipes 1.3.6 inputs. The living
mass convention, IMF, age bins and metallicities are unchanged. The
default `hostsed.grid()` continues to use its R=200 library. To try the
alternative at fixed input photometry and measured redshifts, build it
once on a machine with the raw data and pass the returned path to
`projected_grid`.

```python
from sncandler import hostsed, sedgrids

path = sedgrids.build_projected(
    "host-models",
    wheel="bagpipes-1.3.6-py2.py3-none-any.whl",
    resolution=400,
)
model = hostsed.projected_grid(path, gas="sdss")
out = hostsed.fit(photometry, z_hel, z_cmb, g=model)
print(out["stellar_grid"], out["grade_logm"])
```

Omit `wheel` for locally installed grids. With `download=True`, a
missing verified installation allows a 248 MB wheel download if the
environment permits it. Reuse the resulting NPZ by path. Choose 400
for the first test or 800 for a finer comparison. The build writes a
resolution-specific filename in the given directory. A repeat build
replaces that file. Keep the templates outside the repository, along
with your other local scientific data. Check the source licences
before sharing any model files.

The continuum uses integrals against linear basis functions on the
output wavelength grid. Each line retains its integrated power and
rest wavelength, with two nearby points to support numerical photon
integration. The spacing of these extra points is artificial. Do not
read it as line broadening or use these spectra as resolved
spectroscopy. Bolometric integration uses nonuniform cell widths.
Check `out["stellar_grid"]` for the actual sampling version. Keep the
choice of gas scaling and any empirical calibrations under review,
especially for gas-rich populations and bands with sharp edges.
Improved numerical convergence alone does not establish that a
different physical mass is more accurate.

## Reviewing hosts on images

Use `hostreview` to inspect a proposed host before assigning a spectrum
or measuring its mass. It runs offline. Keep the original catalogue
decision and the image findings together. The review cannot assign a
host, change its probability, or find an object missing from the list.

### Inputs and example

Start with a `HostDecision` called `decision` with a selected host. Use a
local cutout `cut` with the keys returned by `imphot.legacy_cutout` or the
equivalent from your own data. Supply co-registered images in linear
flux units, inverse variances in the matching units, an Astropy celestial
WCS, band names and the transient position `xy` in zero-based pixels.
Arrays have shape `(band, y, x)`. Use a Boolean bad-pixel mask, shared
or per band. Include saturation, diffraction spikes and outliers. The
cutout must have sky around the edges and room for the reflected centres.
Use each filter once. Names that differ only in case or surrounding
spaces count as duplicates. Qualify distinct filters by instrument
if needed. A stored `cut["mask"]` and the extra mask passed to
`review_cutout` both exclude pixels. A masked `transient_free` flag
keeps the transient hidden in that band.

```python
from sncandler import hostreview

# Example for g, r, z in this order. Use the measured PSF FWHM in
# output pixels and the actual epoch information for your images.
seeing = [4.5, 4.1, 3.9]
clean = [True, True, False]
r = hostreview.review_cutout(cut, decision, fwhm=seeing,
                            transient_free=clean, mask=bad)
for pair in r.pairs:
    print(r.candidate_radec[pair.index], pair.relation, pair.bands)
for plane in r.planes:
    print(plane.band, plane.cores, plane.site_links)

if r.pairs:
    import matplotlib.pyplot as plt
    fig = hostreview.plot_pair(cut["image"][1], cut["ivar"][1],
                               r.candidate_xy[:2], sn_xy=r.sn_xy,
                               fwhm=seeing[1], transient_free=clean[1],
                               mask=bad[1] if bad.ndim == 3 else bad)
    fig.savefig("review.png", dpi=140)
    plt.close(fig)
```

Use `review(image, ivar, candidates, sn_xy=xy, fwhm=widths, bands=bands)`
for centres you supply in pixels. Candidate zero is A, the selection.
Each comparison tests A against one alternative B. The WCS adapter uses
the runner-up, rival and remaining candidates, skipping repeated positions,
up to `max_others=3`. No alternatives gives an empty `pairs` tuple.
Use a two-dimensional image to inspect just one filter. Plotting requires
the optional plots extra.

### Reading the evidence

* Prefer pre-event templates. Set `transient_free=True` only with evidence
  that the event is absent. Unknown epochs mask the central two seeing
  widths around the explosion, including the start of every site path.
  Supply a larger mask for extended artefacts. Consistency across filters
  cannot establish persistence across epochs. Compare epochs separately.
* Each plane subtracts the outer-border median and smooths with a Gaussian
  at the supplied seeing. Inverse variance propagates through the kernel.
  Excess scatter on the smoothed border inflates the noise estimate.
  Sky gradients, crowded fields, resampling and large galaxies reaching
  the edge can bias these diagnostics. Recheck on a larger frame.
* A core needs central signal at least 6, a drop of 3 noise units to
  the median of 12 probes one FWHM away and a fall in at least 10 directions.
  A drop at least 60% of that at two FWHM suggests a compact peak. These
  are heuristics. An unresolved galaxy, bright knot and star can look alike.
  A shallow or off-centre core can escape detection.
* Check the signed residual at B after rotating the image 180 degrees
  around A and subtracting, then swap the roles. A symmetric disk can
  disappear while a companion survives. Spiral arms, dust, inaccurate
  centring and other sources can also produce residuals. In the figure
  red is positive and blue is negative. The first panel shows smoothed
  light. Grey indicates unsupported pixels.
* A `bridge` follows the straight line between centres. `site_links` run
  from the explosion to each candidate. A floor of at least 3 noise
  units gives `light`, below 1 gives `gap`. A masked sample gives
  `missing`. The depth below the fainter endpoint is `drop`. Even solid
  light along the path can come from overlapping unrelated galaxies.

The summary requires agreement in at least two filters. Inspect
`planes[i].pairs` to see the individual measurements.

| Finding | Interpretation and follow-up |
|---|---|
| `two_peaks` | Two resolved maxima, a valley and two surviving reflected residuals. Keep both candidates and compare independent spectra. |
| `selected_on_wing`, `alternate_on_wing` | One position lies on continuous light with no detected peak and little symmetric-subtraction residual. Check for a split catalogue source. A peak in another filter vetoes this finding. |
| `selected_compact`, `alternate_compact` | A compact peak persists against a resolved neighbour. Check astrometry, colour, deeper images and other epochs. |
| `unresolved` | Centres are closer than twice the seeing. Seek sharper data. |
| `conflict`, `inconclusive` | Evidence disagrees or is insufficient. Check coverage and the individual filters. |

None of the noise ratios is a calibrated likelihood. The same imaging
may have supplied the catalogue. Do not count the review as another
independent vote or transfer a redshift because two sources share light.

## Joint fits on reference images

Use this optional check when two catalogue centres share light or the
outburst might be present in the coadd. It runs offline and leaves the
input decision, class, probabilities and photometry intact.

### Reference and spectra

Supply a list of local cutouts as above. For each add `fwhm` in pixels,
`mjd_start` and `mjd_end` covering **all** exposures, scalar or per band,
an optional Boolean `mask` and optional measured `psfs` (one centred odd
2D stamp per band at the output sampling). Provide each cutout's own
WCS and transient pixel position `xy`. The ordinary viewer cutout alone
does not supply dates. Use the complete exposure metadata. Set
`before_mjd` earlier than the earliest plausible transient light.
The discovery date alone may include the rising transient.

The full span must end strictly before that cutoff. Missing, partial
or suspect metadata should be marked with a missing date. The routine
chooses one layer with the most pre-event filters covering the site,
taking the first on a tie. It masks two FWHM around the transient in
all other filters. Mask larger artefacts and sources away from the
supplied candidates yourself. Overlapping releases never count twice.

```python
from sncandler import hosts, hostscene

# decision is a HostDecision, frames contains local calibrated cutouts.
# Use only a directly measured SN spectrum for this origin.
sn = hostscene.Redshift(z_sn, sigma_sn, origin="sn_spectrum")
zcat = hosts.SpecZ(galaxy_spectra)
scene = hostscene.fit_cutouts(frames, decision, before_mjd=safe_cutoff,
                              spectra=zcat, redshift=sn)
print(scene.reference_index, scene.reason, scene.spectral_index, scene.proposed_index)
for comparison in scene.pairs:
    print(scene.candidate_radec[comparison.index], comparison.bands,
          comparison.extended_bands)
```

Omit both spectral arguments for an image-only review. Use heliocentric
redshifts throughout. The spectrum table needs `ra`, `dec`, `src` (DESI
or SDSS), `spectype` (GALAXY), `z`, `z_err` and preferably the native
quality and primary flags, `rank` and `pedigree`. Supply only quality-checked
primary spectra from independent galaxy pointings. `SpecZ` assumes an
independent spectrum when pedigree is omitted. Do not put redshifts
inferred from the transient, other candidate positions or photometric
estimates in this table.

A fibre must be within 1 arcsec of the centre and beyond 1.5 arcsec of
every other supplied centre. A shared fibre, conflicting redshifts or
an unreliable uncertainty prevent arbitration. The SN redshift must be
from its own spectrum with a positive quoted error up to 0.02. Direct
galaxy errors must be positive and at most 0.001. The check uses
`hosts.redshift_state` with the two errors in quadrature. Even then,
a coincident galaxy can be unrelated to the event.

### Interpreting the fit

For arrays use `hostscene.fit` with the inputs of `hostreview.review`.
Give pixel positions for up to eight candidates. The cutout adapter
uses the same ordering as the visual review. It can consider up to
seven alternatives with `max_others=7`. Include every plausible nearby
centre before using a suggestion.

A joint nonnegative fit at fixed centres uses a point template and
three circular Gaussian components broadened by the PSF, with free
amplitudes in each filter and an unconstrained tilted sky. Without a
measured PSF it assumes a Moffat profile with beta 3.5. The fit retains
signed image pixels. An empirical sky noise factor and a 3% modelling
floor limit the influence of bright cores. Removing each source and
refitting its neighbours measures its contribution. A second comparison
restricts that source to a point. The centre must stand above a surrounding
annulus in the neighbour-subtracted pixels. Missing cores and pairs
within 1.35 seeing widths lack separate measurements.

* `pair.detected` needs both centres supported together in two filters.
  `pair.both_extended` also requires improvement over the PSF for both.
  Extension depends on the supplied PSF. Even two extended components
  may be knots in one galaxy. Check the residual plots in `hostreview`.
* `scene.light_index` is a lead where the same detected component
  provides at least 85% of the estimated light at the site in at least
  two clean filters, without an opposing dominant component. Use
  `scene.planes` to check each filter. Missing local fractions remain NaN.
* `scene.spectral_index` reports the unique spectroscopic match before
  checking images. It stays available even if the reference image is
  missing a core. Shared redshifts or unmeasured alternatives give no lead.
* `scene.proposed_index` requires exactly one compatible spectrum, every
  rival spectroscopically inconsistent and support in two clean images.
  A conflicting light measurement vetoes the suggestion. Zero retains
  the original candidate, a positive index points to a rival, and
  `None` means abstention. Read `scene.spectra` and `scene.reason` before
  acting. There is no automatic reassignment.
* The fixed basis can miss shifted, asymmetric or very diffuse objects.
  Blended stars can need a broader template and structured light in one
  galaxy can mimic a companion. Inspect stellar astrometry and compare
  the neighbouring sources on the original pixels before merging or splitting.
  It cannot discover an absent candidate. These gains are uncalibrated
  diagnostics. For signed photometry with specified profiles use
  `forced.solve` separately from host review.

## Ranking local candidates

If the catalogue choice is doubtful or a centre might be missing from the
short list, try the opt-in position-only ranker. Supply one Legacy Surveys
Tractor layer covering at least 60 arcsec around the event. Keep every row
including compact, blended and low-weight sources. No service is contacted.

```python
from sncandler import hostrank, hostscene

# ra and dec are the transient coordinates in degrees.
r = hostrank.from_tractor(ra, dec, tractor)
print(r.original, r.choice, r.reason, r.provisional)
for p in r.ranked:
    print(p.source_id, p.position, p.kind, p.sep_arcsec, p.dlr, p.score)

# Optional image check with dated local cutouts from the preceding section.
if r.positions:
    scene = hostscene.fit_cutouts(frames, r, before_mjd=safe_cutoff)
    print(scene.candidate_radec, scene.reason)
```

If you already have a position-only `decision` and its complete
`candidates` table from `hosts.candidates_from_tractor`, use
`hostrank.rank(ra, dec, candidates, decision)`. Keep additional stellar
vetoes on the candidate table. Use the same positions and survey layer as
the original decision. The routine does not edit the table or decision.

- `ranked` gives the raw order. `choice` is the guarded first position in
  `positions`, or None. This list contains at most four distinct centres,
  keeping the original within the list even if a different one comes first.
  The image adapters keep this order. They check the event position
  against the WCS of each cutout to within half a pixel. Index zero then refers to the new first position. Use the returned
  coordinates when interpreting an image or spectrum.
- `changed` marks a preference for an alternative to an existing choice.
  `provisional` means the catalogue made no choice. Inspect provisional
  leads separately, especially if other catalogues were unavailable.
  Scores, score differences and provisional leads carry no calibrated
  probabilities. Check the image and verify the correct fibre before
  deriving physical properties. Never transfer the old host's grade,
  spectrum, fluxes, mass or probability to the new coordinates.
- The ranking uses angular distance, fitted size, softened elliptical
  offset, relative projected neighbour contamination, profile type
  and dereddened r flux (including the documented fallback proxy).
  It uses no transient photometry, redshift, event identifier or
  cosmological distance. Position-only ranking has no way to settle a
  line-of-sight projection. The brightness term can favour a massive
  neighbour over a faint host. Check for selection bias before using
  this in a population analysis.

### Limits of a positional choice

The ranker keeps eligible positive-flux profiles within 60 arcsec,
requiring either at most 12 light radii or a separation at most 10 arcsec.
It also requires a softened radius at most 12. The minor axis is floored
at 0.2 of the major axis and both axes are broadened in quadrature by
0.5 arcsec for this last measurement. Known stars and unfitted Gaia entries
are excluded. Point-like profiles can appear for inspection.

A new lead must be extended in the catalogue, have a measured blend
ratio from zero to one and be within six softened radii (five for a
provisional lead). A tied leader cannot win. An existing centre can be
displaced only when it is measured, fair or doubtful and the raw score
advantage exceeds ln(4). Firm assignments, additional voter families,
redshift evidence and review flags other than a point-source warning
protect the existing choice. This is a separate review result. The
ordinary host finder and its probability model are unchanged.

The fixed coefficients in `hostrank._ordered` were fitted by conditional
logistic regression on positional associations in
[YSE DR1](https://zenodo.org/records/7317476) and development tiles of
[THEx DR1](https://zenodo.org/records/5568962). Each training field
supplied the closest eligible centre within 1.5 arcsec of the
published host. The fit minimized summed negative log likelihood plus
twice the coefficient sum of squares. Profile terms and the score margin
were chosen on separate tiles. Catalogue positions are imperfect labels
and may share imaging with the inputs. This model has not been calibrated
for other image catalogues or for automatic replacement in a combined
spectroscopic search.

## Light from a bright neighbour

When a small source lies on the light of a brighter galaxy, inspect what
survives a half-turn of the image about the bright centre. The smooth
part of a symmetric galaxy cancels. A weak peak on only one side can
remain. A tidal feature, uneven dust absorption, a centring error or an asymmetric
PSF can also produce a peak.

### Search with one known centre

Use small calibrated cutouts registered onto the same grid. Each plane
must represent a different filter, with a linear intensity image, an
inverse variance array and a measured PSF FWHM in output pixels. Use a
Boolean mask for bad pixels, saturation and image artifacts. Coordinates
are zero-based (x, y). The search needs no position for the faint object.

```python
from sncandler import hostcontrast

# Set safe_cutoff to the earliest plausible onset in MJD, or None.
# bright_xy is the bright centre on this grid. The radius is in pixels.
peaks = hostcontrast.peaks_cutout(frame, bright_xy, radius=45.0,
                                  before_mjd=safe_cutoff)
for peak in peaks:
    print(peak.method, peak.bands, frame["wcs"].pixel_to_world(*peak.xy))
```

The default excludes two FWHM around the transient in every band, before
sky estimation or smoothing. To see a faint source at the event site,
supply `frame["mjd_start"]` and `frame["mjd_end"]` for **all** contributing
exposures, as a scalar span or one span per filter. Only a complete span
ending strictly before the cutoff lifts the mask for that band. A
discovery date can be too late. Missing or inverted dates keep the mask.
The bad-pixel mask still applies. A peak needs support in at least two
different filters.

For arrays, use `hostcontrast.peaks` and set `transient_free` to a Boolean or
one Boolean per filter only when the clean bands have been verified. Include
sky beyond the search region and allow room for the reflected region.
A masked centre can hide a real compact host. Each axis must span at
least eight FWHM. Use at least two filters for any suggestion.

The direct search and the reflection search each require a local
maximum outside 1.3 FWHM with signal at least six and a rise of at least
three in empirical noise units. The rise uses opposed samples 1.4 FWHM
from the putative peak. The reflection search also requires positive
light in the original image of at least four noise units. Peaks must
repeat in two filters within 0.65 times the best FWHM. Direct detections
are kept first. `reflected` marks additional detections. The reported
strength is a median local contrast. Correlated pixels and the search
over positions preclude treating it as a formal significance. Check any
new position against deeper imaging, stellar catalogues and spectra
before accepting it as a galaxy.

### Review a doubtful pair

Use the ranking and event position from the same field. Supply complete
exposure spans if available, following [the reference image
instructions](#reference-and-spectra). If the dates or cutoff are missing
the transient mask stays in place. The first two centres are inspected
in their existing order. To compare an arbitrary pair in pixels use
`hostcontrast.compare` with the same inputs as `hostreview.review` and
exactly two positions.

```python
from sncandler import hostrank, hostcontrast

ranking = hostrank.from_tractor(ra, dec, tractor)
lead = hostcontrast.catalogue_lead(ranking)
check = hostcontrast.review_cutout(frame, ranking, before_mjd=safe_cutoff)
print(lead, check.supporting_bands)
print(ranking.choice, check.reason, check.proposed_radec)
for plane in check.planes:
    print(plane.band, plane.transient_free, plane.selected, plane.alternative)
```

- `two_cores` indicates two central excesses surviving reflection subtraction
  in the same two or more filters. Inspect the fibre positions and use
  independent redshifts with [joint fits](#joint-fits-on-reference-images).
  A pair alone cannot establish a physical association.
- A surviving selected core in two filters vetoes a switch. The other
  centre needs light in at least two filters. Inner and outer measurements
  cover half-annuli at 1.4 and 2 FWHM facing away from the transient.
  Missing measurements are NaN.
- `alternative_light` alone is insufficient to suggest a switch. A proposal
  requires an unchanged, doubtful position-only selection. The second
  position must be the unique raw leader, extended, within six softened
  radii, with measured blend ratio between zero and one and score advantage
  above ln(4). A blending warning allows inspection of the original.
  Other evidence and stellar warnings block proposals.
- For a closer candidate, `nearer_light` requires central or halo
  support or an outer half-annulus above three noise units. For a more
  distant galaxy, `reflected_light` requires support and light extending
  to the reflected event radius above three noise units. The path samples
  a sector across three parallel rays. Each test has to pass in the same
  two or more filters listed in `supporting_bands`. The mask may hide
  a compact source. Never interpret a masked centre as blank sky.

The catalogue lead uses the same position and score requirements before
looking at pixels. Keep these cases on the review list even when the
image is inconclusive. The transient mask can hide the very centre that
needs inspection. The image suggestion is a subset of these leads, so
count each event once. Check separate cores for a possible projection.

No proposal updates a decision, candidate order, host probability,
spectrum, photometry or mass. Neither the score nor the contrast is a
calibrated membership probability. Bright galaxies can be overrepresented
among image-supported alternatives.
