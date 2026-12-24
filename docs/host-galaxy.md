[Home](../README.md) · [All pages](README.md)

# The host galaxy

```bash
sncandler host "SN 2011fe"                       # by name
sncandler host 190.70387 10.36006 --z 0.0253     # by the supernova's position
sncandler host 190.7050 10.3575 --z 0.0253 --at-host     # the position is the galaxy's own centre
```

You get the galaxy and the probability that it is the host; its stellar mass, star-formation rate, age, size and shape; where the supernova sits in it; and every public spectrum of its centre, measured in one way. A normal galaxy takes 20–90 s, a large nearby one a few minutes because it is measured on images. A repeated run takes seconds.

## Mass, star formation and age have a grade

| Grade | Meaning |
|---|---|
| `ok` | Use it with its error |
| `weak` | Mostly the prior, or two methods disagree. Use it only with its full error |
| `bad` | Left out of its own column. `host_logm` is then empty, and the value and the reason are in `host_logm_rejected` |

Three columns help you to read the numbers:

- `host_logm_scale` says on which scale the mass is: `hostsed` (the fit to the light in all bands) or `taylor11` (the colour of the catalogue row, 0.16 dex lower). `measure.convert_mass` moves one to the other.
- The error of `host_logm` holds the distance: the error of a measured one, or 300 km/s of the galaxy's own motion (0.09 dex at z = 0.01, 0.03 at z = 0.03). The sizes in kpc hold it too.
- `hostspec_flags` ("why flagged" on the card) gives the reasons behind each flagged number from a spectrum.

## Large nearby galaxies

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/gallery/large-galaxy-dark.webp">
  <img alt="M101 inside one ellipse in three bands, and its mass by three routes" src="../assets/gallery/large-galaxy-light.webp" width="560">
</picture>

<sub>Images: GALEX, MAST / STScI; <a href="https://www.legacysurvey.org/acknowledgment/">Legacy Surveys / D. Lang (Perimeter Institute)</a>; <a href="https://www.legacysurvey.org/acknowledgment/">unWISE / NASA/JPL-Caltech / D. Lang (Perimeter Institute)</a></sub>

Survey catalogues cut a large galaxy into pieces, and their numbers for it can be far off. When the galaxy's D25 radius is 20″ or more and its redshift is below 0.05, the tool measures it on the images instead (`bigphot`): one ellipse in every band from the far ultraviolet to WISE, with a measured distance from Cosmicflows-4 where one exists. The WISE images at 12 and 22 μm lose the light of the largest galaxies, so there the z0MGS atlas gives these two bands.

## Options

| Option | What it does |
|---|---|
| `--find` | Only finds the host. Fast: no photometry, fit or spectra |
| `--quick` | Mass from the colour of the catalogue row, size from the catalogue, no spectra. With `--at-host` it reads the nearest catalogue source within 2″ |
| `--full` | Adds a Sérsic fit on the images (`morph`) and pPXF starlight subtraction, where installed |
| `--list hosts.csv --out DIR` | Many hosts; continues where it stopped, and writes `summary.csv` |
| `--out DIR` | Writes the card as `.json` and `.csv`, and a picture; `--theme dark` for a dark one |
| `--json`, `--lang en\|zh` | Machine-readable output; card in English or Chinese |

Use `hostcard.host("SN 2011fe")` from Python. For a table of positions with a documented CMB-frame redshift for distances, run

```bash
sncandler hosts table.csv --out hosts.csv --workers 4 --z-cmb-column z_cmb
```

Keep `z` heliocentric. The distance column is used only when requested. If a requested value is missing, the physical scale and mass proxy are unavailable for that row. From Python use `query.find_hosts(..., z_cmb_column="z_cmb")`. Guard parallel calls with `if __name__ == "__main__":` in a script. Use `--find --json` on a single position to keep the list of services that failed alongside the match.

## How to read the match

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/gallery/find-the-host-dark.webp">
  <img alt="SN 2007af in NGC 5584: 249 catalogue sources, the nearest one, and the host" src="../assets/gallery/find-the-host-light.webp" width="560">
</picture>

<sub>Image: <a href="https://www.legacysurvey.org/acknowledgment/">Legacy Surveys / D. Lang (Perimeter Institute)</a></sub>

| Class | Meaning |
|---|---|
| `firm` | P(host) is at least 0.95 and nothing speaks against it |
| `fair` | P(host) is 0.80–0.95, or a rule caps the class: the best candidate, but less certain |
| `doubtful` | Something needs a human eye: look at the field (`look.montage`) before you use it |
| `no_host` | Every archive answered, and no candidate passed |
| `incomplete` | No host selected, and some archives did not answer. Run it again; this is not "hostless" |

`firm` is still a model's answer. Before you use a host for a distance or for photometry, look at the field and check the redshift.

These flags make a match `doubtful` and remove its probabilities. They are in `review_flags`, on the card in `host_review_flags`:

| Flag | Evidence |
|---|---|
| `blend_dominated` | A neighbour gives more light at this place than the source itself, and there is a brighter extended galaxy. `host_blend` and `alt_blend` hold the flux ratios |
| `offset_vote` | A catalogue redshift belongs to a brighter peak beside the chosen one |
| `competing_centre` | Another centre has a DESI or SDSS spectrum that agrees with the supernova |
| `centre_not_fetched` | The Legacy Surveys did not answer around the centre of a large galaxy near by. Run it again |
| `stellar_overlap` | Gaia sees a star that moves within 1″ of the centre |
| `discordant_spectra`, `z_ambiguous`, `z_inconsistent` | The redshifts at the centre disagree with each other, or with the supernova |
| `point_source` | The candidate looks like a star, or like the supernova itself |

<details>
<summary><b>Details: centres, redshifts and nearby spectra</b></summary>

- Votes within 5″ count for one galaxy, although that circle can hold several sources. A spectrum counts for the chosen centre only within 1.5″ of it. If the chosen source has no spectrum, the matcher also checks the peaks around it.
- The matcher can prefer a nucleus inside the original half-light ellipse when only that centre is supported by both Pan-STARRS and a galaxy spectrum. It then keeps the first candidate as runner-up. If the new centre is beyond the usual d_DLR limit, it must also be brighter and there must be signs of blending. Check such a match yourself.
- The image vote looks at galaxies within 5 light radii of the supernova, inside 60″ (120″ below z = 0.02) and 100 kpc. `image_catalog` names the catalogue that gave the vote. `PS1:ls_gap` means that the Legacy Surveys have a gap here and Pan-STARRS was used.
- `other_light_share` is the light of all other catalogued galaxies at the supernova, weighted by how well their redshifts fit. It lowers P(host), and the reasons name the strongest one.
- With a photometric redshift of the supernova (`z_err` above 0.02), a host spectrum between 0.06 and 3 `z_err` away is `uncertain` in `host_zspec_state`. It neither supports the galaxy nor speaks against it.
- `down` lists what did not answer: `ls_centre` is a request around the centre of a large galaxy, `photo_z` the photometric redshifts. `find_hosts` asks for both again on the next run.
- An empty `host_zspec` means that no spectrum was adopted at the chosen centre. `nearby_spectra` (`host_nearby_spectra` on the card) lists the others within 5″: check the fibre positions before you assign one.
- Only NED redshifts whose flag starts with `S` are [spectroscopic](https://ned.ipac.caltech.edu/Documents/Guides/Database). Tentative (`?`) and supernova-derived (`SSN`) ones are never used as evidence. [GLADE+](https://glade.elte.hu/) distances can support a nearby match, but they are not a host spectrum.

</details>

<details>
<summary><b>Details: long lists and older results</b></summary>

- Duplicate names and the order of the input are kept. A row's own `z` and `z_err` override the options of the command. If a survey name belongs to several TNS events, give the IAU name.
- A row is computed again when its position, redshift, redshift error or options change, or when the version of the package is another. `--refresh` also repeats the host lookups.
- To apply the present rules to saved replies, run `query.decide_tables` on them with their original `zflag` and `f_dL` columns.
- Read `host_source_id`, `alt_source_id` and `ls_id` as text. Some are too long for a floating-point number.

</details>

## How well it works

For 779 supernovae with a published host, 751 got the same galaxy; of the 650 graded `firm`, 643 did. These supernovae were also used to improve the rules, so expect a little less for new ones. Masses of 446 SDSS galaxies agree with GSWLC-X2 to −0.06 dex, with a scatter of 0.09. Samples, failures and all other tests: [VALIDATION.md](VALIDATION.md). Known weak spots: [Limits](limits.md).
