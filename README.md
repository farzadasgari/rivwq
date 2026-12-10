<div align="center">

# rivwq

### Sentinel-2 improves river turbidity and dissolved oxygen estimates beyond in-situ hydraulics, seasonality and water temperature on unseen rivers

[![GitHub stars](https://img.shields.io/github/stars/farzadasgari/rivwq?style=flat-square)](https://github.com/farzadasgari/rivwq/stargazers)
[![GitHub issues](https://img.shields.io/github/issues/farzadasgari/rivwq?style=flat-square)](https://github.com/farzadasgari/rivwq/issues)
[![GitHub license](https://img.shields.io/github/license/farzadasgari/rivwq?style=flat-square)](https://github.com/farzadasgari/rivwq/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24722565.svg)](https://doi.org/10.5281/zenodo.24722565)

</div>

rivwq is an open-source research pipeline that tests how much Sentinel-2 imagery adds to river turbidity and dissolved oxygen estimates, compared with in-situ hydraulics, seasonality and water temperature, on rivers the models have not seen. It matches USGS station records to Sentinel-2 overpasses, builds the features, runs the validation and scoring steps, and produces every figure and table of the paper.
> **Manuscript status:** Under peer review.

## Data

The raw downloads, intermediate tables, model predictions, scoring outputs, checksum lists and the 70 supplementary CSV files are archived on Zenodo:

- Cite all versions: [10.5281/zenodo.24722565](https://doi.org/10.5281/zenodo.24722565)
- The archive is licensed under CC BY 4.0.
- Verify the downloaded files with `sha256sum -c SHA256SUMS.txt`.

## Installation

The project uses Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/farzadasgari/rivwq.git
cd rivwq
uv sync --frozen --extra dev
make check
```

Earth Engine extraction needs a Google Earth Engine account. Copy `.env.example` to `.env`, set `EARTHENGINE_PROJECT`, and run `earthengine authenticate` once. Rerunning from the archived tables on Zenodo does not need an account.

## Notes

- The prefix "prereg" in some tag and file names is an internal naming habit. Nothing was registered with an external registry.
- Natural Earth map files and figure image files are not included in the data archive.

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

## Contact

For any inquiries, please contact:

- khufarzadasgari@gmail.com
- std_farzad.asgari@khu.ac.ir

## Links

### Farzad Asgari

<div align="center">

[![github](https://img.shields.io/badge/GitHub-6e5494?style=for-the-badge&logo=github&logoColor=white)](https://github.com/farzadasgari)
[![Google Scholar Badge](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=fff&style=for-the-badge)](https://scholar.google.com/citations?user=Rhue_kkAAAAJ&hl=en)
[![linkedin](https://custom-icon-badges.demolab.com/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin-white&logoColor=white)](https://www.linkedin.com/in/farzad-asgari)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0008--3800--0408-A6CE39?logo=orcid&logoColor=fff&style=for-the-badge)](https://orcid.org/0009-0008-3800-0408)

</div>

### Seyed Hossein Mohajeri

<div align="center">

[![Google Scholar Badge](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=fff&style=for-the-badge)](https://scholar.google.com/citations?user=E8PFUBEAAAAJ&hl=en)
[![linkedin](https://custom-icon-badges.demolab.com/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin-white&logoColor=white)](https://www.linkedin.com/in/hossein-mohajeri)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8056--293X-A6CE39?logo=orcid&logoColor=fff&style=for-the-badge)](https://orcid.org/0000-0002-8056-293X)

</div>

### Mohammad Reza Nikoo

<div align="center">

[![Google Scholar Badge](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=fff&style=for-the-badge)](https://scholar.google.com/citations?hl=en&user=tbsw9yAAAAAJ)
[![linkedin](https://custom-icon-badges.demolab.com/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin-white&logoColor=white)](https://www.linkedin.com/in/mohammad-reza-nikoo-2a819b55)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--3740--4389-A6CE39?logo=orcid&logoColor=fff&style=for-the-badge)](https://orcid.org/0000-0002-3740-4389)

</div>

### Mojtaba Mehraein

<div align="center">

[![Google Scholar Badge](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=fff&style=for-the-badge)](https://scholar.google.com/citations?user=GwT49LIAAAAJ&hl=en)
[![linkedin](https://custom-icon-badges.demolab.com/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin-white&logoColor=white)](https://ir.linkedin.com/in/mojtaba-mehraein-002a03238)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--2819--253X-A6CE39?logo=orcid&logoColor=fff&style=for-the-badge)](https://orcid.org/0000-0002-2819-253X)

</div>