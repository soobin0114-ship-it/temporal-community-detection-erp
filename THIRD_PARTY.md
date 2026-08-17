# Third-party software

Third-party source bodies are not redistributed in this repository. Install them from
their upstream sources and comply with their licences.

| Component | Version used | Upstream | Notes |
|---|---:|---|---|
| NetworkX | execution environment recorded in `environment/python_requirements.txt` | https://networkx.org/ | Louvain implementation; repository code calls `louvain_communities`. |
| GenLouvain | 2.2.0 | https://github.com/GenLouvain/GenLouvain | Release commit `4d7afc15ec6a8c0a5e979611bb383b58e61afe8a`; upstream licence applies; source body and compiled MEX files are excluded. |
| MATLAB | R2024b | https://www.mathworks.com/products/matlab.html | Required for the Mucha/GenLouvain route; institutional licence required. |
| dynsbm | 0.8 | https://CRAN.R-project.org/package=dynsbm | GPL-3 package; used from R 4.5.0. |
| NumPy, pandas, SciPy, scikit-learn | see environment file | respective Python package indexes | Used for data preparation, metrics, and report assembly. |

The Dunnhumby dataset is obtained separately from the provider. Its files and any
row-level derivatives are excluded from this release.

