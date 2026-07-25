# Acknowledgments

This project builds on the work of several open-source projects and the
broader federated learning research community:

- [FastAPI](https://fastapi.tiangolo.com/) — the web framework powering the
  platform's API
- [Uvicorn](https://www.uvicorn.org/) — ASGI server
- [scikit-learn](https://scikit-learn.org/) — model training
  (`SGDClassifier`) and reference datasets (breast cancer, wine, digits)
- [NumPy](https://numpy.org/) — numerical operations for aggregation,
  masking, and noise generation
- [Chart.js](https://www.chartjs.org/) — dashboard charts
- [Tabler Icons](https://tabler.io/icons) — dashboard iconography

Thanks to the maintainers and communities behind these tools, and to the
foundational federated learning research this project draws its algorithms
from: Federated Averaging (McMahan et al.), differentially private
stochastic gradient descent (Abadi et al.), and secure aggregation protocols
for federated learning (Bonawitz et al.).
