#!/usr/bin/env zsh
# Moirai (Salesforce's uni2ts package) without its pinned old versions.
#
# uni2ts 2.0.0 asks for PyTorch below 2.5, NumPy 1.26 and SciPy 1.11; installing it normally
# would downgrade all three and break the rest of this project. Its forecasting code runs on
# the current versions, so it and the few small packages it needs are installed without
# their own requirements. Run it inside this project's virtual environment, after
#   pip install -e ".[pretrained]"
# (pip check will list the skipped requirements; that's expected.)
set -euo pipefail

lightning_version=$(python -c "import pytorch_lightning; print(pytorch_lightning.__version__)" 2>/dev/null || echo "2.6.6")

pip install --no-deps \
  uni2ts==2.0.0 \
  gluonts==0.17.0 \
  jaxtyping==0.3.11 \
  wadler_lindig==0.1.8 \
  toolz==0.12.1 \
  "lightning==$lightning_version" \
  hydra-core==1.3.2 \
  omegaconf==2.3.0 \
  antlr4-python3-runtime==4.9.3

python -c "from uni2ts.model.moirai2 import Moirai2Forecast; from uni2ts.model.moirai import MoiraiForecast; print('Moirai is ready.')"
