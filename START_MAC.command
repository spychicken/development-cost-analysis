#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
trap 'echo "Setup or launch failed. Check Python 3, internet access and the extracted files. If moved, delete .venv and rerun."; read -r -p "Press Enter to close..." || true' ERR
if [[ ! -f housing_dashboard.py || ! -f requirements.txt ]]; then
  echo "Extract the entire ZIP before running."; exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
if [[ ! -f .venv/arc500_pdf_ready ]]; then
  echo "Installing required libraries (internet required for first setup)..."
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/arc500_pdf_ready
fi
echo "Keep this terminal open while using the dashboard."
.venv/bin/python -m streamlit run housing_dashboard.py --server.address localhost --browser.gatherUsageStats false
