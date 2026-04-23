# Operator Training and SOP Repository

A Streamlit dashboard for tracking operator training progress, monitoring overdue modules, reviewing training scores, flagging ride-along coaching needs, and maintaining a self-driving operations SOP library.

## Features

- Log new training records in the UI
- Upload CSV support
- Filter by due date, operator, supervisor, location, module type, and status
- Completion, overdue, and score tracking
- Module activity chart
- Operator completion performance chart
- SOP library tab with built-in SOP catalog
- Download filtered CSV exports
- Download sample training and SOP CSV files
- Sample data fallback for testing

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
