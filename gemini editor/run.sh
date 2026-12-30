#!/usr/bin/env bash
set -e
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
