Drop these files into your VS Code project folder alongside your existing app.py and static/index.html:

- requirements.txt
- .env.example (copy to .env if you want to store GEMINI_API_KEY)
- run.sh (macOS/Linux)
- run.bat (Windows)

Make sure FFmpeg is installed and available on your PATH, then run:
uvicorn app:app --reload --port 8000
