"""Local & Colab server launcher for IE105 FastAPI + Frontend Web App."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Khởi chạy IE105 FastAPI Web App.")
    parser.add_argument("--host", default="127.0.0.1", help="Host lắng nghe (Colab dùng 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8000, help="Cổng HTTP. Mặc định 8000.")
    parser.add_argument("--reload", action="store_true", help="Bật auto-reload khi dev.")
    args = parser.parse_args()

    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
