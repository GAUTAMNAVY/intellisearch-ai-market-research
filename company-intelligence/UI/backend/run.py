import socket
import uvicorn


def find_free_port(preferred: int = 8001) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("", port))
                return port
            except OSError:
                continue
    return preferred


if __name__ == "__main__":
    from app.config import settings
    port = find_free_port(settings.BACKEND_PORT)
    if port != settings.BACKEND_PORT:
        print(f"Port {settings.BACKEND_PORT} in use, using {port}")
    print(f"\n{'='*50}")
    print(f"  Company Intelligence Platform API")
    print(f"  Running at: http://localhost:{port}")
    print(f"  Docs:       http://localhost:{port}/docs")
    print(f"{'='*50}\n")
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=True)
