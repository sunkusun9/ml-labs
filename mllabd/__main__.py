import argparse
import contextlib
import json
import os
import secrets
import signal
import sys

SERVER_FILE = '__server.json'


@contextlib.contextmanager
def announced(folder, url, token):
    path = folder / SERVER_FILE
    text = json.dumps({'url': url, 'token': token, 'pid': os.getpid()})
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with open(fd, 'w', encoding='utf-8') as f:
        f.write(text)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            if path.read_text(encoding='utf-8') == text:
                path.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='mllabd', description='Serve an mllabs project to the browser and the mllabs command.')
    parser.add_argument('path', nargs='?', default='./prj', help='project folder (default: ./prj)')
    parser.add_argument('--port', type=int, default=8765, help='0 picks a free one (default: 8765)')
    args = parser.parse_args(argv)
    try:
        import uvicorn
        from .app import STATIC, create_app, open_project
    except ModuleNotFoundError as e:
        sys.exit(f"mllabd needs {e.name}: pip install 'ml-labs[server]'")
    if not STATIC.is_dir():
        sys.exit("The pages are not built: run 'npm ci && npm run build' in mllabd/frontend")
    try:
        project = open_project(args.path)
    except FileNotFoundError as e:
        sys.exit(str(e))
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    token = secrets.token_urlsafe(32)
    config = uvicorn.Config(create_app(project, token), host='127.0.0.1', port=args.port,
                            log_level='warning')
    sock = config.bind_socket()
    sock.listen()
    url = f'http://127.0.0.1:{sock.getsockname()[1]}'
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with announced(project.path, url, token), contextlib.suppress(KeyboardInterrupt):
        print(f'{project.path.resolve()}\n{url}  (Ctrl+C to stop)', flush=True)
        uvicorn.Server(config).run(sockets=[sock])


if __name__ == '__main__':
    main()
