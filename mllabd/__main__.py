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
    parser.add_argument('--create', action='store_true', help='make the project if the folder has none')
    args = parser.parse_args(argv)
    try:
        import uvicorn
        from mllabs._lock import LockedError, OperationLock
        from .app import STATIC, create_app, open_project
    except ModuleNotFoundError as e:
        sys.exit(f"mllabd needs {e.name}: pip install 'ml-labs[server]'")
    if not STATIC.is_dir():
        sys.exit("The pages are not built: run 'npm ci && npm run build' in mllabd/frontend")
    try:
        project = open_project(args.path, args.create)
    except FileNotFoundError as e:
        sys.exit(str(e))
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    token = secrets.token_urlsafe(32)
    (project.path / 'jobs').mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        with OperationLock(project.path / 'jobs').hold('serve', f'The project at {project.path.resolve()}'):
            app = create_app(project, token)
            config = uvicorn.Config(app, host='127.0.0.1', port=args.port, log_level='warning')
            try:
                sock = config.bind_socket()
            except SystemExit:
                sys.exit(f'mllabd cannot use port {args.port}. Give another one, or take a free one with --port 0')
            sock.listen()
            url = f'http://127.0.0.1:{sock.getsockname()[1]}'
            with announced(project.path, url, token):
                print(f'{project.path.resolve()}\n{url}  (Ctrl+C to stop)', flush=True)
                try:
                    with contextlib.suppress(KeyboardInterrupt):
                        uvicorn.Server(config).run(sockets=[sock])
                finally:
                    app.state.jobs.close()
    except LockedError as e:
        sys.exit(str(e))


if __name__ == '__main__':
    main()
