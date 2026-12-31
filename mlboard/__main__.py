import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='mlboard', description='Read an mllabs project in the browser and write its issues.')
    parser.add_argument('path', nargs='?', default='./prj', help='project folder (default: ./prj)')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args(argv)
    try:
        import uvicorn
        from .app import STATIC, create_app, open_project
    except ModuleNotFoundError as e:
        sys.exit(f"mlboard needs {e.name}: pip install 'ml-labs[board]'")
    if not STATIC.is_dir():
        sys.exit("The pages are not built: run 'npm ci && npm run build' in mlboard/frontend")
    try:
        project = open_project(args.path)
    except FileNotFoundError as e:
        sys.exit(str(e))
    print(f'{project.path.resolve()}\nhttp://127.0.0.1:{args.port}  (Ctrl+C to stop)')
    uvicorn.run(create_app(project), host='127.0.0.1', port=args.port, log_level='warning')


if __name__ == '__main__':
    main()
