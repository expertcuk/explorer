"""CLI entry. `serve` must not import the modelling stack."""

from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        import argparse

        parser = argparse.ArgumentParser(description="Drug Explorer")
        parser.add_argument("command")
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=8000)
        args = parser.parse_args()
        from drugresp.app import serve_app

        serve_app(host=args.host, port=args.port)
        return 0
    from drugresp.pipeline import main as pipeline_main

    return pipeline_main()


if __name__ == "__main__":
    raise SystemExit(main())
