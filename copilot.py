"""Public retention copilot entry point."""
from src.copilot import build_brief, run

__all__ = ["build_brief"]


if __name__ == "__main__":
    print(run())

