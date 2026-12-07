"""Public chat client entry point."""
from src.llm_client import call_llm, demonstrations

__all__ = ["call_llm"]


if __name__ == "__main__":
    from src.report import table

    print(table(demonstrations()))

