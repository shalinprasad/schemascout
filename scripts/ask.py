"""Ask one question from the command line (same as the `schemascout ask` command).

Example: python scripts/ask.py ask "Which customers are over their credit limit?" --db erp
"""

from schemascout.app.cli import app

if __name__ == "__main__":
    app()
