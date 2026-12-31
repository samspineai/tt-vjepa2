# Contributing

Issues and pull requests are welcome.

1. `pip install pytest && python -m pytest tests -q` must pass. It needs no special hardware.
2. If you change code that runs on a card, say which card and which tt-metal commit you ran it on, and include the
   output of the check named in [AGENTS.md](AGENTS.md).
3. Report results that did not work, too. A measured negative result saves the next person the run.

Format Python with black (line length 120).
