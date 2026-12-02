"""Stream stand-ins shared by the command tests."""

import io


class BrokenStdout(io.TextIOBase):
    """A standard output whose reader has gone away, as when the output is piped into `head`."""

    def write(self, text):
        raise BrokenPipeError(32, "Broken pipe")
