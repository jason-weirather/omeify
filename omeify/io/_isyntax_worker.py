"""Private pyisyntax process. One handle, one calling thread, no serialized objects."""
from __future__ import annotations

import io
import json
import os
import sys


class _SlideFile(io.FileIO):
    """A short seek-table or block read must never become plausible RGB.

    The binding's C callbacks swallow Python exceptions and report at least
    one byte at EOF. Fail the isolated process on I/O errors. Only the initial
    sequential XML scan legitimately asks for more bytes than a small file has.
    """

    _sequential = True

    def seek(self, offset: int, whence: int = 0) -> int:
        self._sequential = False
        try:
            return super().seek(offset, whence)
        except (OSError, OverflowError, ValueError):
            os._exit(74)

    def readinto(self, buffer) -> int:
        try:
            count = super().readinto(buffer)
        except (OSError, OverflowError, ValueError):
            os._exit(74)
        if count != len(buffer) and (not count or not self._sequential):
            os._exit(74)
        return count


def main() -> None:
    # Native diagnostics can write to fd 1. Give the protocol its own descriptor
    # before importing the extension, including on platforms with text-mode pipes.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as pipe:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def send(value: object) -> None:
            pipe.write(json.dumps(value).encode("ascii") + b"\n")
            pipe.flush()

        try:
            import numpy as np
            from isyntax import ISyntax

            with _SlideFile(sys.argv[1], "rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                if size != int(sys.argv[3]):
                    send("iSyntax file size changed after inspection")
                    return
                with ISyntax(stream, size, cache_size=int(sys.argv[2])) as slide:
                    send([slide.level_dimensions, slide.level_downsamples,
                          [slide.offset_x, slide.offset_y], [slide.tile_height, slide.tile_width]])
                    for request in sys.stdin.buffer:
                        level, y, x, height, width = json.loads(request)
                        pixels = slide.read_region(x, y, width, height, level=level)
                        if (pixels.dtype != np.uint8 or pixels.shape != (height, width, 4)
                                or not np.all(pixels[..., 3] == 255)):
                            send("Expected opaque uint8 RGBA from pyisyntax")
                            return
                        rgb = pixels[..., :3].tobytes()
                        send(len(rgb))
                        pipe.write(rgb)
                        pipe.flush()
        except Exception as exc:
            # Exceptions from the native reader may contain file or slide metadata.
            send(f"pyisyntax failed ({type(exc).__name__})")


if __name__ == "__main__":
    main()
