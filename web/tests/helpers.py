"""Shared test utilities for constructing deterministic synthetic MP4 fixtures."""

from __future__ import annotations

import struct


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def build_minimal_mp4_bytes(
    *,
    duration_sec: float = 84.0,
    timescale: int = 1000,
    mdat_size: int = 4096,
    version: int = 0,
) -> bytes:
    """Construct a minimal ISO-BMFF / MP4 binary with a valid `moov/mvhd` atom.

    Uses a non-repeating prime-modulo byte sequence inside `mdat` so HTTP byte-range
    slices can be verified byte-for-byte without false matches.
    """
    ftyp_payload = b"isom" + struct.pack(">I", 0x200) + b"isomiso2mp41"
    ftyp = _mp4_box(b"ftyp", ftyp_payload)

    duration_ticks = max(1, int(round(duration_sec * timescale)))
    if version == 0:
        mvhd_body = (
            struct.pack(">B3sIIII", 0, b"\x00\x00\x00", 0, 0, timescale, duration_ticks)
            + struct.pack(">IH10s", 0x00010000, 0x0100, b"\x00" * 10)
            + (b"\x00" * 36)
            + (b"\x00" * 24)
            + struct.pack(">I", 2)
        )
    else:
        mvhd_body = (
            struct.pack(">B3sQQIQ", 1, b"\x00\x00\x00", 0, 0, timescale, duration_ticks)
            + struct.pack(">IH10s", 0x00010000, 0x0100, b"\x00" * 10)
            + (b"\x00" * 36)
            + (b"\x00" * 24)
            + struct.pack(">I", 2)
        )

    mvhd = _mp4_box(b"mvhd", mvhd_body)
    moov = _mp4_box(b"moov", mvhd)

    mdat_payload = bytes((idx * 7 + 13) % 251 for idx in range(mdat_size))
    mdat = _mp4_box(b"mdat", mdat_payload)
    return ftyp + moov + mdat
