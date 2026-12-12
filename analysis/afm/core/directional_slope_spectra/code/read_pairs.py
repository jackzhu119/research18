"""Read the two recorded height pairs with original per-channel scales."""

from io import BytesIO
import re

import numpy as np
from tifffile import TiffFile


def read_nanocore(payload, height, width):
    raw_header, raw = payload.split(b"#!", 1)
    header = raw_header.decode("latin-1")
    positions = re.findall(
        r"^\[DataSet-(\d+):(\d+)\]\r\n([^\[]+)", header, re.MULTILINE
    )
    fields = [dict(line.split("=", 1) for line in value.splitlines() if "=" in line)
              for _, _, value in positions]
    # Validate the ordered binary channel list against the top-level group index.
    expected = [(int(group), int(channel)) for group, channel in re.findall(
        r"^Gr(\d+)-Ch(\d+)=DataSet-\d+:\d+\r?$", header, re.MULTILINE
    )]
    assert [(int(group), int(channel)) for group, channel, _ in positions] == expected
    assert len(expected) == 8 and len(raw) == 4 * height * width * len(expected)
    raster = np.frombuffer(raw, dtype="<i4").reshape(len(expected), height, width)
    output = {"sensor": {}, "controller": {}}
    extent = []
    for (direction, _), meta, data in zip(expected, fields, raster, strict=True):
        assert meta["Frame"] == ("Scan forward", "Scan backward")[direction]
        assert tuple(meta[key] for key in ("SaveMode", "SaveBits", "SaveSign", "SaveOrder")) == (
            "Binary", "32", "Signed", "Intel"
        )
        assert (int(meta["Lines"]), int(meta["Points"])) == (height, width)
        key = {"Z-Axis Sensor": "sensor", "Z-Axis": "controller"}.get(meta["Dim2Name"])
        if key is None:
            continue
        assert meta["Dim0Unit"] == meta["Dim2Unit"] == "m"
        gain = float(meta["Dim2Range"])
        z = 1e9 * (data.astype(float) * gain / 2**32 + float(meta["Dim2Min"]) + gain / 2)
        assert direction not in output[key]
        output[key][direction] = z
        extent.append(float(meta["Dim0Range"]))
    assert len(extent) == 4 and np.allclose(extent, extent[0], rtol=1e-10, atol=0)
    return output, extent[0]


def jpk_scale(tags):
    """Use the default linear encoder slot, as in Gwyddion's jpkscan reader."""
    slot = tags[0x8081].value
    for index in range(tags[0x8080].value):
        base = 0x8090 + index * 0x30
        if tags[base].value == slot:
            assert tags[base + 0x12].value == "m"
            assert tags[base + 0x13].value == "LinearScaling"
            return float(tags[base + 0x14].value), float(tags[base + 0x15].value)
    raise ValueError("JPK lacks a default height encoder")


def read_jpk(payload, height, width):
    output = {"sensor": {}, "controller": {}}
    with TiffFile(BytesIO(payload)) as file:
        head = file.pages[0].tags
        extent = float(head[0x8042].value)
        assert (head[0x8047].value, head[0x8046].value) == (height, width)
        reflections = []
        for page in file.pages:
            tags = page.tags
            key = {"measuredHeight": "sensor", "height": "controller"}.get(tags[0x8050].value)
            if key is None:
                continue
            direction = int(tags[0x8051].value)
            assert page.shape == (height, width) and direction in (0, 1)
            assert direction not in output[key]
            gain, offset = jpk_scale(tags)
            assert np.isfinite(gain) and gain != 0 and np.isfinite(offset)
            reflect = bool(tags.get(0x8045, head[0x8045]).value)
            values = page.asarray().astype(float)
            output[key][direction] = 1e9 * (gain * (values if reflect else values[::-1]) + offset)
            reflections.append(reflect)
        assert len(reflections) == 4 and len(set(reflections)) == 1
    return output, extent


def read_pairs(payload, record):
    reader = {"nanocore": read_nanocore, "jpk": read_jpk}[record["submission"]]
    channels, extent_m = reader(payload, record["y"], record["x"])
    deposition_unit = {"µm": 1e-6, "nm": 1e-9}[record["unit"]]
    np.testing.assert_allclose(extent_m, record["size"] * deposition_unit, rtol=5e-5, atol=0)
    assert extent_m > 0 and all(set(direction) == {0, 1} for direction in channels.values())
    return channels, extent_m * 1e9 / record["x"]
