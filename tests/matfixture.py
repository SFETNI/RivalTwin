"""Writes tiny invented MATLAB level 5 tables with the layout seen in the source."""

import struct


def element(kind, data):
    return struct.pack("<II", kind, len(data)) + data + b"\0" * (-len(data) % 8)


def matrix(code, dims, body, name=""):
    return element(14, element(6, struct.pack("<II", code, 0)) + element(5, struct.pack(f"<{len(dims)}i", *dims))
                   + element(1, name.encode()) + body)


def doubles(values, shape=None):
    return matrix(6, shape or (len(values), 1), element(9, struct.pack(f"<{len(values)}d", *values)))


def uint32(values):
    return matrix(13, (len(values), 1), element(6, struct.pack(f"<{len(values)}I", *values)))


def text(value):
    return matrix(4, (1, len(value)), element(4, value.encode("utf-16-le")))


def labels(rows):
    width = max(map(len, rows))
    flat = "".join(r.ljust(width)[c] for c in range(width) for r in rows)
    return matrix(4, (len(rows), width), element(4, flat.encode("utf-16-le")))


def cells(items, shape=None):
    return matrix(1, shape or (len(items), 1), b"".join(items))


def struct1(fields):
    names = b"".join(k.encode().ljust(32, b"\0") for k in fields)
    return matrix(2, (1, 1), element(5, struct.pack("<i", 32)) + element(1, names) + b"".join(fields.values()))


def opaque(name, cls, inner):
    return element(14, element(6, struct.pack("<II", 17, 0)) + element(1, name.encode())
                   + element(1, b"MCOS") + element(1, cls.encode()) + inner)


def reference(object_id, class_id):
    return uint32([0xDD000000, 2, 1, 1, object_id, class_id])


def codes(values):
    return matrix(9, (len(values), 1), element(2, bytes(values)))


def table_file(columns, nrows, durations=(), categoricals=()):
    """columns: {header: matrix bytes}. Objects 2, 3, ... are the durations
    (millisecond vectors), then the categoricals ((names, codes) pairs)."""
    words = ["data", "nrows", "varnames", "millis", "table", "duration", "categoryNames", "codes", "categorical"]
    values = [cells(list(columns.values()), (1, len(columns))), doubles([nrows]),
              cells([text(h) for h in columns], (1, len(columns)))] + [doubles(d) for d in durations]
    for labels_, picks in categoricals:
        values += [cells([text(x) for x in labels_]), codes(picks)]
    objects = [(1, [(1, 1, 0), (2, 1, 1), (3, 1, 2)])] + [(2, [(4, 1, 3 + k)]) for k in range(len(durations))]
    objects += [(3, [(7, 1, 3 + len(durations) + 2 * k), (8, 1, 4 + len(durations) + 2 * k)]) for k in range(len(categoricals))]
    classes = struct.pack("<16I", 0, 0, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 9, 0, 0)
    table, props = struct.pack("<6I", *[0] * 6), struct.pack("<2I", 0, 0)
    for k, (cls, triples) in enumerate(objects, 1):
        table += struct.pack("<6I", cls, 0, 0, 0, k, k)
        block = [len(triples)] + [x for t in triples for x in t]
        props += struct.pack(f"<{len(block) + len(block) % 2}I", *block, *[0] * (len(block) % 2))
    names = b"".join(w.encode() + b"\0" for w in words)
    names += b"\0" * (-(40 + len(names)) % 8)
    a = 40 + len(names)
    b = a + len(classes)
    c = b + 8
    d = c + len(table)
    e = d + len(props)
    meta = struct.pack("<II6I8x", 4, len(words), a, b, c, d, e, e) + names + classes + bytes(8) + table + props
    wrapper = cells([matrix(9, (len(meta), 1), element(2, meta)), doubles([], (0, 0))] + values)
    inner = b"\0\1IM\0\0\0\0" + struct1({"MCOS": opaque("", "FileWrapper__", wrapper)})
    variable = opaque("Invented_dataTable", "table", reference(1, 1))
    head = b"MATLAB 5.0 MAT-file, invented".ljust(116) + struct.pack("<Q", 128 + len(variable)) + b"\0\1IM"
    return head + variable + matrix(9, (len(inner), 1), element(2, inner))
