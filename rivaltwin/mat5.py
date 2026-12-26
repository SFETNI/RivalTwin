"""Lazy, standard-library reader for MATLAB level 5 files, including native tables.

Nothing is converted to numbers until a caller asks for one node by name. That
is what lets an adapter prove it never decoded a reserved column: the bytes of
an unrequested column are skipped using their length only. No embedded function,
object method or saved code is ever evaluated.
"""

import struct
from array import array
import zlib

NUMERIC = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 9: "d", 12: "q", 13: "Q"}
CLASSES = {1: "cell", 2: "struct", 3: "object", 4: "char", 5: "sparse", 6: "double", 7: "single",
           8: "int8", 9: "uint8", 10: "int16", 11: "uint16", 12: "int32", 13: "uint32",
           14: "int64", 15: "uint64", 16: "function", 17: "opaque"}
MAX_BYTES = 4_000_000_000


class MatFormatError(ValueError):
    """The file does not have the layout this reader understands."""


def _tag(buf, pos):
    """Return (type, payload start, payload size, next element)."""
    if pos + 8 > len(buf):
        raise MatFormatError("Truncated element")
    kind, size = struct.unpack_from("<II", buf, pos)
    if kind >> 16:
        return kind & 0xFFFF, pos + 4, kind >> 16, pos + 8
    start = pos + 8
    if start + size > len(buf):
        raise MatFormatError("Element exceeds file")
    after = start + size if kind == 15 else start + size + (-size % 8)
    return kind, start, size, after


def _numbers(buf, pos):
    kind, start, size, after = _tag(buf, pos)
    if kind not in NUMERIC:
        raise MatFormatError("Unsupported numeric storage")
    out = array(NUMERIC[kind])
    out.frombytes(bytes(buf[start:start + size]))
    return out, after


class Node:
    """One MATLAB array. Parses headers eagerly and payloads on request."""

    def __init__(self, buf, start, size):
        self.buf, self.dims, self.name = buf, (0, 0), ""
        self.kind, self.type_system, self.class_name = "double", "", ""
        self.end = start + size
        if size == 0:
            self.body = self.end
            return
        flags, pos = _numbers(buf, start)
        self.kind = CLASSES.get(flags[0] & 0xFF, "unknown")
        if self.kind == "opaque":
            texts = []
            for _ in range(3):
                raw, pos = _numbers(buf, pos)
                texts.append(raw.tobytes().decode("ascii", "replace"))
            self.name, self.type_system, self.class_name = texts
        else:
            dims, pos = _numbers(buf, pos)
            raw, pos = _numbers(buf, pos)
            self.dims, self.name = tuple(dims), raw.tobytes().decode("ascii", "replace")
        self.body = pos

    @property
    def count(self):
        total = 1
        for d in self.dims:
            total *= d
        return total

    def _children(self, pos, n):
        out = []
        for _ in range(n):
            kind, start, size, pos = _tag(self.buf, pos)
            if kind != 14:
                raise MatFormatError("Expected a nested matrix")
            out.append(Node(self.buf, start, size))
        return out

    def cells(self):
        if self.kind != "cell":
            raise MatFormatError(f"Expected a cell array, found {self.kind}")
        return self._children(self.body, self.count)

    def fields(self):
        if self.kind not in ("struct", "object") or self.count != 1:
            raise MatFormatError("Expected a scalar struct")
        pos = self.body
        if self.kind == "object":
            _, pos = _numbers(self.buf, pos)
        width, pos = _numbers(self.buf, pos)
        raw, pos = _numbers(self.buf, pos)
        raw, w = raw.tobytes(), width[0]
        names = [raw[i:i + w].split(b"\0")[0].decode("ascii") for i in range(0, len(raw), w)]
        return dict(zip(names, self._children(pos, len(names))))

    def payload(self):
        """The array inside an opaque object."""
        return self._children(self.body, 1)[0]

    def numbers(self):
        if self.kind in ("cell", "struct", "object", "char", "function", "opaque", "sparse", "unknown"):
            raise MatFormatError(f"Expected numbers, found {self.kind}")
        if self.count == 0:
            return array("d")
        out, _ = _numbers(self.buf, self.body)
        if len(out) != self.count:
            raise MatFormatError("Element count differs from declared shape")
        return out

    def text(self):
        if self.kind != "char":
            raise MatFormatError(f"Expected text, found {self.kind}")
        if self.count == 0:
            return ""
        if len(self.dims) != 2 or self.dims[0] != 1:
            raise MatFormatError("Expected one row of text")
        kind, start, size, _ = _tag(self.buf, self.body)
        raw = bytes(self.buf[start:start + size])
        return raw.decode({16: "utf-8", 17: "utf-16-le", 4: "utf-16-le"}.get(kind, "latin-1"))


def _inflate(buf, start, size):
    engine = zlib.decompressobj()
    data = engine.decompress(bytes(buf[start:start + size]), MAX_BYTES)
    if engine.unconsumed_tail:
        raise MatFormatError("Compressed element exceeds the size limit")
    return memoryview(data)


def _elements(buf, pos):
    while pos < len(buf):
        kind, start, size, after = _tag(buf, pos)
        if kind == 15:
            inner = _inflate(buf, start, size)
            kind, s, n, _ = _tag(inner, 0)
            if kind == 14:
                yield pos, Node(inner, s, n)
        elif kind == 14:
            yield pos, Node(buf, start, size)
        pos = after


class MatFile:
    """Variables of one file plus the saved properties of its MATLAB objects."""

    def __init__(self, data):
        buf = memoryview(data)
        if len(buf) < 136 or bytes(buf[126:128]) != b"IM":
            raise MatFormatError("Not a little-endian MATLAB level 5 file")
        offset = struct.unpack_from("<Q", buf, 116)[0]
        self.variables, self.wrapper = {}, None
        for pos, node in _elements(buf, 128):
            if pos == offset:
                self._subsystem(node)
            elif node.name in self.variables:
                raise MatFormatError("Repeated variable name")
            else:
                self.variables[node.name] = node

    def _subsystem(self, node):
        _, start, size, _ = _tag(node.buf, node.body)
        inner = node.buf[start:start + size]
        for _, item in _elements(inner, 8):
            if item.kind == "struct" and "MCOS" in item.fields():
                self.wrapper = item.fields()["MCOS"].payload().cells()
        if not self.wrapper:
            return
        meta = self.wrapper[0].numbers().tobytes()
        version, n_names = struct.unpack_from("<II", meta, 0)
        if version not in (2, 3, 4):
            raise MatFormatError("Unsupported object metadata version")
        self.offsets = struct.unpack_from("<6I", meta, 8)
        self.meta = meta
        self.names = [x.decode("utf-8") for x in meta[40:self.offsets[0]].split(b"\0")[:n_names]]

    def _ints(self, a, b):
        return struct.unpack(f"<{(b - a) // 4}I", self.meta[a:b])

    def _name(self, index):
        return self.names[index - 1] if index else ""

    def _block(self, region, index):
        """The index-th variable-length property list in one metadata region."""
        ints = self._ints(self.offsets[region], self.offsets[region + 1])
        pos = 0
        for k in range(index + 1):
            if pos >= len(ints):
                raise MatFormatError("Missing object property list")
            n = ints[pos]
            triples = [ints[pos + 1 + 3 * j:pos + 4 + 3 * j] for j in range(n)]
            pos += 1 + 3 * n
            pos += pos % 2
        return triples

    def properties(self, item):
        """Class name and {property: Node or literal} for one saved object.

        Top-level objects are opaque variables. Objects nested in cells are bare
        uint32 reference vectors, recognised by their fixed marker.
        """
        if self.wrapper is None:
            raise MatFormatError("Object metadata is missing")
        ref = list((item.payload() if item.kind == "opaque" else item).numbers())
        if len(ref) < 6 or ref[0] != 0xDD000000 or any(x != 1 for x in ref[2:2 + ref[1]]):
            raise MatFormatError("Expected a reference to one saved object")
        object_id = ref[2 + ref[1]]
        objects = self._ints(self.offsets[2], self.offsets[3])
        if 6 * object_id + 6 > len(objects):
            raise MatFormatError("Object reference out of range")
        class_id, _, _, seg1, seg2, _ = objects[6 * object_id:6 * object_id + 6]
        classes = self._ints(self.offsets[0], self.offsets[1])
        name = self._name(classes[4 * class_id + 1])
        triples = self._block(1, seg1) if seg1 else self._block(3, seg2)
        found = {}
        for key, flag, value in triples:
            found[self._name(key)] = self.wrapper[value + 2] if flag == 1 else value
        return name, found


class Table:
    """Column access by exact header. Opening a table decodes headers only."""

    def __init__(self, mat, node):
        if node.kind != "opaque" or node.class_name != "table":
            raise MatFormatError("Expected a MATLAB table")
        _, props = mat.properties(node)
        if "data" not in props and len(props) == 1:
            inner = next(iter(props.values()))
            props = inner.fields()
        try:
            self.headers = [c.text() for c in props["varnames" if "varnames" in props else "varNames"].cells()]
            self._columns = props["data"].cells()
            self.rows = int(props["nrows"].numbers()[0])
        except KeyError:
            raise MatFormatError("Unrecognised table properties") from None
        if len(self.headers) != len(self._columns):
            raise MatFormatError("Table headers and columns differ in number")
        self.requested = []

    def column(self, header):
        hits = [i for i, h in enumerate(self.headers) if h == header]
        if len(hits) != 1:
            raise MatFormatError(f"Need exactly one column named {header!r}, found {len(hits)}")
        self.requested.append(header)
        return self._columns[hits[0]]
