"""Offline A8xx vector-add encoding check. Reads XML data only, never runs a GPU."""
import argparse
import hashlib
from pathlib import Path
import struct
import xml.etree.ElementTree as ET


# Mesa f1ec46beaa6739fb15de953e6f4dc679b4e8c07f, src/freedreno/isa.
# See docs/PHASE_66.md for the source links and reproduction commands.
PINS = {
    "ir3.xml": "6c10da025271d08b1eeee0339d4cc32b9a9e6d9e004c1380eefd5950544b61eb",
    "ir3-common.xml": "9d3883119c6128d759711d65aa59f564363d5a0fa47001de51fa09db4f201969",
    "ir3-cat0.xml": "ed21b672b52e2262c6fdf247d5ffa6e907ddb738247344c0a66a534164494d76",
    "ir3-cat2.xml": "3fad40803bde5d18b6ce26bcc797415afe60e472b755866be0a014f6cec5962f",
    "ir3-cat6.xml": "74175f712b3dd442dbeebd15cd8894034894a530a8ac69a92a73c9a2cd5f1127",
}


def load_isa(folder):
    groups, enums = {}, {}
    for filename, digest in PINS.items():
        data = (folder / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected Mesa XML digest for {filename}")
        root = ET.fromstring(data)
        for node in root.findall("bitset"):
            gen = node.find("gen")
            if gen is None or int(gen.get("min", 0)) <= 800 <= int(gen.get("max", 9999)):
                groups.setdefault(node.get("name"), []).append(node)
        for enum in root.findall("enum"):
            enums[enum.get("name")] = {v.get("display"): int(v.get("val")) for v in enum.findall("value")}
    return groups, enums


def check(isa, name, word, operands):
    """Check the selected encoding and its ancestors. Unused bits must be zero."""
    groups, enums = isa
    pending = operands.copy()
    covered = 0
    while name:
        node, = groups[name]
        for item in node.findall("pattern") + node.findall("field"):
            lo = int(item.get("low", item.get("pos")))
            width = int(item.get("high", lo)) - lo + 1
            mask = (1 << width) - 1
            covered |= mask << lo
            actual = (word >> lo) & mask
            if item.tag == "pattern":
                expected = int(item.text.strip().replace("x", "0"), 2)
                key = f"bits {lo + width - 1}:{lo}"
            else:
                key = item.get("name")
                expected = pending.pop(key, 0)
                if isinstance(expected, str):
                    expected = enums[item.get("type")][expected]
                elif isinstance(expected, tuple):
                    check(isa, expected[0], actual, expected[1])
                    continue
            if actual != expected:
                raise ValueError(f"{name} {key}: got {actual}, expected {expected}")
        name = node.get("extends")
    if covered != (1 << int(node.get("size"))) - 1:
        raise ValueError("incomplete encoding")
    if pending:
        raise ValueError(f"unknown operands {sorted(pending)}")


def vector_add():
    # Register numbers are scalar slots, e.g. r2.z = 4*2 + 2.
    def gpr(slot):
        return "#multisrc-gpr", dict(SRC=slot)

    def shift(dst, src, bits):
        # The XML spells this name "mulitsrc".
        return "shl.b", dict(FULL=1, DST=dst, SRC1=gpr(src), SRC2=("#mulitsrc-immed", dict(IMMED=bits)))

    def memory(base):
        return dict(TYPE="u32", SIZE=1, SRC1_CONST=1, SRC1=base, SRC2=10)

    return [
        shift(8, 4, 6),
        ("nop", dict(REPEAT=2)),
        ("add.u", dict(FULL=1, DST=9, SRC1=gpr(8), SRC2=gpr(0))),
        ("nop", dict(REPEAT=2)),
        ("cmps.u", dict(COND="ge", FULL=1, DST=248, SRC1=gpr(9), SRC2=("#multisrc-const", dict(SRC=6)))),
        ("nop", dict(REPEAT=5)),
        ("br", dict(COMP1="x", IMMED=9)),
        shift(10, 9, 2),
        ("nop", dict(REPEAT=5)),
        ("ldg.a", dict(memory(0), DST=12)),
        ("ldg.a", dict(memory(2), DST=13)),
        ("add.u", dict(SY=1, SS=1, FULL=1, DST=12, SRC1=gpr(12), SRC2=gpr(13))),
        ("nop", dict(REPEAT=5)),
        ("stg.a", dict(memory(4), DST_OFF=1, SRC3=12)),
        ("nop", dict(SS=1, SY=1)),
        ("nop", dict(JP=1, EOLM=1, EOGM=1)),
        ("end", {}),
    ] + [("nop", {})] * 15


def verify(isa, data):
    if len(data) != 256:
        raise ValueError("expected 32 little-endian 64-bit words")
    for pc, (word, (op, fields)) in enumerate(zip(struct.unpack("<32Q", data), vector_add(), strict=True)):
        try:
            check(isa, op, word, fields)
        except ValueError as error:
            raise ValueError(f"word {pc} ({op}): {error}") from error


def check_mutations(isa, data):
    def must_reject(candidate):
        try:
            verify(isa, candidate)
        except ValueError:
            return
        raise ValueError("corrupted image unexpectedly accepted")

    for bit in range(8 * len(data)):
        candidate = bytearray(data)
        candidate[bit // 8] ^= 1 << (bit % 8)
        must_reject(candidate)
    for n in (1, 8):
        must_reject(data[:-n])
        must_reject(data + bytes(n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_dir", type=Path)
    parser.add_argument("raw_binary", type=Path)
    parser.add_argument("--mutations", action="store_true", help="also check every one-bit change and invalid sizes")
    args = parser.parse_args()
    try:
        isa = load_isa(args.isa_dir)
        data = args.raw_binary.read_bytes()
        verify(isa, data)
        if args.mutations:
            check_mutations(isa, data)
            print("Rejected all 2048 one-bit changes and 4 length changes.")
    except (OSError, ValueError, KeyError, ET.ParseError) as exc:
        parser.error(str(exc))
    print("A8xx vector-add matches Mesa XML: 17 instructions and 15 padding nops. Offline check only.")
