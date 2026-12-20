"""Offline A8xx encoding check. Reads XML data only, never runs a GPU."""
import argparse
import hashlib
from pathlib import Path
import struct
import xml.etree.ElementTree as ET


# Mesa f1ec46beaa6739fb15de953e6f4dc679b4e8c07f, src/freedreno/isa.
# See docs/ADRENO_RUNTIME.md for the source links and reproduction commands.
PINS = {
    "ir3.xml": "6c10da025271d08b1eeee0339d4cc32b9a9e6d9e004c1380eefd5950544b61eb",
    "ir3-common.xml": "9d3883119c6128d759711d65aa59f564363d5a0fa47001de51fa09db4f201969",
    "ir3-cat0.xml": "ed21b672b52e2262c6fdf247d5ffa6e907ddb738247344c0a66a534164494d76",
    "ir3-cat2.xml": "3fad40803bde5d18b6ce26bcc797415afe60e472b755866be0a014f6cec5962f",
    "ir3-cat6.xml": "74175f712b3dd442dbeebd15cd8894034894a530a8ac69a92a73c9a2cd5f1127",
}


def load_isa(folder, special=False):
    groups, enums = {}, {}
    pins = PINS.copy()
    if special:
        pins["ir3-cat4.xml"] = "0da65138acf41f17a7c0c433278b44723f11e222864eca96e4eb73212383a958"
    for filename, digest in pins.items():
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


KERNELS = {"vector-add": "add.u", "residual-f32": "add.f", "gate-f32": "mul.f"}
ROWS = ("matvec-f32", "rms-f32", "softmax-f32")


def row_instructions(kernel):
    # Four-column diagnostic. Check the register dataflow, address offsets,
    # exact SFU selection, sync flags and branch destination against XML.
    ops = instructions("vector-add")[:9]
    delay = ("nop", dict(REPEAT=5))

    def operand(value):
        if isinstance(value, int):
            return "#multisrc-gpr", dict(SRC=value)
        if value.startswith("c"):
            return "#multisrc-const", dict(SRC=int(value[1:]))
        return "#mulitsrc-immed", dict(IMMED=int(value))

    def alu(name, dst, a, b=None):
        src = dict(SRC=operand(a)) if b is None else dict(SRC1=operand(a), SRC2=operand(b))
        ops.extend([(name, dict(SY=1, SS=1, FULL=1, DST=dst, **src)), delay])

    def load(i, weight=False):
        ops.append(("ldg.a", dict(TYPE="u32", SIZE=1, SRC1_CONST=1, SRC1=2 if weight else 0,
                                  SRC2=12 if weight else 11, OFF=4*i, DST=16 if weight else 15)))

    def store(i, dst, src):
        ops.append(("stg.a", dict(TYPE="u32", SIZE=1, SRC1_CONST=1, SRC1=4,
                                  SRC2=dst, OFF=4*i, DST_OFF=1, SRC3=src)))
        ops.append(("nop", dict(SY=1, SS=1)))

    def exp():
        alu("add.f", 15, 15, 18)
        alu("mul.f", 15, 15, "c11")
        alu("exp2", 15, 15)

    alu("sub.u", 12, 9, 9)
    alu("shl.b", 11, 9, "4")
    if kernel == "softmax-f32":
        for i in range(4):
            load(i)
            alu("max.f", 18, 18 if i else 15, 15)
        alu("mul.f", 18, 18, "c10")
    alu("add.u", 17, 12, 12)
    for i in range(4):
        load(i)
        if kernel == "softmax-f32":
            exp()
        else:
            if kernel == "matvec-f32":
                load(i, True)
            alu("mul.f", 15, 15, 16 if kernel == "matvec-f32" else 15)
        alu("add.f", 17, 17, 15)
    if kernel == "matvec-f32":
        alu("mul.f", 17, 17, "c9")
        store(0, 10, 17)
    else:
        if kernel == "rms-f32":
            alu("mul.f", 17, 17, "c7")
            alu("add.f", 17, 17, "c8")
            alu("rsq", 17, 17)
        else:
            alu("rcp", 17, 17)
        for i in range(4):
            load(i)
            if kernel == "rms-f32":
                load(i, True)
            else:
                exp()
            alu("mul.f", 15, 15, 17)
            if kernel == "rms-f32":
                alu("mul.f", 15, 15, 16)
            store(i, 11, 15)
    ops[6][1]["IMMED"] = len(ops)-6
    ops.extend([("nop", dict(JP=1, EOLM=1, EOGM=1)), ("end", {})])
    return ops + [("nop", {})] * (-len(ops) % 16)


def instructions(kernel):
    if kernel in ROWS:
        return row_instructions(kernel)
    # Register numbers are scalar slots, e.g. r2.z = 4*2 + 2.
    def gpr(slot):
        return "#multisrc-gpr", dict(SRC=slot)

    def shift(dst, src, bits):
        # The XML spells this name "mulitsrc".
        return "shl.b", dict(FULL=1, DST=dst, SRC1=gpr(src), SRC2=("#mulitsrc-immed", dict(IMMED=bits)))

    def memory(base):
        return dict(TYPE="u32", SIZE=1, SRC1_CONST=1, SRC1=base, SRC2=10)

    return [
        shift(8, 192, 6),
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
        (KERNELS[kernel], dict(SY=1, SS=1, FULL=1, DST=12, SRC1=gpr(12), SRC2=gpr(13))),
        ("nop", dict(REPEAT=5)),
        ("stg.a", dict(memory(4), DST_OFF=1, SRC3=12)),
        ("nop", dict(SS=1, SY=1)),
        ("nop", dict(JP=1, EOLM=1, EOGM=1)),
        ("end", {}),
    ] + [("nop", {})] * 15


def verify(isa, data, kernel="vector-add"):
    program = instructions(kernel)
    if len(data) != len(program)*8:
        raise ValueError(f"expected {len(program)} little-endian 64-bit words")
    for pc, (word, (op, fields)) in enumerate(zip(struct.unpack(f"<{len(program)}Q", data), program, strict=True)):
        try:
            check(isa, op, word, fields)
        except ValueError as error:
            raise ValueError(f"word {pc} ({op}): {error}") from error


def check_mutations(isa, data, kernel="vector-add"):
    def must_reject(candidate):
        try:
            verify(isa, candidate, kernel)
        except ValueError:
            return
        raise ValueError("corrupted image unexpectedly accepted")

    verify(isa, data, kernel)
    for pc, (op, fields) in enumerate(instructions(kernel)):
        word, = struct.unpack_from("<Q", data, 8*pc)
        for bit in range(64):
            try:
                check(isa, op, word ^ (1 << bit), fields)
            except ValueError:
                continue
            raise ValueError(f"accepted changed bit {bit} in word {pc}")
    for n in (1, 8):
        must_reject(data[:-n])
        must_reject(data + bytes(n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_dir", type=Path)
    parser.add_argument("raw_binary", type=Path)
    parser.add_argument("--kernel", choices=(*KERNELS, *ROWS), default="vector-add")
    parser.add_argument("--mutations", action="store_true", help="also check every one-bit change and invalid sizes")
    args = parser.parse_args()
    try:
        isa = load_isa(args.isa_dir, args.kernel in ROWS)
        data = args.raw_binary.read_bytes()
        verify(isa, data, args.kernel)
        if args.mutations:
            check_mutations(isa, data, args.kernel)
            print(f"Rejected all {8*len(data)} one-bit changes and 4 length changes.")
    except (OSError, ValueError, KeyError, ET.ParseError) as exc:
        parser.error(str(exc))
    print(f"A8xx {args.kernel} matches Mesa XML for {len(data)//8} words including padding. Offline check only.")
