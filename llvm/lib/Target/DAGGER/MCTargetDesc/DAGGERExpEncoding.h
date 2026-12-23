//===-- DAGGERExpEncoding.h - 128-bit experimental encoding -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Encode/decode/validate for the experimental 128-bit format
// (dagger repo docs/design/experimental-encoding.md), shared by the
// MC code emitter, assembler parser, instruction printer and
// disassembler so the four cannot diverge -- the same arrangement as
// the current-encoding form table in DAGGEREncoding.h.
//
// MCInst representation in experimental mode: the opcode is the
// current-encoding form opcode naming the same operation (ADD48 for
// RR add, LDOPX for a load descriptor, ...; X_MADD is the one
// operation with no current form), and operands carry X-packed
// fields (DAGGEREncoding.h): placement tag (colour / 512+delta /
// -1 fiber-less), X destination packing, 20-bit X source fields.
// Operand layouts per form are documented at xEncode below; where
// the X syntax names a placement or destination the current form
// lacks, the X layout has one extra leading operand and both
// layouts encode (compiler emission uses the current layout, the
// assembler/disassembler use the X layout).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGEREXPENCODING_H
#define LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGEREXPENCODING_H

#include "DAGGEREncoding.h"
#include "llvm/MC/MCInst.h"
#include <cstdint>
#include <optional>
#include <string>

namespace llvm {
namespace dagger {

// Fixup flavour an X instruction's expr operand needs, if any.
enum class XFixup { None, Br32, Li64, Jmp32 };

struct XEncoded {
  uint64_t Lo = 0, Hi = 0;
  XFixup Fix = XFixup::None;
  int FixOperand = -1; // MCInst operand index carrying the expr
};

// Validate an experimental MCInst against the active limits
// (field widths, MBZ-by-construction, and the limit knobs, mirroring
// the Sail validation). Returns an error string or nullopt.
// Placement-relative checks (remote locality, remote write) are
// exact for absolute placements; for delta/fiber-less placements the
// cursor lane is not statically known and locality is not checked
// here (the Sail model traps on the actual cursor).
std::optional<std::string> validateX(const MCInst &MI);

// Encode a validated experimental MCInst to its 128-bit fields.
// Expr operands leave their field zero and report the fixup.
// LDESC template operands ride after the header operands and are
// not part of the 128 bits (the emitter appends them).
XEncoded xEncode(const MCInst &MI);

// Decode 16 bytes (plus LDESC templates when present) at Address.
// Returns false on an illegal encoding (reserved op/funct, MBZ
// violation, or limit violation under the active limits), mirroring
// the Sail validation. On success Instr holds the canonical X
// layout; Size is 16, or 16+8n for LDESC.
bool xDecode(MCInst &Instr, uint64_t &Size, ArrayRef<uint8_t> Bytes,
             uint64_t Address, MCContext &Ctx);

// X mnemonic for an opcode in experimental syntax ("x.add"), or
// nullptr. FP rounding-mode suffixes are the printer's business.
const char *xMnemonic(unsigned Opcode);

} // namespace dagger
} // namespace llvm

#endif
