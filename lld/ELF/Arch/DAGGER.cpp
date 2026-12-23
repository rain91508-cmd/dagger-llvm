//===- DAGGER.cpp ---------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// DAGGER: DAG-Guided Execution without Renaming. Relocation fields sit at
// fixed bit positions per type; the relocation offset points at the
// instruction start. PC-relative fields hold parcel offsets ((S+A-P)/2).
//===----------------------------------------------------------------------===//

#include "Symbols.h"
#include "Target.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Endian.h"

using namespace llvm;
using namespace llvm::object;
using namespace llvm::support::endian;
using namespace llvm::ELF;
using namespace lld;
using namespace lld::elf;

namespace {
class DAGGER final : public TargetInfo {
public:
  DAGGER(Ctx &);
  RelExpr getRelExpr(RelType type, const Symbol &s,
                     const uint8_t *loc) const override;
  void relocate(uint8_t *loc, const Relocation &rel,
                uint64_t val) const override;
};
} // namespace

DAGGER::DAGGER(Ctx &ctx) : TargetInfo(ctx) {
  // pad h1, 0
  trapInstr = {0x84, 0x00, 0x84, 0x00};
}

RelExpr DAGGER::getRelExpr(RelType type, const Symbol &s,
                           const uint8_t *loc) const {
  switch (type) {
  case R_DAGGER_BR8_PCREL:
  case R_DAGGER_BR14_PCREL:
  case R_DAGGER_BR15_PCREL:
  case R_DAGGER_CALL26_PCREL:
  case R_DAGGER_X_BR32_PCREL:
    return R_PC;
  default:
    return R_ABS;
  }
}

// Insert Value into the field at [BitPos, BitPos+Width), preserving the
// surrounding instruction bits.
static void insertField(uint8_t *loc, unsigned BitPos, unsigned Width,
                        uint64_t Value) {
  uint64_t Mask = (Width == 64) ? ~0ULL : ((1ULL << Width) - 1);
  unsigned __int128 Bits = (unsigned __int128)(Value & Mask) << BitPos;
  unsigned FirstByte = BitPos / 8;
  unsigned LastByte = (BitPos + Width + 7) / 8;
  for (unsigned I = FirstByte; I < LastByte; ++I) {
    uint8_t FieldMask = 0;
    for (unsigned B = 0; B < 8; ++B) {
      unsigned Bit = I * 8 + B;
      if (Bit >= BitPos && Bit < BitPos + Width)
        FieldMask |= 1 << B;
    }
    loc[I] = (loc[I] & ~FieldMask) |
             uint8_t(uint64_t(Bits >> (I * 8)) & FieldMask);
  }
}

void DAGGER::relocate(uint8_t *loc, const Relocation &rel,
                      uint64_t val) const {
  switch (rel.type) {
  case R_DAGGER_NONE:
    break;
  case R_DAGGER_8:
    checkIntUInt(ctx, loc, val, 8, rel);
    *loc = val;
    break;
  case R_DAGGER_16:
    checkIntUInt(ctx, loc, val, 16, rel);
    write16le(loc, val);
    break;
  case R_DAGGER_32:
    checkIntUInt(ctx, loc, val, 32, rel);
    write32le(loc, val);
    break;
  case R_DAGGER_64:
    write64le(loc, val);
    break;
  case R_DAGGER_BR8_PCREL:
  case R_DAGGER_BR14_PCREL:
  case R_DAGGER_BR15_PCREL:
  case R_DAGGER_CALL26_PCREL: {
    unsigned BitPos = rel.type == R_DAGGER_BR8_PCREL    ? 8
                      : rel.type == R_DAGGER_BR14_PCREL ? 31
                      : rel.type == R_DAGGER_BR15_PCREL ? 17
                                                        : 6;
    unsigned Width = rel.type == R_DAGGER_BR8_PCREL    ? 8
                     : rel.type == R_DAGGER_BR14_PCREL ? 14
                     : rel.type == R_DAGGER_BR15_PCREL ? 15
                                                       : 26;
    int64_t Offset = static_cast<int64_t>(val);
    if (Offset & 1)
      Err(ctx) << getErrorLoc(ctx, loc)
               << "branch target must be 2-byte aligned";
    Offset /= 2;
    checkInt(ctx, loc, Offset, Width, rel);
    insertField(loc, BitPos, Width, static_cast<uint64_t>(Offset));
    break;
  }
  case R_DAGGER_LI26:
    checkInt(ctx, loc, static_cast<int64_t>(val), 26, rel);
    insertField(loc, 22, 26, val);
    break;
  case R_DAGGER_LI42:
    checkInt(ctx, loc, static_cast<int64_t>(val), 42, rel);
    insertField(loc, 22, 42, val);
    break;
  case R_DAGGER_JMP24:
    checkInt(ctx, loc, static_cast<int64_t>(val), 24, rel);
    insertField(loc, 18, 24, val);
    break;
  case R_DAGGER_CALLX32:
    checkInt(ctx, loc, static_cast<int64_t>(val), 32, rel);
    insertField(loc, 30, 32, val);
    break;
  // Experimental 128-bit fields (byte offsets, not parcels).
  case R_DAGGER_X_BR32_PCREL:
    checkInt(ctx, loc, static_cast<int64_t>(val), 32, rel);
    insertField(loc, 96, 32, val);
    break;
  case R_DAGGER_X_LI64:
    insertField(loc, 64, 64, val);
    break;
  case R_DAGGER_X_JMP32:
    checkInt(ctx, loc, static_cast<int64_t>(val), 32, rel);
    insertField(loc, 96, 32, val);
    break;
  default:
    Err(ctx) << getErrorLoc(ctx, loc) << "unrecognized relocation " << rel.type;
  }
}

void elf::setDAGGERTargetInfo(Ctx &ctx) { ctx.target.reset(new DAGGER(ctx)); }
