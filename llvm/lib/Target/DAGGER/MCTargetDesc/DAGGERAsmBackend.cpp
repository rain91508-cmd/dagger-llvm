//===-- DAGGERAsmBackend.cpp - DAGGER Assembler Backend -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Fixups sit at fragment offset 0 (the instruction address) with the field
// bit position as TargetOffset, so PC-relative values are target - PC of
// the instruction itself, matching the parcel-offset convention
// (isa-encoding.md section 0). No relaxation in v1: out-of-range branch /
// call targets are errors, not widened sequences.
//===----------------------------------------------------------------------===//

#include "DAGGERExpConfig.h"
#include "DAGGERFixupKinds.h"
#include "DAGGERMCTargetDesc.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAssembler.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

namespace {

struct FixupSpec {
  const char *Name;
  unsigned BitPos;
  unsigned Width;
  bool PCRelParcels; // value is a byte distance, field holds parcels
  bool Signed;
};

// Must match DAGGERFixupKinds.h order.
const FixupSpec Specs[] = {
    {"fixup_dagger_br8", 8, 8, true, true},
    {"fixup_dagger_br14", 31, 14, true, true},
    {"fixup_dagger_br15", 17, 15, true, true},
    {"fixup_dagger_call26", 6, 26, true, true},
    {"fixup_dagger_li26", 22, 26, false, true},
    {"fixup_dagger_li42", 22, 42, false, true},
    {"fixup_dagger_jmp24", 18, 24, false, true},
    {"fixup_dagger_callx32", 30, 32, false, true},
    {"fixup_dagger_x_br32", 96, 32, false, true},
    {"fixup_dagger_x_li64", 64, 64, false, true},
    {"fixup_dagger_x_jmp32", 96, 32, false, true},
};
static_assert(std::size(Specs) == DAGGER::NumTargetFixupKinds,
              "fixup spec table out of sync");

class DAGGERAsmBackend : public MCAsmBackend {
  uint8_t OSABI;

public:
  DAGGERAsmBackend(const MCSubtargetInfo &STI, uint8_t OSABI)
      : MCAsmBackend(llvm::endianness::little), OSABI(OSABI) {}

  void applyFixup(const MCFragment &F, const MCFixup &Fixup,
                  const MCValue &Target, uint8_t *Data, uint64_t Value,
                  bool IsResolved) override;

  std::unique_ptr<MCObjectTargetWriter>
  createObjectTargetWriter() const override {
    return createDAGGERELFObjectWriter(OSABI);
  }

  MCFixupKindInfo getFixupKindInfo(MCFixupKind Kind) const override {
    if (Kind < FirstTargetFixupKind)
      return MCAsmBackend::getFixupKindInfo(Kind);
    const FixupSpec &S = Specs[Kind - FirstTargetFixupKind];
    return {S.Name, S.BitPos, S.Width,
            0};
  }

  bool writeNopData(raw_ostream &OS, uint64_t Count,
                    const MCSubtargetInfo *STI) const override {
    if (dagger::expEnabled()) {
      if (Count % 16 != 0)
        return false;
      // Experimental nop: x.pad 0, h1, 0 (op 14, dst_hand 1).
      static const char XNop[16] = {0x0E, 0, 0, 0x01};
      for (uint64_t I = 0; I < Count / 16; ++I)
        OS.write(XNop, 16);
      return true;
    }
    if (Count % 2 != 0)
      return false;
    // Canonical nop: pad h1, 0 (isa-encoding.md section 8.3).
    for (uint64_t I = 0; I < Count / 2; ++I)
      OS.write("\x84\x00", 2);
    return true;
  }
};

} // namespace

void DAGGERAsmBackend::applyFixup(const MCFragment &F, const MCFixup &Fixup,
                                  const MCValue &Target, uint8_t *Data,
                                  uint64_t Value, bool IsResolved) {
  maybeAddReloc(F, Fixup, Target, Value, IsResolved);
  if (Fixup.getKind() < FirstTargetFixupKind) {
    // Generic data fixups (.word symbol etc.): standard handling.
    if (!IsResolved)
      return;
    MCFixupKindInfo Info = getFixupKindInfo(Fixup.getKind());
    uint64_t V = Value << Info.TargetOffset;
    unsigned NumBytes = alignTo(Info.TargetSize + Info.TargetOffset, 8) / 8;
    for (unsigned I = 0; I != NumBytes; ++I)
      Data[I] |= uint8_t((V >> (I * 8)) & 0xFF);
    return;
  }
  if (!IsResolved)
    return; // relocation carries the addend; field stays zero
  const FixupSpec &S = Specs[Fixup.getKind() - FirstTargetFixupKind];
  int64_t V = static_cast<int64_t>(Value);
  MCContext &Ctx = getContext();
  if (S.PCRelParcels) {
    if (V & 1) {
      Ctx.reportError(Fixup.getLoc(),
                      "branch target must be 2-byte aligned");
      return;
    }
    V /= 2;
  }
  if (S.Width < 64) {
    int64_t Lo = -(1LL << (S.Width - 1)), Hi = (1LL << (S.Width - 1)) - 1;
    if (V < Lo || V > Hi) {
      Ctx.reportError(Fixup.getLoc(), "fixup value out of range for field");
      return;
    }
  }
  unsigned __int128 Bits =
      (unsigned __int128)(static_cast<uint64_t>(V) &
                          ((S.Width == 64) ? ~0ULL : ((1ULL << S.Width) - 1)))
      << S.BitPos;
  unsigned NumBytes = alignTo(S.BitPos + S.Width, 8) / 8;
  for (unsigned I = 0; I != NumBytes; ++I)
    Data[I] |= uint8_t((Bits >> (I * 8)) & 0xFF);
}

MCAsmBackend *llvm::createDAGGERMCAsmBackend(const Target &T,
                                             const MCSubtargetInfo &STI,
                                             const MCRegisterInfo &MRI,
                                             const MCTargetOptions &Options) {
  return new DAGGERAsmBackend(STI, Options.getABIName() == "GNU" ? 3 : 0);
}
