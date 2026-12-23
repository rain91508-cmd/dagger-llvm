//===-- DAGGERMCCodeEmitter.cpp - DAGGER code emission --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGEREncoding.h"
#include "DAGGERExpEncoding.h"
#include "DAGGERFixupKinds.h"
#include "DAGGERMCTargetDesc.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;
using namespace llvm::dagger;

namespace {

class DAGGERMCCodeEmitter : public MCCodeEmitter {
  MCContext &Ctx;
  const MCInstrInfo &MCII;

public:
  DAGGERMCCodeEmitter(MCContext &Ctx, const MCInstrInfo &MCII)
      : Ctx(Ctx), MCII(MCII) {}

  void encodeInstruction(const MCInst &MI, SmallVectorImpl<char> &CB,
                         SmallVectorImpl<MCFixup> &Fixups,
                         const MCSubtargetInfo &STI) const override;
};

uint16_t fixupKindFor(const Field &Fd) {
  switch (Fd.Kind) {
  case FieldKind::Target:
    switch (Fd.Width) {
    case 8: return DAGGER::fixup_dagger_br8;
    case 14: return DAGGER::fixup_dagger_br14;
    case 15: return DAGGER::fixup_dagger_br15;
    case 26: return DAGGER::fixup_dagger_call26;
    }
    break;
  case FieldKind::ImmAbs:
    return Fd.Width == 26 ? DAGGER::fixup_dagger_li26
                          : DAGGER::fixup_dagger_li42;
  case FieldKind::ByteOff:
    return Fd.Width == 24 ? DAGGER::fixup_dagger_jmp24
                          : DAGGER::fixup_dagger_callx32;
  default:
    break;
  }
  llvm_unreachable("expr operand in non-expr field");
}

bool isPCRel(const Field &Fd) { return Fd.Kind == FieldKind::Target; }

} // namespace

void DAGGERMCCodeEmitter::encodeInstruction(
    const MCInst &MI, SmallVectorImpl<char> &CB,
    SmallVectorImpl<MCFixup> &Fixups, const MCSubtargetInfo &STI) const {
  if (expEnabled()) {
    // Experimental 128-bit encoding: validate against the active
    // limits so compiler emission fails loudly instead of producing
    // trapping code (the assembler parser reports the same checks
    // with source locations).
    if (auto Err = validateX(MI))
      report_fatal_error(Twine("dagger experimental emission: ") + *Err);
    XEncoded E = xEncode(MI);
    if (E.Fix != XFixup::None) {
      unsigned Kind = E.Fix == XFixup::Br32   ? DAGGER::fixup_dagger_x_br32
                      : E.Fix == XFixup::Li64 ? DAGGER::fixup_dagger_x_li64
                                              : DAGGER::fixup_dagger_x_jmp32;
      Fixups.push_back(MCFixup::create(
          0, MI.getOperand(E.FixOperand).getExpr(), MCFixupKind(Kind),
          E.Fix == XFixup::Br32));
    }
    support::endian::write(CB, E.Lo, llvm::endianness::little);
    support::endian::write(CB, E.Hi, llvm::endianness::little);
    const Form *F = formForOpcode(MI.getOpcode());
    if (F && F->Syn == Syntax::Ldesc) {
      for (unsigned I = 3; I < MI.getNumOperands(); ++I) {
        uint64_t T = static_cast<uint64_t>(MI.getOperand(I).getImm());
        support::endian::write(CB, T, llvm::endianness::little);
      }
    }
    return;
  }
  const Form *F = formForOpcode(MI.getOpcode());
  assert(F && "unknown DAGGER opcode");
  uint64_t Bits = F->Fixed;
  for (const Field &Fd : F->Fields) {
    if (Fd.Width == 0)
      continue;
    const MCOperand &MO = MI.getOperand(Fd.Op);
    if (MO.isExpr()) {
      Fixups.push_back(
          MCFixup::create(0, MO.getExpr(), fixupKindFor(Fd), isPCRel(Fd)));
      continue;
    }
    uint64_t V = static_cast<uint64_t>(MO.getImm());
    uint64_t Mask = Fd.Width == 64 ? ~0ULL : ((1ULL << Fd.Width) - 1);
    Bits |= (V & Mask) << Fd.Pos;
  }
  for (int I = 0; I < F->Size; ++I)
    CB.push_back(static_cast<char>((Bits >> (8 * I)) & 0xFF));
  // LDESC literal templates ride as extra operands (disassembly path);
  // the assembler emits them via .pfdesc directives instead.
  if (F->Syn == Syntax::Ldesc) {
    for (unsigned I = 3; I < MI.getNumOperands(); ++I) {
      uint64_t T = static_cast<uint64_t>(MI.getOperand(I).getImm());
      support::endian::write(CB, T, llvm::endianness::little);
    }
  }
}

MCCodeEmitter *llvm::createDAGGERMCCodeEmitter(const MCInstrInfo &MCII,
                                               MCContext &Ctx) {
  return new DAGGERMCCodeEmitter(Ctx, MCII);
}
