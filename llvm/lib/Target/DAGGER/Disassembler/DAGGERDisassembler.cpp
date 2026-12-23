//===-- DAGGERDisassembler.cpp - DAGGER Disassembler ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Table-driven decode over the generated form table. Illegal encodings
// (isa-encoding.md section 10, MC-checkable subset) fail to decode.
// LDESC consumes its literal template block; templates ride as extra
// MCInst operands so the printer can emit .pfdesc lines.
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/DAGGEREncoding.h"
#include "MCTargetDesc/DAGGERExpEncoding.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "TargetInfo/DAGGERTargetInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCDisassembler/MCDisassembler.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Endian.h"

using namespace llvm;
using namespace llvm::dagger;

namespace {

class DAGGERDisassembler : public MCDisassembler {
public:
  DAGGERDisassembler(const MCSubtargetInfo &STI, MCContext &Ctx)
      : MCDisassembler(STI, Ctx) {}

  DecodeStatus getInstruction(MCInst &Instr, uint64_t &Size,
                              ArrayRef<uint8_t> Bytes, uint64_t Address,
                              raw_ostream &CStream) const override;
};

int64_t signExtend(uint64_t V, int Width) {
  return static_cast<int64_t>(V << (64 - Width)) >> (64 - Width);
}

} // namespace

MCDisassembler::DecodeStatus DAGGERDisassembler::getInstruction(
    MCInst &Instr, uint64_t &Size, ArrayRef<uint8_t> Bytes, uint64_t Address,
    raw_ostream &CStream) const {
  Size = 0;
  if (expEnabled())
    return xDecode(Instr, Size, Bytes, Address, getContext()) ? Success
                                                               : Fail;
  if (Bytes.size() < 2)
    return Fail;
  uint16_t Parcel0 = support::endian::read16le(Bytes.data());
  int LenCode = Parcel0 & 3;
  static const int Sizes[4] = {2, 4, 6, 8};
  int InstSize = Sizes[LenCode];
  if (Bytes.size() < static_cast<size_t>(InstSize))
    return Fail;
  uint64_t Bits = 0;
  for (int I = 0; I < InstSize; ++I)
    Bits |= uint64_t(Bytes[I]) << (8 * I);

  const Form *Match = nullptr;
  for (const Form &F : Forms) {
    if (F.Size != InstSize)
      continue;
    if ((Bits & F.Mask) != F.Fixed)
      continue;
    if (F.Syn == Syntax::PushPop) {
      // PUSH/POP share the SYS pattern; sysop value distinguishes.
      int64_t Sysop = (Bits >> 7) & 0x1FF;
      int64_t N = Sysop - F.Aux;
      if (N < 1 || N > 8)
        continue;
    }
    Match = &F;
    break;
  }
  if (!Match)
    return Fail;
  const Form &F = *Match;

  // Operand values by MCInst index; expr fields become absolute targets.
  int64_t Ops[8] = {};
  const MCExpr *Exprs[8] = {};
  int NumOps = 0;
  for (const Field &Fd : F.Fields) {
    if (Fd.Width == 0)
      continue;
    NumOps = std::max(NumOps, Fd.Op + 1);
    uint64_t Raw = (Bits >> Fd.Pos) &
                   (Fd.Width == 64 ? ~0ULL : ((1ULL << Fd.Width) - 1));
    switch (Fd.Kind) {
    case FieldKind::Target: {
      int64_t Off = signExtend(Raw, Fd.Width) * 2;
      Exprs[Fd.Op] = MCConstantExpr::create(Address + Off, getContext());
      break;
    }
    case FieldKind::ImmAbs:
    case FieldKind::ByteOff:
      // Stored as a plain immediate: the field value itself. LI prints the
      // sign-extended constant; jmp/call.x print the byte offset.
      Ops[Fd.Op] = signExtend(Raw, Fd.Width);
      break;
    case FieldKind::SImm:
      Ops[Fd.Op] = signExtend(Raw, Fd.Width);
      break;
    default:
      Ops[Fd.Op] = static_cast<int64_t>(Raw);
      break;
    }
  }
  if (validate(F, Ops, daggerLaneLimit(STI)))
    return Fail;

  Instr.setOpcode(F.Opcode);
  for (int I = 0; I < NumOps; ++I) {
    if (Exprs[I])
      Instr.addOperand(MCOperand::createExpr(Exprs[I]));
    else
      Instr.addOperand(MCOperand::createImm(Ops[I]));
  }
  Size = InstSize;
  if (F.Syn == Syntax::Ldesc) {
    int64_t Cnt = Ops[2] + 1;
    if (Bytes.size() < static_cast<size_t>(8 + 8 * Cnt))
      return Fail;
    for (int64_t I = 0; I < Cnt; ++I) {
      uint64_t T = support::endian::read64le(Bytes.data() + 8 + 8 * I);
      // Template validation (ambiguity ruling 8): valid + form >= 2 illegal.
      if ((T & 1) && ((T >> 2) & 3) >= 2)
        return Fail;
      Instr.addOperand(MCOperand::createImm(static_cast<int64_t>(T)));
    }
    Size = 8 + 8 * Cnt;
  }
  return Success;
}

static MCDisassembler *createDAGGERDisassembler(const Target &T,
                                                const MCSubtargetInfo &STI,
                                                MCContext &Ctx) {
  return new DAGGERDisassembler(STI, Ctx);
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeDAGGERDisassembler() {
  TargetRegistry::RegisterMCDisassembler(getTheDAGGERTarget(),
                                         createDAGGERDisassembler);
}
