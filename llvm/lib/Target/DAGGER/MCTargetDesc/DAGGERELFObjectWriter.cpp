//===-- DAGGERELFObjectWriter.cpp - DAGGER ELF Writer ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERFixupKinds.h"
#include "DAGGERMCTargetDesc.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/MC/MCELFObjectWriter.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCValue.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

namespace {

class DAGGERELFObjectWriter : public MCELFObjectTargetWriter {
public:
  explicit DAGGERELFObjectWriter(uint8_t OSABI)
      : MCELFObjectTargetWriter(/*Is64Bit=*/true, OSABI, ELF::EM_DAGGER,
                                /*HasRelocationAddend=*/true) {}

protected:
  unsigned getRelocType(const MCFixup &Fixup, const MCValue &Target,
                        bool IsPCRel) const override {
    switch (Fixup.getKind()) {
    case FK_Data_1: return ELF::R_DAGGER_8;
    case FK_Data_2: return ELF::R_DAGGER_16;
    case FK_Data_4: return ELF::R_DAGGER_32;
    case FK_Data_8: return ELF::R_DAGGER_64;
    case DAGGER::fixup_dagger_br8: return ELF::R_DAGGER_BR8_PCREL;
    case DAGGER::fixup_dagger_br14: return ELF::R_DAGGER_BR14_PCREL;
    case DAGGER::fixup_dagger_br15: return ELF::R_DAGGER_BR15_PCREL;
    case DAGGER::fixup_dagger_call26: return ELF::R_DAGGER_CALL26_PCREL;
    case DAGGER::fixup_dagger_li26: return ELF::R_DAGGER_LI26;
    case DAGGER::fixup_dagger_li42: return ELF::R_DAGGER_LI42;
    case DAGGER::fixup_dagger_jmp24: return ELF::R_DAGGER_JMP24;
    case DAGGER::fixup_dagger_callx32: return ELF::R_DAGGER_CALLX32;
    case DAGGER::fixup_dagger_x_br32: return ELF::R_DAGGER_X_BR32_PCREL;
    case DAGGER::fixup_dagger_x_li64: return ELF::R_DAGGER_X_LI64;
    case DAGGER::fixup_dagger_x_jmp32: return ELF::R_DAGGER_X_JMP32;
    default:
      llvm_unreachable("invalid DAGGER fixup kind");
    }
  }
};

} // namespace

std::unique_ptr<MCObjectTargetWriter>
llvm::createDAGGERELFObjectWriter(uint8_t OSABI) {
  return std::make_unique<DAGGERELFObjectWriter>(OSABI);
}
