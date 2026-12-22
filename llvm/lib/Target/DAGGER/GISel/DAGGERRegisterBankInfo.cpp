//===-- DAGGERRegisterBankInfo.cpp - DAGGER Register Banks --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// One bank for everything: banks carry no allocation meaning in the
// memory-home skeleton. Every register operand maps to the GPR bank;
// s128 operands map as two 64-bit partial mappings.
//===----------------------------------------------------------------------===//

#include "DAGGERRegisterBankInfo.h"
#include "../DAGGERRegisterInfo.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"

using namespace llvm;

#define GET_TARGET_REGBANK_IMPL
#include "DAGGERGenRegisterBank.inc"

DAGGERRegisterBankInfo::DAGGERRegisterBankInfo() = default;

const RegisterBankInfo::InstructionMapping &
DAGGERRegisterBankInfo::getInstrMapping(const MachineInstr &MI) const {
  const MachineFunction &MF = *MI.getParent()->getParent();
  const MachineRegisterInfo &MRI = MF.getRegInfo();

  SmallVector<const ValueMapping *, 8> Opds;
  for (const MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.getReg().isVirtual()) {
      Opds.push_back(nullptr);
      continue;
    }
    LLT Ty = MRI.getType(MO.getReg());
    unsigned Size = Ty.isValid() ? Ty.getSizeInBits() : 64;
    // s128 operands get a single 128-bit partial mapping; bank size is
    // not enforced for assignment and no allocator runs.
    Opds.push_back(&getValueMapping(0, Size ? Size : 64, DAGGER::GPRRegBank));
  }
  // Copy-like instructions map only the definition operand.
  bool IsCopyLike = MI.isCopy() || MI.isPHI() ||
                    MI.getOpcode() == TargetOpcode::REG_SEQUENCE;
  if (IsCopyLike)
    Opds.resize(1);
  return getInstructionMapping(
      DefaultMappingID, /*Cost=*/1, getOperandsMapping(Opds),
      IsCopyLike ? 1 : MI.getNumOperands());
}
