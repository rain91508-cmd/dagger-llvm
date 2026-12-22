//===-- DAGGERRegisterBankInfo.h - DAGGER Register Banks ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_GISEL_DAGGERREGISTERBANKINFO_H
#define LLVM_LIB_TARGET_DAGGER_GISEL_DAGGERREGISTERBANKINFO_H

#include "llvm/CodeGen/RegisterBankInfo.h"

#define GET_REGBANK_DECLARATIONS
#include "DAGGERGenRegisterBank.inc"
#undef GET_REGBANK_DECLARATIONS

namespace llvm {

class DAGGERGenRegisterBankInfo : public RegisterBankInfo {
protected:
#define GET_TARGET_REGBANK_CLASS
#include "DAGGERGenRegisterBank.inc"
#undef GET_TARGET_REGBANK_CLASS
};

class DAGGERRegisterBankInfo final : public DAGGERGenRegisterBankInfo {
public:
  DAGGERRegisterBankInfo();

  const InstructionMapping &
  getInstrMapping(const MachineInstr &MI) const override;
};

} // namespace llvm

#endif
