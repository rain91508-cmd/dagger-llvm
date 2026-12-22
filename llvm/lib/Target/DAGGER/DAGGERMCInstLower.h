//===-- DAGGERMCInstLower.h - DAGGER MCInst Lowering --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_DAGGERMCINSTLOWER_H
#define LLVM_LIB_TARGET_DAGGER_DAGGERMCINSTLOWER_H

namespace llvm {

class AsmPrinter;
class MachineInstr;
class MCInst;
class MCOperand;

class DAGGERMCInstLower {
  AsmPrinter &Printer;

public:
  explicit DAGGERMCInstLower(AsmPrinter &Printer) : Printer(Printer) {}

  void lower(const MachineInstr *MI, MCInst &OutMI) const;
  MCOperand lowerOperand(const MachineInstr *MI, unsigned OpIdx) const;
};

} // namespace llvm

#endif
