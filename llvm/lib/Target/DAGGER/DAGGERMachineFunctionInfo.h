//===-- DAGGERMachineFunctionInfo.h - DAGGER MF info --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_DAGGERMACHINEFUNCTIONINFO_H
#define LLVM_LIB_TARGET_DAGGER_DAGGERMACHINEFUNCTIONINFO_H

#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/Register.h"
#include "llvm/ADT/DenseMap.h"

namespace llvm {

class DAGGERMachineFunctionInfo : public MachineFunctionInfo {
  // Function contains a call: LR must be saved/restored (ABI v1).
  bool HasCalls = false;
  // Variadic function: prologue copies mailbox slots 0-7 to the 64-byte
  // save area at [SP_entry-64, SP_entry); NamedSlots is the number of ABI
  // slots consumed by named arguments (va_start base computation).
  bool IsVarArg = false;
  unsigned NamedSlots = 0;
  // Hidden sret pointer vreg (formal argument), returned in h0.0.
  Register SRetReg;
  // Frame indices created lazily by frame lowering / selector. -1 = none.
  int VarArgSaveFI = -1; // fixed object at SP_entry-64, 64 bytes
  int LRSaveFI = -1;     // saved LR slot (non-leaf functions)
  int DummyFI = -1;      // fixed object at SP_entry; triggers PEI expansion
                         // of outgoing/incoming/va_start pseudos

  // Phase 4: vreg -> home frame slot, recorded by the selector for every
  // virtual value so the allocator can memory-home live-ins/live-outs and
  // fallback values (block-entry state is skeleton state in stage 4a).
  DenseMap<Register, int> SlotFI;

public:
  void setSlotFI(Register R, int FI) { SlotFI[R] = FI; }
  int getSlotFI(Register R) const {
    auto It = SlotFI.find(R);
    return It == SlotFI.end() ? -1 : It->second;
  }
  DAGGERMachineFunctionInfo(const Function &F,
                            const TargetSubtargetInfo *STI) {}

  bool hasCalls() const { return HasCalls; }
  void setHasCalls() { HasCalls = true; }

  bool isVarArg() const { return IsVarArg; }
  unsigned getNamedSlots() const { return NamedSlots; }
  void setVarArg(unsigned Named) {
    IsVarArg = true;
    NamedSlots = Named;
  }

  Register getSRetReg() const { return SRetReg; }
  void setSRetReg(Register R) { SRetReg = R; }

  int getVarArgSaveFI() const { return VarArgSaveFI; }
  void setVarArgSaveFI(int FI) { VarArgSaveFI = FI; }
  int getLRSaveFI() const { return LRSaveFI; }
  void setLRSaveFI(int FI) { LRSaveFI = FI; }
  int getDummyFI() const { return DummyFI; }
  void setDummyFI(int FI) { DummyFI = FI; }
};

} // namespace llvm

#endif
