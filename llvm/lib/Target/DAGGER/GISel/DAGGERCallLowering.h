//===-- DAGGERCallLowering.h - DAGGER Call Lowering ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// ABI v1 (dagger repo docs/design/llvm-backend.md, ruling 36): unified
// 64-bit slots, slots 0-7 in the lane-0 hand-0 mailbox published
// descending (slot i at h0.i), slots >= 8 on the stack at
// [SP_entry + (i-8)*8], returns in h0.0/h0.1. This class only assigns
// slots and emits CAPTURE_*/PUBLISH_*/CALL/RET pseudos; the selector
// expands them into final-form templates.
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_GISEL_DAGGERCALLLOWERING_H
#define LLVM_LIB_TARGET_DAGGER_GISEL_DAGGERCALLLOWERING_H

#include "llvm/CodeGen/GlobalISel/CallLowering.h"

namespace llvm {

class DAGGERTargetLowering;

class DAGGERCallLowering : public CallLowering {
public:
  explicit DAGGERCallLowering(const DAGGERTargetLowering &TLI);

  using CallLowering::splitToValueTypes;

  bool canLowerReturn(MachineFunction &MF, CallingConv::ID CallConv,
                      SmallVectorImpl<BaseArgInfo> &Outs,
                      bool IsVarArg) const override;

  bool lowerFormalArguments(MachineIRBuilder &MIRBuilder, const Function &F,
                            ArrayRef<ArrayRef<Register>> VRegs,
                            FunctionLoweringInfo &FLI) const override;

  bool lowerCall(MachineIRBuilder &MIRBuilder,
                 CallLoweringInfo &Info) const override;

  bool lowerReturn(MachineIRBuilder &MIRBuilder, const Value *Val,
                   ArrayRef<Register> VRegs,
                   FunctionLoweringInfo &FLI) const override;
};

} // namespace llvm

#endif
