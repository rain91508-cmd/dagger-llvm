//===-- DAGGERFrameLowering.h - DAGGER Frame Lowering -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// ABI v1 frame (dagger repo docs/design/llvm-backend.md): SP grows down,
// 16-byte aligned at calls and entry, no frame pointer, no red zone.
// Layout from SP_entry downward: incoming stack arguments (above), 64-byte
// vararg save area (variadic functions), saved LR (non-leaf), vreg slots
// and locals, outgoing stack-argument area (reserved call frame at the
// bottom). PEI assigns object offsets; the vararg area is a fixed object
// at SP_entry-64 so PEI allocates everything else below it.
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_DAGGERFRAMELOWERING_H
#define LLVM_LIB_TARGET_DAGGER_DAGGERFRAMELOWERING_H

#include "llvm/CodeGen/TargetFrameLowering.h"

namespace llvm {

class DAGGERSubtarget;

class DAGGERFrameLowering : public TargetFrameLowering {
public:
  explicit DAGGERFrameLowering(const DAGGERSubtarget &ST);

  void emitPrologue(MachineFunction &MF, MachineBasicBlock &MBB) const override;
  void emitEpilogue(MachineFunction &MF, MachineBasicBlock &MBB) const override;

  bool hasFPImpl(const MachineFunction &MF) const override { return false; }

  // Reserved call frame: ADJCALLSTACKDOWN/UP only size the outgoing
  // area; SP moves once in the prologue/epilogue.
  MachineBasicBlock::iterator eliminateCallFramePseudoInstr(
      MachineFunction &MF, MachineBasicBlock &MBB,
      MachineBasicBlock::iterator MI) const override {
    return MBB.erase(MI);
  }

  void processFunctionBeforeFrameFinalized(MachineFunction &MF,
                                           RegScavenger *RS) const override;
};

} // namespace llvm

#endif
