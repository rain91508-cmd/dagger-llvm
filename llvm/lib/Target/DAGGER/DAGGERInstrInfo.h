//===-- DAGGERInstrInfo.h - DAGGER Instruction Information --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_DAGGERINSTRINFO_H
#define LLVM_LIB_TARGET_DAGGER_DAGGERINSTRINFO_H

#include "DAGGERRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"

#define GET_INSTRINFO_HEADER
#include "DAGGERGenInstrInfo.inc"

namespace llvm {

class DAGGERSubtarget;

class DAGGERInstrInfo : public DAGGERGenInstrInfo {
public:
  explicit DAGGERInstrInfo(const DAGGERSubtarget &STI);

  // Branch analysis is refused: the selector emits final-form branch
  // templates (inverted BR32 over JMP.X) whose layout no pass may change.
  bool analyzeBranch(MachineBasicBlock &MBB, MachineBasicBlock *&TBB,
                     MachineBasicBlock *&FBB,
                     SmallVectorImpl<MachineOperand> &Cond,
                     bool AllowModify = false) const override {
    return true;
  }
  unsigned insertBranch(MachineBasicBlock &MBB, MachineBasicBlock *TBB,
                        MachineBasicBlock *FBB, ArrayRef<MachineOperand> Cond,
                        const DebugLoc &DL,
                        int *BytesAdded = nullptr) const override;
  unsigned removeBranch(MachineBasicBlock &MBB,
                        int *BytesRemoved = nullptr) const override;

  void copyPhysReg(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                   const DebugLoc &DL, Register DestReg, Register SrcReg,
                   bool KillSrc, bool RenamableDest = false,
                   bool RenamableSrc = false) const override;
  void storeRegToStackSlot(MachineBasicBlock &MBB,
                           MachineBasicBlock::iterator I, Register SrcReg,
                           bool isKill, int FrameIndex,
                           const TargetRegisterClass *RC, Register VReg,
                           MachineInstr::MIFlag Flags) const override;
  void loadRegFromStackSlot(MachineBasicBlock &MBB,
                            MachineBasicBlock::iterator I, Register DestReg,
                            int FrameIndex, const TargetRegisterClass *RC,
                            Register VReg, unsigned SubReg = 0,
                            MachineInstr::MIFlag Flags =
                                MachineInstr::NoFlags) const override;
};

// Expand one frame pseudo (LOAD_SLOT/STORE_SLOT/LOAD_INCOMING/
// STORE_OUTGOING/ADDR_SLOT/STORE_BYTES/VA_START) at II into final-form
// instructions; erases the pseudo. Called from eliminateFrameIndex once
// PEI has assigned frame offsets. SPAdj is unused (reserved call frame).
bool expandDAGGERFramePseudo(MachineBasicBlock::iterator II);

} // namespace llvm

#endif
