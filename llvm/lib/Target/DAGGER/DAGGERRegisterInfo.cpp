//===-- DAGGERRegisterInfo.cpp - DAGGER Register Information -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERRegisterInfo.h"
#include "DAGGERFrameLowering.h"
#include "DAGGERInstrInfo.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"

using namespace llvm;

#define GET_REGINFO_TARGET_DESC
#include "DAGGERGenRegisterInfo.inc"

DAGGERRegisterInfo::DAGGERRegisterInfo() : DAGGERGenRegisterInfo(DAGGER::LR) {}

const MCPhysReg *
DAGGERRegisterInfo::getCalleeSavedRegs(const MachineFunction *MF) const {
  // ABI v1: no callee-saved hands/fiber registers; SP/LR/pfsp/TLS/tvec/frm
  // discipline is handled by frame lowering and the selector, not CSR spill.
  static const MCPhysReg CalleeSaved[] = {0};
  return CalleeSaved;
}

BitVector DAGGERRegisterInfo::getReservedRegs(const MachineFunction &MF) const {
  BitVector Reserved(getNumRegs());
  // SP/LR are specials, X0-X7 fictional: nothing is allocatable.
  for (unsigned I = 0, E = getNumRegs(); I != E; ++I)
    Reserved.set(I);
  return Reserved;
}

Register DAGGERRegisterInfo::getFrameRegister(const MachineFunction &MF) const {
  return DAGGER::SP;
}

bool DAGGERRegisterInfo::eliminateFrameIndex(MachineBasicBlock::iterator II,
                                             int SPAdj, unsigned FIOperandNum,
                                             RegScavenger *RS) const {
  // Frame pseudos expand into final-form descriptor/phase templates once
  // PEI has assigned offsets. SPAdj is always 0: the outgoing area is part
  // of the fixed frame (reserved call frame), SP never moves at call sites.
  return expandDAGGERFramePseudo(II);
}
