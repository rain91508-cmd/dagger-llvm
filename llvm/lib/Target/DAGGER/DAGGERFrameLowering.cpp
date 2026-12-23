//===-- DAGGERFrameLowering.cpp - DAGGER Frame Lowering -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Prologue: setf 0.0, addsp -StackSize, save LR (non-leaf), copy mailbox
// to the vararg save area (variadic). Epilogue: load LR + SETLR, addsp
// +StackSize, before RET. Neither writes hand 0, so mailbox arguments
// survive the prologue and return values survive the epilogue (ABI v1).
//===----------------------------------------------------------------------===//

#include "DAGGERFrameLowering.h"
#include "DAGGERAlloc.h"
#include "DAGGERInstrBuilder.h"
#include "DAGGERMachineFunctionInfo.h"
#include "DAGGERSubtarget.h"
#include "MCTargetDesc/DAGGERExpConfig.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;
using namespace llvm::daggeremit;

DAGGERFrameLowering::DAGGERFrameLowering(const DAGGERSubtarget &ST)
    : TargetFrameLowering(StackGrowsDown, Align(16), 0, Align(16)) {}

// SP += Imm (addsp stack-adjust class; LI+ADD+SETSP for large frames).
static void emitAdjustSP(MachineBasicBlock &MBB,
                         MachineBasicBlock::iterator It, const DebugLoc &DL,
                         int64_t Imm) {
  if (Imm == 0)
    return;
  if (Imm >= -32768 && Imm <= 32767) {
    // Experimental dest=0 re-imposes the current destination rules
    // and Sail rejects spec destinations there (the current ISA
    // stack-adjust class has no wide-format form at dest=0), so
    // adjust through the frame scratch hand + SETSP instead. The
    // hand-only destination leaves the fiber register untouched,
    // as the spec destination does.
    if (expEnabled() && !expLimits().Dest) {
      emit(MBB, It, DL, DAGGER::ADDI48, {0, dstHand(3), srcSp(), Imm});
      emit(MBB, It, DL, DAGGER::SETSP, {srcHand(3, 0)});
    } else if (Imm >= -64 && Imm <= 63)
      emit(MBB, It, DL, DAGGER::ADDI32, {0, dstSpecSP(), srcSp(), Imm});
    else
      emit(MBB, It, DL, DAGGER::ADDI48, {0, dstSpecSP(), srcSp(), Imm});
    return;
  }
  emitLi(MBB, It, DL, 3, Imm);
  emit(MBB, It, DL, DAGGER::ADD48, {0, dstDual(3), srcHand(3, 0), srcSp()});
  emit(MBB, It, DL, DAGGER::SETSP, {srcHand(3, 0)});
}

void DAGGERFrameLowering::processFunctionBeforeFrameFinalized(
    MachineFunction &MF, RegScavenger *RS) const {
  MachineFrameInfo &MFI = MF.getFrameInfo();
  auto *Info = MF.getInfo<DAGGERMachineFunctionInfo>();

  if (MFI.hasVarSizedObjects())
    report_fatal_error(
        "DAGGER skeleton: dynamic alloca/VLA not supported (fixed frames "
        "only, ABI v1)");

  for (int I = MFI.getObjectIndexBegin(), E = MFI.getObjectIndexEnd(); I != E;
       ++I) {
    if (MFI.isDeadObjectIndex(I))
      continue;
    if (MFI.getObjectAlign(I) > Align(16))
      report_fatal_error(
          "DAGGER skeleton: stack object alignment over 16 not supported "
          "(SP is 16-byte aligned, no realignment)");
  }

  if (Info->isVarArg() && Info->getVarArgSaveFI() < 0)
    Info->setVarArgSaveFI(MFI.CreateFixedObject(64, -64, true));
  if (Info->hasCalls() && Info->getLRSaveFI() < 0)
    Info->setLRSaveFI(MFI.CreateStackObject(8, Align(8), false));
}

void DAGGERFrameLowering::emitPrologue(MachineFunction &MF,
                                       MachineBasicBlock &MBB) const {
  MachineFrameInfo &MFI = MF.getFrameInfo();
  auto *Info = MF.getInfo<DAGGERMachineFunctionInfo>();
  MachineBasicBlock::iterator It = MBB.begin();
  DebugLoc DL;
  int64_t StackSize = MFI.getStackSize();

  emitSetf00(MBB, It, DL);
  emitAdjustSP(MBB, It, DL, -StackSize);

  if (Info->getLRSaveFI() >= 0) {
    int64_t Off = StackSize + MFI.getObjectOffset(Info->getLRSaveFI());
    emitAddImmToHand(MBB, It, DL, 3, srcSp(), Off);
    emitStoreDesc(MBB, It, DL, 8,
                    frameStoreClass(daggeralloc::contractEnabled()));
    emitPhase(MBB, It, DL, 14, srcHand(3, 0));
    emitPhase(MBB, It, DL, 15, srcLr());
  }

  if (Info->isVarArg()) {
    // Copy mailbox slots 0-7 into [SP_entry-64, SP_entry). Reads h0.i,
    // writes no hand 0: named-argument capture afterwards still sees the
    // mailbox at ABI distances.
    for (int I = 0; I < 8; ++I) {
      int64_t Off = StackSize - 64 + I * 8;
      emitAddImmToHand(MBB, It, DL, 3, srcSp(), Off);
      emitStoreDesc(MBB, It, DL, 8,
                    frameStoreClass(daggeralloc::contractEnabled()));
      emitPhase(MBB, It, DL, 14, srcHand(3, 0));
      emitPhase(MBB, It, DL, 15, srcHand(0, I));
    }
  }
}

void DAGGERFrameLowering::emitEpilogue(MachineFunction &MF,
                                       MachineBasicBlock &MBB) const {
  MachineFrameInfo &MFI = MF.getFrameInfo();
  auto *Info = MF.getInfo<DAGGERMachineFunctionInfo>();
  DebugLoc DL;
  int64_t StackSize = MFI.getStackSize();

  // Insert before RET (the return pseudo survives to the asm printer).
  MachineBasicBlock::iterator It = MBB.end();
  for (auto I = MBB.begin(), E = MBB.end(); I != E; ++I)
    if (I->isReturn()) {
      It = I;
      break;
    }
  assert(It != MBB.end() && "epilogue in block without RET");

  if (Info->getLRSaveFI() >= 0) {
    int64_t Off = StackSize + MFI.getObjectOffset(Info->getLRSaveFI());
    emitAddImmToHand(MBB, It, DL, 3, srcSp(), Off);
    emitLoadDesc(MBB, It, DL, 8, /*kind se*/ 0);
    emitPhase(MBB, It, DL, 13, srcHand(3, 0));
    emit(MBB, It, DL, DAGGER::SETLR, {srcWindow()});
  }
  emitAdjustSP(MBB, It, DL, StackSize);
}
