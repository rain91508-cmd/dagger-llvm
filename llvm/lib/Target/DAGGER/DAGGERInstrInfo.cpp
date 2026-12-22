//===-- DAGGERInstrInfo.cpp - DAGGER Instruction Information -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERInstrInfo.h"
#include "DAGGERSubtarget.h"
#include "DAGGERInstrBuilder.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;
using namespace llvm::daggeremit;

#define GET_INSTRINFO_CTOR_DTOR
#include "DAGGERGenInstrInfo.inc"

DAGGERInstrInfo::DAGGERInstrInfo(const DAGGERSubtarget &STI)
    : DAGGERGenInstrInfo(STI, *STI.getRegisterInfo(),
                         DAGGER::ADJCALLSTACKDOWN, DAGGER::ADJCALLSTACKUP,
                         ~0u, DAGGER::RET) {}

unsigned DAGGERInstrInfo::insertBranch(MachineBasicBlock &MBB,
                                       MachineBasicBlock *TBB,
                                       MachineBasicBlock *FBB,
                                       ArrayRef<MachineOperand> Cond,
                                       const DebugLoc &DL,
                                       int *BytesAdded) const {
  llvm_unreachable("DAGGER: insertBranch refused (final-form templates)");
}

unsigned DAGGERInstrInfo::removeBranch(MachineBasicBlock &MBB,
                                       int *BytesRemoved) const {
  llvm_unreachable("DAGGER: removeBranch refused (final-form templates)");
}

void DAGGERInstrInfo::copyPhysReg(MachineBasicBlock &MBB,
                                  MachineBasicBlock::iterator I,
                                  const DebugLoc &DL, Register DestReg,
                                  Register SrcReg, bool KillSrc,
                                  bool RenamableDest, bool RenamableSrc) const {
  llvm_unreachable("DAGGER: no physical register copies in the skeleton");
}

void DAGGERInstrInfo::storeRegToStackSlot(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator I, Register SrcReg,
    bool isKill, int FrameIndex, const TargetRegisterClass *RC, Register VReg,
    MachineInstr::MIFlag Flags) const {
  llvm_unreachable("DAGGER: no register spill slots in the skeleton");
}

void DAGGERInstrInfo::loadRegFromStackSlot(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator I, Register DestReg,
    int FrameIndex, const TargetRegisterClass *RC, Register VReg,
    unsigned SubReg, MachineInstr::MIFlag Flags) const {
  llvm_unreachable("DAGGER: no register spill slots in the skeleton");
}

// Address of a frame object (+ addend) as an offset from the current SP.
// PEI object offsets are relative to SP_entry; SP = SP_entry - StackSize.
static int64_t frameOffsetFromSP(const MachineFunction &MF, int FI,
                                 int64_t Addend) {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  return static_cast<int64_t>(MFI.getStackSize()) + MFI.getObjectOffset(FI) +
         Addend;
}

bool llvm::expandDAGGERFramePseudo(MachineBasicBlock::iterator II) {
  MachineInstr &MI = *II;
  MachineBasicBlock &MBB = *MI.getParent();
  MachineFunction &MF = *MBB.getParent();
  DebugLoc DL = MI.getDebugLoc();
  unsigned Opcode = MI.getOpcode();

  auto loadFromSPOffset = [&](int64_t Off) {
    // h3 = SP + Off; ldop.d unknown; >h13 = h3.0. Result in window.
    emitAddImmToHand(MBB, II, DL, 3, SrcSp, Off);
    emitLoadDesc(MBB, II, DL, 8, /*kind se (D: no extension)*/ 0);
    emitPhase(MBB, II, DL, 13, srcHand(3, 0));
  };
  auto storeToSPOffset = [&](int64_t Off, int64_t Src) {
    // h3 = SP + Off; stop.d class 0; >h14 = h3.0; >h15 = Src.
    emitAddImmToHand(MBB, II, DL, 3, SrcSp, Off);
    emitStoreDesc(MBB, II, DL, 8);
    emitPhase(MBB, II, DL, 14, srcHand(3, 0));
    emitPhase(MBB, II, DL, 15, Src);
  };

  switch (Opcode) {
  case TargetOpcode::LIFETIME_START:
  case TargetOpcode::LIFETIME_END:
    // Lifetime markers carry a frame index but no code; drop them.
    break;
  case DAGGER::LOAD_SLOT: {
    int FI = MI.getOperand(0).getIndex();
    loadFromSPOffset(frameOffsetFromSP(MF, FI, MI.getOperand(1).getImm()));
    break;
  }
  case DAGGER::STORE_SLOT: {
    int FI = MI.getOperand(0).getIndex();
    storeToSPOffset(frameOffsetFromSP(MF, FI, MI.getOperand(1).getImm()),
                    MI.getOperand(2).getImm());
    break;
  }
  case DAGGER::LOAD_INCOMING: {
    // Incoming stack slot at [SP_entry + Off].
    int64_t Off = static_cast<int64_t>(MF.getFrameInfo().getStackSize()) +
                  MI.getOperand(1).getImm();
    loadFromSPOffset(Off);
    break;
  }
  case DAGGER::STORE_OUTGOING: {
    // Outgoing stack slot at [SP + Off] (reserved call frame bottom).
    storeToSPOffset(MI.getOperand(1).getImm(), MI.getOperand(2).getImm());
    break;
  }
  case DAGGER::ADDR_SLOT: {
    int FI = MI.getOperand(0).getIndex();
    int64_t Off = frameOffsetFromSP(MF, FI, MI.getOperand(1).getImm());
    emitAddImmToHand(MBB, II, DL, 1, SrcSp, Off);
    break;
  }
  case DAGGER::STORE_BYTES: {
    int FI = MI.getOperand(0).getIndex();
    int64_t Base = frameOffsetFromSP(MF, FI, MI.getOperand(1).getImm());
    int64_t Size = MI.getOperand(2).getImm();
    int64_t Src = MI.getOperand(3).getImm();
    // Store the low Size bytes of Src, largest chunk first. Value shifts
    // go through h2, addresses through h3; Src names neither (selector
    // convention: value in h1).
    int64_t Done = 0;
    while (Done < Size) {
      int64_t Remain = Size - Done;
      unsigned Chunk = Remain >= 8 ? 8 : Remain >= 4 ? 4 : Remain >= 2 ? 2 : 1;
      int64_t ValSrc = Src;
      if (Done != 0) {
        emitShiftImm(MBB, II, DL, DAGGER::SRLI32, 2, Src, int(Done * 8));
        ValSrc = srcHand(2, 0);
      }
      emitAddImmToHand(MBB, II, DL, 3, SrcSp, Base + Done);
      emitStoreDesc(MBB, II, DL, Chunk);
      emitPhase(MBB, II, DL, 14, srcHand(3, 0));
      emitPhase(MBB, II, DL, 15, ValSrc);
      Done += Chunk;
    }
    break;
  }
  case DAGGER::VA_START: {
    // va_list address in h4.0 (selector convention). Store
    // SP_entry - 64 + named*8 through it.
    int64_t Named = MI.getOperand(1).getImm();
    int64_t Off = static_cast<int64_t>(MF.getFrameInfo().getStackSize()) -
                  64 + Named * 8;
    emitAddImmToHand(MBB, II, DL, 1, SrcSp, Off);
    emitStoreDesc(MBB, II, DL, 8);
    emitPhase(MBB, II, DL, 14, srcHand(4, 0));
    emitPhase(MBB, II, DL, 15, srcHand(1, 0));
    break;
  }
  default:
    llvm_unreachable("DAGGER: unexpected frame pseudo in eliminateFrameIndex");
  }
  MI.eraseFromParent();
  return true;
}
