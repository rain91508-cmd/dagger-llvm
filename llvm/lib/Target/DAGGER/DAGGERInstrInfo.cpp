//===-- DAGGERInstrInfo.cpp - DAGGER Instruction Information -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERInstrInfo.h"
#include "DAGGERAlloc.h"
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


// LI into HAND h3 at absolute placement Abs (fiber register untouched).
static void emitLiHand3(MachineBasicBlock &MBB,
                        MachineBasicBlock::iterator It, const DebugLoc &DL,
                        int64_t Abs, int64_t Val) {
  if (Val >= -(1LL << 25) && Val < (1LL << 25)) {
    emit(MBB, It, DL, DAGGER::LI48, {Abs, dstHand(3), Val});
    return;
  }
  if (Val >= -(1LL << 41) && Val < (1LL << 41)) {
    emit(MBB, It, DL, DAGGER::LI64, {Abs, dstHand(3), Val});
    return;
  }
  uint64_t U = static_cast<uint64_t>(Val);
  emit(MBB, It, DL, DAGGER::LI48,
       {Abs, dstHand(3), static_cast<int64_t>(static_cast<int16_t>(U >> 48))});
  for (int Shift = 32; Shift >= 0; Shift -= 16) {
    emit(MBB, It, DL, DAGGER::SLLI32,
         {0, dstHand(3), srcHandLane(laneOfColour(int(Abs)), 3, 0), 16});
    uint64_t Chunk = (U >> Shift) & 0xFFFF;
    if (Chunk)
      emit(MBB, It, DL, DAGGER::ORI48,
           {Abs, dstHand(3), srcHandLane(laneOfColour(int(Abs)), 3, 0),
            static_cast<int64_t>(Chunk)});
  }
}

bool llvm::expandDAGGERFramePseudo(MachineBasicBlock::iterator II) {
  MachineInstr &MI = *II;
  MachineBasicBlock &MBB = *MI.getParent();
  MachineFunction &MF = *MBB.getParent();
  DebugLoc DL = MI.getDebugLoc();
  unsigned Opcode = MI.getOpcode();

  auto loadFromSPOffset = [&](int64_t Off) {
    // h3 = SP + Off; ldop.d unknown; >h13 = h3.0. Result in window.
    emitAddImmToHand(MBB, II, DL, 3, srcSp(), Off);
    emitLoadDesc(MBB, II, DL, 8, /*kind se (D: no extension)*/ 0);
    emitPhase(MBB, II, DL, 13, srcHand(3, 0));
  };
  auto storeToSPOffset = [&](int64_t Off, int64_t Src) {
    // h3 = SP + Off; stop.d frame class; >h14 = h3.0; >h15 = Src.
    emitAddImmToHand(MBB, II, DL, 3, srcSp(), Off);
    emitStoreDesc(MBB, II, DL, 8,
                  frameStoreClass(daggeralloc::contractEnabled()));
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
    emitAddImmToHand(MBB, II, DL, 1, srcSp(), Off);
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
      emitAddImmToHand(MBB, II, DL, 3, srcSp(), Base + Done);
      emitStoreDesc(MBB, II, DL, Chunk,
                    frameStoreClass(daggeralloc::contractEnabled()));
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
    emitAddImmToHand(MBB, II, DL, 1, srcSp(), Off);
    emitStoreDesc(MBB, II, DL, 8);
    emitPhase(MBB, II, DL, 14, srcHand(4, 0));
    emitPhase(MBB, II, DL, 15, srcHand(1, 0));
    break;
  }
  case DAGGER::LOAD_SLOT2: {
    // Fiber-safe slot load: frame address into HAND h3 (no fiber write),
    // descriptor, address phase. Result in the load-result window.
    int FI = MI.getOperand(0).getIndex();
    int64_t Off = frameOffsetFromSP(MF, FI, MI.getOperand(1).getImm());
    int64_t Abs = MI.getOperand(2).getImm();
    if (!expEnabled() && Off >= -64 && Off <= 63)
      emit(MBB, II, DL, DAGGER::ADDI32, {0, dstHand(3), srcSp(), Off});
    else if (Off >= -32768 && Off <= 32767)
      emit(MBB, II, DL, DAGGER::ADDI48, {Abs, dstHand(3), srcSp(), Off});
    else {
      emitLiHand3(MBB, II, DL, Abs, Off);
      emit(MBB, II, DL, DAGGER::ADD48,
           {Abs, dstHand(3), srcHandLane(laneOfColour(int(Abs)), 3, 0),
            srcSp()});
    }
    emitLoadDesc(MBB, II, DL, 8, 0);
    emitPhaseAt(MBB, II, DL, Abs, 13,
                srcHandLane(laneOfColour(int(Abs)), 3, 0));
    break;
  }
  case DAGGER::STORE_SLOT2: {
    // Descriptor, data phase (source read while its fiber/hand naming is
    // intact), frame address into HAND h3, address phase.
    int FI = MI.getOperand(0).getIndex();
    int64_t Off = frameOffsetFromSP(MF, FI, MI.getOperand(1).getImm());
    int64_t Src = MI.getOperand(2).getImm();
    int64_t Abs = MI.getOperand(3).getImm();
    emitStoreDesc(MBB, II, DL, 8,
                  frameStoreClass(daggeralloc::contractEnabled()));
    // Data phase delta-0: allocator guarantees cursor == Abs here.
    emit(MBB, II, DL, DAGGER::ADDI32, {0, dstHand(15), Src, 0});
    if (!expEnabled() && Off >= -64 && Off <= 63)
      emit(MBB, II, DL, DAGGER::ADDI32, {0, dstHand(3), srcSp(), Off});
    else if (Off >= -32768 && Off <= 32767)
      emit(MBB, II, DL, DAGGER::ADDI48, {Abs, dstHand(3), srcSp(), Off});
    else {
      emitLiHand3(MBB, II, DL, Abs, Off);
      emit(MBB, II, DL, DAGGER::ADD48,
           {Abs, dstHand(3), srcHandLane(laneOfColour(int(Abs)), 3, 0),
            srcSp()});
    }
    emitPhaseAt(MBB, II, DL, Abs, 14,
                srcHandLane(laneOfColour(int(Abs)), 3, 0));
    break;
  }
  case DAGGER::ADDR_SLOT_DST: {
    int FI = MI.getOperand(0).getIndex();
    int64_t Off = frameOffsetFromSP(MF, FI, MI.getOperand(1).getImm());
    int64_t Abs = MI.getOperand(2).getImm();
    int64_t Dst = MI.getOperand(3).getImm();
    // Always exactly two destination writes (LI + ADD): the allocator
    // accounts hand distances before frame offsets are known, so the
    // expansion write count must not depend on the offset magnitude.
    // Destination decode is packing-dependent: current mode packs
    // mode[5:4]|payload[3:0], experimental mode xDst (mode[2:0],
    // hand[8:3]). The LI writes the fiber register iff the mode is
    // fiber/dual (fiber+spec experimentally); otherwise the ADD
    // reads the offset back from the destination hand in the
    // placement lane.
    bool Fiber;
    int Payload;
    if (expEnabled()) {
      int Mode = xDstMode(Dst);
      Fiber = Mode == 1 || Mode == 2 || Mode == 5;
      Payload = xDstHand(Dst);
    } else {
      int Mode = int(Dst >> 4);
      Fiber = Mode == 0 || Mode == 1;
      Payload = int(Dst & 15);
    }
    if (Off >= -(1LL << 25) && Off < (1LL << 25))
      emit(MBB, II, DL, DAGGER::LI48, {Abs, Dst, Off});
    else
      emit(MBB, II, DL, DAGGER::LI64, {Abs, Dst, Off});
    int64_t Back = Fiber ? srcFib()
                         : srcHandLane(laneOfColour(int(Abs)), Payload, 0);
    emit(MBB, II, DL, DAGGER::ADD48, {Abs, Dst, Back, srcSp()});
    break;
  }
  case DAGGER::LOAD_INCOMING2: {
    // Fiber-safe incoming stack slot load (stage 4b capture): frame
    // address into HAND h3 at absolute placement, descriptor, phase.
    int64_t Off = static_cast<int64_t>(MF.getFrameInfo().getStackSize()) +
                  MI.getOperand(1).getImm();
    int64_t Abs = MI.getOperand(2).getImm();
    if (!expEnabled() && Off >= -64 && Off <= 63)
      emit(MBB, II, DL, DAGGER::ADDI32, {0, dstHand(3), srcSp(), Off});
    else if (Off >= -32768 && Off <= 32767)
      emit(MBB, II, DL, DAGGER::ADDI48, {Abs, dstHand(3), srcSp(), Off});
    else {
      emitLiHand3(MBB, II, DL, Abs, Off);
      emit(MBB, II, DL, DAGGER::ADD48,
           {Abs, dstHand(3), srcHandLane(laneOfColour(int(Abs)), 3, 0),
            srcSp()});
    }
    emitLoadDesc(MBB, II, DL, 8, 0);
    emitPhaseAt(MBB, II, DL, Abs, 13,
                srcHandLane(laneOfColour(int(Abs)), 3, 0));
    break;
  }
  case DAGGER::STORE_OUTGOING2: {
    // Fiber-safe outgoing stack slot store (stage 4b publish):
    // descriptor, data phase, frame address into HAND h3, address phase.
    int64_t Off = MI.getOperand(1).getImm();
    int64_t Src = MI.getOperand(2).getImm();
    int64_t Abs = MI.getOperand(3).getImm();
    emitStoreDesc(MBB, II, DL, 8,
                  frameStoreClass(daggeralloc::contractEnabled()));
    emit(MBB, II, DL, DAGGER::ADDI32, {0, dstHand(15), Src, 0});
    if (!expEnabled() && Off >= -64 && Off <= 63)
      emit(MBB, II, DL, DAGGER::ADDI32, {0, dstHand(3), srcSp(), Off});
    else if (Off >= -32768 && Off <= 32767)
      emit(MBB, II, DL, DAGGER::ADDI48, {Abs, dstHand(3), srcSp(), Off});
    else {
      emitLiHand3(MBB, II, DL, Abs, Off);
      emit(MBB, II, DL, DAGGER::ADD48,
           {Abs, dstHand(3), srcHandLane(laneOfColour(int(Abs)), 3, 0),
            srcSp()});
    }
    emitPhaseAt(MBB, II, DL, Abs, 14,
                srcHandLane(laneOfColour(int(Abs)), 3, 0));
    break;
  }
  default:
    llvm_unreachable("DAGGER: unexpected frame pseudo in eliminateFrameIndex");
  }
  MI.eraseFromParent();
  return true;
}
