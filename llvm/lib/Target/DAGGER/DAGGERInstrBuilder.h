//===-- DAGGERInstrBuilder.h - final-form emit helpers ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Shared emission helpers for the selector, frame lowering, and frame
// pseudo expansion. Everything emitted is final form: placement delta 0 /
// absolute fiber 0.0 (cursor pinned to lane 0 fiber 0), destination and
// source fields packed immediates (isa-encoding.md sections 1.1-1.3).
//
// Hand conventions in skeleton templates: h0 = ABI mailbox, h1 = compute
// result, h2 = second operand / accumulator, h3 = frame-address scratch
// (only frame pseudo expansion and prologue/epilogue write it), h4 =
// extra scratch for multi-value templates, h13/h14/h15 = memory phases.
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_DAGGERINSTRBUILDER_H
#define LLVM_LIB_TARGET_DAGGER_DAGGERINSTRBUILDER_H

#include "MCTargetDesc/DAGGEREncoding.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/Support/ErrorHandling.h"

namespace llvm {
namespace daggeremit {

using namespace dagger;

inline int64_t srcHand(int Hand, int Dist) { return packSrc(false, Hand, Dist); }
inline int64_t dstDual(int Hand) { return packDst(1, Hand); }
inline int64_t dstHand(int Hand) { return packDst(2, Hand); }
inline constexpr int64_t DstFiber = 0;
inline constexpr int64_t DstSpecSP = (3 << 4) | 1;
// Load-result window, most recent result.
inline int64_t srcWindow() { return srcHand(13, 0); }

inline MachineInstrBuilder emit(MachineBasicBlock &MBB,
                                MachineBasicBlock::iterator It,
                                const DebugLoc &DL, unsigned Opcode,
                                ArrayRef<int64_t> Imms) {
  MachineInstrBuilder MIB =
      BuildMI(MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                               Opcode));
  for (int64_t Imm : Imms)
    MIB.addImm(Imm);
  return MIB;
}

inline void emitSetf00(MachineBasicBlock &MBB, MachineBasicBlock::iterator It,
                       const DebugLoc &DL) {
  emit(MBB, It, DL, DAGGER::SETF, {0});
}

// addi dst, src, imm with the narrowest RI form; imm must fit imm16.
inline void emitAddi(MachineBasicBlock &MBB, MachineBasicBlock::iterator It,
                     const DebugLoc &DL, int64_t Dst, int64_t Src,
                     int64_t Imm) {
  if (Imm >= -64 && Imm <= 63)
    emit(MBB, It, DL, DAGGER::ADDI32, {0, Dst, Src, Imm});
  else if (Imm >= -32768 && Imm <= 32767)
    emit(MBB, It, DL, DAGGER::ADDI48, {0, Dst, Src, Imm});
  else
    llvm_unreachable("emitAddi immediate out of imm16 range");
}

// Move a source operand into a hand (DUAL): addi &hN, src, 0.
inline void emitMoveToHand(MachineBasicBlock &MBB,
                           MachineBasicBlock::iterator It, const DebugLoc &DL,
                           int Hand, int64_t Src) {
  emitAddi(MBB, It, DL, dstDual(Hand), Src, 0);
}

// Phase write: addi >hN, src, 0 (HAND destination).
inline void emitPhase(MachineBasicBlock &MBB, MachineBasicBlock::iterator It,
                      const DebugLoc &DL, int Hand, int64_t Src) {
  emitAddi(MBB, It, DL, dstHand(Hand), Src, 0);
}

// Load immediate into a DUAL hand destination, any 64-bit value.
inline void emitLi(MachineBasicBlock &MBB, MachineBasicBlock::iterator It,
                   const DebugLoc &DL, int Hand, int64_t Val) {
  int64_t Dst = dstDual(Hand);
  if (Val >= -(1LL << 25) && Val < (1LL << 25)) {
    emit(MBB, It, DL, DAGGER::LI48, {0, Dst, Val});
    return;
  }
  if (Val >= -(1LL << 41) && Val < (1LL << 41)) {
    emit(MBB, It, DL, DAGGER::LI64, {0, Dst, Val});
    return;
  }
  // Chunk synthesis: top 16 bits, then shift/or 16-bit chunks.
  uint64_t U = static_cast<uint64_t>(Val);
  emit(MBB, It, DL, DAGGER::LI48,
       {0, Dst, static_cast<int64_t>(static_cast<int16_t>(U >> 48))});
  for (int Shift = 32; Shift >= 0; Shift -= 16) {
    emit(MBB, It, DL, DAGGER::SLLI32, {0, Dst, srcHand(Hand, 0), 16});
    uint64_t Chunk = (U >> Shift) & 0xFFFF;
    if (Chunk)
      emit(MBB, It, DL, DAGGER::ORI48,
           {0, Dst, srcHand(Hand, 0), static_cast<int64_t>(Chunk)});
  }
}

// dst(DUAL hand) = src + imm, any imm (frame offsets). Large immediates go
// through LI64 into the destination hand then ADD48; src is read after the
// LI, so src must not name the destination hand.
inline void emitAddImmToHand(MachineBasicBlock &MBB,
                             MachineBasicBlock::iterator It,
                             const DebugLoc &DL, int Hand, int64_t Src,
                             int64_t Imm) {
  if (Imm >= -32768 && Imm <= 32767) {
    emitAddi(MBB, It, DL, dstDual(Hand), Src, Imm);
    return;
  }
  emitLi(MBB, It, DL, Hand, Imm);
  emit(MBB, It, DL, DAGGER::ADD48, {0, dstDual(Hand), srcHand(Hand, 0), Src});
}

// Shift-immediate into a DUAL hand: Op32 is SLLI32/SRLI32/SRAI32.
inline void emitShiftImm(MachineBasicBlock &MBB,
                         MachineBasicBlock::iterator It, const DebugLoc &DL,
                         unsigned Op32, int Hand, int64_t Src, int Amt) {
  emit(MBB, It, DL, Op32, {0, dstDual(Hand), Src, Amt});
}

// Descriptor size code for a byte size (1/2/4/8 -> B/H/W/D = 0/1/2/3).
inline int sizeCode(unsigned Bytes) {
  switch (Bytes) {
  case 1: return 0;
  case 2: return 1;
  case 4: return 2;
  case 8: return 3;
  }
  llvm_unreachable("bad descriptor size");
}

// Load descriptor: unknown mode (ruling 37), stream 0. Kind: 0 se, 1 ze,
// 2 fp.
inline void emitLoadDesc(MachineBasicBlock &MBB,
                         MachineBasicBlock::iterator It, const DebugLoc &DL,
                         unsigned Bytes, int Kind) {
  emit(MBB, It, DL, DAGGER::LDOP16, {sizeCode(Bytes), /*mode unknown*/ 1,
                                     /*stream*/ 0, Kind});
}

// Store descriptor: alias class 0 (ruling 37), link 0 (chain head).
inline void emitStoreDesc(MachineBasicBlock &MBB,
                          MachineBasicBlock::iterator It, const DebugLoc &DL,
                          unsigned Bytes) {
  emit(MBB, It, DL, DAGGER::STOP16, {sizeCode(Bytes), /*link*/ 0,
                                     /*class*/ 0});
}

} // namespace daggeremit
} // namespace llvm

#endif
