//===-- DAGGERAlloc.h - Phase 4 virtual MI + allocator interface -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Phase 4 stage 4a (docs/design/phase4-allocation.md sections 2-3, 7.1):
// the selector emits virtual DAGGER pseudos (VOP) carrying operation +
// virtual operands + chain-affinity/descriptor-ordinal constraints, and
// the allocator machine pass assigns fiber/hand/sequence and encodes
// distances/deltas/widths last. Virtual form never carries a distance,
// delta, encoding width, or hand number (ruling D1).
//
// VOP operand layout:
//   [0] imm: VOpKind
//   [1] imm: aux (operation opcode / packed semantic fields, per kind)
//   [2] imm: immediate value (LI value, RI immediate, else 0)
//   [3..] register operands: destination def first (kinds with a result),
//         then source uses; LIADDR/FRAMEADDR carry one extra non-register
//         operand (global / frame index) after the destination.
// Aux packing:
//   BINOP/RIOP/FP_BINOP/FP_UNOP: aux[15:0] = final-form opcode naming the
//     operation class (RR48/RI48/FP48 form), aux[16] = variable-latency
//     tail (consumer may not continue this fiber), aux[17] = chain-able.
//   LOAD:  aux = bytes | kind<<8 | descriptor ordinal<<16.
//   STORE: aux = bytes | descriptor ordinal<<16.
//   RDSPEC: aux = packed special source operand (SP/LR).
// Descriptor ordinals are per-function, assigned by the selector in
// program order; phases bind by ordinal (section 5.1), so relative
// descriptor/phase order is semantics the allocator must preserve.
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_DAGGERALLOC_H
#define LLVM_LIB_TARGET_DAGGER_DAGGERALLOC_H

#include "llvm/ADT/StringRef.h"
#include <cstdint>

namespace llvm {

class FunctionPass;
class MachineFunction;

namespace daggeralloc {

enum VOpKind : int64_t {
  VK_LI = 0,      // dst; imm = value
  VK_LIADDR = 1,  // dst, extra global/jt/cp/blockaddr operand
  VK_FRAMEADDR = 2, // dst, extra frame-index operand
  VK_COPY = 3,    // dst, src
  VK_RDSPEC = 4,  // dst; aux = special source
  VK_BINOP = 5,   // dst, a, b; aux = RR48-class opcode + flags
  VK_RIOP = 6,    // dst, a; aux = RI48-class opcode + flags; imm
  VK_FP_BINOP = 7, // dst, a, b; aux = FP48 opcode + flags
  VK_FP_UNOP = 8, // dst, a; aux = FP48 opcode + flags
  VK_FMA = 9,     // dst, a, b, c
  VK_SEL = 10,    // dst, cond, true, false
  VK_LOAD = 11,   // dst, addr; descriptor node + address phase node
  VK_STORE = 12,  // addr, val; descriptor node + address/data phase nodes
};

inline constexpr int64_t VFlagVarLatency = 1 << 16;
inline constexpr int64_t VFlagChainable = 1 << 17;

inline bool vopHasDst(int64_t Kind) { return Kind != VK_STORE; }
inline unsigned vopNumSrcs(int64_t Kind) {
  switch (Kind) {
  case VK_LI:
  case VK_LIADDR:
  case VK_FRAMEADDR:
  case VK_RDSPEC:
    return 0;
  case VK_COPY:
  case VK_RIOP:
  case VK_FP_UNOP:
  case VK_LOAD:
    return 1;
  case VK_BINOP:
  case VK_FP_BINOP:
  case VK_STORE:
    return 2;
  case VK_FMA:
  case VK_SEL:
    return 3;
  }
  return 0;
}

// -dagger-alloc=off|on|block|function|full (off = permanent memory-home
// baseline, ruling D2; the other spellings enable stage-4a allocation,
// whose layered fallback is value -> block in 4a).
bool allocEnabled();
bool allocStatsEnabled();
// 0 = none, 1 = corrupt one encoded distance, 2 = corrupt phase order.
// Test hook proving the checkers fire (design section 7.2).
int allocCorruptMode();

} // namespace daggeralloc

FunctionPass *createDAGGERAllocPass();

} // namespace llvm

#endif
