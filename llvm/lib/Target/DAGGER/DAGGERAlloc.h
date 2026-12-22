//===-- DAGGERAlloc.h - Phase 4 virtual MI + allocator interface -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Phase 4 stages 4a-4d (docs/design/phase4-allocation.md sections 2-6, 7.1):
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
//   LOAD:  aux = bytes | kind<<8 | descriptor ordinal<<16 (24 bits)
//          | alias-scope id<<40 | noalias-scope id<<48
//          | TBAA tag id<<56 | volatile/barrier flag<<60 (stage 4c,
//          section 6.3 attack 3; scope/TBAA ids index the
//          MachineFunctionInfo tables, 0 = no metadata claim).
//   STORE: aux = bytes | descriptor ordinal<<16 | scope/noalias/TBAA
//          ids as LOAD | flag<<60.
//   RDSPEC: aux = packed special source operand (SP/LR).
//   CAPTURE/PUBLISH: aux = mailbox slot | flags (ABI v1, ruling 36;
//     capture reads h0.slot, publish writes h0; allocator sequences the
//     descending publish burst and captures before any publish, 4b).
//     Formal-argument captures additionally carry bit 20, the argument
//     index at bits 24..39, and the parameter noalias (restrict) flag
//     at bit 40 (section 6.3 attack 3 provenance identity).
//   CAPTURE_STACK/PUBLISH_STACK: aux = byte offset in the incoming /
//     outgoing stack area (formal bits as CAPTURE); atomic descriptor
//     actions like slot accesses.
//   BRCOND: src = condition, extra operands = true/false blocks.
//   BRIND: src = target address.
// Phi nodes travel as generic PHI pseudos (destination def, then incoming
// (register, predecessor block) pairs); the allocator republishes each
// incoming value to the phi's agreed hand in the predecessor (D6).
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
  VK_CAPTURE = 13,       // dst; aux = mailbox slot
  VK_PUBLISH = 14,       // src; aux = mailbox slot
  VK_CAPTURE_STACK = 15, // dst; aux = incoming stack byte offset
  VK_PUBLISH_STACK = 16, // src; aux = outgoing stack byte offset
  VK_BRCOND = 17,        // cond; extras = true block, false block
  VK_BRIND = 18,         // target
  // Stage 4e allocator-synthesised nodes (never selector-emitted):
  VK_STREAMCFG = 19,     // srcs = stream base values; region config
  VK_STREAMPOP = 20,     // no operands; POP region window shift
  VK_PREFETCH = 21,      // src = address; kind=3 one-off descriptor
};

inline constexpr int64_t VFlagVarLatency = 1 << 16;
inline constexpr int64_t VFlagChainable = 1 << 17;

inline bool vopHasDst(int64_t Kind) {
  return Kind != VK_STORE && Kind != VK_PUBLISH &&
         Kind != VK_PUBLISH_STACK && Kind != VK_BRCOND &&
         Kind != VK_BRIND && Kind != VK_STREAMCFG &&
         Kind != VK_STREAMPOP && Kind != VK_PREFETCH;
}
inline unsigned vopNumSrcs(int64_t Kind) {
  switch (Kind) {
  case VK_LI:
  case VK_LIADDR:
  case VK_FRAMEADDR:
  case VK_RDSPEC:
  case VK_CAPTURE:
  case VK_CAPTURE_STACK:
    return 0;
  case VK_COPY:
  case VK_RIOP:
  case VK_FP_UNOP:
  case VK_LOAD:
  case VK_PUBLISH:
  case VK_PUBLISH_STACK:
  case VK_BRCOND:
  case VK_BRIND:
  case VK_PREFETCH:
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
// baseline, ruling D2; the other spellings enable stage-4b allocation,
// whose layered fallback is value -> block -> function).
bool allocEnabled();
bool allocStatsEnabled();
// Stage 4c memory-contract selection (guaranteed/chained/none modes,
// alias classes, reuse). -dagger-alloc-contract=off forces unknown
// mode / class 0 for bisection; descriptor scheduling still applies.
bool contractEnabled();
// Stage 4e prefetch-stream emission (LDESC-first regions, PFCONF
// singles, kind=3 one-offs). -dagger-alloc-streams=off is the
// bisection flag; -dagger-alloc=off baseline never emits streams.
bool streamsEnabled();
// 0 = none, 1 = corrupt distance, 2 = corrupt phase order,
// 3 = corrupt a contract field (dep/class/link/reuse offset),
// 4 = corrupt a remote operand lane (stage 4d),
// 5 = corrupt capture order, 6 = corrupt a stream field (stage 4e).
// Test hook proving the checkers fire (design section 7.2).
int allocCorruptMode();

} // namespace daggeralloc

FunctionPass *createDAGGERAllocPass();

} // namespace llvm

#endif
