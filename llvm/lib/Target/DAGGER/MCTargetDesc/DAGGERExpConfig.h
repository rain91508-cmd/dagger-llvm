//===-- DAGGERExpConfig.h - experimental 128-bit encoding config -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compiler-side interface for the experimental 128-bit encoding
// (dagger repo docs/design/experimental-encoding.md). The limit knobs
// mirror the Sail model DAGGER_EXP_LIMITS table exactly: same names,
// same endpoint defaults, same valid ranges. Interface:
//
//   -dagger-exp                        enable, endpoint limits
//   -dagger-exp-limits=lanes=8,...     per-knob overrides on the
//                                      endpoint defaults (mirrors
//                                      DAGGER_EXP=1 + DAGGER_EXP_LIMITS)
//   -dagger-exp-preset=endpoint        enable, endpoint limits
//   -dagger-exp-preset=current         enable, current-ISA limits
//                                      re-imposed in the wide format
//                                      (the control point)
//
// -dagger-exp-limits without -dagger-exp/-dagger-exp-preset is parsed
// and validated but does not enable the mode, mirroring Sail. With a
// preset, -dagger-exp-limits overrides individual preset values.
// Unknown keys and out-of-range values are fatal: a sweep point that
// silently differs from the requested one is worse than none.
//
// The options live in the MC descriptor library so every tool that
// links it (clang, llc, llvm-mc, llvm-objdump) sees the same mode:
// codegen emission, the assembler, the printer and the disassembler
// must agree on which encoding a byte stream is, and the ELF carries
// no mode flag (the Sail mode is environment-selected too).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGEREXPCONFIG_H
#define LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGEREXPCONFIG_H

#include <cstdint>
#include <string>

namespace llvm {
namespace dagger {

struct ExpLimits {
  int Lanes = 8;
  int Hands = 32;
  int Fibers = 64;
  int Reach = 128;
  int Remote = 2;       // 0 local only, 1 hand-0 only, 2 any hand
  int RemoteWrite = 0;  // OFF at the endpoint by ruling
  int Dest = 1;         // 0 current dst rules, 1 free
  int Alias = 64;
  int Stream = 31;
  int Result = 256;
  int LoadWin = 256;
  int StoreWin = 128;
  int DescWin = 384;
  int Mailbox = 32;
  int Dep = 255;
  int Link = 255;
  int Offset = 32768;
  int RemoteHands = 28; // remote-readable hand count (order in AllocPass)
  int FreeHands = 25;   // allocator free-hand pool size (allocator-only)
};

// Remote-readable hand order: hand 0, base free hands, invariant
// h11/h12, then endpoint hands. remotehands=N admits first N.
inline int remoteHandOrder(int Hand) {
  static const int Order[] = {0,1,2,4,5,6,7,8,9,10,11,12,
    16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
  for (int I = 0; I < 28; ++I) if (Order[I] == Hand) return I;
  return 99;
}
inline bool remoteReadable(const ExpLimits &L, int Hand) {
  return (L.Remote == 2 && remoteHandOrder(Hand) < L.RemoteHands) ||
         (L.Remote == 1 && Hand == 0);
}

// True when experimental emission/assembly/disassembly is selected.
bool expEnabled();
// The active limit assignment (endpoint defaults unless preset or
// overrides say otherwise). Validated on first use; fatal on error.
const ExpLimits &expLimits();
// Canonical "k=v,..." string for the active assignment, in Sail
// DAGGER_EXP_LIMITS syntax, for trace metadata and stats dumps.
std::string expLimitsString();

} // namespace dagger
} // namespace llvm

#endif
