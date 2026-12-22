//===-- DAGGERInstructionSelector.h - DAGGER Selector -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Stateful GlobalISel selector emitting final-form instructions directly
// (ruling 34). Phase 3 policy is memory-home on lane 0 fiber 0 (ruling
// 35): every vreg has a frame slot, operands are loaded fresh through
// unknown-mode descriptors, compute lands in hand 1 (DUAL &h1), the
// result is stored back to its slot. All distances are template-local
// constants. No vreg survives selection.
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_GISEL_DAGGERINSTRUCTIONSELECTOR_H
#define LLVM_LIB_TARGET_DAGGER_GISEL_DAGGERINSTRUCTIONSELECTOR_H

#include "llvm/CodeGen/GlobalISel/InstructionSelector.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/Register.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace llvm {

class DAGGERSubtarget;
class MachineBasicBlock;
class MachineFunction;

class DAGGERInstructionSelector : public InstructionSelector {
  const DAGGERSubtarget &STI;
  // vreg -> frame index of its home slot (per function, reset in setupMF).
  DenseMap<Register, int> SlotFI;
  // PHI dst vreg -> temporary slot for parallel edge copies.
  DenseMap<Register, int> PhiTempFI;
  // PHIs already handled as part of their block's parallel copy set.
  DenseSet<const MachineInstr *> HandledPHIs;

public:
  explicit DAGGERInstructionSelector(const DAGGERSubtarget &STI);

  void setupMF(MachineFunction &MF, GISelValueTracking *VT,
               CodeGenCoverage *CovInfo = nullptr,
               ProfileSummaryInfo *PSI = nullptr,
               BlockFrequencyInfo *BFI = nullptr) override;

  bool select(MachineInstr &I) override;
  void setupGeneratedPerFunctionState(MachineFunction &MF) override {}
};

} // namespace llvm

#endif
