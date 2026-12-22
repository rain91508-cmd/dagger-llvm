//===-- DAGGERISelLowering.h - DAGGER ISel Lowering ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Minimal TargetLowering: GlobalISel does the work (LegalizerInfo +
// CallLowering + stateful selector); this class supplies the data layout
// facts, libcall names, and type legality queries other machinery makes.
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_DAGGERISELLOWERING_H
#define LLVM_LIB_TARGET_DAGGER_DAGGERISELLOWERING_H

#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/TargetLowering.h"

namespace llvm {

class DAGGERSubtarget;

class DAGGERTargetLowering : public TargetLowering {
public:
  DAGGERTargetLowering(const TargetMachine &TM, const DAGGERSubtarget &STI);

  const char *getTargetNodeName(unsigned Opcode) const override {
    return nullptr;
  }
};

} // namespace llvm

#endif
