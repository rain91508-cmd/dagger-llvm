//===-- DAGGERLegalizerInfo.h - DAGGER Legalizer Info -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_GISEL_DAGGERLEGALIZERINFO_H
#define LLVM_LIB_TARGET_DAGGER_GISEL_DAGGERLEGALIZERINFO_H

#include "llvm/CodeGen/GlobalISel/LegalizerInfo.h"

namespace llvm {

class DAGGERSubtarget;

struct DAGGERLegalizerInfo : public LegalizerInfo {
  explicit DAGGERLegalizerInfo(const DAGGERSubtarget &ST);
};

} // namespace llvm

#endif
