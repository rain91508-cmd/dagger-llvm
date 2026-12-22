//===-- DAGGERTargetInfo.cpp - DAGGER Target Implementation ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TargetInfo/DAGGERTargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"
using namespace llvm;

Target &llvm::getTheDAGGERTarget() {
  static Target TheDAGGERTarget;
  return TheDAGGERTarget;
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeDAGGERTargetInfo() {
  RegisterTarget<Triple::dagger64> X(getTheDAGGERTarget(), "dagger64",
                                     "DAGGER (64-bit) [experimental]",
                                     "DAGGER");
}
