//===-- DAGGERISelLowering.cpp - DAGGER ISel Lowering -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERISelLowering.h"
#include "DAGGERSubtarget.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"

using namespace llvm;

DAGGERTargetLowering::DAGGERTargetLowering(const TargetMachine &TM,
                                           const DAGGERSubtarget &STI)
    : TargetLowering(TM, STI) {
  // Fictional class for GISel well-formedness; never allocated/emitted.
  addRegisterClass(MVT::i64, &DAGGER::GPR64RegClass);
  addRegisterClass(MVT::i32, &DAGGER::GPR64RegClass);
  addRegisterClass(MVT::i16, &DAGGER::GPR64RegClass);
  addRegisterClass(MVT::i8, &DAGGER::GPR64RegClass);
  addRegisterClass(MVT::i1, &DAGGER::GPR64RegClass);
  addRegisterClass(MVT::f64, &DAGGER::GPR64RegClass);
  addRegisterClass(MVT::f32, &DAGGER::GPR64RegClass);
  computeRegisterProperties(STI.getRegisterInfo());

  setStackPointerRegisterToSaveRestore(DAGGER::SP);
  setBooleanContents(ZeroOrOneBooleanContent);
  setBooleanVectorContents(ZeroOrOneBooleanContent);

  // No atomics/FENCE in the skeleton (ruling 30, O4/O5 deferred): the
  // legalizer rejects atomic operations with a diagnostic.
  setMaxAtomicSizeInBitsSupported(0);
}
