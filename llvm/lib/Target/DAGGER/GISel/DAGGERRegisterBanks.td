//===-- DAGGERRegisterBanks.td - DAGGER register banks -----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// One bank: the Phase 3 memory-home selector gives every vreg a frame slot,
// so banks carry no allocation meaning; the bank exists for GlobalISel
// well-formedness only (ruling 35).
//===----------------------------------------------------------------------===//

def GPRRegBank : RegisterBank<"GPR", [GPR64, GPR128]>;
