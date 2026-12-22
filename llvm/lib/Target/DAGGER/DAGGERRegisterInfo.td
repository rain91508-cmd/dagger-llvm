//===-- DAGGERRegisterInfo.td - DAGGER Register defs -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// DAGGER has no named architectural registers: operands name hand slots by
// (hand, distance), fiber registers by placement, and specials by name in
// source-operand position. The MC layer therefore has no register operands;
// this file defines a single dummy register so MCRegisterInfo is well-formed.
//===----------------------------------------------------------------------===//

class DAGGERReg<string n> : Register<n> {
  let Namespace = "DAGGER";
}

def DUMMY : DAGGERReg<"dummy">;

def DummyRegs : RegisterClass<"DAGGER", [i64], 64, (add DUMMY)>;
