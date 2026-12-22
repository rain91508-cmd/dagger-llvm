//===-- DAGGERRegisterInfo.td - DAGGER Register defs -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// DAGGER has no named architectural registers: operands name hand slots by
// (hand, distance), fiber registers by placement, and specials by name in
// source-operand position. SP and LR exist as LLVM registers because frame
// lowering and PEI name them; they are never encoded as register operands
// (SP/LR are source-operand specials, written only by addsp/SETSP/SETLR and
// the call instruction). The GPR64 class is fictional: GlobalISel
// well-formedness (register bank, verifier) needs a class, but the Phase 3
// memory-home selector emits no register operands and no allocator runs, so
// X0-X7 are never emitted. See docs/design/llvm-backend.md (dagger repo),
// Phase 3, ruling 35.
//===----------------------------------------------------------------------===//

class DAGGERReg<string n, list<int> dwarf = [-1]>
    : Register<n>, DwarfRegNum<dwarf> {
  let Namespace = "DAGGER";
}

// DWARF numbers are nominal (no CFI consumer in the skeleton); they exist
// so .eh_frame emission has a return-address register encoding.
def SP : DAGGERReg<"sp", [1]>;
def LR : DAGGERReg<"lr", [2]>;

// Fictional general-purpose registers for GISel well-formedness only.
def X0 : DAGGERReg<"x0", [3]>;
def X1 : DAGGERReg<"x1", [4]>;
def X2 : DAGGERReg<"x2", [5]>;
def X3 : DAGGERReg<"x3", [6]>;
def X4 : DAGGERReg<"x4", [7]>;
def X5 : DAGGERReg<"x5", [8]>;
def X6 : DAGGERReg<"x6", [9]>;
def X7 : DAGGERReg<"x7", [10]>;

def GPR64 : RegisterClass<"DAGGER", [i64], 64,
                          (add X0, X1, X2, X3, X4, X5, X6, X7)>;

// Fictional 128-bit class so the single register bank can hold s128
// vregs for the machine verifier; never allocated.
def GPR128 : RegisterClass<"DAGGER", [i128], 128,
                           (add X0, X1, X2, X3, X4, X5, X6, X7)>;
