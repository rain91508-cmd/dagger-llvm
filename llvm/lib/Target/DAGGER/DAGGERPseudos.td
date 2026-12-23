//===-- DAGGERPseudos.td - DAGGER codegen pseudos ----------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Phase 3 memory-home pseudos (docs/design/llvm-backend.md in the dagger
// repo, rulings 34-39). Two families:
//
//  * CallLowering pseudos carry vreg operands and are expanded by the
//    instruction selector into final-form templates. CAPTURE_*/PUBLISH_*
//    move one ABI slot (mailbox hand 0 or stack) to/from the vreg frame
//    slots of the aggregate parts packed into it. Variadic part operands
//    come in groups of four: (vreg, byte offset in slot, width in bits,
//    kind). Kind: 0 = integer (capture sign-extends to the canonical slot
//    form; publish masks the part), 1 = float32 (mask to 32 bits),
//    2 = raw 64-bit part. A single sub-64 part at offset 0 publishes with
//    the extension kind 3 = zero-extend / 4 = sign-extend instead of
//    masking, per ABI v1 caller extension.
//  * Frame pseudos carry a frame-index operand and no vregs; PEI's
//    eliminateFrameIndex expands them once frame offsets are known.
//    LOAD_SLOT/LOAD_INCOMING leave the loaded value in the load-result
//    window at combined distance 0 (source operand h13.0). STORE_SLOT /
//    STORE_OUTGOING / STORE_BYTES take a packed source operand (section
//    1.1 encoding) naming the value. ADDR_SLOT leaves the slot address in
//    hand 1 distance 0. VA_START expects the va_list address in h4.0 and
//    stores SP_entry - 64 + named*8 through it.
//
// RET survives to the asm printer, which emits the jump through LR; PEI
// needs isReturn to place the epilogue.
//===----------------------------------------------------------------------===//

class DAGGERPseudo<dag outs, dag ins, string asm> : Instruction {
  let Namespace = "DAGGER";
  let Size = 0;
  let OutOperandList = outs;
  let InOperandList = ins;
  let AsmString = asm;
  let isPseudo = 1;
  let hasSideEffects = 1;
  bits<64> Inst;
}

// --- CallLowering pseudos (selector-expanded) ---

def CAPTURE_MAILBOX : DAGGERPseudo<(outs), (ins i64imm:$slot, variable_ops), "capture_mailbox"> {
  let mayLoad = 1;
}
def CAPTURE_STACK : DAGGERPseudo<(outs), (ins i64imm:$off, variable_ops), "capture_stack"> {
  let mayLoad = 1;
}
def PUBLISH_MAILBOX : DAGGERPseudo<(outs), (ins i64imm:$slot, variable_ops), "publish_mailbox"> {
}
def PUBLISH_STACK : DAGGERPseudo<(outs), (ins i64imm:$off, variable_ops), "publish_stack"> {
  let mayStore = 1;
}
// ins: slot index (mailbox) or byte offset from frame SP (stack, kind=1),
// kind (0 mailbox / 1 stack), byte offset in the byval copy, byte size;
// variadic operand 0 is the byval copy frame index (capture) or the source
// pointer vreg (publish).
def CAPTURE_BYVAL : DAGGERPseudo<(outs),
    (ins i64imm:$slot, i64imm:$kind, i64imm:$off, i64imm:$size,
         variable_ops),
    "capture_byval"> {
  let mayLoad = 1;
  let mayStore = 1;
}
def PUBLISH_BYVAL : DAGGERPseudo<(outs),
    (ins i64imm:$slot, i64imm:$kind, i64imm:$off, i64imm:$size,
         variable_ops),
    "publish_byval"> {
  let mayLoad = 1;
  let mayStore = 1;
}
// Callee operand: global/external symbol (direct) or vreg (indirect).
def CALL : DAGGERPseudo<(outs), (ins variable_ops), "call_pseudo"> {
  let isCall = 1;
}

// Call-frame pseudos (PEI sizes the outgoing area from these; erased by
// eliminateCallFramePseudoInstr since the call frame is reserved).
let Defs = [SP], Uses = [SP] in {
def ADJCALLSTACKDOWN : DAGGERPseudo<(outs),
    (ins i64imm:$amt1, i64imm:$amt2), "adjcallstackdown">;
def ADJCALLSTACKUP : DAGGERPseudo<(outs),
    (ins i64imm:$amt1, i64imm:$amt2), "adjcallstackup">;
}

// --- Frame pseudos (eliminateFrameIndex-expanded) ---

// LOAD_SLOT/STORE_SLOT carry an implicit operand naming the vreg whose
// home slot they touch (use on load, def on the addend-0 store): this
// keeps the value live for the selector's dead-def elimination and the
// machine verifier, since consumer templates read the slot, not the vreg.
def LOAD_SLOT : DAGGERPseudo<(outs),
    (ins i64imm:$fi, i64imm:$addend, variable_ops), "load_slot"> {
  let mayLoad = 1;
}
def STORE_SLOT : DAGGERPseudo<(outs),
    (ins i64imm:$fi, i64imm:$addend, i64imm:$src, variable_ops),
    "store_slot"> {
  let mayStore = 1;
}
def LOAD_INCOMING : DAGGERPseudo<(outs), (ins i64imm:$fi, i64imm:$off),
                                 "load_incoming"> {
  let mayLoad = 1;
}
def STORE_OUTGOING : DAGGERPseudo<(outs),
    (ins i64imm:$fi, i64imm:$off, i64imm:$src), "store_outgoing"> {
  let mayStore = 1;
}
def ADDR_SLOT : DAGGERPseudo<(outs), (ins i64imm:$fi, i64imm:$addend),
                             "addr_slot">;
def STORE_BYTES : DAGGERPseudo<(outs),
    (ins i64imm:$fi, i64imm:$addend, i64imm:$size, i64imm:$src),
    "store_bytes"> {
  let mayStore = 1;
}
def VA_START : DAGGERPseudo<(outs), (ins i64imm:$fi, i64imm:$named),
                            "va_start"> {
  let mayStore = 1;
}

def RET : DAGGERPseudo<(outs), (ins), "ret_pseudo"> {
  let isReturn = 1;
  let isTerminator = 1;
  let isBranch = 1;
  let isIndirectBranch = 1;
}

// --- Phase 4 virtual MI (selector -> allocator pass, ruling D1) ---
// VOP carries operation + virtual operands + constraints only: no
// distance, delta, encoding width, or hand number. Operand layout is
// documented in DAGGERAlloc.h. hasSideEffects keeps dead-def elimination
// from dropping values the allocator still has to place or home.
def VOP : DAGGERPseudo<(outs), (ins variable_ops), "vop"> {
  let mayLoad = 1;
  let mayStore = 1;
}


// Fiber-safe frame pseudos for allocator emission: unlike LOAD_SLOT /
// STORE_SLOT (skeleton templates, cursor pinned to fiber 0), these never
// write a fiber register, so allocated chain values survive them.
// LOAD_SLOT2: fi, addend, cursor fiber (absolute placement for the
// address computation); result in the load-result window.
// STORE_SLOT2: fi, addend, packed source, source fiber; the data phase
// is emitted before the frame-address computation so a fib source still
// names the chain value when read.
// ADDR_SLOT_DST: fi, addend, absolute fiber, packed destination field.
def LOAD_SLOT2 : DAGGERPseudo<(outs),
    (ins i64imm:$fi, i64imm:$addend, i64imm:$abs, variable_ops),
    "load_slot2"> {
  let mayLoad = 1;
}
def STORE_SLOT2 : DAGGERPseudo<(outs),
    (ins i64imm:$fi, i64imm:$addend, i64imm:$src, i64imm:$abs,
         variable_ops),
    "store_slot2"> {
  let mayStore = 1;
}
def ADDR_SLOT_DST : DAGGERPseudo<(outs),
    (ins i64imm:$fi, i64imm:$addend, i64imm:$abs, i64imm:$dst),
    "addr_slot_dst">;

// Fiber-safe incoming/outgoing stack slot accesses for allocator
// capture/publish of stack argument slots (stage 4b): like LOAD_SLOT2 /
// STORE_SLOT2, frame address goes to HAND h3, never a fiber register.
// LOAD_INCOMING2: fi (dummy), byte offset from SP_entry, cursor fiber;
// result in the load-result window. STORE_OUTGOING2: fi (dummy), byte
// offset from SP, packed source, source fiber.
def LOAD_INCOMING2 : DAGGERPseudo<(outs),
    (ins i64imm:$fi, i64imm:$off, i64imm:$abs, variable_ops),
    "load_incoming2"> {
  let mayLoad = 1;
}
def STORE_OUTGOING2 : DAGGERPseudo<(outs),
    (ins i64imm:$fi, i64imm:$off, i64imm:$src, i64imm:$abs,
         variable_ops),
    "store_outgoing2"> {
  let mayStore = 1;
}

// Experimental-encoding-only operation (128-bit format, op RR funct
// MADD): no current-encoding form exists, so it carries its own
// opcode; every other experimental operation reuses the current
// form opcode naming the same operation. Operands: placement tag,
// destination, three X-packed sources (DAGGERExpEncoding.h).
def X_MADD : DAGGERInst<16, (outs), (ins i64imm:$op0, i64imm:$op1,
    i64imm:$op2, i64imm:$op3, i64imm:$op4), "x.madd"> {
  let hasSideEffects = 1;
}

// Experimental no-link CALL (funct 0); CALL32 is the linking form.
// Operands: placement tag, target.
def X_CALLN : DAGGERInst<16, (outs), (ins i64imm:$op0, i64imm:$op1),
    "x.calln"> {
  let hasSideEffects = 1;
}
