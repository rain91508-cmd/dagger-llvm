//===-- DAGGERInstructionSelector.cpp - DAGGER Selector -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Memory-home templates (ruling 35). Canonical slot form: a narrow integer
// value lives sign-extended in its 64-bit frame slot (s1 as 0/1; float
// bits sign-extended from 32 internally, masked to the ABI form at call
// boundaries), everything else as its 64-bit
// pattern (s128 in a 16-byte slot, low half first). Every producer
// normalizes to canonical form; consumers normalize inputs where the
// operation's signedness requires it. Loads are unknown-mode, stores
// class 0 (ruling 37), descriptor and phases adjacent in program order.
//
// Template hand discipline: h1 compute, h2 second operand, h4 extra
// scratch, h0 mailbox only at call/return boundaries, h3 reserved for
// frame pseudo expansion. Distances are template-local constants because
// each template's write sequence is fixed.
//===----------------------------------------------------------------------===//

#include "DAGGERInstructionSelector.h"
#include "../DAGGERAlloc.h"
#include "../DAGGERInstrBuilder.h"
#include "../DAGGERMachineFunctionInfo.h"
#include "../DAGGERSubtarget.h"
#include "../MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Metadata.h"
#include <functional>

using namespace llvm;
using namespace llvm::daggeremit;

namespace {

struct Emitter {
  MachineFunction &MF;
  MachineRegisterInfo &MRI;
  DenseMap<Register, int> &SlotFI;
  MachineBasicBlock &MBB;
  MachineBasicBlock::iterator It;
  DebugLoc DL;

  Emitter(MachineFunction &MF, DenseMap<Register, int> &SlotFI,
          MachineBasicBlock &MBB, MachineBasicBlock::iterator It)
      : MF(MF), MRI(MF.getRegInfo()), SlotFI(SlotFI), MBB(MBB), It(It),
        DL(It == MBB.end() ? DebugLoc() : It->getDebugLoc()) {}

  unsigned widthOf(Register Reg) const {
    LLT Ty = MRI.getType(Reg);
    if (!Ty.isValid())
      return 64;
    return Ty.isPointer() ? 64 : Ty.getSizeInBits();
  }

  int slotFor(Register Reg) {
    auto Found = SlotFI.find(Reg);
    if (Found != SlotFI.end())
      return Found->second;
    unsigned Size = widthOf(Reg) > 64 ? 16 : 8;
    int FI = MF.getFrameInfo().CreateStackObject(
        Size, Size == 16 ? Align(16) : Align(8), false);
    SlotFI[Reg] = FI;
    MF.getInfo<DAGGERMachineFunctionInfo>()->setSlotFI(Reg, FI);
    return FI;
  }

  int dummyFI() {
    auto *Info = MF.getInfo<DAGGERMachineFunctionInfo>();
    if (Info->getDummyFI() < 0)
      Info->setDummyFI(
          MF.getFrameInfo().CreateFixedObject(8, 0, true));
    return Info->getDummyFI();
  }

  void raw(unsigned Opcode, ArrayRef<int64_t> Imms) {
    emit(MBB, It, DL, Opcode, Imms);
  }
  // Frame pseudos: first operand is a real frame index so PEI calls
  // eliminateFrameIndex on them.
  void rawFI(unsigned Opcode, int FI, ArrayRef<int64_t> Imms) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL,
        MBB.getParent()->getSubtarget().getInstrInfo()->get(Opcode));
    MIB.addFrameIndex(FI);
    for (int64_t Imm : Imms)
      MIB.addImm(Imm);
  }
  enum class Implicit { Auto, None, Use, Def };
  void loadSlot(Register Reg, int64_t Addend = 0) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL,
        MBB.getParent()->getSubtarget().getInstrInfo()->get(
            DAGGER::LOAD_SLOT));
    MIB.addFrameIndex(slotFor(Reg)).addImm(Addend);
    if (Reg.isVirtual()) {
      if (!MRI.getRegClassOrNull(Reg))
        MRI.setRegClass(Reg, widthOf(Reg) > 64 ? &DAGGER::GPR128RegClass
                                                 : &DAGGER::GPR64RegClass);
      MIB.addUse(Reg, RegState::Implicit);
    }
  }
  void storeSlot(Register Reg, int64_t Src, int64_t Addend = 0,
                 Implicit Imp = Implicit::Auto) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL,
        MBB.getParent()->getSubtarget().getInstrInfo()->get(
            DAGGER::STORE_SLOT));
    MIB.addFrameIndex(slotFor(Reg)).addImm(Addend).addImm(Src);
    if (!Reg.isVirtual() || Imp == Implicit::None)
      return;
    if (!MRI.getRegClassOrNull(Reg))
      MRI.setRegClass(Reg, widthOf(Reg) > 64 ? &DAGGER::GPR128RegClass
                                                 : &DAGGER::GPR64RegClass);
    bool IsDef = Imp == Implicit::Def ||
                 (Imp == Implicit::Auto && Addend == 0);
    if (IsDef)
      MIB.addDef(Reg, RegState::Implicit);
    else
      MIB.addUse(Reg, RegState::Implicit);
  }
  void loadToHand(Register Reg, int Hand, int64_t Addend = 0) {
    loadSlot(Reg, Addend);
    emitMoveToHand(MBB, It, DL, Hand, srcWindow());
  }
  void storeFromHand(Register Reg, int Hand, int64_t Addend = 0) {
    storeSlot(Reg, srcHand(Hand, 0), Addend);
  }
  // Slot-to-slot copy (both halves for s128).
  void copyReg(Register Dst, Register Src) {
    loadSlot(Src, 0);
    storeSlot(Dst, srcWindow(), 0);
    if (widthOf(Dst) > 64 || widthOf(Src) > 64) {
      loadSlot(Src, 8);
      storeSlot(Dst, srcWindow(), 8);
    }
  }

  // Sign-extend hand value from Width bits (canonical narrow form).
  void sextHand(int Hand, unsigned Width) {
    if (Width >= 64)
      return;
    if (Width == 1) {
      emit(MBB, It, DL, DAGGER::ANDI32, {0, dstDual(Hand), srcHand(Hand, 0), 1});
      return;
    }
    emitShiftImm(MBB, It, DL, DAGGER::SLLI32, Hand, srcHand(Hand, 0),
                 64 - Width);
    emitShiftImm(MBB, It, DL, DAGGER::SRAI32, Hand, srcHand(Hand, 0),
                 64 - Width);
  }
  // Zero-extend (mask) hand value to Width bits.
  void maskHand(int Hand, unsigned Width) {
    if (Width >= 64)
      return;
    emitShiftImm(MBB, It, DL, DAGGER::SLLI32, Hand, srcHand(Hand, 0),
                 64 - Width);
    emitShiftImm(MBB, It, DL, DAGGER::SRLI32, Hand, srcHand(Hand, 0),
                 64 - Width);
  }
  // True sign extension from Width (for G_SEXT of s1: 1 -> -1).
  void sextFromHand(int Hand, unsigned Width) {
    if (Width >= 64)
      return;
    emitShiftImm(MBB, It, DL, DAGGER::SLLI32, Hand, srcHand(Hand, 0),
                 64 - Width);
    emitShiftImm(MBB, It, DL, DAGGER::SRAI32, Hand, srcHand(Hand, 0),
                 64 - Width);
  }
};

} // namespace

DAGGERInstructionSelector::DAGGERInstructionSelector(
    const DAGGERSubtarget &STI)
    : STI(STI) {}

void DAGGERInstructionSelector::setupMF(MachineFunction &MF,
                                        GISelValueTracking *VT,
                                        CodeGenCoverage *CovInfo,
                                        ProfileSummaryInfo *PSI,
                                        BlockFrequencyInfo *BFI) {
  InstructionSelector::setupMF(MF, VT, CovInfo, PSI, BFI);
  SlotFI.clear();
  PhiTempFI.clear();
  HandledPHIs.clear();
  DescOrdinal.clear();
  {
    unsigned Ord = 0;
    for (MachineBasicBlock &B : MF)
      for (MachineInstr &I : B)
        if (I.getOpcode() == TargetOpcode::G_LOAD ||
            I.getOpcode() == TargetOpcode::G_SEXTLOAD ||
            I.getOpcode() == TargetOpcode::G_ZEXTLOAD ||
            I.getOpcode() == TargetOpcode::G_STORE)
          DescOrdinal[&I] = Ord++;
  }
  // Cursor pinned to lane 0 fiber 0 at every block entry (ruling 35);
  // templates use delta 0 / absolute 0.0 and never move it. The SETF
  // lands after any phis (PHI instructions must lead the block; stage
  // 4b keeps them for the allocator, ruling D6).
  for (MachineBasicBlock &MBB : MF) {
    auto It = MBB.begin();
    while (It != MBB.end() && It->getOpcode() == TargetOpcode::G_PHI)
      ++It;
    emitSetf00(MBB, It, DebugLoc());
  }
}

bool DAGGERInstructionSelector::select(MachineInstr &MI) {
  MachineBasicBlock &MBB = *MI.getParent();
  MachineFunction &MF = *MBB.getParent();
  unsigned Opcode = MI.getOpcode();

  // Already final form / frame pseudos / call-frame pseudos / RET.
  if (!isPreISelGenericOpcode(Opcode) && Opcode != TargetOpcode::COPY &&
      Opcode != TargetOpcode::G_ASSERT_SEXT &&
      Opcode != TargetOpcode::G_ASSERT_ZEXT &&
      Opcode != TargetOpcode::G_ASSERT_ALIGN &&
      Opcode != DAGGER::CAPTURE_MAILBOX && Opcode != DAGGER::CAPTURE_STACK &&
      Opcode != DAGGER::PUBLISH_MAILBOX && Opcode != DAGGER::PUBLISH_STACK &&
      Opcode != DAGGER::CAPTURE_BYVAL && Opcode != DAGGER::PUBLISH_BYVAL &&
      Opcode != DAGGER::CALL)
    return true;

  if (daggeralloc::allocEnabled() && tryVirtualize(MI)) {
    MI.eraseFromParent();
    return true;
  }

  Emitter E(MF, SlotFI, MBB, MachineBasicBlock::iterator(MI));
  auto &It = E.It;
  DebugLoc DL = MI.getDebugLoc();
  auto reg = [&](unsigned I) { return MI.getOperand(I).getReg(); };

  switch (Opcode) {
  case TargetOpcode::COPY:
  case TargetOpcode::G_FREEZE:
  case TargetOpcode::G_ASSERT_SEXT:
  case TargetOpcode::G_ASSERT_ZEXT:
  case TargetOpcode::G_ASSERT_ALIGN: {
    Register Dst = reg(0), Src = reg(1);
    if (!Dst.isVirtual())
      return false;
    if (Src.isVirtual()) {
      E.copyReg(Dst, Src);
    } else if (Src == DAGGER::SP || Src == DAGGER::LR) {
      emitMoveToHand(MBB, It, DL, 1, Src == DAGGER::SP ? srcSp() : srcLr());
      E.storeFromHand(Dst, 1);
    } else {
      return false;
    }
    break;
  }
  case TargetOpcode::G_IMPLICIT_DEF: {
    emitLi(MBB, It, DL, 1, 0);
    E.storeFromHand(reg(0), 1, 0);
    if (E.widthOf(reg(0)) > 64)
      E.storeFromHand(reg(0), 1, 8);
    break;
  }
  case TargetOpcode::G_PHI: {
    if (HandledPHIs.count(&MI))
      break;
    // Handle every PHI in the block as one parallel copy set per edge:
    // sources to per-PHI temporaries first, then temporaries to homes, so
    // swap PHIs cannot clobber each other.
    SmallVector<MachineInstr *, 8> Phis;
    for (MachineInstr &I : MBB)
      if (I.getOpcode() == TargetOpcode::G_PHI)
        Phis.push_back(&I);
    // Group incoming values by predecessor.
    DenseMap<MachineBasicBlock *,
             SmallVector<std::pair<Register, Register>, 8>>
        ByPred;
    for (MachineInstr *Phi : Phis) {
      HandledPHIs.insert(Phi);
      Register Dst = Phi->getOperand(0).getReg();
      if (!PhiTempFI.count(Dst))
        PhiTempFI[Dst] = MF.getFrameInfo().CreateStackObject(
            E.widthOf(Dst) > 64 ? 16 : 8,
            E.widthOf(Dst) > 64 ? Align(16) : Align(8), false);
      for (unsigned I = 1, N = Phi->getNumOperands(); I + 1 < N; I += 2) {
        Register Src = Phi->getOperand(I).getReg();
        MachineBasicBlock *Pred = Phi->getOperand(I + 1).getMBB();
        ByPred[Pred].push_back({Dst, Src});
      }
    }
    // Edge copies store incoming values to per-PHI temporaries in the
    // predecessor; the temporary-to-home copy lives at the top of the
    // PHI block. Copying to the home in the predecessor would clobber
    // the phi value on other outgoing edges (a loop latch's exit path
    // must see the last iteration's phi value, not the next one's).
    for (MachineInstr *Phi : Phis) {
      Register Dst = Phi->getOperand(0).getReg();
      auto InsertIt = MBB.begin();
      while (InsertIt != MBB.end() &&
             (InsertIt->getOpcode() == TargetOpcode::G_PHI ||
              InsertIt->getOpcode() == DAGGER::SETF))
        ++InsertIt;
      Emitter BE(MF, SlotFI, MBB, InsertIt);
      if (!BE.MRI.getRegClassOrNull(Dst))
        BE.MRI.setRegClass(Dst, BE.widthOf(Dst) > 64
                                        ? &DAGGER::GPR128RegClass
                                        : &DAGGER::GPR64RegClass);
      BE.rawFI(DAGGER::LOAD_SLOT, PhiTempFI[Dst], {0});
      BE.storeSlot(Dst, srcWindow(), 0, Emitter::Implicit::Def);
      if (BE.widthOf(Dst) > 64) {
        BE.rawFI(DAGGER::LOAD_SLOT, PhiTempFI[Dst], {8});
        BE.storeSlot(Dst, srcWindow(), 8, Emitter::Implicit::None);
      }
    }
    for (auto &KV : ByPred) {
      MachineBasicBlock *Pred = KV.first;
      auto InsertIt = Pred->getFirstTerminator();
      // The branch template loads its condition into the load-result
      // window immediately before BRNZ; edge copies also use the
      // window, so they must land before that load.
      if (InsertIt != Pred->end() && InsertIt != Pred->begin() &&
          InsertIt->getOpcode() == DAGGER::BRNZ) {
        auto Prev = std::prev(InsertIt);
        if (Prev->getOpcode() == DAGGER::LOAD_SLOT)
          InsertIt = Prev;
      }
      Emitter PE(MF, SlotFI, *Pred, InsertIt);
      for (auto &Pair : KV.second) {
        PE.loadSlot(Pair.second, 0);
        PE.rawFI(DAGGER::STORE_SLOT, PhiTempFI[Pair.first],
                 {0, srcWindow()});
        if (PE.widthOf(Pair.first) > 64) {
          PE.loadSlot(Pair.second, 8);
          PE.rawFI(DAGGER::STORE_SLOT, PhiTempFI[Pair.first],
                   {8, srcWindow()});
        }
      }
    }
    break;
  }
  case TargetOpcode::G_CONSTANT: {
    const ConstantInt *CI = MI.getOperand(1).getCImm();
    int64_t Val = CI->getSExtValue();
    if (E.widthOf(reg(0)) == 1)
      Val &= 1; // canonical s1 slot form is 0/1, not sign-extended
    emitLi(MBB, It, DL, 1, Val);
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_FCONSTANT: {
    const ConstantFP *CF = MI.getOperand(1).getFPImm();
    APInt Bits = CF->getValueAPF().bitcastToAPInt();
    emitLi(MBB, It, DL, 1, Bits.getSExtValue());
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_GLOBAL_VALUE:
  case TargetOpcode::G_JUMP_TABLE:
  case TargetOpcode::G_CONSTANT_POOL:
  case TargetOpcode::G_BLOCK_ADDR: {
    // Absolute address via LI42 relocation (ruling 32). Thread-local
    // globals need a TLS relocation the skeleton does not have yet:
    // reject loudly rather than materialize the link-time address.
    if (Opcode == TargetOpcode::G_GLOBAL_VALUE &&
        MI.getOperand(1).getGlobal()->isThreadLocal())
      return false;
    BuildMI(MBB, It, DL, MF.getSubtarget().getInstrInfo()->get(DAGGER::LI64))
        .addImm(0)
        .addImm(dstDual(1))
        .add(MI.getOperand(1));
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_FRAME_INDEX: {
    int FI = MI.getOperand(1).getIndex();
    E.rawFI(DAGGER::ADDR_SLOT, FI, {0});
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_PTRTOINT:
  case TargetOpcode::G_INTTOPTR:
    E.copyReg(reg(0), reg(1));
    break;

  case TargetOpcode::G_ADD:
  case TargetOpcode::G_SUB:
  case TargetOpcode::G_MUL:
  case TargetOpcode::G_AND:
  case TargetOpcode::G_OR:
  case TargetOpcode::G_XOR:
  case TargetOpcode::G_SHL:
  case TargetOpcode::G_LSHR:
  case TargetOpcode::G_ASHR:
  case TargetOpcode::G_SDIV:
  case TargetOpcode::G_UDIV:
  case TargetOpcode::G_SREM:
  case TargetOpcode::G_UREM:
  case TargetOpcode::G_SMULH:
  case TargetOpcode::G_UMULH:
  case TargetOpcode::G_PTR_ADD: {
    unsigned RR48 = 0;
    bool MaskLhs = false, MaskRhs = false;
    switch (Opcode) {
    case TargetOpcode::G_ADD:
    case TargetOpcode::G_PTR_ADD: RR48 = DAGGER::ADD48; break;
    case TargetOpcode::G_SUB: RR48 = DAGGER::SUB48; break;
    case TargetOpcode::G_MUL: RR48 = DAGGER::MUL; break;
    case TargetOpcode::G_AND: RR48 = DAGGER::AND48; break;
    case TargetOpcode::G_OR: RR48 = DAGGER::OR48; break;
    case TargetOpcode::G_XOR: RR48 = DAGGER::XOR48; break;
    case TargetOpcode::G_SHL: RR48 = DAGGER::SLL48; break;
    case TargetOpcode::G_LSHR: RR48 = DAGGER::SRL48; MaskLhs = true; break;
    case TargetOpcode::G_ASHR: RR48 = DAGGER::SRA48; break;
    case TargetOpcode::G_SDIV: RR48 = DAGGER::DIV; break;
    case TargetOpcode::G_UDIV:
      RR48 = DAGGER::DIVU; MaskLhs = MaskRhs = true; break;
    case TargetOpcode::G_SREM: RR48 = DAGGER::REM; break;
    case TargetOpcode::G_UREM:
      RR48 = DAGGER::REMU; MaskLhs = MaskRhs = true; break;
    case TargetOpcode::G_SMULH: RR48 = DAGGER::MULH; break;
    case TargetOpcode::G_UMULH:
      RR48 = DAGGER::MULHU; MaskLhs = MaskRhs = true; break;
    }
    unsigned Width = E.widthOf(reg(0));
    bool NarrowMulH = (Opcode == TargetOpcode::G_SMULH ||
                       Opcode == TargetOpcode::G_UMULH) &&
                      Width < 64;
    E.loadToHand(reg(1), 1);
    if (MaskLhs)
      E.maskHand(1, Width);
    E.loadSlot(reg(2));
    int64_t Src2 = srcWindow();
    if (MaskRhs) {
      emitMoveToHand(MBB, It, DL, 2, srcWindow());
      E.maskHand(2, Width);
      Src2 = srcHand(2, 0);
    }
    E.raw(NarrowMulH ? DAGGER::MUL : RR48,
          {0, dstDual(1), srcHand(1, 0), Src2});
    if (NarrowMulH) {
      // Product of extended narrow inputs is exact in 64 bits; the high
      // half is an arithmetic/logical shift of the low product.
      emitShiftImm(MBB, It, DL,
                   Opcode == TargetOpcode::G_SMULH ? DAGGER::SRAI32
                                                   : DAGGER::SRLI32,
                   1, srcHand(1, 0), Width);
    }
    E.sextHand(1, Width);
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_ICMP: {
    auto Pred = static_cast<CmpInst::Predicate>(MI.getOperand(1).getPredicate());
    unsigned Width = E.widthOf(reg(2));
    bool Unsigned = CmpInst::isUnsigned(Pred);
    E.loadToHand(reg(2), 1);
    if (Unsigned)
      E.maskHand(1, Width);
    E.loadSlot(reg(3));
    int64_t Src2 = srcWindow();
    if (Unsigned) {
      emitMoveToHand(MBB, It, DL, 2, srcWindow());
      E.maskHand(2, Width);
      Src2 = srcHand(2, 0);
    }
    unsigned CmpOp = Unsigned ? DAGGER::SLTU48 : DAGGER::SLT48;
    switch (Pred) {
    case CmpInst::ICMP_EQ:
      E.raw(DAGGER::SUB48, {0, dstDual(1), srcHand(1, 0), Src2});
      emit(MBB, It, DL, DAGGER::SLTIU32, {0, dstDual(1), srcHand(1, 0), 1});
      break;
    case CmpInst::ICMP_NE:
      E.raw(DAGGER::SUB48, {0, dstDual(1), srcHand(1, 0), Src2});
      E.raw(DAGGER::SLTU48, {0, dstDual(1), srcZero(), srcHand(1, 0)});
      break;
    case CmpInst::ICMP_SLT:
    case CmpInst::ICMP_ULT:
      E.raw(CmpOp, {0, dstDual(1), srcHand(1, 0), Src2});
      break;
    case CmpInst::ICMP_SGT:
    case CmpInst::ICMP_UGT:
      E.raw(CmpOp, {0, dstDual(1), Src2, srcHand(1, 0)});
      break;
    case CmpInst::ICMP_SGE:
    case CmpInst::ICMP_UGE:
      E.raw(CmpOp, {0, dstDual(1), srcHand(1, 0), Src2});
      emit(MBB, It, DL, DAGGER::XORI32, {0, dstDual(1), srcHand(1, 0), 1});
      break;
    case CmpInst::ICMP_SLE:
    case CmpInst::ICMP_ULE:
      E.raw(CmpOp, {0, dstDual(1), Src2, srcHand(1, 0)});
      emit(MBB, It, DL, DAGGER::XORI32, {0, dstDual(1), srcHand(1, 0), 1});
      break;
    default:
      return false;
    }
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_SELECT: {
    E.loadToHand(reg(3), 1); // false value
    E.loadToHand(reg(2), 2); // true value
    E.loadSlot(reg(1));      // condition in window
    E.raw(DAGGER::SEL3, {0, dstDual(1), srcWindow(), srcHand(2, 0),
                         srcHand(1, 0)});
    E.storeFromHand(reg(0), 1);
    break;
  }

  case TargetOpcode::G_FADD:
  case TargetOpcode::G_FSUB:
  case TargetOpcode::G_FMUL:
  case TargetOpcode::G_FDIV:
  case TargetOpcode::G_FMINNUM:
  case TargetOpcode::G_FMAXNUM: {
    // FP48 binary64 forms, rm = DYN (7). f32 widens both operands to
    // binary64 and narrows the result (exact under RNE); the narrowed
    // bits are sign-extended to canonical slot form.
    unsigned FPOp = 0;
    switch (Opcode) {
    case TargetOpcode::G_FADD: FPOp = DAGGER::FADD; break;
    case TargetOpcode::G_FSUB: FPOp = DAGGER::FSUB; break;
    case TargetOpcode::G_FMUL: FPOp = DAGGER::FMUL; break;
    case TargetOpcode::G_FDIV: FPOp = DAGGER::FDIV; break;
    case TargetOpcode::G_FMINNUM: FPOp = DAGGER::FMIN; break;
    case TargetOpcode::G_FMAXNUM: FPOp = DAGGER::FMAX; break;
    }
    bool IsF32 = E.widthOf(reg(0)) == 32;
    E.loadToHand(reg(1), 1);
    if (IsF32)
      E.raw(DAGGER::FCVT_D_S, {0, dstDual(1), srcHand(1, 0)});
    E.loadSlot(reg(2));
    int64_t Src2 = srcWindow();
    if (IsF32) {
      emitMoveToHand(MBB, It, DL, 2, srcWindow());
      E.raw(DAGGER::FCVT_D_S, {0, dstDual(2), srcHand(2, 0)});
      Src2 = srcHand(2, 0);
    }
    E.raw(FPOp, {0, dstDual(1), srcHand(1, 0), Src2, /*rm dyn*/ 7});
    if (IsF32) {
      E.raw(DAGGER::FCVT_S_D, {0, dstDual(1), srcHand(1, 0)});
      E.sextHand(1, 32);
    }
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_FSQRT: {
    bool IsF32 = E.widthOf(reg(0)) == 32;
    E.loadToHand(reg(1), 1);
    if (IsF32)
      E.raw(DAGGER::FCVT_D_S, {0, dstDual(1), srcHand(1, 0)});
    // src2 field is MBZ (operand 3 is a dummy the form table ignores).
    E.raw(DAGGER::FSQRT, {0, dstDual(1), srcHand(1, 0), 0, /*rm dyn*/ 7});
    if (IsF32) {
      E.raw(DAGGER::FCVT_S_D, {0, dstDual(1), srcHand(1, 0)});
      E.sextHand(1, 32);
    }
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_FMA:
  case TargetOpcode::G_FMAD: {
    // RR3 FMA over binary64, rounding per frm (no rm field). fmuladd
    // permits fusion, so both opcodes select to the fused form.
    bool IsF32 = E.widthOf(reg(0)) == 32;
    E.loadToHand(reg(1), 1);
    if (IsF32)
      E.raw(DAGGER::FCVT_D_S, {0, dstDual(1), srcHand(1, 0)});
    E.loadToHand(reg(2), 2);
    if (IsF32)
      E.raw(DAGGER::FCVT_D_S, {0, dstDual(2), srcHand(2, 0)});
    E.loadSlot(reg(3));
    int64_t Src3 = srcWindow();
    if (IsF32) {
      emitMoveToHand(MBB, It, DL, 4, srcWindow());
      E.raw(DAGGER::FCVT_D_S, {0, dstDual(4), srcHand(4, 0)});
      Src3 = srcHand(4, 0);
    }
    E.raw(DAGGER::FMA, {0, dstDual(1), srcHand(1, 0), srcHand(2, 0), Src3});
    if (IsF32) {
      E.raw(DAGGER::FCVT_S_D, {0, dstDual(1), srcHand(1, 0)});
      E.sextHand(1, 32);
    }
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_FCMP: {
    auto Pred = static_cast<CmpInst::Predicate>(MI.getOperand(1).getPredicate());
    bool IsF32 = E.widthOf(reg(2)) == 32;
    E.loadToHand(reg(2), 1); // a
    if (IsF32)
      E.raw(DAGGER::FCVT_D_S, {0, dstDual(1), srcHand(1, 0)});
    E.loadToHand(reg(3), 2); // b
    if (IsF32)
      E.raw(DAGGER::FCVT_D_S, {0, dstDual(2), srcHand(2, 0)});
    // Terms accumulate in h5; each compare lands in h4. FEQ/FLT/FLE are
    // the only predicate forms; the rest compose (unordered = either
    // operand NaN, tested by self-equality).
    struct Term { unsigned Op; int X, Y; bool And; };
    SmallVector<Term, 3> Terms;
    bool InitOne = false, FinalXor = false;
    auto Uno = [&]() {
      Terms.push_back({DAGGER::FEQ, 1, 1, true});
      Terms.push_back({DAGGER::FEQ, 2, 2, true});
    };
    switch (Pred) {
    case CmpInst::FCMP_FALSE:
      break;
    case CmpInst::FCMP_TRUE:
      InitOne = true;
      break;
    case CmpInst::FCMP_OEQ:
      Terms.push_back({DAGGER::FEQ, 1, 2, false});
      break;
    case CmpInst::FCMP_OLT:
      Terms.push_back({DAGGER::FLT, 1, 2, false});
      break;
    case CmpInst::FCMP_OLE:
      Terms.push_back({DAGGER::FLE, 1, 2, false});
      break;
    case CmpInst::FCMP_OGT:
      Terms.push_back({DAGGER::FLT, 2, 1, false});
      break;
    case CmpInst::FCMP_OGE:
      Terms.push_back({DAGGER::FLE, 2, 1, false});
      break;
    case CmpInst::FCMP_ONE:
      Terms.push_back({DAGGER::FLT, 1, 2, false});
      Terms.push_back({DAGGER::FLT, 2, 1, false});
      break;
    case CmpInst::FCMP_ORD:
      InitOne = true;
      Uno();
      break;
    case CmpInst::FCMP_UNO:
      InitOne = true;
      Uno();
      FinalXor = true;
      break;
    case CmpInst::FCMP_UEQ:
    case CmpInst::FCMP_ULT:
    case CmpInst::FCMP_ULE:
    case CmpInst::FCMP_UGT:
    case CmpInst::FCMP_UGE:
    case CmpInst::FCMP_UNE:
      break; // composed after the switch
    default:
      return false;
    }
    if (Pred == CmpInst::FCMP_UEQ || Pred == CmpInst::FCMP_ULT ||
        Pred == CmpInst::FCMP_ULE || Pred == CmpInst::FCMP_UGT ||
        Pred == CmpInst::FCMP_UGE || Pred == CmpInst::FCMP_UNE) {
      // result = orderedPredicate OR unordered, where
      // unordered = !(a==a AND b==b). Compute ordered-ness into h5
      // first (AND of self-equalities), negate it, then OR the
      // ordered predicate term. UNE is just NOT(a==b).
      Terms.clear();
      if (Pred == CmpInst::FCMP_UNE) {
        Terms.push_back({DAGGER::FEQ, 1, 2, false});
        FinalXor = true;
      } else {
        InitOne = true;
        Uno();
        // Emit the AND accumulation, then flip h5 and OR the predicate.
        emitLi(MBB, It, DL, 5, 1);
        for (const Term &T : Terms) {
          E.raw(T.Op, {0, dstDual(4), srcHand(T.X, 0), srcHand(T.Y, 0)});
          E.raw(DAGGER::AND48, {0, dstDual(5), srcHand(5, 0), srcHand(4, 0)});
        }
        emit(MBB, It, DL, DAGGER::XORI32, {0, dstDual(5), srcHand(5, 0), 1});
        unsigned Op = Pred == CmpInst::FCMP_UEQ   ? DAGGER::FEQ
                      : Pred == CmpInst::FCMP_ULT ? DAGGER::FLT
                      : Pred == CmpInst::FCMP_ULE ? DAGGER::FLE
                      : Pred == CmpInst::FCMP_UGT ? DAGGER::FLT
                                                  : DAGGER::FLE;
        int X = (Pred == CmpInst::FCMP_UGT || Pred == CmpInst::FCMP_UGE) ? 2 : 1;
        int Y = X == 1 ? 2 : 1;
        E.raw(Op, {0, dstDual(4), srcHand(X, 0), srcHand(Y, 0)});
        E.raw(DAGGER::OR48, {0, dstDual(5), srcHand(5, 0), srcHand(4, 0)});
        E.storeFromHand(reg(0), 5);
        break;
      }
    }
    emitLi(MBB, It, DL, 5, InitOne ? 1 : 0);
    for (const Term &T : Terms) {
      E.raw(T.Op, {0, dstDual(4), srcHand(T.X, 0), srcHand(T.Y, 0)});
      E.raw(T.And ? DAGGER::AND48 : DAGGER::OR48,
            {0, dstDual(5), srcHand(5, 0), srcHand(4, 0)});
    }
    if (FinalXor)
      emit(MBB, It, DL, DAGGER::XORI32, {0, dstDual(5), srcHand(5, 0), 1});
    E.storeFromHand(reg(0), 5);
    break;
  }
  case TargetOpcode::G_FPEXT: {
    // f32 -> f64. FCVT.D.S reads the low 32 bits, ignoring the rest.
    E.loadToHand(reg(1), 1);
    E.raw(DAGGER::FCVT_D_S, {0, dstDual(1), srcHand(1, 0)});
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_FPTRUNC: {
    // f64 -> f32, rounded per frm; result bits sign-extended to
    // canonical slot form.
    E.loadToHand(reg(1), 1);
    E.raw(DAGGER::FCVT_S_D, {0, dstDual(1), srcHand(1, 0)});
    E.sextHand(1, 32);
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_FPTOSI:
  case TargetOpcode::G_FPTOUI: {
    // FCVT.W.D/FCVT.WU.D convert to 64-bit integers, rounding per frm
    // and saturating (LLVM leaves overflow poison, so saturation is a
    // valid refinement). Narrower results truncate to canonical form.
    bool IsF32 = E.widthOf(reg(1)) == 32;
    E.loadToHand(reg(1), 1);
    if (IsF32)
      E.raw(DAGGER::FCVT_D_S, {0, dstDual(1), srcHand(1, 0)});
    E.raw(Opcode == TargetOpcode::G_FPTOSI ? DAGGER::FCVT_W_D
                                           : DAGGER::FCVT_WU_D,
          {0, dstDual(1), srcHand(1, 0)});
    if (E.widthOf(reg(0)) < 64)
      E.sextHand(1, E.widthOf(reg(0)));
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_SITOFP:
  case TargetOpcode::G_UITOFP: {
    // FCVT.D.W/FCVT.D.WU convert from 64-bit integers, rounding per
    // frm. A narrow unsigned source is masked first (its slot form is
    // sign-extended); a narrow signed source already is.
    E.loadToHand(reg(1), 1);
    if (Opcode == TargetOpcode::G_UITOFP && E.widthOf(reg(1)) < 64)
      E.maskHand(1, E.widthOf(reg(1)));
    E.raw(Opcode == TargetOpcode::G_SITOFP ? DAGGER::FCVT_D_W
                                           : DAGGER::FCVT_D_WU,
          {0, dstDual(1), srcHand(1, 0)});
    if (E.widthOf(reg(0)) == 32) {
      E.raw(DAGGER::FCVT_S_D, {0, dstDual(1), srcHand(1, 0)});
      E.sextHand(1, 32);
    }
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_SEXT:
  case TargetOpcode::G_ZEXT:
  case TargetOpcode::G_ANYEXT:
  case TargetOpcode::G_TRUNC:
  case TargetOpcode::G_SEXT_INREG:
  case TargetOpcode::G_BITCAST: {
    unsigned DstW = E.widthOf(reg(0));
    unsigned SrcW = E.widthOf(reg(1));
    E.loadToHand(reg(1), 1);
    if (Opcode == TargetOpcode::G_SEXT)
      E.sextFromHand(1, SrcW);
    else if (Opcode == TargetOpcode::G_ZEXT)
      E.maskHand(1, SrcW);
    else if (Opcode == TargetOpcode::G_TRUNC)
      E.sextHand(1, DstW);
    else if (Opcode == TargetOpcode::G_SEXT_INREG)
      E.sextFromHand(1, unsigned(MI.getOperand(2).getImm()));
    else if (Opcode == TargetOpcode::G_ANYEXT)
      E.sextHand(1, DstW);
    else if (Opcode == TargetOpcode::G_BITCAST) {
      // Internal canonical form is sign-extended for both integer and
      // float bits. Normalize explicitly: producers that lower to bit
      // operations (fabs/fneg/fcopysign) leave the slot zero-extended.
      if (DstW < 64)
        E.sextHand(1, DstW);
    }
    E.storeFromHand(reg(0), 1);
    break;
  }
  case TargetOpcode::G_MERGE_VALUES:
  case TargetOpcode::G_UNMERGE_VALUES: {
    bool Merge = Opcode == TargetOpcode::G_MERGE_VALUES;
    unsigned NumParts = Merge ? MI.getNumOperands() - 1
                              : MI.getNumOperands() - 1;
    Register Wide = Merge ? reg(0) : reg(MI.getNumOperands() - 1);
    unsigned PartW = E.widthOf(Merge ? reg(1) : reg(0));
    if (PartW == 0 || PartW > 64 || NumParts * PartW > 128)
      return false;
    if (Merge) {
      // Accumulate parts into h1 (low) and h4 (high), store both halves.
      emitLi(MBB, It, DL, 1, 0);
      emitLi(MBB, It, DL, 4, 0);
      for (unsigned I = 0; I < NumParts; ++I) {
        unsigned BitOff = I * PartW;
        int Acc = BitOff < 64 ? 1 : 4;
        E.loadSlot(reg(1 + I));
        emitMoveToHand(MBB, It, DL, 2, srcWindow());
        E.maskHand(2, PartW);
        if (BitOff % 64)
          emitShiftImm(MBB, It, DL, DAGGER::SLLI32, 2, srcHand(2, 0),
                       BitOff % 64);
        E.raw(DAGGER::OR48,
              {0, dstDual(Acc), srcHand(Acc, 0), srcHand(2, 0)});
      }
      E.storeFromHand(Wide, 1, 0);
      if (E.widthOf(Wide) > 64)
        E.storeFromHand(Wide, 4, 8);
    } else {
      for (unsigned I = 0; I < NumParts; ++I) {
        unsigned BitOff = I * PartW;
        E.loadSlot(Wide, BitOff < 64 ? 0 : 8);
        emitMoveToHand(MBB, It, DL, 1, srcWindow());
        if (BitOff % 64)
          emitShiftImm(MBB, It, DL, DAGGER::SRLI32, 1, srcHand(1, 0),
                       BitOff % 64);
        E.sextHand(1, PartW);
        E.storeFromHand(reg(I), 1);
      }
    }
    break;
  }
  case TargetOpcode::G_LOAD:
  case TargetOpcode::G_SEXTLOAD:
  case TargetOpcode::G_ZEXTLOAD: {
    if (MI.memoperands_empty())
      return false;
    const MachineMemOperand &MMO = **MI.memoperands_begin();
    if (MMO.isAtomic())
      return false; // atomics unsupported (ruling 30)
    unsigned Bytes = MMO.getSize().getValue();
    if (Bytes > 8 || E.widthOf(reg(0)) > 64)
      return false;
    // G_SEXTLOAD sign-extends in hardware; other narrow loads zero-extend
    // and the template sign-extends to canonical form (float bits too).
    int Kind = Opcode == TargetOpcode::G_SEXTLOAD ? 0 : Bytes < 8 ? 1 : 0;
    E.loadToHand(reg(1), 1);
    emitLoadDesc(MBB, It, DL, Bytes, Kind);
    emitPhase(MBB, It, DL, 13, srcHand(1, 0));
    if (E.widthOf(reg(0)) < 64) {
      emitMoveToHand(MBB, It, DL, 1, srcWindow());
      E.sextHand(1, E.widthOf(reg(0)));
      E.storeFromHand(reg(0), 1);
    } else {
      E.storeSlot(reg(0), srcWindow());
    }
    break;
  }
  case TargetOpcode::G_STORE: {
    if (MI.memoperands_empty())
      return false;
    const MachineMemOperand &MMO = **MI.memoperands_begin();
    if (MMO.isAtomic())
      return false;
    unsigned Bytes = MMO.getSize().getValue();
    if (Bytes > 8)
      return false;
    E.loadToHand(reg(1), 1); // address
    E.loadToHand(reg(0), 2); // value
    emitStoreDesc(MBB, It, DL, Bytes);
    emitPhase(MBB, It, DL, 14, srcHand(1, 0));
    emitPhase(MBB, It, DL, 15, srcHand(2, 0));
    break;
  }
  case TargetOpcode::G_BR: {
    BuildMI(MBB, It, DL, MF.getSubtarget().getInstrInfo()->get(DAGGER::JMPX))
        .addImm(0)
        .addImm(srcZero())
        .addMBB(MI.getOperand(0).getMBB());
    break;
  }
  case TargetOpcode::G_BRCOND: {
    MachineBasicBlock *TrueBB = MI.getOperand(1).getMBB();
    MachineBasicBlock *FalseBB = nullptr;
    for (MachineBasicBlock *Succ : MBB.successors())
      if (Succ != TrueBB)
        FalseBB = Succ;
    if (!FalseBB) {
      BuildMI(MBB, It, DL, MF.getSubtarget().getInstrInfo()->get(DAGGER::JMPX))
          .addImm(0)
          .addImm(srcZero())
          .addMBB(TrueBB);
      break;
    }
    // Far branch: BRNZ over JMP.X to the false target, then
    // JMP.X to the true target. Layout-independent, always in range.
    E.loadSlot(reg(0));
    E.raw(DAGGER::BRNZ, {srcWindow(), branchSkipOffset()});
    BuildMI(MBB, It, DL, MF.getSubtarget().getInstrInfo()->get(DAGGER::JMPX))
        .addImm(0)
        .addImm(srcZero())
        .addMBB(FalseBB);
    BuildMI(MBB, It, DL, MF.getSubtarget().getInstrInfo()->get(DAGGER::JMPX))
        .addImm(0)
        .addImm(srcZero())
        .addMBB(TrueBB);
    break;
  }
  case TargetOpcode::G_BRJT: {
    // Operands: table base, jump-table index, entry index. Entries are
    // 8-byte absolute addresses; load entry and jump through it.
    E.loadToHand(reg(0), 1);
    E.loadToHand(reg(2), 2);
    emitShiftImm(MBB, It, DL, DAGGER::SLLI32, 2, srcHand(2, 0), 3);
    E.raw(DAGGER::ADD48, {0, dstDual(1), srcHand(1, 0), srcHand(2, 0)});
    emitLoadDesc(MBB, It, DL, 8, /*kind se*/ 0);
    emitPhase(MBB, It, DL, 13, srcHand(1, 0));
    emitMoveToHand(MBB, It, DL, 1, srcWindow());
    E.raw(DAGGER::JMP48, {srcHand(1, 0), 0});
    break;
  }
  case TargetOpcode::G_BRINDIRECT: {
    E.loadToHand(reg(0), 1);
    E.raw(DAGGER::JMP48, {srcHand(1, 0), 0});
    break;
  }
  case TargetOpcode::G_VASTART: {
    E.loadToHand(reg(0), 4);
    unsigned Named =
        MF.getInfo<DAGGERMachineFunctionInfo>()->getNamedSlots();
    E.rawFI(DAGGER::VA_START, E.dummyFI(), {int64_t(Named)});
    break;
  }
  case TargetOpcode::G_VAARG: {
    unsigned Width = E.widthOf(reg(0));
    if (Width > 64)
      return false;
    E.loadToHand(reg(1), 4); // va_list address
    emitLoadDesc(MBB, It, DL, 8, 0);
    emitPhase(MBB, It, DL, 13, srcHand(4, 0));
    emitMoveToHand(MBB, It, DL, 2, srcWindow()); // va pointer
    emitLoadDesc(MBB, It, DL, 8, 0);
    emitPhase(MBB, It, DL, 13, srcHand(2, 0));
    emitMoveToHand(MBB, It, DL, 1, srcWindow()); // argument slot
    E.sextHand(1, Width);
    E.storeFromHand(reg(0), 1);
    emitAddi(MBB, It, DL, dstDual(1), srcHand(2, 0), 8);
    emitStoreDesc(MBB, It, DL, 8);
    emitPhase(MBB, It, DL, 14, srcHand(4, 0));
    emitPhase(MBB, It, DL, 15, srcHand(1, 0));
    break;
  }
  case TargetOpcode::G_PREFETCH:
    break; // hint dropped: semantics-preserving
  case TargetOpcode::G_TRAP:
  case TargetOpcode::G_DEBUGTRAP:
  case TargetOpcode::G_UBSANTRAP:
    E.raw(DAGGER::EBREAK16, {});
    break;

  case DAGGER::CAPTURE_MAILBOX:
  case DAGGER::CAPTURE_STACK: {
    if (Opcode == DAGGER::CAPTURE_MAILBOX) {
      emitMoveToHand(MBB, It, DL, 1, srcHand(0, MI.getOperand(0).getImm()));
    } else {
      E.rawFI(DAGGER::LOAD_INCOMING, E.dummyFI(),
                {MI.getOperand(0).getImm()});
      emitMoveToHand(MBB, It, DL, 1, srcWindow());
    }
    for (unsigned I = 1, N = MI.getNumOperands(); I < N;
         I += 5) {
      Register PartReg = MI.getOperand(I).getReg();
      unsigned ByteOff = MI.getOperand(I + 1).getImm();
      unsigned Width = MI.getOperand(I + 2).getImm();
      int Kind = MI.getOperand(I + 3).getImm();
      unsigned Addend = MI.getOperand(I + 4).getImm();
      if (ByteOff == 0 && Width == 64 && Kind == 2) {
        E.storeSlot(PartReg, srcHand(1, 0), Addend);
        continue;
      }
      if (ByteOff)
        emitShiftImm(MBB, It, DL, DAGGER::SRLI32, 2, srcHand(1, 0),
                     ByteOff * 8);
      else
        emitMoveToHand(MBB, It, DL, 2, srcHand(1, 0));
      if (Kind == 1)
        E.sextHand(2, 32);
      else if (Kind != 2)
        E.sextHand(2, Width);
      E.storeSlot(PartReg, srcHand(2, 0), Addend);
    }
    break;
  }
  case DAGGER::PUBLISH_MAILBOX:
  case DAGGER::PUBLISH_STACK: {
    bool Mailbox = Opcode == DAGGER::PUBLISH_MAILBOX;
    unsigned NumParts = (MI.getNumOperands() - 1) / 5;
    auto publishH1 = [&]() {
      if (Mailbox)
        emitAddi(MBB, It, DL, dstDual(0), srcHand(1, 0), 0);
      else
        E.rawFI(DAGGER::STORE_OUTGOING, E.dummyFI(),
                {MI.getOperand(0).getImm(), srcHand(1, 0)});
    };
    if (NumParts == 1) {
      Register PartReg = MI.getOperand(1).getReg();
      unsigned ByteOff = MI.getOperand(2).getImm();
      unsigned Width = MI.getOperand(3).getImm();
      int Kind = MI.getOperand(4).getImm();
      unsigned Addend = MI.getOperand(5).getImm();
      E.loadSlot(PartReg, Addend);
      if (ByteOff == 0 && Kind != 3 && Kind != 1 && Mailbox) {
        // Canonical/raw/sign-extended: publish the slot as-is.
        emitAddi(MBB, It, DL, dstDual(0), srcWindow(), 0);
        break;
      }
      emitMoveToHand(MBB, It, DL, 1, srcWindow());
      if (Kind == 3)
        E.maskHand(1, Width);
      else if (Kind == 1)
        E.maskHand(1, 32);
      if (ByteOff)
        emitShiftImm(MBB, It, DL, DAGGER::SLLI32, 1, srcHand(1, 0),
                     ByteOff * 8);
      publishH1();
      break;
    }
    emitLi(MBB, It, DL, 1, 0);
    for (unsigned I = 1, N = MI.getNumOperands(); I < N; I += 5) {
      Register PartReg = MI.getOperand(I).getReg();
      unsigned ByteOff = MI.getOperand(I + 1).getImm();
      unsigned Width = MI.getOperand(I + 2).getImm();
      unsigned Addend = MI.getOperand(I + 4).getImm();
      E.loadSlot(PartReg, Addend);
      emitMoveToHand(MBB, It, DL, 2, srcWindow());
      E.maskHand(2, Width);
      if (ByteOff)
        emitShiftImm(MBB, It, DL, DAGGER::SLLI32, 2, srcHand(2, 0),
                     ByteOff * 8);
      E.raw(DAGGER::OR48, {0, dstDual(1), srcHand(1, 0), srcHand(2, 0)});
    }
    publishH1();
    break;
  }
  case DAGGER::CAPTURE_BYVAL: {
    int64_t SlotOrOff = MI.getOperand(0).getImm();
    int64_t Kind = MI.getOperand(1).getImm();
    int64_t Off = MI.getOperand(2).getImm();
    int64_t Size = MI.getOperand(3).getImm();
    int FI = MI.getOperand(4).getIndex();
    if (Kind == 0) {
      emitMoveToHand(MBB, It, DL, 1, srcHand(0, SlotOrOff));
    } else {
      E.rawFI(DAGGER::LOAD_INCOMING, E.dummyFI(), {SlotOrOff});
      emitMoveToHand(MBB, It, DL, 1, srcWindow());
    }
    E.rawFI(DAGGER::STORE_BYTES, FI, {Off, Size, srcHand(1, 0)});
    break;
  }
  case DAGGER::PUBLISH_BYVAL: {
    int64_t SlotOrOff = MI.getOperand(0).getImm();
    int64_t Kind = MI.getOperand(1).getImm();
    int64_t Off = MI.getOperand(2).getImm();
    int64_t Size = MI.getOperand(3).getImm();
    Register PtrReg = MI.getOperand(4).getReg();
    E.loadToHand(PtrReg, 4);
    int64_t Done = 0;
    while (Done < Size) {
      int64_t Remain = Size - Done;
      unsigned Chunk = Remain >= 8 ? 8 : Remain >= 4 ? 4 : Remain >= 2 ? 2 : 1;
      emitAddi(MBB, It, DL, dstDual(2), srcHand(4, 0), Off + Done);
      emitLoadDesc(MBB, It, DL, Chunk, /*kind ze*/ 1);
      emitPhase(MBB, It, DL, 13, srcHand(2, 0));
      if (Done == 0) {
        emitMoveToHand(MBB, It, DL, 1, srcWindow());
      } else {
        emitMoveToHand(MBB, It, DL, 2, srcWindow());
        emitShiftImm(MBB, It, DL, DAGGER::SLLI32, 2, srcHand(2, 0),
                     int(Done * 8));
        E.raw(DAGGER::OR48, {0, dstDual(1), srcHand(1, 0), srcHand(2, 0)});
      }
      Done += Chunk;
    }
    if (Kind == 0)
      emitAddi(MBB, It, DL, dstDual(0), srcHand(1, 0), 0);
    else
      E.rawFI(DAGGER::STORE_OUTGOING, E.dummyFI(),
              {SlotOrOff, srcHand(1, 0)});
    break;
  }
  case DAGGER::CALL: {
    const MachineOperand &Callee = MI.getOperand(0);
    if (Callee.isReg()) {
      // Indirect: target loaded after mailbox publication; the load
      // template writes no hand 0, so published slots keep ABI distances.
      E.loadToHand(Callee.getReg(), 1);
      E.raw(DAGGER::CALLR48, {srcHand(1, 0), 0});
    } else {
      BuildMI(MBB, It, DL, MF.getSubtarget().getInstrInfo()->get(DAGGER::CALLX))
          .addImm(0)
          .addImm(srcZero())
          .add(Callee);
    }
    emitSetf00(MBB, It, DL);
    break;
  }
  default:
    return false;
  }

  MI.eraseFromParent();
  return true;
}

//===----------------------------------------------------------------------===//
// Phase 4 stage 4a/4b virtualization: decompose eligible generic
// operations into virtual DAGGER pseudos (VOP, DAGGERAlloc.h; phis as PHI).
// Canonical-form maintenance (mask/sign-extend) becomes explicit virtual
// nodes so the allocator sees the true DAG. Stage 4b also virtualizes
// phis (republish-at-join, ruling D6), conditional/indirect branches
// (condition/target read from allocator placement), and ABI capture /
// publish of mailbox and stack slots (allocator-sequenced export burst,
// ruling 36). Remaining barrier operations return false and keep
// skeleton templates, bounding allocation segments; values crossing a
// barrier the allocator cannot keep in a hand memory-home in frame slots.
//===----------------------------------------------------------------------===//

bool DAGGERInstructionSelector::tryVirtualize(MachineInstr &MI) {
  MachineBasicBlock &MBB = *MI.getParent();
  MachineFunction &MF = *MBB.getParent();
  MachineRegisterInfo &MRI = MF.getRegInfo();
  unsigned Opcode = MI.getOpcode();
  DebugLoc DL = MI.getDebugLoc();
  auto It = MachineBasicBlock::iterator(MI);
  auto reg = [&](unsigned I) { return MI.getOperand(I).getReg(); };
  auto widthOf = [&](Register R) -> unsigned {
    LLT Ty = MRI.getType(R);
    if (!Ty.isValid())
      return 64;
    return Ty.isPointer() ? 64 : Ty.getSizeInBits();
  };
  // Eligibility pre-check: no partial emission on failure.
  for (const MachineOperand &MO : MI.operands())
    if (MO.isReg() && MO.getReg().isVirtual() && widthOf(MO.getReg()) > 64 &&
        Opcode != TargetOpcode::G_MERGE_VALUES &&
        Opcode != TargetOpcode::G_UNMERGE_VALUES)
      return false;

  Emitter E(MF, SlotFI, MBB, It);
  auto ensure = [&](Register R) {
    E.slotFor(R);
    if (!MRI.getRegClassOrNull(R))
      MRI.setRegClass(R, &DAGGER::GPR64RegClass);
  };
  auto tmp = [&]() {
    Register R = MRI.createVirtualRegister(&DAGGER::GPR64RegClass);
    MRI.setType(R, LLT::scalar(64));
    ensure(R);
    return R;
  };
  using namespace daggeralloc;
  auto vop = [&](int64_t Kind, int64_t Aux, int64_t Imm, Register Dst,
                 ArrayRef<Register> Srcs,
                 const MachineOperand *Extra = nullptr) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MF.getSubtarget().getInstrInfo()->get(DAGGER::VOP));
    MIB.addImm(Kind).addImm(Aux).addImm(Imm);
    if (vopHasDst(Kind)) {
      ensure(Dst);
      MIB.addDef(Dst);
    }
    for (Register S : Srcs) {
      ensure(S);
      MIB.addUse(S);
    }
    if (Extra)
      MIB.add(*Extra);
  };
  auto vRi = [&](unsigned Op48, Register Dst, Register Src, int64_t Imm) {
    vop(VK_RIOP, int64_t(Op48) | VFlagChainable, Imm, Dst, {Src});
  };
  // Alias metadata carriage (section 6.3 attack 3): single-scope
  // alias.scope/noalias lists and the TBAA access tag encode as small
  // ids in load/store aux (DAGGERAlloc.h packing). Multi-scope lists
  // encode 0: no claim is made from metadata we do not model exactly.
  auto aaBits = [&](const MachineMemOperand &MMO) -> int64_t {
    auto *Info = MF.getInfo<DAGGERMachineFunctionInfo>();
    AAMDNodes AA = MMO.getAAInfo();
    auto singleScope = [&](MDNode *List) -> int {
      if (!List || List->getNumOperands() != 1)
        return 0;
      auto *Scope = dyn_cast<MDNode>(List->getOperand(0));
      return Scope ? Info->scopeId(Scope) : 0;
    };
    int64_t Bits = int64_t(singleScope(AA.Scope)) << 40;
    Bits |= int64_t(singleScope(AA.NoAlias)) << 48;
    if (AA.TBAA)
      Bits |= int64_t(Info->tbaaId(AA.TBAA)) << 56;
    return Bits;
  };
  // Canonical-form helpers as virtual nodes; return the resulting value.
  std::function<Register(Register, unsigned, bool)> norm =
      [&](Register Src, unsigned Width, bool Sign) -> Register {
    if (Width >= 64)
      return Src;
    Register T1 = tmp();
    vRi(DAGGER::SLLI48, T1, Src, 64 - Width);
    Register T2 = tmp();
    vRi(Sign ? DAGGER::SRAI48 : DAGGER::SRLI48, T2, T1, 64 - Width);
    return T2;
  };
  auto sextCanon = [&](Register Src, unsigned Width) -> Register {
    if (Width >= 64)
      return Src;
    if (Width == 1) {
      Register T = tmp();
      vRi(DAGGER::ANDI48, T, Src, 1);
      return T;
    }
    return norm(Src, Width, true);
  };
  auto maskCanon = [&](Register Src, unsigned Width) {
    return norm(Src, Width, false);
  };
  // Emit op into a fresh tmp, then canonicalize into Dst if needed.
  auto finish = [&](Register Dst, Register Val, unsigned Width) {
    Register V = sextCanon(Val, Width);
    if (V != Dst)
      vop(VK_COPY, 0, 0, Dst, {V});
  };

  switch (Opcode) {
  case TargetOpcode::COPY:
  case TargetOpcode::G_FREEZE:
  case TargetOpcode::G_ASSERT_SEXT:
  case TargetOpcode::G_ASSERT_ZEXT:
  case TargetOpcode::G_ASSERT_ALIGN:
  case TargetOpcode::G_PTRTOINT:
  case TargetOpcode::G_INTTOPTR: {
    if (!reg(0).isVirtual())
      return false;
    if (reg(1).isVirtual())
      vop(VK_COPY, 0, 0, reg(0), {reg(1)});
    else if (reg(1) == DAGGER::SP || reg(1) == DAGGER::LR)
      vop(VK_RDSPEC, reg(1) == DAGGER::SP ? srcSp() : srcLr(), 0, reg(0), {});
    else
      return false;
    return true;
  }
  case TargetOpcode::G_IMPLICIT_DEF:
    vop(VK_LI, 0, 0, reg(0), {});
    return true;
  case TargetOpcode::G_CONSTANT: {
    int64_t Val = MI.getOperand(1).getCImm()->getSExtValue();
    if (widthOf(reg(0)) == 1)
      Val &= 1;
    vop(VK_LI, 0, Val, reg(0), {});
    return true;
  }
  case TargetOpcode::G_FCONSTANT: {
    APInt Bits = MI.getOperand(1).getFPImm()->getValueAPF().bitcastToAPInt();
    vop(VK_LI, 0, Bits.getSExtValue(), reg(0), {});
    return true;
  }
  case TargetOpcode::G_GLOBAL_VALUE:
  case TargetOpcode::G_JUMP_TABLE:
  case TargetOpcode::G_CONSTANT_POOL:
  case TargetOpcode::G_BLOCK_ADDR: {
    if (Opcode == TargetOpcode::G_GLOBAL_VALUE &&
        MI.getOperand(1).getGlobal()->isThreadLocal())
      return false; // template path rejects loudly
    vop(VK_LIADDR, 0, 0, reg(0), {}, &MI.getOperand(1));
    return true;
  }
  case TargetOpcode::G_FRAME_INDEX: {
    MachineOperand FI = MI.getOperand(1);
    vop(VK_FRAMEADDR, 0, 0, reg(0), {}, &FI);
    return true;
  }
  case TargetOpcode::G_ADD:
  case TargetOpcode::G_SUB:
  case TargetOpcode::G_MUL:
  case TargetOpcode::G_AND:
  case TargetOpcode::G_OR:
  case TargetOpcode::G_XOR:
  case TargetOpcode::G_SHL:
  case TargetOpcode::G_LSHR:
  case TargetOpcode::G_ASHR:
  case TargetOpcode::G_SDIV:
  case TargetOpcode::G_UDIV:
  case TargetOpcode::G_SREM:
  case TargetOpcode::G_UREM:
  case TargetOpcode::G_SMULH:
  case TargetOpcode::G_UMULH:
  case TargetOpcode::G_PTR_ADD: {
    unsigned RR48 = 0;
    bool MaskLhs = false, MaskRhs = false, VarLat = false;
    switch (Opcode) {
    case TargetOpcode::G_ADD:
    case TargetOpcode::G_PTR_ADD: RR48 = DAGGER::ADD48; break;
    case TargetOpcode::G_SUB: RR48 = DAGGER::SUB48; break;
    case TargetOpcode::G_MUL: RR48 = DAGGER::MUL; break;
    case TargetOpcode::G_AND: RR48 = DAGGER::AND48; break;
    case TargetOpcode::G_OR: RR48 = DAGGER::OR48; break;
    case TargetOpcode::G_XOR: RR48 = DAGGER::XOR48; break;
    case TargetOpcode::G_SHL: RR48 = DAGGER::SLL48; break;
    case TargetOpcode::G_LSHR: RR48 = DAGGER::SRL48; MaskLhs = true; break;
    case TargetOpcode::G_ASHR: RR48 = DAGGER::SRA48; break;
    case TargetOpcode::G_SDIV: RR48 = DAGGER::DIV; VarLat = true; break;
    case TargetOpcode::G_UDIV:
      RR48 = DAGGER::DIVU; MaskLhs = MaskRhs = true; VarLat = true; break;
    case TargetOpcode::G_SREM: RR48 = DAGGER::REM; VarLat = true; break;
    case TargetOpcode::G_UREM:
      RR48 = DAGGER::REMU; MaskLhs = MaskRhs = true; VarLat = true; break;
    case TargetOpcode::G_SMULH: RR48 = DAGGER::MULH; break;
    case TargetOpcode::G_UMULH:
      RR48 = DAGGER::MULHU; MaskLhs = MaskRhs = true; break;
    }
    unsigned Width = widthOf(reg(0));
    bool NarrowMulH = (Opcode == TargetOpcode::G_SMULH ||
                       Opcode == TargetOpcode::G_UMULH) &&
                      Width < 64;
    Register A = MaskLhs ? maskCanon(reg(1), Width) : reg(1);
    Register B = MaskRhs ? maskCanon(reg(2), Width) : reg(2);
    Register T = tmp();
    vop(VK_BINOP,
        int64_t(NarrowMulH ? DAGGER::MUL : RR48) | VFlagChainable |
            (VarLat ? VFlagVarLatency : 0),
        0, T, {A, B});
    if (NarrowMulH) {
      Register T2 = tmp();
      vRi(Opcode == TargetOpcode::G_SMULH ? DAGGER::SRAI48 : DAGGER::SRLI48,
          T2, T, Width);
      T = T2;
    }
    finish(reg(0), T, Width);
    return true;
  }
  case TargetOpcode::G_ICMP: {
    auto Pred =
        static_cast<CmpInst::Predicate>(MI.getOperand(1).getPredicate());
    unsigned Width = widthOf(reg(2));
    bool Unsigned = CmpInst::isUnsigned(Pred);
    Register A = Unsigned ? maskCanon(reg(2), Width) : reg(2);
    Register B = Unsigned ? maskCanon(reg(3), Width) : reg(3);
    unsigned CmpOp = Unsigned ? DAGGER::SLTU48 : DAGGER::SLT48;
    auto bin = [&](unsigned Op, Register X, Register Y) {
      Register T = tmp();
      vop(VK_BINOP, int64_t(Op) | VFlagChainable, 0, T, {X, Y});
      return T;
    };
    Register R;
    switch (Pred) {
    case CmpInst::ICMP_EQ: {
      Register T = bin(DAGGER::SUB48, A, B);
      R = tmp();
      vRi(DAGGER::SLTIU48, R, T, 1);
      break;
    }
    case CmpInst::ICMP_NE: {
      Register T = bin(DAGGER::SUB48, A, B);
      Register Z = tmp();
      vop(VK_LI, 0, 0, Z, {});
      R = bin(DAGGER::SLTU48, Z, T);
      break;
    }
    case CmpInst::ICMP_SLT:
    case CmpInst::ICMP_ULT: R = bin(CmpOp, A, B); break;
    case CmpInst::ICMP_SGT:
    case CmpInst::ICMP_UGT: R = bin(CmpOp, B, A); break;
    case CmpInst::ICMP_SGE:
    case CmpInst::ICMP_UGE: {
      Register T = bin(CmpOp, A, B);
      R = tmp();
      vRi(DAGGER::XORI48, R, T, 1);
      break;
    }
    case CmpInst::ICMP_SLE:
    case CmpInst::ICMP_ULE: {
      Register T = bin(CmpOp, B, A);
      R = tmp();
      vRi(DAGGER::XORI48, R, T, 1);
      break;
    }
    default:
      return false;
    }
    vop(VK_COPY, 0, 0, reg(0), {R});
    return true;
  }
  case TargetOpcode::G_SELECT:
    vop(VK_SEL, VFlagChainable, 0, reg(0), {reg(1), reg(2), reg(3)});
    return true;
  case TargetOpcode::G_FADD:
  case TargetOpcode::G_FSUB:
  case TargetOpcode::G_FMUL:
  case TargetOpcode::G_FDIV:
  case TargetOpcode::G_FMINNUM:
  case TargetOpcode::G_FMAXNUM: {
    unsigned FPOp = 0;
    bool VarLat = false;
    switch (Opcode) {
    case TargetOpcode::G_FADD: FPOp = DAGGER::FADD; break;
    case TargetOpcode::G_FSUB: FPOp = DAGGER::FSUB; break;
    case TargetOpcode::G_FMUL: FPOp = DAGGER::FMUL; break;
    case TargetOpcode::G_FDIV: FPOp = DAGGER::FDIV; VarLat = true; break;
    case TargetOpcode::G_FMINNUM: FPOp = DAGGER::FMIN; break;
    case TargetOpcode::G_FMAXNUM: FPOp = DAGGER::FMAX; break;
    }
    bool IsF32 = widthOf(reg(0)) == 32;
    auto widen = [&](Register S) {
      if (!IsF32)
        return S;
      Register T = tmp();
      vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_D_S) | VFlagChainable, 0, T, {S});
      return T;
    };
    Register T = tmp();
    vop(VK_FP_BINOP,
        int64_t(FPOp) | VFlagChainable | (VarLat ? VFlagVarLatency : 0), 0, T,
        {widen(reg(1)), widen(reg(2))});
    if (IsF32) {
      Register T2 = tmp();
      vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_S_D) | VFlagChainable, 0, T2, {T});
      finish(reg(0), T2, 32);
    } else {
      vop(VK_COPY, 0, 0, reg(0), {T});
    }
    return true;
  }
  case TargetOpcode::G_FSQRT: {
    bool IsF32 = widthOf(reg(0)) == 32;
    Register A = reg(1);
    if (IsF32) {
      Register T = tmp();
      vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_D_S) | VFlagChainable, 0, T, {A});
      A = T;
    }
    Register T = tmp();
    vop(VK_FP_UNOP,
        int64_t(DAGGER::FSQRT) | VFlagChainable | VFlagVarLatency, 0, T, {A});
    if (IsF32) {
      Register T2 = tmp();
      vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_S_D) | VFlagChainable, 0, T2, {T});
      finish(reg(0), T2, 32);
    } else {
      vop(VK_COPY, 0, 0, reg(0), {T});
    }
    return true;
  }
  case TargetOpcode::G_FMA:
  case TargetOpcode::G_FMAD: {
    bool IsF32 = widthOf(reg(0)) == 32;
    auto widen = [&](Register S) {
      if (!IsF32)
        return S;
      Register T = tmp();
      vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_D_S) | VFlagChainable, 0, T, {S});
      return T;
    };
    Register T = tmp();
    vop(VK_FMA, VFlagChainable, 0, T,
        {widen(reg(1)), widen(reg(2)), widen(reg(3))});
    if (IsF32) {
      Register T2 = tmp();
      vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_S_D) | VFlagChainable, 0, T2, {T});
      finish(reg(0), T2, 32);
    } else {
      vop(VK_COPY, 0, 0, reg(0), {T});
    }
    return true;
  }
  case TargetOpcode::G_FCMP: {
    auto Pred =
        static_cast<CmpInst::Predicate>(MI.getOperand(1).getPredicate());
    bool IsF32 = widthOf(reg(2)) == 32;
    auto widen = [&](Register S) {
      if (!IsF32)
        return S;
      Register T = tmp();
      vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_D_S) | VFlagChainable, 0, T, {S});
      return T;
    };
    Register A = widen(reg(2)), B = widen(reg(3));
    struct Term { unsigned Op; Register X, Y; bool And; };
    SmallVector<Term, 3> Terms;
    bool InitOne = false, FinalXor = false;
    auto uno = [&]() {
      Terms.push_back({DAGGER::FEQ, A, A, true});
      Terms.push_back({DAGGER::FEQ, B, B, true});
    };
    switch (Pred) {
    case CmpInst::FCMP_FALSE: break;
    case CmpInst::FCMP_TRUE: InitOne = true; break;
    case CmpInst::FCMP_OEQ: Terms.push_back({DAGGER::FEQ, A, B, false}); break;
    case CmpInst::FCMP_OLT: Terms.push_back({DAGGER::FLT, A, B, false}); break;
    case CmpInst::FCMP_OLE: Terms.push_back({DAGGER::FLE, A, B, false}); break;
    case CmpInst::FCMP_OGT: Terms.push_back({DAGGER::FLT, B, A, false}); break;
    case CmpInst::FCMP_OGE: Terms.push_back({DAGGER::FLE, B, A, false}); break;
    case CmpInst::FCMP_ONE:
      Terms.push_back({DAGGER::FLT, A, B, false});
      Terms.push_back({DAGGER::FLT, B, A, false});
      break;
    case CmpInst::FCMP_ORD: InitOne = true; uno(); break;
    case CmpInst::FCMP_UNO: InitOne = true; uno(); FinalXor = true; break;
    case CmpInst::FCMP_UEQ:
    case CmpInst::FCMP_ULT:
    case CmpInst::FCMP_ULE:
    case CmpInst::FCMP_UGT:
    case CmpInst::FCMP_UGE:
    case CmpInst::FCMP_UNE: break;
    default: return false;
    }
    auto accumulate = [&](bool Init, ArrayRef<Term> Ts) {
      Register Acc = tmp();
      vop(VK_LI, 0, Init ? 1 : 0, Acc, {});
      for (const Term &T : Ts) {
        Register C = tmp();
        vop(VK_FP_BINOP, int64_t(T.Op) | VFlagChainable, 0, C, {T.X, T.Y});
        Register N = tmp();
        vop(VK_BINOP,
            int64_t(T.And ? DAGGER::AND48 : DAGGER::OR48) | VFlagChainable, 0,
            N, {Acc, C});
        Acc = N;
      }
      return Acc;
    };
    Register R;
    if (Pred == CmpInst::FCMP_UEQ || Pred == CmpInst::FCMP_ULT ||
        Pred == CmpInst::FCMP_ULE || Pred == CmpInst::FCMP_UGT ||
        Pred == CmpInst::FCMP_UGE || Pred == CmpInst::FCMP_UNE) {
      if (Pred == CmpInst::FCMP_UNE) {
        R = accumulate(false, {{DAGGER::FEQ, A, B, false}});
        FinalXor = true;
      } else {
        SmallVector<Term, 2> UnoTerms;
        UnoTerms.push_back({DAGGER::FEQ, A, A, true});
        UnoTerms.push_back({DAGGER::FEQ, B, B, true});
        Register Acc = accumulate(true, UnoTerms);
        Register Flip = tmp();
        vRi(DAGGER::XORI48, Flip, Acc, 1);
        unsigned Op = Pred == CmpInst::FCMP_UEQ   ? DAGGER::FEQ
                      : Pred == CmpInst::FCMP_ULT ? DAGGER::FLT
                      : Pred == CmpInst::FCMP_ULE ? DAGGER::FLE
                      : Pred == CmpInst::FCMP_UGT ? DAGGER::FLT
                                                  : DAGGER::FLE;
        bool Swap = Pred == CmpInst::FCMP_UGT || Pred == CmpInst::FCMP_UGE;
        Register C = tmp();
        vop(VK_FP_BINOP, int64_t(Op) | VFlagChainable, 0, C,
            {Swap ? B : A, Swap ? A : B});
        R = tmp();
        vop(VK_BINOP, int64_t(DAGGER::OR48) | VFlagChainable, 0, R,
            {Flip, C});
      }
    } else {
      R = accumulate(InitOne, Terms);
    }
    if (FinalXor) {
      Register T = tmp();
      vRi(DAGGER::XORI48, T, R, 1);
      R = T;
    }
    vop(VK_COPY, 0, 0, reg(0), {R});
    return true;
  }
  case TargetOpcode::G_FPEXT:
    vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_D_S) | VFlagChainable, 0, reg(0),
        {reg(1)});
    return true;
  case TargetOpcode::G_FPTRUNC: {
    Register T = tmp();
    vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_S_D) | VFlagChainable, 0, T,
        {reg(1)});
    finish(reg(0), T, 32);
    return true;
  }
  case TargetOpcode::G_FPTOSI:
  case TargetOpcode::G_FPTOUI: {
    Register A = reg(1);
    if (widthOf(A) == 32) {
      Register T = tmp();
      vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_D_S) | VFlagChainable, 0, T, {A});
      A = T;
    }
    Register T = tmp();
    vop(VK_FP_UNOP,
        int64_t(Opcode == TargetOpcode::G_FPTOSI ? DAGGER::FCVT_W_D
                                                 : DAGGER::FCVT_WU_D) |
            VFlagChainable,
        0, T, {A});
    finish(reg(0), T, widthOf(reg(0)));
    return true;
  }
  case TargetOpcode::G_SITOFP:
  case TargetOpcode::G_UITOFP: {
    Register A = reg(1);
    if (Opcode == TargetOpcode::G_UITOFP && widthOf(A) < 64)
      A = maskCanon(A, widthOf(A));
    Register T = tmp();
    vop(VK_FP_UNOP,
        int64_t(Opcode == TargetOpcode::G_SITOFP ? DAGGER::FCVT_D_W
                                                 : DAGGER::FCVT_D_WU) |
            VFlagChainable,
        0, T, {A});
    if (widthOf(reg(0)) == 32) {
      Register T2 = tmp();
      vop(VK_FP_UNOP, int64_t(DAGGER::FCVT_S_D) | VFlagChainable, 0, T2, {T});
      finish(reg(0), T2, 32);
    } else {
      vop(VK_COPY, 0, 0, reg(0), {T});
    }
    return true;
  }
  case TargetOpcode::G_SEXT:
  case TargetOpcode::G_ZEXT:
  case TargetOpcode::G_ANYEXT:
  case TargetOpcode::G_TRUNC:
  case TargetOpcode::G_SEXT_INREG:
  case TargetOpcode::G_BITCAST: {
    unsigned DstW = widthOf(reg(0)), SrcW = widthOf(reg(1));
    Register V = reg(1);
    if (Opcode == TargetOpcode::G_SEXT)
      V = norm(V, SrcW, true);
    else if (Opcode == TargetOpcode::G_ZEXT)
      V = maskCanon(V, SrcW);
    else if (Opcode == TargetOpcode::G_TRUNC)
      V = sextCanon(V, DstW);
    else if (Opcode == TargetOpcode::G_SEXT_INREG)
      V = norm(V, unsigned(MI.getOperand(2).getImm()), true);
    else if (Opcode == TargetOpcode::G_ANYEXT)
      V = sextCanon(V, DstW);
    else if (DstW < 64)
      V = sextCanon(V, DstW);
    vop(VK_COPY, 0, 0, reg(0), {V});
    return true;
  }
  case TargetOpcode::G_MERGE_VALUES:
  case TargetOpcode::G_UNMERGE_VALUES: {
    bool Merge = Opcode == TargetOpcode::G_MERGE_VALUES;
    unsigned NumParts = MI.getNumOperands() - 1;
    Register Wide = Merge ? reg(0) : reg(MI.getNumOperands() - 1);
    unsigned PartW = widthOf(Merge ? reg(1) : reg(0));
    if (PartW == 0 || PartW > 64 || NumParts * PartW > 64)
      return false; // s128 stays a skeleton barrier in 4a
    if (Merge) {
      Register Acc = tmp();
      vop(VK_LI, 0, 0, Acc, {});
      for (unsigned I = 0; I < NumParts; ++I) {
        Register Part = maskCanon(reg(1 + I), PartW);
        if (I != 0) {
          Register Sh = tmp();
          vRi(DAGGER::SLLI48, Sh, Part, I * PartW);
          Part = Sh;
        }
        Register N = tmp();
        vop(VK_BINOP, int64_t(DAGGER::OR48) | VFlagChainable, 0, N,
            {Acc, Part});
        Acc = N;
      }
      vop(VK_COPY, 0, 0, Wide, {Acc});
    } else {
      for (unsigned I = 0; I < NumParts; ++I) {
        Register V = Wide;
        if (I != 0) {
          Register Sh = tmp();
          vRi(DAGGER::SRLI48, Sh, V, I * PartW);
          V = Sh;
        }
        Register C = sextCanon(V, PartW);
        vop(VK_COPY, 0, 0, reg(I), {C});
      }
    }
    return true;
  }
  case TargetOpcode::G_LOAD:
  case TargetOpcode::G_SEXTLOAD:
  case TargetOpcode::G_ZEXTLOAD: {
    if (MI.memoperands_empty())
      return false;
    const MachineMemOperand &MMO = **MI.memoperands_begin();
    if (MMO.isAtomic())
      return false;
    unsigned Bytes = MMO.getSize().getValue();
    if (Bytes > 8 || DescOrdinal[&MI] >= (1u << 24))
      return false;
    int Kind = Opcode == TargetOpcode::G_SEXTLOAD ? 0 : Bytes < 8 ? 1 : 0;
    // Volatile / non-zero address space: contract barrier (stage 4c
    // forces unknown mode, class 0, no reuse for these).
    int64_t Barrier =
        (MMO.isVolatile() || MMO.getAddrSpace() != 0) ? (int64_t(1) << 60) : 0;
    Register T = tmp();
    vop(VK_LOAD,
        int64_t(Bytes) | (int64_t(Kind) << 8) |
            (int64_t(DescOrdinal[&MI]) << 16) | aaBits(MMO) | Barrier,
        0, T, {reg(1)});
    if (Opcode != TargetOpcode::G_SEXTLOAD && widthOf(reg(0)) < 64)
      finish(reg(0), T, widthOf(reg(0)));
    else
      vop(VK_COPY, 0, 0, reg(0), {T});
    return true;
  }
  case TargetOpcode::G_STORE: {
    if (MI.memoperands_empty())
      return false;
    const MachineMemOperand &MMO = **MI.memoperands_begin();
    if (MMO.isAtomic())
      return false;
    unsigned Bytes = MMO.getSize().getValue();
    if (Bytes > 8 || DescOrdinal[&MI] >= (1u << 24))
      return false;
    int64_t Barrier =
        (MMO.isVolatile() || MMO.getAddrSpace() != 0) ? (int64_t(1) << 60) : 0;
    // G_STORE operands: value, address.
    vop(VK_STORE,
        int64_t(Bytes) | (int64_t(DescOrdinal[&MI]) << 16) | aaBits(MMO) |
            Barrier,
        0, Register(), {reg(1), reg(0)});
    return true;
  }
  case TargetOpcode::G_PREFETCH:
    return true; // hint dropped, no segment split
  case TargetOpcode::G_PHI: {
    // Stage 4b: phi as generic PHI pseudo; allocator republishes incoming
    // values to the agreed hand in each predecessor (ruling D6). A wide
    // phi anywhere in the block keeps the whole parallel-copy template.
    for (MachineInstr &I : MBB)
      if (I.getOpcode() == TargetOpcode::G_PHI &&
          widthOf(I.getOperand(0).getReg()) > 64)
        return false;
    if (HandledPHIs.count(&MI))
      return false; // template already handled this block's phis
    ensure(reg(0));
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MF.getSubtarget().getInstrInfo()->get(TargetOpcode::PHI));
    MIB.addDef(reg(0));
    for (unsigned I = 1, N = MI.getNumOperands(); I + 1 < N; I += 2) {
      ensure(MI.getOperand(I).getReg());
      MIB.addUse(MI.getOperand(I).getReg());
      MIB.addMBB(MI.getOperand(I + 1).getMBB());
    }
    return true;
  }
  case TargetOpcode::G_BRCOND: {
    MachineBasicBlock *TrueBB = MI.getOperand(1).getMBB();
    MachineBasicBlock *FalseBB = nullptr;
    for (MachineBasicBlock *Succ : MBB.successors())
      if (Succ != TrueBB)
        FalseBB = Succ;
    if (!FalseBB || FalseBB == TrueBB)
      return false;
    ensure(reg(0));
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MF.getSubtarget().getInstrInfo()->get(DAGGER::VOP));
    MIB.addImm(VK_BRCOND).addImm(0).addImm(0);
    MIB.addUse(reg(0));
    MIB.addMBB(TrueBB);
    MIB.addMBB(FalseBB);
    return true;
  }
  case TargetOpcode::G_BRINDIRECT:
    vop(VK_BRIND, 0, 0, Register(), {reg(0)});
    return true;
  case DAGGER::CAPTURE_MAILBOX:
  case DAGGER::CAPTURE_STACK: {
    // Capture-to-hands (stage 4b): one capture node per ABI slot, part
    // extraction as virtual shift/sext nodes. Wide parts (s128 halves,
    // addend != 0) keep the skeleton template.
    for (unsigned I = 1, N = MI.getNumOperands(); I < N; I += 5) {
      Register PartReg = MI.getOperand(I).getReg();
      unsigned Addend = MI.getOperand(I + 4).getImm();
      if (widthOf(PartReg) > 64 || Addend != 0)
        return false;
    }
    Register SlotVal = tmp();
    // Formal-argument identity (section 6.3 attack 3): tagged only
    // for formal captures recorded by call lowering.
    int64_t FormalBits = 0;
    int FC = MF.getInfo<DAGGERMachineFunctionInfo>()->getFormalCapture(&MI);
    if (FC >= 0 && MI.getOperand(0).getImm() < (1 << 20))
      FormalBits = (int64_t(1) << 20) | (int64_t(FC & 0xFFFF) << 24) |
                   ((FC >> 16) ? (int64_t(1) << 40) : 0);
    if (Opcode == DAGGER::CAPTURE_MAILBOX)
      vop(VK_CAPTURE,
          MI.getOperand(0).getImm() | VFlagChainable | FormalBits, 0,
          SlotVal, {});
    else
      vop(VK_CAPTURE_STACK, MI.getOperand(0).getImm() | FormalBits, 0,
          SlotVal, {});
    for (unsigned I = 1, N = MI.getNumOperands(); I < N; I += 5) {
      Register PartReg = MI.getOperand(I).getReg();
      unsigned ByteOff = MI.getOperand(I + 1).getImm();
      unsigned Width = MI.getOperand(I + 2).getImm();
      int Kind = MI.getOperand(I + 3).getImm();
      Register V = SlotVal;
      if (ByteOff) {
        Register T = tmp();
        vRi(DAGGER::SRLI48, T, V, ByteOff * 8);
        V = T;
      }
      if (Kind == 1)
        V = sextCanon(V, 32);
      else if (Kind != 2)
        V = sextCanon(V, Width);
      vop(VK_COPY, 0, 0, PartReg, {V});
    }
    return true;
  }
  case DAGGER::PUBLISH_MAILBOX:
  case DAGGER::PUBLISH_STACK: {
    // Publish from allocator placement (stage 4b): part packing as
    // virtual mask/shift/or nodes, one publish node per ABI slot; the
    // allocator sequences mailbox publishes descending (ruling 36).
    for (unsigned I = 1, N = MI.getNumOperands(); I < N; I += 5) {
      Register PartReg = MI.getOperand(I).getReg();
      unsigned Addend = MI.getOperand(I + 4).getImm();
      if (widthOf(PartReg) > 64 || Addend != 0)
        return false;
    }
    bool Mailbox = Opcode == DAGGER::PUBLISH_MAILBOX;
    unsigned NumParts = (MI.getNumOperands() - 1) / 5;
    Register Val;
    if (NumParts == 1) {
      Register PartReg = MI.getOperand(1).getReg();
      unsigned ByteOff = MI.getOperand(2).getImm();
      unsigned Width = MI.getOperand(3).getImm();
      int Kind = MI.getOperand(4).getImm();
      Val = PartReg;
      if (Kind == 3)
        Val = maskCanon(Val, Width);
      else if (Kind == 1)
        Val = maskCanon(Val, 32);
      if (ByteOff) {
        Register T = tmp();
        vRi(DAGGER::SLLI48, T, Val, ByteOff * 8);
        Val = T;
      }
    } else {
      Val = tmp();
      vop(VK_LI, 0, 0, Val, {});
      for (unsigned I = 1, N = MI.getNumOperands(); I < N; I += 5) {
        Register PartReg = MI.getOperand(I).getReg();
        unsigned ByteOff = MI.getOperand(I + 1).getImm();
        unsigned Width = MI.getOperand(I + 2).getImm();
        Register Part = maskCanon(PartReg, Width);
        if (ByteOff) {
          Register T = tmp();
          vRi(DAGGER::SLLI48, T, Part, ByteOff * 8);
          Part = T;
        }
        Register N2 = tmp();
        vop(VK_BINOP, int64_t(DAGGER::OR48) | VFlagChainable, 0, N2,
            {Val, Part});
        Val = N2;
      }
    }
    if (Mailbox)
      vop(VK_PUBLISH, MI.getOperand(0).getImm(), 0, Register(), {Val});
    else
      vop(VK_PUBLISH_STACK, MI.getOperand(0).getImm(), 0, Register(),
          {Val});
    return true;
  }
  default:
    return false;
  }
}
