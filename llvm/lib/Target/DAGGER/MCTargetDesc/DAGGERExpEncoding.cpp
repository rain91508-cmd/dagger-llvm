//===-- DAGGERExpEncoding.cpp - 128-bit experimental encoding ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERExpEncoding.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;
using namespace llvm::dagger;

namespace {

int64_t imm(const MCInst &MI, unsigned I) {
  return I < MI.getNumOperands() && MI.getOperand(I).isImm()
             ? MI.getOperand(I).getImm()
             : 0;
}
bool isExpr(const MCInst &MI, unsigned I) {
  return I < MI.getNumOperands() && MI.getOperand(I).isExpr();
}

int riFunct(unsigned Op) {
  switch (Op) {
  case DAGGER::ADDI32: case DAGGER::ADDI48: return 0;
  case DAGGER::ANDI32: case DAGGER::ANDI48: return 1;
  case DAGGER::ORI32: case DAGGER::ORI48: return 2;
  case DAGGER::XORI32: case DAGGER::XORI48: return 3;
  case DAGGER::SLLI32: case DAGGER::SLLI48: return 4;
  case DAGGER::SRLI32: case DAGGER::SRLI48: return 5;
  case DAGGER::SRAI32: case DAGGER::SRAI48: return 6;
  case DAGGER::SLTI32: case DAGGER::SLTI48: return 7;
  case DAGGER::SLTIU32: case DAGGER::SLTIU48: return 8;
  case DAGGER::SELI32: case DAGGER::SELI48: return 9;
  }
  return -1;
}

struct Fields {
  int Op = 0, PMode = 0, Lane = 0, Fiber = 0;
  int DstMode = 0, DstHand = 0, DstLane = 0;
  bool DstLaneValid = false;
  int Funct = 0;
  int64_t Src1 = 0, Src2 = 0, Src3 = 0;
  // Tail overlays, already at absolute bit positions above bit 83
  // are applied by the caller through Extra.
  unsigned __int128 Extra = 0;
  XFixup Fix = XFixup::None;
  int FixOperand = -1;
};

void setPlacement(Fields &F, int64_t Tag) {
  if (Tag < 0) {
    F.PMode = 0;
  } else if (isDeltaTag(Tag)) {
    F.PMode = 2;
    F.Fiber = deltaOfTag(Tag);
  } else {
    F.PMode = 1;
    F.Lane = laneOfColour(int(Tag));
    F.Fiber = fiberOfColour(int(Tag));
  }
}
void setDst(Fields &F, int64_t D) {
  F.DstMode = xDstMode(D);
  F.DstHand = xDstHand(D);
  F.DstLane = xDstLane(D);
  F.DstLaneValid = xDstLaneValid(D);
}
void setImm32(Fields &F, int64_t V) {
  F.Extra |= (unsigned __int128)(uint32_t)V << 96;
}
void setTarget(Fields &F, const MCInst &MI, unsigned I) {
  if (isExpr(MI, I)) {
    F.Fix = XFixup::Br32;
    F.FixOperand = int(I);
  } else {
    setImm32(F, imm(MI, I)); // allocator skip offset, already bytes
  }
}
void setByteOff(Fields &F, const MCInst &MI, unsigned I) {
  if (isExpr(MI, I)) {
    F.Fix = XFixup::Jmp32;
    F.FixOperand = int(I);
  } else {
    setImm32(F, imm(MI, I));
  }
}

// Lower an experimental MCInst to X fields. Operand layouts:
//   abs/delta forms  [tag, dst, src...] (RR48/RI48/FP/LI/PFCONF/
//                    LDESC/JMPX/CALLX/WRCSR/FMA/SEL3/X_MADD)
//   RR32/RI32        [delta, dst, src, src/imm] (compiler skeleton)
//   BRCMP            [tag, src, src, target]
//   BRZ/BRNZ         [src, target] or [tag, src, target]
//   CALL32           [target] or [tag, target]
//   JMP48/CALLR48    [src, off] or [tag, src, off]
//   SETTLS/SP/LR     [src] or [tag, src]
//   CHAIN            [delta, imm] or [tag, dst, imm]
//   TAP_S            [delta, hand] or [tag, dst, src]
//   RDSPEC           [delta] or [tag, dst]
//   RDCSR            [colour, csr] or [tag, dst, csr]
//   descriptors/PAD/SETF/PUSH/POP/sys-none as in the current forms,
//   with PAD operand 0 = lane<<6|hand.
Fields lower(const MCInst &MI) {
  Fields F;
  unsigned Op = MI.getOpcode();
  const Form *Form = formForOpcode(Op);
  Syntax Syn = Form ? Form->Syn
                    : Op == DAGGER::X_CALLN ? Syntax::Call32
                                            : Syntax::RR48;
  int Aux = Form ? Form->Aux : 0;
  unsigned N = MI.getNumOperands();
  switch (Syn) {
  case Syntax::Setf:
    F.Op = 15;
    setPlacement(F, imm(MI, 0));
    break;
  case Syntax::Pad:
    F.Op = 14;
    F.Lane = int(imm(MI, 0)) >> 6;
    F.DstHand = int(imm(MI, 0)) & 63;
    F.Extra |= (unsigned __int128)(uint64_t)(imm(MI, 1) & 0xFF) << 103;
    break;
  case Syntax::Ldop16:
  case Syntax::LdopX: {
    F.Op = 12;
    int64_t Size = imm(MI, 0), Mode = imm(MI, 1), Stream = imm(MI, 2),
            Kind = imm(MI, 3);
    int64_t Dep = Syn == Syntax::LdopX ? imm(MI, 4) : 0;
    int64_t Reuse = Syn == Syntax::LdopX ? imm(MI, 5) : 0;
    int64_t Off = Syn == Syntax::LdopX ? imm(MI, 6) : 0;
    F.Extra |= (unsigned __int128)(uint64_t)(Size & 3) << 83;
    F.Extra |= (unsigned __int128)(uint64_t)(Mode & 3) << 85;
    F.Extra |= (unsigned __int128)(uint64_t)(Kind & 3) << 87;
    F.Extra |= (unsigned __int128)(uint64_t)(Stream & 31) << 89;
    F.Extra |= (unsigned __int128)(uint64_t)(Dep & 0xFF) << 94;
    F.Extra |= (unsigned __int128)(uint64_t)(Reuse & 1) << 102;
    F.Extra |= (unsigned __int128)(uint64_t)(Off & 0xFFFF) << 103;
    break;
  }
  case Syntax::Stop16:
  case Syntax::StopX: {
    F.Op = 13;
    int64_t Size = imm(MI, 0);
    int64_t Class = Syn == Syntax::Stop16 ? imm(MI, 2) : imm(MI, 1);
    int64_t Link = Syn == Syntax::Stop16 ? imm(MI, 1) : imm(MI, 2);
    int64_t Reuse = Syn == Syntax::StopX ? imm(MI, 3) : 0;
    int64_t Off = Syn == Syntax::StopX ? imm(MI, 4) : 0;
    F.Extra |= (unsigned __int128)(uint64_t)(Size & 3) << 83;
    F.Extra |= (unsigned __int128)(uint64_t)(Class & 63) << 85;
    F.Extra |= (unsigned __int128)(uint64_t)(Link & 0xFF) << 91;
    F.Extra |= (unsigned __int128)(uint64_t)(Reuse & 1) << 99;
    F.Extra |= (unsigned __int128)(uint64_t)(Off & 0xFFFF) << 100;
    break;
  }
  case Syntax::Chain:
    F.Op = 18;
    F.Funct = Aux;
    if (N >= 3) {
      setPlacement(F, imm(MI, 0));
      setDst(F, imm(MI, 1));
      setImm32(F, imm(MI, 2));
    } else {
      setPlacement(F, placeTagDelta(int(imm(MI, 0))));
      setDst(F, dstFiber());
      setImm32(F, imm(MI, 1));
    }
    break;
  case Syntax::Brs:
    F.Op = 9;
    F.Funct = Op == DAGGER::BRS_NZ ? 1 : 0;
    setPlacement(F, imm(MI, 0));
    setTarget(F, MI, 1);
    break;
  case Syntax::TapS:
    F.Op = 16;
    if (N >= 3) {
      setPlacement(F, imm(MI, 0));
      setDst(F, imm(MI, 1));
      F.Src1 = imm(MI, 2);
    } else {
      setPlacement(F, placeTagDelta(int(imm(MI, 0))));
      setDst(F, packDst(1, int(imm(MI, 1))));
      F.Src1 = srcFib();
    }
    break;
  case Syntax::Rdspec:
    F.Op = 17;
    F.Funct = 4 + Aux;
    if (N >= 2) {
      setPlacement(F, imm(MI, 0));
      setDst(F, imm(MI, 1));
    } else {
      setPlacement(F, placeTagDelta(int(imm(MI, 0))));
      setDst(F, dstFiber());
    }
    break;
  case Syntax::SysNone:
    F.Op = 21;
    F.Funct = Aux; // ecall 0, ebreak 1, tret 22
    if (N >= 1)
      setPlacement(F, imm(MI, 0));
    break;
  case Syntax::PushPop: {
    F.Op = 21;
    F.Funct = Op == DAGGER::PUSH16 || Op == DAGGER::PUSH32 ? 22 : 23;
    int64_t Count = imm(MI, 0) - Aux;
    F.Extra |= (unsigned __int128)(uint64_t)(Count & 0xFF) << 103;
    break;
  }
  case Syntax::RR32:
    F.Op = 0;
    F.Funct = Op == DAGGER::SEL32 ? 18 : Aux;
    setPlacement(F, placeTagDelta(int(imm(MI, 0))));
    setDst(F, imm(MI, 1));
    F.Src1 = imm(MI, 2);
    F.Src2 = imm(MI, 3);
    break;
  case Syntax::RI32:
    F.Op = 1;
    F.Funct = riFunct(Op);
    setPlacement(F, placeTagDelta(int(imm(MI, 0))));
    setDst(F, imm(MI, 1));
    F.Src1 = imm(MI, 2);
    setImm32(F, imm(MI, 3));
    break;
  case Syntax::Br32:
    F.Op = 8;
    F.Funct = Op == DAGGER::BRNZ ? 1 : 0;
    if (N >= 3) {
      setPlacement(F, imm(MI, 0));
      F.Src1 = imm(MI, 1);
      setTarget(F, MI, 2);
    } else {
      F.Src1 = imm(MI, 0);
      setTarget(F, MI, 1);
    }
    break;
  case Syntax::Call32:
    F.Op = 10;
    F.Funct = Op == DAGGER::X_CALLN ? 0 : 1;
    if (N >= 2) {
      setPlacement(F, imm(MI, 0));
      setTarget(F, MI, 1);
    } else {
      setTarget(F, MI, 0);
    }
    break;
  case Syntax::Fence:
    F.Op = 21;
    F.Funct = 2; // reserved: traps, as in the current ISA
    if (N >= 1)
      setPlacement(F, imm(MI, 0));
    break;
  case Syntax::RR48:
    F.Op = 0;
    F.Funct = Aux;
    setPlacement(F, imm(MI, 0));
    setDst(F, imm(MI, 1));
    F.Src1 = imm(MI, 2);
    F.Src2 = imm(MI, 3);
    break;
  case Syntax::RI48:
    F.Op = 1;
    F.Funct = riFunct(Op);
    setPlacement(F, imm(MI, 0));
    setDst(F, imm(MI, 1));
    F.Src1 = imm(MI, 2);
    setImm32(F, imm(MI, 3));
    break;
  case Syntax::FPArith:
  case Syntax::FPArith1: {
    F.Op = 2;
    F.Funct = (Aux << 3) | int(imm(MI, 4) & 7); // Aux is the X fop
    setPlacement(F, imm(MI, 0));
    setDst(F, imm(MI, 1));
    F.Src1 = imm(MI, 2);
    F.Src2 = Syn == Syntax::FPArith1 ? 0 : imm(MI, 3);
    break;
  }
  case Syntax::FPMisc:
  case Syntax::FPMisc1:
    F.Op = 3;
    F.Funct = Aux;
    setPlacement(F, imm(MI, 0));
    setDst(F, imm(MI, 1));
    F.Src1 = imm(MI, 2);
    // FCVT forms ignore src2 in Sail but require a valid source;
    // FMV.D (funct 9) requires src2 MBZ.
    F.Src2 = Syn == Syntax::FPMisc ? imm(MI, 3)
             : Aux == 9            ? 0
                                   : xSrcSpec(3);
    break;
  case Syntax::FPChain:
    F.Op = 4;
    F.Funct = (Aux << 3) | int(imm(MI, 4) & 7);
    setPlacement(F, imm(MI, 0));
    setDst(F, imm(MI, 1));
    F.Src1 = imm(MI, 2);
    F.Src2 = imm(MI, 3);
    break;
  case Syntax::RR3:
    F.Op = 5;
    F.Funct = Op == DAGGER::SEL3 ? 1 : 0;
    setPlacement(F, imm(MI, 0));
    setDst(F, imm(MI, 1));
    F.Src1 = imm(MI, 2);
    F.Src2 = imm(MI, 3);
    F.Src3 = imm(MI, 4);
    break;
  case Syntax::BrCmp:
    F.Op = 7;
    F.Funct = Aux;
    setPlacement(F, imm(MI, 0));
    F.Src1 = imm(MI, 1);
    F.Src2 = imm(MI, 2);
    setTarget(F, MI, 3);
    break;
  case Syntax::Jmp48:
    F.Op = 11;
    F.Funct = Op == DAGGER::CALLR48 ? 1 : 0;
    if (N >= 3) {
      setPlacement(F, imm(MI, 0));
      F.Src1 = imm(MI, 1);
      setByteOff(F, MI, 2);
    } else {
      F.Src1 = imm(MI, 0);
      setByteOff(F, MI, 1);
    }
    break;
  case Syntax::Li:
    F.Op = 6;
    setPlacement(F, imm(MI, 0));
    setDst(F, imm(MI, 1));
    if (isExpr(MI, 2)) {
      F.Fix = XFixup::Li64;
      F.FixOperand = 2;
    } else {
      F.Extra |= (unsigned __int128)(uint64_t)imm(MI, 2) << 64;
    }
    break;
  case Syntax::Pfconf:
    F.Op = 19;
    setPlacement(F, imm(MI, 0));
    F.Src1 = imm(MI, 2);
    F.Extra |= (unsigned __int128)(uint32_t)imm(MI, 4) << 64; // stride
    F.Extra |= (unsigned __int128)(uint64_t)(imm(MI, 1) & 31) << 103;
    F.Extra |= (unsigned __int128)(uint64_t)(imm(MI, 3) & 3) << 108;
    F.Extra |= (unsigned __int128)(uint64_t)(imm(MI, 6) & 1) << 110;
    F.Extra |= (unsigned __int128)(uint64_t)(imm(MI, 5) & 0xFFFF) << 111;
    break;
  case Syntax::CallX:
    F.Op = 11;
    F.Funct = Op == DAGGER::CALLX ? 1 : 0;
    setPlacement(F, imm(MI, 0));
    F.Src1 = imm(MI, 1);
    setByteOff(F, MI, 2);
    break;
  case Syntax::SysSrc:
    F.Op = 21;
    F.Funct = Op == DAGGER::SETTLS ? 3 : Op == DAGGER::SETSP ? 25 : 26;
    if (N >= 2) {
      setPlacement(F, imm(MI, 0));
      F.Src1 = imm(MI, 1);
    } else {
      F.Src1 = imm(MI, 0);
    }
    break;
  case Syntax::Rdcsr:
    F.Op = 21;
    F.Funct = 4;
    if (N >= 3) {
      setPlacement(F, imm(MI, 0));
      setDst(F, imm(MI, 1));
      F.Extra |= (unsigned __int128)(uint64_t)(imm(MI, 2) & 0xFFF) << 103;
    } else {
      setPlacement(F, imm(MI, 0));
      setDst(F, dstFiber());
      F.Extra |= (unsigned __int128)(uint64_t)(imm(MI, 1) & 0xFFF) << 103;
    }
    break;
  case Syntax::Wrcsr:
    F.Op = 21;
    F.Funct = 5;
    setPlacement(F, imm(MI, 0));
    F.Extra |= (unsigned __int128)(uint64_t)(imm(MI, 1) & 0xFFF) << 103;
    F.Src1 = imm(MI, 2);
    break;
  case Syntax::Ldesc:
    F.Op = 20;
    setPlacement(F, imm(MI, 0));
    F.Src1 = imm(MI, 1);
    F.Extra |= (unsigned __int128)(uint64_t)(imm(MI, 2) & 31) << 103;
    break;
  }
  if (Op == DAGGER::X_MADD) {
    F.Op = 0;
    F.Funct = 20;
    setPlacement(F, imm(MI, 0));
    setDst(F, imm(MI, 1));
    F.Src1 = imm(MI, 2);
    F.Src2 = imm(MI, 3);
    F.Src3 = imm(MI, 4);
  }
  return F;
}

unsigned __int128 packFields(const Fields &F) {
  unsigned __int128 B = 0;
  B |= (unsigned __int128)(F.Op & 0xFF);
  B |= (unsigned __int128)(F.PMode & 3) << 8;
  B |= (unsigned __int128)(F.Lane & 15) << 10;
  B |= (unsigned __int128)(F.Fiber & 127) << 14;
  B |= (unsigned __int128)(F.DstMode & 7) << 21;
  B |= (unsigned __int128)(F.DstHand & 63) << 24;
  B |= (unsigned __int128)(F.DstLane & 15) << 30;
  if (F.DstLaneValid)
    B |= (unsigned __int128)1 << 34;
  B |= (unsigned __int128)(F.Funct & 0xFF) << 35;
  B |= (unsigned __int128)(uint64_t)(F.Src1 & 0xFFFFF) << 43;
  B |= (unsigned __int128)(uint64_t)(F.Src2 & 0xFFFFF) << 63;
  B |= (unsigned __int128)(uint64_t)(F.Src3 & 0xFFFFF) << 83;
  B |= F.Extra;
  return B;
}

// Source validity under the limits; PlaceLane < 0 = cursor lane not
// statically known (locality unchecked).
std::optional<std::string> checkSrc(int64_t S, int PlaceLane) {
  const ExpLimits &L = expLimits();
  int Kind = int(S) & 3;
  int Lane = (int(S) >> 2) & 15;
  int Hand = (int(S) >> 6) & 63;
  int Dist = int(S >> 12) & 0xFF;
  if (S < 0 || S >= (1 << 20))
    return "source operand out of field range";
  switch (Kind) {
  case 0:
    if (Lane >= L.Lanes)
      return "source lane >= lanes limit";
    if (Hand >= L.Hands)
      return "source hand >= hands limit";
    if (Hand >= 13 && Hand <= 15)
      return "ring source names a phase hand (13-15)";
    if (Dist >= L.Reach)
      return "source distance >= reach limit";
    if (PlaceLane >= 0 && Lane != PlaceLane &&
        !(L.Remote == 2 || (L.Remote == 1 && Hand == 0)))
      return "remote source exceeds remote limit";
    break;
  case 1:
    if (Lane || Hand)
      return "result source lane/hand must be zero";
    if (Dist >= L.Result)
      return "result distance >= result limit";
    break;
  case 2:
    if (Lane || Hand || Dist > 7)
      return "special source id out of range";
    break;
  case 3:
    if (Hand)
      return "fiber source hand must be zero";
    if (Lane >= L.Lanes)
      return "fiber source lane >= lanes limit";
    if (Dist >= L.Fibers)
      return "fiber source fiber >= fibers limit";
    if (PlaceLane >= 0 && Lane != PlaceLane && L.Remote != 2)
      return "remote fiber source exceeds remote limit";
    break;
  }
  return std::nullopt;
}

std::optional<std::string> checkDst(const Fields &F, int PlaceLane) {
  const ExpLimits &L = expLimits();
  switch (F.DstMode) {
  case 0:
    if (F.DstHand || F.DstLaneValid)
      return "none destination with hand/lane set";
    break;
  case 1:
    if (F.DstHand || F.DstLaneValid)
      return "fiber destination with hand/lane set";
    break;
  case 2:
  case 3:
    if (F.DstHand >= L.Hands)
      return "destination hand >= hands limit";
    if (F.DstHand >= 13 && F.DstHand <= 15) {
      if (F.DstLaneValid)
        return "phase destination with destination lane";
    } else {
      if (F.DstLaneValid && F.DstLane >= L.Lanes)
        return "destination lane >= lanes limit";
      bool Remote = F.DstLaneValid &&
                    (PlaceLane < 0 || F.DstLane != PlaceLane);
      if (Remote && !L.RemoteWrite)
        return "remote write exceeds remotewrite limit";
      if (F.DstLaneValid && !L.Dest)
        return "destination lane exceeds dest limit";
    }
    break;
  case 4:
  case 5:
    // dest=0 still admits mode-4 spec SP (DstHand 1): the current
    // ISA has the addsp spec-SP form.
    if (!L.Dest && !(F.DstMode == 4 && F.DstHand == 1))
      return "spec destination exceeds dest limit";
    if (F.DstLaneValid)
      return "spec destination with destination lane";
    if (!(F.DstHand == 0 || F.DstHand == 1 || F.DstHand == 2 ||
          F.DstHand == 4))
      return "spec destination id must be lr/sp/fib/tls";
    break;
  default:
    return "reserved destination mode";
  }
  if (!F.DstLaneValid && F.DstLane)
    return "destination lane set without valid bit";
  return std::nullopt;
}

} // namespace

std::optional<std::string> dagger::validateX(const MCInst &MI) {
  const ExpLimits &L = expLimits();
  unsigned Op = MI.getOpcode();
  const Form *Form = formForOpcode(Op);
  if (!Form && Op != DAGGER::X_MADD && Op != DAGGER::X_CALLN)
    return "opcode has no experimental encoding";
  Fields F = lower(MI);
  int PlaceLane = F.PMode == 1 ? F.Lane : -1;
  // Placement.
  if (F.PMode == 1) {
    if (F.Lane >= L.Lanes)
      return "placement lane >= lanes limit";
    if (F.Fiber >= L.Fibers)
      return "placement fiber >= fibers limit";
  }
  if (F.PMode == 3)
    return "reserved placement mode";
  if (F.Op != 14)
    if (auto E = checkDst(F, PlaceLane))
      return E;
  auto Src = [&](int64_t S) { return checkSrc(S, PlaceLane); };
  // Per-operation field checks (mirrors the Sail validation; MBZ
  // fields are zero by construction in lower()).
  switch (F.Op) {
  case 0: // RR
    if (auto E = Src(F.Src1)) return E;
    if (auto E = Src(F.Src2)) return E;
    if (F.Funct >= 19)
      if (auto E = Src(F.Src3)) return E;
    break;
  case 1: // RI
    if (auto E = Src(F.Src1)) return E;
    break;
  case 2: // FP-ARITH
    if (auto E = Src(F.Src1)) return E;
    if ((F.Funct >> 3) != 4)
      if (auto E = Src(F.Src2)) return E;
    if ((F.Funct & 7) == 5 || (F.Funct & 7) == 6)
      return "reserved rounding mode";
    break;
  case 3: // FP-MISC
    if (auto E = Src(F.Src1)) return E;
    if (F.Funct != 9)
      if (auto E = Src(F.Src2)) return E;
    break;
  case 4: // FP-CHAIN
    if (auto E = Src(F.Src1)) return E;
    if (auto E = Src(F.Src2)) return E;
    if ((F.Funct & 7) == 5 || (F.Funct & 7) == 6)
      return "reserved rounding mode";
    break;
  case 5: // RR3
    if (auto E = Src(F.Src1)) return E;
    if (auto E = Src(F.Src2)) return E;
    if (auto E = Src(F.Src3)) return E;
    break;
  case 6: // LI
    break;
  case 7: // BRCMP
    if (auto E = Src(F.Src1)) return E;
    if (auto E = Src(F.Src2)) return E;
    break;
  case 8: // BR
    if (auto E = Src(F.Src1)) return E;
    break;
  case 9: case 10: // BRS, CALL
    break;
  case 11: // JMP
    if (auto E = Src(F.Src1)) return E;
    break;
  case 12: { // LDOP
    int Mode = int((F.Extra >> 85) & 3), Kind = int((F.Extra >> 87) & 3);
    int Stream = int((F.Extra >> 89) & 31);
    int Dep = int((F.Extra >> 94) & 0xFF);
    int Reuse = int((F.Extra >> 102) & 1);
    int Off = int((F.Extra >> 103) & 0xFFFF);
    if (Off & 0x8000) Off -= 0x10000;
    if (Kind == 3 && Mode != 0)
      return "ldop spec kind requires unknown mode";
    if (Stream > L.Stream)
      return "ldop stream >= stream limit";
    if (Mode == 0 && Dep)
      return "ldop unknown mode with dep set";
    if (Mode == 1 && Dep)
      return "ldop indep mode with dep set";
    if (Mode == 2 && Dep > L.Dep)
      return "ldop dep exceeds dep limit";
    if (Mode == 3 && Dep >= L.Alias)
      return "ldop alias class >= alias limit";
    if (Off < -L.Offset || Off >= L.Offset)
      return "ldop reuse offset exceeds offset limit";
    if (!Reuse && Off)
      return "ldop offset set without reuse";
    break;
  }
  case 13: { // STOP
    int Class = int((F.Extra >> 85) & 63);
    int Link = int((F.Extra >> 91) & 0xFF);
    int Reuse = int((F.Extra >> 99) & 1);
    int Off = int((F.Extra >> 100) & 0xFFFF);
    if (Off & 0x8000) Off -= 0x10000;
    if (Class >= L.Alias)
      return "stop alias class >= alias limit";
    if (Link > L.Link)
      return "stop link exceeds link limit";
    if (Off < -L.Offset || Off >= L.Offset)
      return "stop reuse offset exceeds offset limit";
    if (!Reuse && Off)
      return "stop offset set without reuse";
    break;
  }
  case 14: // PAD
    if (F.DstHand >= L.Hands)
      return "pad hand >= hands limit";
    if (F.DstHand == 15)
      return "pad hand must not be 15";
    if (F.DstHand >= 13 && F.DstHand <= 15) {
      if (F.Lane)
        return "pad phase hand with lane set";
    } else if (F.Lane >= L.Lanes) {
      return "pad lane >= lanes limit";
    }
    break;
  case 15: // SETF
    if (F.PMode != 1)
      return "setf requires absolute placement";
    break;
  case 16: // TAP
    if (F.DstMode == 0)
      return "tap requires a destination";
    if (auto E = Src(F.Src1)) return E;
    break;
  case 17: // RDSPEC
    break;
  case 18: // CHAIN
    break;
  case 19: { // PFCONF
    int Stream = int((F.Extra >> 103) & 31);
    int Form2 = int((F.Extra >> 108) & 3);
    if (Stream == 0 || Stream > L.Stream)
      return "pfconf stream out of range";
    if (Form2 >= 2)
      return "pfconf form out of range";
    if (auto E = Src(F.Src1)) return E;
    break;
  }
  case 20: { // LDESC
    int N = int((F.Extra >> 103) & 31) + 1;
    if (N > L.Stream)
      return "ldesc count exceeds stream limit";
    if (N > 29)
      return "ldesc count exceeds trace length cap 29";
    if (auto E = Src(F.Src1)) return E;
    for (unsigned I = 3; I < MI.getNumOperands(); ++I) {
      uint64_t T = uint64_t(imm(MI, I));
      if ((T & 1) && ((T >> 2) & 3) >= 2)
        return "ldesc template with reserved form";
    }
    break;
  }
  case 21: // SYS
    if (F.Funct == 3 || F.Funct == 5 || F.Funct == 25 || F.Funct == 26)
      if (auto E = Src(F.Src1)) return E;
    if (F.Funct == 4 && F.DstMode == 0)
      return "rdcsr requires a destination";
    if (F.Funct == 4 || F.Funct == 5) {
      int Csr = int((F.Extra >> 103) & 0xFFF);
      const CsrInfo *Def = csrByAddr(Csr);
      if (!Def)
        return "undefined CSR";
      if (F.Funct == 5 && Def->ReadOnly)
        return "write to read-only CSR";
    }
    if (F.Funct == 22 || F.Funct == 23) {
      int N = int((F.Extra >> 103) & 0xFF);
      if (N < 1 || N > L.Stream + 1)
        return "push/pop count exceeds stream limit";
    }
    break;
  }
  // Destination presence rules for ops whose encoding carries no
  // destination (lower() leaves DstMode 0 for them; an operand dst
  // on TAP/RDCSR is checked above).
  return std::nullopt;
}

XEncoded dagger::xEncode(const MCInst &MI) {
  Fields F = lower(MI);
  unsigned __int128 B = packFields(F);
  XEncoded E;
  E.Lo = uint64_t(B);
  E.Hi = uint64_t(B >> 64);
  E.Fix = F.Fix;
  E.FixOperand = F.FixOperand;
  return E;
}

namespace {

struct Raw {
  int Op, PMode, Lane, Fiber, DstMode, DstHand, DstLane, Funct;
  bool DstLaneValid;
  int64_t Src1, Src2, Src3;
  unsigned __int128 B;
  int field(int Pos, int Width) const {
    return int(uint64_t((B >> Pos) &
                    (((unsigned __int128)1 << Width) - 1)));
  }
  int64_t tag() const {
    if (PMode == 0)
      return -1;
    if (PMode == 2)
      return placeTagDelta(Fiber);
    return colourOf(Lane, Fiber);
  }
  int64_t dst() const { return xDst(DstMode, DstHand, DstLane, DstLaneValid); }
};

unsigned riOpcode(int Funct) {
  static const unsigned Ops[] = {
      DAGGER::ADDI48, DAGGER::ANDI48, DAGGER::ORI48,  DAGGER::XORI48,
      DAGGER::SLLI48, DAGGER::SRLI48, DAGGER::SRAI48, DAGGER::SLTI48,
      DAGGER::SLTIU48, DAGGER::SELI48};
  return Ops[Funct];
}
unsigned rrOpcode(int Funct) {
  // RR48 form opcodes in funct order (gen_forms RR48 list).
  static const unsigned Ops[] = {
      DAGGER::ADD48,  DAGGER::SUB48,  DAGGER::AND48,  DAGGER::OR48,
      DAGGER::XOR48,  DAGGER::SLL48,  DAGGER::SRL48,  DAGGER::SRA48,
      DAGGER::SLT48,  DAGGER::SLTU48, DAGGER::MUL,  DAGGER::MULH,
      DAGGER::MULHU, DAGGER::MULHSU, DAGGER::DIV, DAGGER::DIVU,
      DAGGER::REM,  DAGGER::REMU, DAGGER::SEL_C};
  return Ops[Funct];
}
unsigned fpArithOpcode(int Fop) {
  static const unsigned Ops[] = {DAGGER::FADD, DAGGER::FSUB,
                                 DAGGER::FMUL, DAGGER::FDIV,
                                 DAGGER::FSQRT, DAGGER::FMIN,
                                 DAGGER::FMAX};
  return Ops[Fop];
}
unsigned fpMiscOpcode(int Funct) {
  static const unsigned Ops[] = {
      DAGGER::FEQ, DAGGER::FLT, DAGGER::FLE, DAGGER::FCVT_W_D,
      DAGGER::FCVT_WU_D, DAGGER::FCVT_D_W, DAGGER::FCVT_D_WU,
      DAGGER::FCVT_S_D, DAGGER::FCVT_D_S, DAGGER::FMV_D};
  return Ops[Funct];
}
unsigned brCmpOpcode(int Funct) {
  static const unsigned Ops[] = {DAGGER::BEQ, DAGGER::BNE, DAGGER::BLT,
                                 DAGGER::BGE, DAGGER::BLTU, DAGGER::BGEU};
  return Ops[Funct];
}
unsigned chainOpcode(int Funct) {
  static const unsigned Ops[] = {DAGGER::CADD, DAGGER::CSUB, DAGGER::CAND,
                                 DAGGER::COR,  DAGGER::CXOR, DAGGER::CSLL,
                                 DAGGER::CSRL, DAGGER::CSRA};
  return Ops[Funct];
}
unsigned rdspecOpcode(int Funct) {
  static const unsigned Ops[] = {DAGGER::RDTLS, DAGGER::RDLANE,
                                 DAGGER::RDPC, DAGGER::RDCURSOR};
  return Ops[Funct - 4];
}

} // namespace

bool dagger::xDecode(MCInst &Instr, uint64_t &Size, ArrayRef<uint8_t> Bytes,
                     uint64_t Address, MCContext &Ctx) {
  if (Bytes.size() < 16)
    return false;
  Raw R;
  R.B = 0;
  for (int I = 15; I >= 0; --I)
    R.B = (R.B << 8) | Bytes[I];
  R.Op = R.field(0, 8);
  R.PMode = R.field(8, 2);
  R.Lane = R.field(10, 4);
  R.Fiber = R.field(14, 7);
  R.DstMode = R.field(21, 3);
  R.DstHand = R.field(24, 6);
  R.DstLane = R.field(30, 4);
  R.DstLaneValid = R.field(34, 1);
  R.Funct = R.field(35, 8);
  R.Src1 = R.field(43, 20);
  R.Src2 = R.field(63, 20);
  R.Src3 = R.field(83, 20);
  Size = 16;

  const ExpLimits &L = expLimits();
  if (R.PMode == 3)
    return false;
  int PlaceLane = R.PMode == 1 ? R.Lane : -1;
  if (R.PMode == 1 && (R.Lane >= L.Lanes || R.Fiber >= L.Fibers))
    return false;
  if (R.Op != 14 && R.PMode != 1 && R.Lane)
    return false; // lane field MBZ except pmode 1 (PAD: target lane)
  if (R.PMode == 0 && R.Fiber)
    return false; // fiber field MBZ in fiber-less placement
  Fields F;
  F.DstMode = R.DstMode;
  F.DstHand = R.DstHand;
  F.DstLane = R.DstLane;
  F.DstLaneValid = R.DstLaneValid;
  if (R.Op != 14 && checkDst(F, PlaceLane))
    return false;
  auto SrcOk = [&](int64_t S) { return !checkSrc(S, PlaceLane); };
  auto DstNone = [&] { return R.DstMode == 0; };
  auto TailZero = [&](int From) {
    return (R.B >> From) == 0;
  };
  auto Target = [&] {
    int32_t Off = int32_t(uint32_t(R.field(96, 32)));
    return MCOperand::createExpr(
        MCConstantExpr::create(Address + int64_t(Off), Ctx));
  };

  MCInst MI;
  auto Add = [&](int64_t V) { MI.addOperand(MCOperand::createImm(V)); };
  switch (R.Op) {
  case 0: { // RR
    if (R.Funct > 20 || !SrcOk(R.Src1) || !SrcOk(R.Src2))
      return false;
    if (R.Funct >= 19) {
      if (!SrcOk(R.Src3) || !TailZero(103))
        return false;
      MI.setOpcode(R.Funct == 20 ? DAGGER::X_MADD : DAGGER::SEL3);
      Add(R.tag()); Add(R.dst()); Add(R.Src1); Add(R.Src2); Add(R.Src3);
    } else {
      if (R.Src3 || !TailZero(103))
        return false;
      MI.setOpcode(rrOpcode(R.Funct));
      Add(R.tag()); Add(R.dst()); Add(R.Src1); Add(R.Src2);
    }
    break;
  }
  case 1: // RI
    if (R.Funct > 9 || !SrcOk(R.Src1) || R.Src2 || R.field(83, 13))
      return false;
    MI.setOpcode(riOpcode(R.Funct));
    Add(R.tag()); Add(R.dst()); Add(R.Src1);
    Add(int32_t(uint32_t(R.field(96, 32))));
    break;
  case 2: { // FP-ARITH
    int Fop = R.Funct >> 3, Rm = R.Funct & 7;
    if (Fop > 6 || Rm == 5 || Rm == 6 || !SrcOk(R.Src1) ||
        (Fop == 4 ? R.Src2 != 0 : !SrcOk(R.Src2)) || R.Src3 ||
        !TailZero(103))
      return false;
    MI.setOpcode(fpArithOpcode(Fop));
    Add(R.tag()); Add(R.dst()); Add(R.Src1);
    if (Fop == 4)
      Add(0);
    else
      Add(R.Src2);
    Add(Rm);
    break;
  }
  case 3: // FP-MISC
    if (R.Funct > 9 || !SrcOk(R.Src1) ||
        (R.Funct == 9 ? R.Src2 != 0 : !SrcOk(R.Src2)) || R.Src3 ||
        !TailZero(103))
      return false;
    MI.setOpcode(fpMiscOpcode(R.Funct));
    Add(R.tag()); Add(R.dst()); Add(R.Src1);
    if (R.Funct <= 2)
      Add(R.Src2);
    break;
  case 4: { // FP-CHAIN
    int Fop = R.Funct >> 3, Rm = R.Funct & 7;
    if (Fop > 1 || Rm == 5 || Rm == 6 || !SrcOk(R.Src1) || !SrcOk(R.Src2) ||
        R.Src3 || !TailZero(103))
      return false;
    MI.setOpcode(Fop == 0 ? DAGGER::FMA_C : DAGGER::FSEL_C);
    Add(R.tag()); Add(R.dst()); Add(R.Src1); Add(R.Src2); Add(Rm);
    break;
  }
  case 5: // RR3
    if (R.Funct > 1 || !SrcOk(R.Src1) || !SrcOk(R.Src2) || !SrcOk(R.Src3) ||
        !TailZero(103))
      return false;
    MI.setOpcode(R.Funct == 0 ? DAGGER::FMA : DAGGER::SEL3);
    Add(R.tag()); Add(R.dst()); Add(R.Src1); Add(R.Src2); Add(R.Src3);
    break;
  case 6: // LI
    if (R.Funct || R.Src1 || R.field(63, 1))
      return false;
    MI.setOpcode(DAGGER::LI64);
    Add(R.tag()); Add(R.dst());
    Add(int64_t(uint64_t(R.B >> 64)));
    break;
  case 7: // BRCMP
    if (R.Funct > 5 || !DstNone() || !SrcOk(R.Src1) || !SrcOk(R.Src2) ||
        R.field(83, 13))
      return false;
    MI.setOpcode(brCmpOpcode(R.Funct));
    Add(R.tag()); Add(R.Src1); Add(R.Src2);
    MI.addOperand(Target());
    break;
  case 8: // BR
    if (R.Funct > 1 || !DstNone() || !SrcOk(R.Src1) || R.Src2 ||
        R.field(83, 13))
      return false;
    MI.setOpcode(R.Funct == 0 ? DAGGER::BRZ : DAGGER::BRNZ);
    Add(R.tag()); Add(R.Src1);
    MI.addOperand(Target());
    break;
  case 9: // BRS
    if (R.Funct > 1 || !DstNone() || R.Src1 || R.Src2 || R.field(83, 13))
      return false;
    MI.setOpcode(R.Funct == 0 ? DAGGER::BRS_Z : DAGGER::BRS_NZ);
    Add(R.tag());
    MI.addOperand(Target());
    break;
  case 10: // CALL
    if (R.Funct > 1 || !DstNone() || R.Src1 || R.Src2 || R.field(83, 13))
      return false;
    MI.setOpcode(R.Funct == 0 ? DAGGER::X_CALLN : DAGGER::CALL32);
    Add(R.tag());
    MI.addOperand(Target());
    break;
  case 11: // JMP
    if (R.Funct > 1 || !DstNone() || !SrcOk(R.Src1) || R.Src2 ||
        R.field(83, 13))
      return false;
    MI.setOpcode(R.Funct == 0 ? DAGGER::JMP48 : DAGGER::CALLR48);
    Add(R.tag()); Add(R.Src1);
    Add(int32_t(uint32_t(R.field(96, 32))));
    break;
  case 12: { // LDOP
    if (R.PMode != 0 || R.Funct || !DstNone() || R.Src1 || R.Src2)
      return false;
    int Size2 = R.field(83, 2), Mode = R.field(85, 2), Kind = R.field(87, 2);
    int Stream = R.field(89, 5), Dep = R.field(94, 8);
    int Reuse = R.field(102, 1), Off = R.field(103, 16);
    if (Off & 0x8000) Off -= 0x10000;
    if ((Kind == 3 && Mode != 0) || Stream > L.Stream ||
        R.field(119, 9))
      return false;
    if (Mode <= 1 && Dep)
      return false;
    if (Mode == 2 && Dep > L.Dep)
      return false;
    if (Mode == 3 && Dep >= L.Alias)
      return false;
    if (Off < -L.Offset || Off >= L.Offset)
      return false;
    if (!Reuse && Off)
      return false;
    if (Dep || Reuse) {
      MI.setOpcode(DAGGER::LDOPX);
      Add(Size2); Add(Mode); Add(Stream); Add(Kind); Add(Dep); Add(Reuse);
      Add(Off);
    } else {
      MI.setOpcode(DAGGER::LDOP16);
      Add(Size2); Add(Mode); Add(Stream); Add(Kind);
    }
    break;
  }
  case 13: { // STOP
    if (R.PMode != 0 || R.Funct || !DstNone() || R.Src1 || R.Src2)
      return false;
    int Size2 = R.field(83, 2), Class = R.field(85, 6);
    int Link = R.field(91, 8), Reuse = R.field(99, 1);
    int Off = R.field(100, 16);
    if (Off & 0x8000) Off -= 0x10000;
    if (Class >= L.Alias || Link > L.Link || R.field(116, 12))
      return false;
    if (Off < -L.Offset || Off >= L.Offset)
      return false;
    if (!Reuse && Off)
      return false;
    if (Link > 2 || Reuse) {
      MI.setOpcode(DAGGER::STOPX);
      Add(Size2); Add(Class); Add(Link); Add(Reuse); Add(Off);
    } else {
      MI.setOpcode(DAGGER::STOP16);
      Add(Size2); Add(Link); Add(Class);
    }
    break;
  }
  case 14: { // PAD (lane field is the pad lane, not placement)
    if (R.PMode != 0 || R.Fiber || R.DstMode || R.DstLaneValid ||
        R.DstLane || R.Funct || R.Src1 || R.Src2 || R.field(83, 20) ||
        R.field(111, 17))
      return false;
    if (R.DstHand >= L.Hands || R.DstHand == 15)
      return false;
    if (R.DstHand >= 13 && R.DstHand <= 15 ? R.Lane != 0
                                           : R.Lane >= L.Lanes)
      return false;
    MI.setOpcode(DAGGER::PAD);
    Add((R.Lane << 6) | R.DstHand);
    Add(R.field(103, 8));
    break;
  }
  case 15: // SETF
    if (R.PMode != 1 || !DstNone() || R.Funct || R.Src1 || R.Src2 ||
        R.Src3 || !TailZero(103))
      return false;
    MI.setOpcode(DAGGER::SETF);
    Add(colourOf(R.Lane, R.Fiber));
    break;
  case 16: // TAP
    if (R.DstMode == 0 || R.Funct || !SrcOk(R.Src1) || R.Src2 || R.Src3 ||
        !TailZero(103))
      return false;
    MI.setOpcode(DAGGER::TAP_S);
    Add(R.tag()); Add(R.dst()); Add(R.Src1);
    break;
  case 17: // RDSPEC
    if (R.Funct < 4 || R.Funct > 7 || R.Src1 || R.Src2 || R.Src3 ||
        !TailZero(103))
      return false;
    MI.setOpcode(rdspecOpcode(R.Funct));
    Add(R.tag()); Add(R.dst());
    break;
  case 18: // CHAIN
    if (R.Funct > 7 || R.Src1 || R.Src2 || R.field(83, 13))
      return false;
    MI.setOpcode(chainOpcode(R.Funct));
    Add(R.tag()); Add(R.dst());
    Add(int32_t(uint32_t(R.field(96, 32))));
    break;
  case 19: { // PFCONF
    if (!DstNone() || R.Funct || !SrcOk(R.Src1) || R.field(63, 1) ||
        R.field(127, 1))
      return false;
    int Stream = R.field(103, 5), Form2 = R.field(108, 2);
    if (Stream == 0 || Stream > L.Stream || Form2 >= 2)
      return false;
    MI.setOpcode(DAGGER::PFCONF);
    Add(R.tag()); Add(Stream); Add(R.Src1); Add(Form2);
    Add(int32_t(uint32_t(R.field(64, 32)))); // stride
    Add(R.field(111, 16));                   // count field
    Add(R.field(110, 1));                    // intent
    break;
  }
  case 20: { // LDESC
    if (!DstNone() || R.Funct || !SrcOk(R.Src1) || R.Src2 ||
        R.field(83, 20) || R.field(108, 20))
      return false;
    int N = R.field(103, 5) + 1;
    if (N > L.Stream || N > 29)
      return false;
    if (Bytes.size() < 16 + 8 * unsigned(N))
      return false;
    MI.setOpcode(DAGGER::LDESC);
    Add(R.tag()); Add(R.Src1); Add(N - 1);
    for (int I = 0; I < N; ++I) {
      uint64_t T = support::endian::read64le(Bytes.data() + 16 + 8 * I);
      if ((T & 1) && ((T >> 2) & 3) >= 2)
        return false; // valid template with reserved form
      Add(int64_t(T));
    }
    Size = 16 + 8 * uint64_t(N);
    break;
  }
  case 21: { // SYS
    switch (R.Funct) {
    case 0: case 1: case 2: case 24: {
      if (!DstNone() || R.Src1 || R.Src2 || R.Src3 || !TailZero(103))
        return false;
      if (R.Funct == 24 && R.PMode != 0)
        return false;
      MI.setOpcode(R.Funct == 0   ? DAGGER::ECALL16
                   : R.Funct == 1 ? DAGGER::EBREAK16
                   : R.Funct == 2 ? DAGGER::FENCE32
                                  : DAGGER::TRET16);
      Add(R.tag()); // placement rides along for exact round-trip;
                    // current-syntax forms have no operand (printer
                    // omits the tag when it is fiber-less)
      break;
    }
    case 3: case 25: case 26:
      if (!DstNone() || !SrcOk(R.Src1) || R.Src2 || R.Src3 ||
          !TailZero(103))
        return false;
      MI.setOpcode(R.Funct == 3    ? DAGGER::SETTLS
                   : R.Funct == 25 ? DAGGER::SETSP
                                   : DAGGER::SETLR);
      Add(R.tag()); Add(R.Src1);
      break;
    case 4: case 5: {
      int Csr = R.field(103, 12);
      if (!csrByAddr(Csr) || R.Src2 || R.Src3 || R.field(115, 13))
        return false;
      if (R.Funct == 4) {
        if (R.DstMode == 0 || R.Src1)
          return false;
        MI.setOpcode(DAGGER::RDCSR);
        Add(R.tag()); Add(R.dst()); Add(Csr);
      } else {
        if (!DstNone() || !SrcOk(R.Src1))
          return false;
        MI.setOpcode(DAGGER::WRCSR);
        Add(R.tag()); Add(Csr); Add(R.Src1);
      }
      break;
    }
    case 22: case 23: {
      int N = R.field(103, 8);
      if (R.PMode != 0 || !DstNone() || R.Src1 || R.Src2 || R.Src3 ||
          R.field(111, 17))
        return false;
      if (N < 1 || N > L.Stream + 1)
        return false;
      MI.setOpcode(R.Funct == 22 ? DAGGER::PUSH16 : DAGGER::POP16);
      Add((R.Funct == 22 ? 5 : 13) + N);
      break;
    }
    default:
      return false;
    }
    break;
  }
  default:
    return false;
  }
  Instr = MI;
  return true;
}

const char *dagger::xMnemonic(unsigned Op) {
  switch (Op) {
  case DAGGER::X_MADD: return "x.madd";
  case DAGGER::X_CALLN: return "x.calln";
  case DAGGER::SEL32: return "x.sel.c";
  case DAGGER::LI48: case DAGGER::LI64: return "x.li";
  case DAGGER::LDOP16: case DAGGER::LDOPX: return "x.ldop";
  case DAGGER::STOP16: case DAGGER::STOPX: return "x.stop";
  case DAGGER::TAP_S: return "x.tap";
  case DAGGER::SEL3: return "x.sel3";
  case DAGGER::FMA: return "x.fma";
  case DAGGER::JMP48: case DAGGER::JMPX: return "x.jmp";
  case DAGGER::CALLR48: case DAGGER::CALLX: return "x.callr";
  case DAGGER::CALL32: return "x.call";
  case DAGGER::ECALL16: case DAGGER::ECALL32: return "x.ecall";
  case DAGGER::EBREAK16: case DAGGER::EBREAK32: return "x.ebreak";
  case DAGGER::TRET16: case DAGGER::TRET32: return "x.tret";
  case DAGGER::PUSH16: case DAGGER::PUSH32: return "x.push";
  case DAGGER::POP16: case DAGGER::POP32: return "x.pop";
  case DAGGER::FENCE32: case DAGGER::FENCE64: return "x.fence";
  case DAGGER::PFCONF: return "x.pfconf";
  case DAGGER::LDESC: return "x.ldesc";
  case DAGGER::RDCSR: return "x.rdcsr";
  case DAGGER::WRCSR: return "x.wrcsr";
  case DAGGER::SETTLS: return "x.settls";
  case DAGGER::SETSP: return "x.setsp";
  case DAGGER::SETLR: return "x.setlr";
  case DAGGER::SETF: return "x.setf";
  case DAGGER::PAD: return "x.pad";
  default: break;
  }
  const Form *F = formForOpcode(Op);
  if (!F)
    return nullptr;
  // "x." + base mnemonic, with the width suffix dropped.
  static thread_local std::string Buf;
  std::string Base(F->Mnemonic);
  if (Base.size() > 3 &&
      (Base.compare(Base.size() - 3, 3, ".32") == 0 ||
       Base.compare(Base.size() - 3, 3, ".48") == 0))
    Base.resize(Base.size() - 3);
  Buf = "x." + Base;
  return Buf.c_str();
}
