//===-- DAGGEREncoding.h - DAGGER MC form table & helpers -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Shared encoding knowledge for the DAGGER MC layer: the form table
// (generated from the isa-encoding.md format tables), operand packing,
// CSR names, and illegal-encoding validation (isa-encoding.md section 10,
// the MC-checkable subset). The AsmParser, InstPrinter, MCCodeEmitter and
// Disassembler are all driven by this table so the four cannot diverge.
//
// MCInst operand conventions (all immediates except expr fields):
//   Src      packed 10-bit source operand (section 1.1)
//   SrcShort packed 7-bit short source operand (section 1.2)
//   Dst      packed 6-bit destination field (section 1.3)
//   Delta    fiber delta;  Abs  absolute fiber (lane<<5 | fiber)
//   Target   expr, PC-relative parcel offset field
//   ImmAbs   expr, absolute immediate field (LI48/LI64)
//   ByteOff  expr, byte offset added to a source operand (JMP48/CALL.X)
//   others   raw field values (SImm sign-extended on decode)
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGERENCODING_H
#define LLVM_LIB_TARGET_DAGGER_MCTARGETDESC_DAGGERENCODING_H

#include "DAGGERMCTargetDesc.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <optional>

namespace llvm {
namespace dagger {

enum class FieldKind {
  Raw, Src, SrcShort, Dst, Delta, Abs, SImm, UImm, Target, ImmAbs, ByteOff
};

enum class Syntax {
  Setf, Pad, Ldop16, Stop16, Chain, Brs, TapS, Rdspec, SysNone, PushPop,
  RR32, RI32, Br32, Call32, LdopX, StopX, Fence,
  RR48, RI48, FPArith, FPArith1, FPMisc, FPMisc1, FPChain, RR3, BrCmp,
  Jmp48, Li, Pfconf, CallX, SysSrc, Rdcsr, Wrcsr, Ldesc
};

struct Field {
  int Op;    // MCInst operand index
  int Pos;   // bit position
  int Width; // bit width
  FieldKind Kind;
};

struct Form {
  unsigned Opcode;
  const char *Mnemonic;
  int Size; // bytes (LDESC: header only, templates follow)
  uint64_t Fixed;
  uint64_t Mask; // bits that must equal Fixed (opcode + MBZ)
  Syntax Syn;
  int Aux; // family tag (funct/sysop base/...)
  Field Fields[8];
};

inline const Form Forms[] = {
#include "DAGGERForms.inc"
};

// TableGen opcode enum order is alphabetical, NOT form-table order:
// never do opcode arithmetic. Look forms up by mnemonic + syntax.
inline const Form *formByMnemonic(StringRef Mnemonic, Syntax Syn) {
  for (const Form &F : Forms)
    if (F.Syn == Syn && Mnemonic == F.Mnemonic)
      return &F;
  return nullptr;
}

inline const Form *formForOpcode(unsigned Opcode) {
  for (const Form &F : Forms)
    if (F.Opcode == Opcode)
      return &F;
  return nullptr;
}

// Source operand packing (section 1.1/1.2).
constexpr int64_t packSrc(bool Remote, int HandOrLane, int Dist) {
  return (Remote ? 1 << 9 : 0) | (HandOrLane << 5) | Dist;
}
constexpr int64_t packShort(int Hand, int Dist) { return (Hand << 3) | Dist; }
constexpr int64_t SrcZero = packSrc(false, 0, 31);
constexpr int64_t SrcFib = packSrc(false, 0, 30);
constexpr int64_t SrcSp = packSrc(false, 0, 29);
constexpr int64_t SrcLr = packSrc(false, 0, 28);
// Destination packing (section 1.3): mode 0 FIBER, 1 DUAL, 2 HAND, 3 SPEC.
constexpr int64_t DstFiber = 0;
constexpr int64_t packDst(int Mode, int Payload) { return (Mode << 4) | Payload; }

// CSR map (section 7.9).
struct CsrInfo {
  const char *Name;
  uint16_t Addr;
  bool ReadOnly;
};
inline const CsrInfo Csrs[] = {
    {"fflags", 0x001, false}, {"frm", 0x002, false},
    {"fcsr", 0x003, false},   {"cycle", 0xC00, true},
    {"time", 0xC01, true},    {"instret", 0xC02, true},
    {"pfsp", 0x7C0, false},   {"pflimit", 0x7C1, false},
    {"tcause", 0x7C2, false}, {"tfaddr", 0x7C3, false},
    {"tepc", 0x7C4, false},   {"tvec", 0x7C5, false},
    {"tcursor", 0x7C6, false},
};
inline const CsrInfo *csrByName(StringRef Name) {
  for (const CsrInfo &C : Csrs)
    if (Name == C.Name)
      return &C;
  return nullptr;
}
inline const CsrInfo *csrByAddr(int64_t Addr) {
  for (const CsrInfo &C : Csrs)
    if (Addr == C.Addr)
      return &C;
  return nullptr;
}

// Validate one decoded/assembled instruction's operand values against the
// MC-checkable illegal-encoding rules (section 10). Ops[] holds operand
// values by MCInst index (expr fields pass 0). LaneLimit is the implemented
// lane count assumed by MC (8 = encoding maximum by default).
// Returns an error string, or std::nullopt if legal.
inline std::optional<const char *>
validate(const Form &F, const int64_t *Ops, int LaneLimit) {
  auto srcCheck = [&](int64_t S) -> const char * {
    bool Remote = S & (1 << 9);
    int Field = (S >> 5) & 0xF, Dist = S & 0x1F;
    if (Remote) {
      if (Field & 0x8)
        return "remote operand lane field top bit set (illegal)";
      if (Dist >= 28)
        return "remote special operand (illegal)";
      if (Field >= LaneLimit)
        return "remote operand lane >= implemented lane count (illegal)";
    }
    return nullptr;
  };
  for (const Field &Fd : F.Fields) {
    if (Fd.Width == 0)
      continue;
    int64_t V = Ops[Fd.Op];
    switch (Fd.Kind) {
    case FieldKind::Src:
      if (const char *E = srcCheck(V))
        return E;
      break;
    case FieldKind::Abs:
      if (((V >> 5) & 7) >= LaneLimit)
        return "absolute fiber lane >= implemented lane count (illegal)";
      break;
    case FieldKind::Dst: {
      int Mode = (V >> 4) & 3, Payload = V & 0xF;
      if (Mode == 0 && Payload != 0)
        return "FIBER destination payload nonzero (illegal)";
      if (Mode == 3) {
        // Only the stack-adjust class (section 7.2): ADDI32/48, payload SP,
        // src1 = sp. Operand layout for RI forms: [place, dst, src1, imm].
        bool IsAddi = F.Opcode == DAGGER::ADDI32 || F.Opcode == DAGGER::ADDI48;
        if (!IsAddi || Payload != 1 || Ops[2] != SrcSp)
          return "SPEC destination outside stack-adjust class (illegal)";
      }
      break;
    }
    default:
      break;
    }
  }
  switch (F.Syn) {
  case Syntax::Pad:
    if (Ops[0] == 15)
      return "PAD hand 15 (illegal)";
    break;
  case Syntax::Ldop16:
  case Syntax::LdopX: {
    int Mode = Ops[1], Kind = Ops[3];
    if (Kind == 3 && Mode != 0)
      return "prefetch-only descriptor with mode != none (illegal)";
    if (F.Syn == Syntax::LdopX) {
      int Dep = Ops[4], Reuse = Ops[5];
      int64_t Off = Ops[6];
      if ((Mode == 0 || Mode == 1) && Dep != 0)
        return "descriptor dep nonzero in none/unknown mode (illegal)";
      if (Mode == 3 && (Dep & 0x30))
        return "chained descriptor dep[5:4] nonzero (illegal)";
      if (!Reuse && Off != 0)
        return "descriptor offset nonzero without reuse (illegal)";
    }
    break;
  }
  case Syntax::Stop16:
    if (Ops[1] == 3)
      return "STOP16 link 3 (illegal; use stop.x)";
    break;
  case Syntax::StopX:
    if (!Ops[3] && Ops[4] != 0)
      return "descriptor offset nonzero without reuse (illegal)";
    break;
  case Syntax::Pfconf:
    if (Ops[1] == 0)
      return "PFCONF stream 0 (illegal)";
    if (Ops[3] >= 2)
      return "PFCONF form >= 2 (illegal)";
    break;
  case Syntax::FPArith:
  case Syntax::FPArith1:
  case Syntax::FPChain: {
    int Rm = Ops[4];
    if (Rm == 5 || Rm == 6)
      return "FP rm 5-6 (illegal)";
    break;
  }
  case Syntax::Rdcsr:
  case Syntax::Wrcsr: {
    const CsrInfo *C = csrByAddr(Ops[1]);
    if (!C)
      return "undefined CSR (illegal)";
    if (F.Syn == Syntax::Wrcsr && C->ReadOnly)
      return "write to read-only CSR (illegal)";
    break;
  }
  case Syntax::Ldesc:
    if (Ops[2] == 7)
      return "LDESC cnt 7 (illegal)";
    break;
  default:
    break;
  }
  return std::nullopt;
}

} // namespace dagger
} // namespace llvm

#endif
