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

#include "DAGGERExpConfig.h"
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

// Source operand packing (section 1.1/1.2). In experimental mode the
// packed operand is the 20-bit X source field itself
// (experimental-encoding.md section 2.1): kind[1:0], lane[5:2],
// hand[11:6], dist[19:12]. packSrc keeps its current-ISA meaning at
// call sites (local hand in the placement lane -- lane 0 for the
// skeleton templates, the only packSrc callers that do not name a
// lane; remote = producer lane hand 0); callers that know the source
// lane use srcHandLane. Local hands 13-15 are the load-result window
// in the current packing and become kind-1 result sources in X.
constexpr int64_t xSrcRing(int Lane, int Hand, int Dist) {
  return (int64_t(Dist) << 12) | (Hand << 6) | (Lane << 2) | 0;
}
constexpr int64_t xSrcResult(int Dist) { return (int64_t(Dist) << 12) | 1; }
constexpr int64_t xSrcSpec(int Id) { return (int64_t(Id) << 12) | 2; }
constexpr int64_t xSrcFiber(int Lane, int Fiber) {
  return (int64_t(Fiber) << 12) | (Lane << 2) | 3;
}
inline int64_t packSrc(bool Remote, int HandOrLane, int Dist) {
  if (expEnabled()) {
    if (Remote)
      return xSrcRing(HandOrLane, 0, Dist);
    if (HandOrLane >= 13 && HandOrLane <= 15)
      return xSrcResult((HandOrLane - 13) * 32 + Dist);
    return xSrcRing(0, HandOrLane, Dist);
  }
  return (Remote ? 1 << 9 : 0) | (HandOrLane << 5) | Dist;
}
// Local hand source in a known lane (allocator emission).
inline int64_t srcHandLane(int Lane, int Hand, int Dist) {
  if (expEnabled()) {
    if (Hand >= 13 && Hand <= 15)
      return xSrcResult((Hand - 13) * 32 + Dist);
    return xSrcRing(Lane, Hand, Dist);
  }
  return packSrc(false, Hand, Dist);
}
inline int64_t packShort(int Hand, int Dist) {
  if (expEnabled())
    return xSrcRing(0, Hand, Dist);
  return (Hand << 3) | Dist;
}
// Special sources. X kind-2 ids: 0 LR, 1 SP, 2 fiber, 3 zero, 4 TLS,
// 5 lane, 6 PC, 7 cursor.
inline int64_t srcZero() {
  return expEnabled() ? xSrcSpec(3) : packSrc(false, 0, 31);
}
inline int64_t srcFib() {
  return expEnabled() ? xSrcSpec(2) : packSrc(false, 0, 30);
}
inline int64_t srcSp() {
  return expEnabled() ? xSrcSpec(1) : packSrc(false, 0, 29);
}
inline int64_t srcLr() {
  return expEnabled() ? xSrcSpec(0) : packSrc(false, 0, 28);
}
// Destination packing (section 1.3): mode 0 FIBER, 1 DUAL, 2 HAND,
// 3 SPEC. In experimental mode the packed operand carries the X
// destination fields: mode[2:0] (0 none, 1 fiber, 2 dual, 3 hand,
// 4 spec, 5 fiber+spec), hand/spec[8:3], dst lane[12:9],
// dst-lane-valid[13].
constexpr int64_t xDst(int Mode, int Hand, int Lane, bool LaneValid) {
  return Mode | (Hand << 3) | (Lane << 9) | (LaneValid ? 1 << 13 : 0);
}
inline int64_t packDst(int Mode, int Payload) {
  if (expEnabled()) {
    static const int XMode[] = {1, 2, 3, 4};
    return xDst(XMode[Mode & 3], Payload, 0, false);
  }
  return (Mode << 4) | Payload;
}
inline int64_t dstFiber() { return packDst(0, 0); }
inline int64_t dstSpecSP() { return packDst(3, 1); }
// X destination field extraction (experimental packing only).
constexpr int xDstMode(int64_t D) { return int(D) & 7; }
constexpr int xDstHand(int64_t D) { return (int(D) >> 3) & 63; }
constexpr int xDstLane(int64_t D) { return (int(D) >> 9) & 15; }
constexpr bool xDstLaneValid(int64_t D) { return D & (1 << 13); }
// Absolute placement ("colour") packing: lane<<5|fiber in the current
// encoding (32 fibers), lane<<6|fiber in experimental mode (64).
inline int colourOf(int Lane, int Fiber) {
  return expEnabled() ? (Lane << 6) | Fiber : (Lane << 5) | Fiber;
}
inline int laneOfColour(int Colour) {
  return expEnabled() ? Colour >> 6 : Colour >> 5;
}
inline int fiberOfColour(int Colour) {
  return expEnabled() ? Colour & 63 : Colour & 31;
}
// Experimental placement operand tagging: 0..511 absolute colour,
// 512+delta delta placement, -1 fiber-less (cursor context). Only
// used where the X syntax names a placement the current form lacks
// (branches, call, sys-src) and for delta placements of absolute
// forms; compiler emission always names absolute colours.
constexpr int64_t placeTagDelta(int Delta) { return 512 + Delta; }
constexpr bool isDeltaTag(int64_t Tag) { return Tag >= 512; }
constexpr int deltaOfTag(int64_t Tag) { return int(Tag) - 512; }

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
        if (!IsAddi || Payload != 1 || Ops[2] != srcSp())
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
