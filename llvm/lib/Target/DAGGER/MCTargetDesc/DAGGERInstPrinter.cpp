//===-- DAGGERInstPrinter.cpp - DAGGER MCInst printing --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Assembly syntax (isa-encoding.md section 8.2, extended where it was
// silent; choices recorded in docs/design/llvm-backend.md of the dagger
// repo):
//   placement prefix  @+<delta> (omitted when 0) / @<lane>.<fiber>
//   source            h<hand>.<dist> | L<lane>.<dist> | zero|fib|sp|lr
//   short source      s<hand>.<dist>
//   destination       omitted = FIBER, &h<n> = DUAL, >h<n> = HAND
//   descriptors       ldop[.x].<size>.<kind>.<mode> [fields]
//                     stop[.x].<size> [fields]
// Printed form re-assembles to the same encoding.
//===----------------------------------------------------------------------===//

#include "DAGGERInstPrinter.h"
#include "DAGGEREncoding.h"
#include "DAGGERExpEncoding.h"
#include "llvm/ADT/Twine.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace llvm::dagger;

void DAGGERInstPrinter::printRegName(raw_ostream &O, MCRegister Reg) {
  O << "dummy";
}

std::pair<const char *, uint64_t>
DAGGERInstPrinter::getMnemonic(const MCInst &MI) const {
  if (expEnabled())
    if (const char *M = xMnemonic(MI.getOpcode()))
      return {M, 0};
  const Form *F = formForOpcode(MI.getOpcode());
  return {F ? F->Mnemonic : "<unknown>", 0};
}

namespace {

int64_t imm(const MCInst *MI, unsigned I) {
  return I < MI->getNumOperands() && MI->getOperand(I).isImm()
             ? MI->getOperand(I).getImm()
             : 0;
}

void printSrc(raw_ostream &O, int64_t S) {
  if (S == srcZero()) { O << "zero"; return; }
  if (S == srcFib()) { O << "fib"; return; }
  if (S == srcSp()) { O << "sp"; return; }
  if (S == srcLr()) { O << "lr"; return; }
  bool Remote = S & (1 << 9);
  int Field = (S >> 5) & 0xF, Dist = S & 0x1F;
  O << (Remote ? "L" : "h") << Field << "." << Dist;
}

void printShort(raw_ostream &O, int64_t S) {
  O << "s" << ((S >> 3) & 0xF) << "." << (S & 7);
}

// Returns true if a destination token was printed (needs comma after).
bool printDst(raw_ostream &O, int64_t D) {
  int Mode = (D >> 4) & 3, Payload = D & 0xF;
  if (Mode == 1) { O << "&h" << Payload; return true; }
  if (Mode == 2) { O << ">h" << Payload; return true; }
  return false; // FIBER (SPEC prints as addsp, handled by caller)
}

// Placement is the first operand: "add @+1, ..." / "li @0.0, ...".
// printDelta/printAbs emit the placement plus trailing comma-space;
// callers print mnemonic + space first. Delta 0 is omitted.
void printDelta(raw_ostream &O, int64_t D) {
  if (D != 0)
    O << "@+" << D << ", ";
}

void printAbs(raw_ostream &O, int64_t A) {
  O << "@" << ((A >> 5) & 7) << "." << (A & 0x1F) << ", ";
}

const char *rmName(int64_t Rm) {
  switch (Rm) {
  case 0: return ".rne";
  case 1: return ".rtz";
  case 2: return ".rdn";
  case 3: return ".rup";
  case 4: return ".rmm";
  default: return ""; // 7 = dyn, the default
  }
}

const char *sizeName(int64_t S) {
  static const char *Names[] = {"b", "h", "w", "d"};
  return Names[S & 3];
}
const char *kindName(int64_t K) {
  static const char *Names[] = {"se", "ze", "fp", "pf"};
  return Names[K & 3];
}
const char *modeName(int64_t M) {
  static const char *Names[] = {"none", "unknown", "guaranteed", "chained"};
  return Names[M & 3];
}

// Bracketed descriptor fields; prints " [a=1, b]" or nothing.
struct Bracket {
  raw_ostream &O;
  bool First = true;
  explicit Bracket(raw_ostream &O) : O(O) {}
  void add(StringRef S) {
    O << (First ? " [" : ", ") << S;
    First = false;
  }
  void addKV(StringRef K, int64_t V) {
    O << (First ? " [" : ", ") << K << "=" << V;
    First = false;
  }
  void done() {
    if (!First)
      O << "]";
  }
};

} // namespace

void DAGGERInstPrinter::printInst(const MCInst *MI, uint64_t Address,
                                  StringRef Annot,
                                  const MCSubtargetInfo &STI,
                                  raw_ostream &O) {
  if (expEnabled()) {
    printInstExp(MI, Annot, O);
    return;
  }
  const Form *F = formForOpcode(MI->getOpcode());
  if (!F) {
    O << "<unknown>";
    return;
  }
  auto printExprOp = [&](unsigned I) {
    const MCOperand &MO = MI->getOperand(I);
    if (MO.isExpr())
      MAI.printExpr(O, *MO.getExpr());
    else
      O << MO.getImm();
  };
  // SPEC destination only occurs as addsp (section 7.2).
  if ((F->Syn == Syntax::RI32 || F->Syn == Syntax::RI48) &&
      ((imm(MI, 1) >> 4) & 3) == 3) {
    if (F->Syn == Syntax::RI32) {
      O << "addsp ";
      printDelta(O, imm(MI, 0));
      O << imm(MI, 3);
    } else {
      O << "addsp.48 ";
      printAbs(O, imm(MI, 0));
      O << imm(MI, 3);
    }
    printAnnotation(O, Annot);
    return;
  }

  switch (F->Syn) {
  case Syntax::Setf:
    O << "setf " << ((imm(MI, 0) >> 5) & 7) << "." << (imm(MI, 0) & 0x1F);
    break;
  case Syntax::Pad:
    O << "pad h" << imm(MI, 0) << ", " << imm(MI, 1);
    break;
  case Syntax::Ldop16:
  case Syntax::LdopX: {
    O << "ldop" << (F->Syn == Syntax::LdopX ? ".x" : "") << "."
      << sizeName(imm(MI, 0)) << "." << kindName(imm(MI, 3)) << "."
      << modeName(imm(MI, 1));
    Bracket B(O);
    if (imm(MI, 2))
      B.addKV("stream", imm(MI, 2));
    if (F->Syn == Syntax::LdopX) {
      if (imm(MI, 1) == 2 && imm(MI, 4))
        B.addKV("dep", imm(MI, 4));
      if (imm(MI, 1) == 3 && imm(MI, 4))
        B.addKV("class", imm(MI, 4) & 0xF);
      if (imm(MI, 5)) {
        B.add("reuse");
        if (imm(MI, 6))
          B.addKV("off", imm(MI, 6));
      }
    }
    B.done();
    break;
  }
  case Syntax::Stop16:
  case Syntax::StopX: {
    O << "stop" << (F->Syn == Syntax::StopX ? ".x" : "") << "."
      << sizeName(imm(MI, 0));
    Bracket B(O);
    int64_t Class = F->Syn == Syntax::Stop16 ? imm(MI, 2) : imm(MI, 1);
    int64_t Link = F->Syn == Syntax::Stop16 ? imm(MI, 1) : imm(MI, 2);
    if (Class)
      B.addKV("class", Class);
    if (Link)
      B.addKV("link", Link);
    if (F->Syn == Syntax::StopX && imm(MI, 3)) {
      B.add("reuse");
      if (imm(MI, 4))
        B.addKV("off", imm(MI, 4));
    }
    B.done();
    break;
  }
  case Syntax::Chain:
    O << F->Mnemonic << " ";
    printDelta(O, imm(MI, 0));
    O << imm(MI, 1);
    break;
  case Syntax::Brs:
    O << F->Mnemonic << " ";
    printDelta(O, imm(MI, 0));
    printExprOp(1);
    break;
  case Syntax::TapS:
    O << "tap.s ";
    printDelta(O, imm(MI, 0));
    O << "h" << imm(MI, 1);
    break;
  case Syntax::Rdspec:
    O << F->Mnemonic;
    if (imm(MI, 0) != 0)
      O << " @+" << imm(MI, 0);
    break;
  case Syntax::SysNone:
    O << F->Mnemonic;
    if (F->Size == 4)
      O << ".32";
    else if (F->Size == 8)
      O << ".64";
    break;
  case Syntax::PushPop: {
    int64_t N = imm(MI, 0) - F->Aux;
    O << F->Mnemonic << (F->Size == 4 ? ".32 " : " ") << N;
    break;
  }
  case Syntax::RR32:
    O << F->Mnemonic << " ";
    printDelta(O, imm(MI, 0));
    if (printDst(O, imm(MI, 1)))
      O << ", ";
    printSrc(O, imm(MI, 2));
    O << ", ";
    printShort(O, imm(MI, 3));
    break;
  case Syntax::RI32:
    O << F->Mnemonic << " ";
    printDelta(O, imm(MI, 0));
    if (printDst(O, imm(MI, 1)))
      O << ", ";
    printSrc(O, imm(MI, 2));
    O << ", " << imm(MI, 3);
    break;
  case Syntax::Br32:
    O << F->Mnemonic << " ";
    printSrc(O, imm(MI, 0));
    O << ", ";
    printExprOp(1);
    break;
  case Syntax::Call32:
    O << "call ";
    printExprOp(0);
    break;
  case Syntax::Fence:
    O << "fence";
    break;
  case Syntax::RR48:
    O << F->Mnemonic << " ";
    printAbs(O, imm(MI, 0));
    if (printDst(O, imm(MI, 1)))
      O << ", ";
    printSrc(O, imm(MI, 2));
    O << ", ";
    printSrc(O, imm(MI, 3));
    break;
  case Syntax::RI48:
    O << F->Mnemonic << " ";
    printAbs(O, imm(MI, 0));
    if (printDst(O, imm(MI, 1)))
      O << ", ";
    printSrc(O, imm(MI, 2));
    O << ", " << imm(MI, 3);
    break;
  case Syntax::FPArith:
  case Syntax::FPArith1:
  case Syntax::FPChain:
    O << F->Mnemonic << rmName(imm(MI, 4)) << " ";
    printAbs(O, imm(MI, 0));
    if (printDst(O, imm(MI, 1)))
      O << ", ";
    printSrc(O, imm(MI, 2));
    if (F->Syn != Syntax::FPArith1) {
      O << ", ";
      printSrc(O, imm(MI, 3));
    }
    break;
  case Syntax::FPMisc:
  case Syntax::FPMisc1:
    O << F->Mnemonic << " ";
    printAbs(O, imm(MI, 0));
    if (printDst(O, imm(MI, 1)))
      O << ", ";
    printSrc(O, imm(MI, 2));
    if (F->Syn == Syntax::FPMisc) {
      O << ", ";
      printSrc(O, imm(MI, 3));
    }
    break;
  case Syntax::RR3:
    O << F->Mnemonic << " ";
    printDelta(O, imm(MI, 0));
    if (printDst(O, imm(MI, 1)))
      O << ", ";
    printSrc(O, imm(MI, 2));
    O << ", ";
    printSrc(O, imm(MI, 3));
    O << ", ";
    printSrc(O, imm(MI, 4));
    break;
  case Syntax::BrCmp:
    O << F->Mnemonic << " ";
    printDelta(O, imm(MI, 0));
    printSrc(O, imm(MI, 1));
    O << ", ";
    printSrc(O, imm(MI, 2));
    O << ", ";
    printExprOp(3);
    break;
  case Syntax::Jmp48:
    O << F->Mnemonic << " ";
    printSrc(O, imm(MI, 0));
    O << ", ";
    printExprOp(1);
    break;
  case Syntax::Li:
    O << "li." << (F->Size == 6 ? "48 " : "64 ");
    printAbs(O, imm(MI, 0));
    if (printDst(O, imm(MI, 1)))
      O << ", ";
    printExprOp(2);
    break;
  case Syntax::Pfconf: {
    O << "pfconf ";
    printAbs(O, imm(MI, 0));
    O << imm(MI, 1) << ", ";
    printSrc(O, imm(MI, 2));
    O << ", form=" << imm(MI, 3) << ", stride=" << imm(MI, 4);
    int64_t Count = imm(MI, 5);
    if (imm(MI, 3) == 1)
      O << ", rows=" << (((Count >> 6) & 0x3F) + 1)
        << ", rowlen=" << ((Count & 0x3F) + 1);
    else
      O << ", count=" << (Count + 1);
    if (imm(MI, 6))
      O << ", intent=rfo";
    break;
  }
  case Syntax::CallX:
    O << F->Mnemonic << " ";
    printAbs(O, imm(MI, 0));
    printSrc(O, imm(MI, 1));
    O << ", ";
    printExprOp(2);
    break;
  case Syntax::SysSrc:
    O << F->Mnemonic << " ";
    printSrc(O, imm(MI, 0));
    break;
  case Syntax::Rdcsr: {
    O << "rdcsr ";
    printAbs(O, imm(MI, 0));
    if (const CsrInfo *C = csrByAddr(imm(MI, 1)))
      O << C->Name;
    else
      O << imm(MI, 1);
    break;
  }
  case Syntax::Wrcsr: {
    O << "wrcsr ";
    printAbs(O, imm(MI, 0));
    if (const CsrInfo *C = csrByAddr(imm(MI, 1)))
      O << C->Name;
    else
      O << imm(MI, 1);
    O << ", ";
    printSrc(O, imm(MI, 2));
    break;
  }
  case Syntax::Ldesc: {
    O << "ldesc ";
    printAbs(O, imm(MI, 0));
    printSrc(O, imm(MI, 1));
    O << ", " << (imm(MI, 2) + 1);
    // Templates ride as extra operands when disassembled.
    for (unsigned I = 3; I < MI->getNumOperands(); ++I) {
      uint64_t T = static_cast<uint64_t>(imm(MI, I));
      O << "\n\t.pfdesc ";
      if (!(T & 1)) {
        if (T == 0)
          O << "valid=0";
        else
          O << "raw=0x" << Twine::utohexstr(T);
        continue;
      }
      int64_t Off = static_cast<int32_t>(T >> 32);
      int64_t Count = (T >> 20) & 0xFFF;
      int64_t Stride = static_cast<int16_t>((T >> 4) & 0xFFFF);
      int64_t Form = (T >> 2) & 3;
      O << "form=" << Form << ", stride=" << Stride;
      if (Form == 1)
        O << ", rows=" << (((Count >> 6) & 0x3F) + 1)
          << ", rowlen=" << ((Count & 0x3F) + 1);
      else
        O << ", count=" << (Count + 1);
      O << ", off=" << Off;
      if (T & 2)
        O << ", intent=rfo";
    }
    break;
  }
  }
  printAnnotation(O, Annot);
}


//===----------------------------------------------------------------------===//
// Experimental 128-bit syntax (docs/design/experimental-encoding.md):
//   x.add @<lane>.<fiber>, &h<hand>[@<lane>], r<lane>.<hand>.<dist>, ...
//   placement   @<lane>.<fiber> | @+<delta> | omitted (fiber-less)
//   source      r<lane>.<hand>.<dist> | res<dist> | f<lane>.<fiber> |
//               lr|sp|fib|zero|tls|lane|pc|cursor
//   destination omitted = fiber, none, &h<n>[@<lane>] dual,
//               >h<n>[@<lane>] hand, >lr|>sp|>fib|>tls spec,
//               &lr|&sp|&fib|&tls fiber+spec
// Printed form re-assembles to the same encoding under -dagger-exp.
//===----------------------------------------------------------------------===//

namespace {

void printXSrc(raw_ostream &O, int64_t S) {
  int Kind = int(S) & 3;
  int Lane = (int(S) >> 2) & 15;
  int Hand = (int(S) >> 6) & 63;
  int Dist = int(S >> 12) & 0xFF;
  switch (Kind) {
  case 0:
    O << "r" << Lane << "." << Hand << "." << Dist;
    break;
  case 1:
    O << "res" << Dist;
    break;
  case 2: {
    static const char *Names[] = {"lr", "sp", "fib", "zero",
                                  "tls", "lane", "pc", "cursor"};
    O << (Dist <= 7 ? Names[Dist] : "zero");
    break;
  }
  default:
    O << "f" << Lane << "." << Dist;
    break;
  }
}

const char *specName(int Hand) {
  switch (Hand) {
  case 0: return "lr";
  case 1: return "sp";
  case 2: return "fib";
  case 4: return "tls";
  default: return "sp";
  }
}

// Returns true if a destination token was printed.
bool printXDst(raw_ostream &O, int64_t D) {
  int Mode = xDstMode(D), Hand = xDstHand(D);
  switch (Mode) {
  case 0:
    O << "none";
    return true;
  case 1:
    return false;
  case 2:
  case 3:
    O << (Mode == 2 ? "&h" : ">h") << Hand;
    if (xDstLaneValid(D))
      O << "@" << xDstLane(D);
    return true;
  case 4:
    O << ">" << specName(Hand);
    return true;
  default:
    O << "&" << specName(Hand);
    return true;
  }
}

struct XOps {
  raw_ostream &O;
  bool First = true;
  explicit XOps(raw_ostream &O) : O(O) {}
  void sep() {
    O << (First ? " " : ", ");
    First = false;
  }
  void tag(int64_t T) {
    if (T < 0)
      return;
    sep();
    if (isDeltaTag(T))
      O << "@+" << deltaOfTag(T);
    else
      O << "@" << laneOfColour(int(T)) << "." << fiberOfColour(int(T));
  }
  void dst(int64_t D) {
    // Peek: fiber destination prints nothing and takes no separator.
    if (xDstMode(D) == 1)
      return;
    sep();
    printXDst(O, D);
  }
  void src(int64_t S) {
    sep();
    printXSrc(O, S);
  }
  void num(int64_t V) {
    sep();
    O << V;
  }
};

} // namespace

void DAGGERInstPrinter::printInstExp(const MCInst *MI, StringRef Annot,
                                     raw_ostream &O) {
  unsigned Op = MI->getOpcode();
  const Form *F = formForOpcode(Op);
  Syntax Syn = F ? F->Syn : Syntax::RR48;
  unsigned N = MI->getNumOperands();
  auto printExprOp = [&](XOps &Ops, unsigned I) {
    Ops.sep();
    const MCOperand &MO = MI->getOperand(I);
    if (MO.isExpr())
      MAI.printExpr(O, *MO.getExpr());
    else
      O << MO.getImm();
  };
  auto printTargetOp = [&](XOps &Ops, unsigned I) {
    Ops.sep();
    const MCOperand &MO = MI->getOperand(I);
    if (MO.isExpr())
      MAI.printExpr(O, *MO.getExpr());
    else if (MO.getImm() >= 0)
      O << ".+" << MO.getImm(); // compiler skip offset, in bytes
    else
      O << ".-" << -MO.getImm();
  };

  if (Op == DAGGER::X_MADD || Op == DAGGER::X_CALLN) {
    O << xMnemonic(Op);
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    if (Op == DAGGER::X_MADD) {
      Ops.dst(imm(MI, 1));
      Ops.src(imm(MI, 2));
      Ops.src(imm(MI, 3));
      Ops.src(imm(MI, 4));
    } else {
      printTargetOp(Ops, 1);
    }
    if (!Ops.First)
      O << "";
    printAnnotation(O, Annot);
    return;
  }

  switch (Syn) {
  case Syntax::Setf:
    O << "x.setf " << laneOfColour(int(imm(MI, 0))) << "."
      << fiberOfColour(int(imm(MI, 0)));
    break;
  case Syntax::Pad:
    O << "x.pad " << (imm(MI, 0) >> 6) << ", h" << (imm(MI, 0) & 63)
      << ", " << imm(MI, 1);
    break;
  case Syntax::Ldop16:
  case Syntax::LdopX: {
    O << "x.ldop." << sizeName(imm(MI, 0)) << "." << kindName(imm(MI, 3))
      << "." << modeName(imm(MI, 1));
    Bracket B(O);
    if (imm(MI, 2))
      B.addKV("stream", imm(MI, 2));
    if (Syn == Syntax::LdopX) {
      if (imm(MI, 1) == 2 && imm(MI, 4))
        B.addKV("dep", imm(MI, 4));
      if (imm(MI, 1) == 3 && imm(MI, 4))
        B.addKV("class", imm(MI, 4));
      if (imm(MI, 5)) {
        B.add("reuse");
        if (imm(MI, 6))
          B.addKV("off", imm(MI, 6));
      }
    }
    B.done();
    break;
  }
  case Syntax::Stop16:
  case Syntax::StopX: {
    O << "x.stop." << sizeName(imm(MI, 0));
    Bracket B(O);
    int64_t Class = Syn == Syntax::Stop16 ? imm(MI, 2) : imm(MI, 1);
    int64_t Link = Syn == Syntax::Stop16 ? imm(MI, 1) : imm(MI, 2);
    if (Class)
      B.addKV("class", Class);
    if (Link)
      B.addKV("link", Link);
    if (Syn == Syntax::StopX && imm(MI, 3)) {
      B.add("reuse");
      if (imm(MI, 4))
        B.addKV("off", imm(MI, 4));
    }
    B.done();
    break;
  }
  case Syntax::Chain: {
    O << xMnemonic(Op);
    XOps Ops(O);
    if (N >= 3) {
      Ops.tag(imm(MI, 0));
      Ops.dst(imm(MI, 1));
      Ops.num(imm(MI, 2));
    } else {
      Ops.tag(placeTagDelta(int(imm(MI, 0))));
      Ops.num(imm(MI, 1));
    }
    break;
  }
  case Syntax::Brs: {
    O << xMnemonic(Op);
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    printTargetOp(Ops, 1);
    break;
  }
  case Syntax::TapS: {
    O << "x.tap";
    XOps Ops(O);
    if (N >= 3) {
      Ops.tag(imm(MI, 0));
      Ops.dst(imm(MI, 1));
      Ops.src(imm(MI, 2));
    } else {
      Ops.tag(placeTagDelta(int(imm(MI, 0))));
      Ops.dst(packDst(1, int(imm(MI, 1))));
      Ops.src(srcFib());
    }
    break;
  }
  case Syntax::Rdspec: {
    O << xMnemonic(Op);
    XOps Ops(O);
    if (N >= 2) {
      Ops.tag(imm(MI, 0));
      Ops.dst(imm(MI, 1));
    } else {
      Ops.tag(placeTagDelta(int(imm(MI, 0))));
    }
    break;
  }
  case Syntax::SysNone:
  case Syntax::Fence: {
    O << xMnemonic(Op);
    if (N >= 1 && imm(MI, 0) >= 0) {
      XOps Ops(O);
      Ops.tag(imm(MI, 0));
    }
    break;
  }
  case Syntax::PushPop:
    O << xMnemonic(Op) << " " << (imm(MI, 0) - F->Aux);
    break;
  case Syntax::RR32:
  case Syntax::RI32: {
    O << xMnemonic(Op);
    XOps Ops(O);
    Ops.tag(placeTagDelta(int(imm(MI, 0))));
    Ops.dst(imm(MI, 1));
    Ops.src(imm(MI, 2));
    if (Syn == Syntax::RR32)
      Ops.src(imm(MI, 3));
    else
      Ops.num(imm(MI, 3));
    break;
  }
  case Syntax::Br32: {
    O << xMnemonic(Op);
    XOps Ops(O);
    if (N >= 3) {
      Ops.tag(imm(MI, 0));
      Ops.src(imm(MI, 1));
      printTargetOp(Ops, 2);
    } else {
      Ops.src(imm(MI, 0));
      printTargetOp(Ops, 1);
    }
    break;
  }
  case Syntax::Call32: {
    O << "x.call";
    XOps Ops(O);
    if (N >= 2) {
      Ops.tag(imm(MI, 0));
      printTargetOp(Ops, 1);
    } else {
      printTargetOp(Ops, 0);
    }
    break;
  }
  case Syntax::RR48:
  case Syntax::RI48:
  case Syntax::FPArith:
  case Syntax::FPArith1:
  case Syntax::FPChain:
  case Syntax::FPMisc:
  case Syntax::FPMisc1:
  case Syntax::RR3: {
    O << xMnemonic(Op);
    if (Syn == Syntax::FPArith || Syn == Syntax::FPArith1 ||
        Syn == Syntax::FPChain)
      O << rmName(imm(MI, 4));
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    Ops.dst(imm(MI, 1));
    Ops.src(imm(MI, 2));
    if (Syn == Syntax::RI48)
      Ops.num(imm(MI, 3));
    else if (Syn != Syntax::FPArith1 && Syn != Syntax::FPMisc1)
      Ops.src(imm(MI, 3));
    if (Syn == Syntax::RR3)
      Ops.src(imm(MI, 4));
    break;
  }
  case Syntax::BrCmp: {
    O << xMnemonic(Op);
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    Ops.src(imm(MI, 1));
    Ops.src(imm(MI, 2));
    printTargetOp(Ops, 3);
    break;
  }
  case Syntax::Jmp48: {
    O << xMnemonic(Op);
    XOps Ops(O);
    if (N >= 3) {
      Ops.tag(imm(MI, 0));
      Ops.src(imm(MI, 1));
      printExprOp(Ops, 2);
    } else {
      Ops.src(imm(MI, 0));
      printExprOp(Ops, 1);
    }
    break;
  }
  case Syntax::Li: {
    O << "x.li";
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    Ops.dst(imm(MI, 1));
    printExprOp(Ops, 2);
    break;
  }
  case Syntax::Pfconf: {
    O << "x.pfconf";
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    Ops.num(imm(MI, 1));
    Ops.src(imm(MI, 2));
    O << ", form=" << imm(MI, 3) << ", stride=" << imm(MI, 4);
    int64_t Count = imm(MI, 5);
    if (imm(MI, 3) == 1 && Count < 4096)
      O << ", rows=" << (((Count >> 6) & 0x3F) + 1)
        << ", rowlen=" << ((Count & 0x3F) + 1);
    else if (imm(MI, 3) == 1)
      O << ", countfield=" << Count;
    else
      O << ", count=" << (Count + 1);
    if (imm(MI, 6))
      O << ", intent=rfo";
    break;
  }
  case Syntax::CallX: {
    O << xMnemonic(Op);
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    Ops.src(imm(MI, 1));
    printExprOp(Ops, 2);
    break;
  }
  case Syntax::SysSrc: {
    O << xMnemonic(Op);
    XOps Ops(O);
    if (N >= 2) {
      Ops.tag(imm(MI, 0));
      Ops.src(imm(MI, 1));
    } else {
      Ops.src(imm(MI, 0));
    }
    break;
  }
  case Syntax::Rdcsr: {
    O << "x.rdcsr";
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    int64_t Csr = N >= 3 ? imm(MI, 2) : imm(MI, 1);
    if (N >= 3)
      Ops.dst(imm(MI, 1));
    Ops.sep();
    if (const CsrInfo *C = csrByAddr(Csr))
      O << C->Name;
    else
      O << Csr;
    break;
  }
  case Syntax::Wrcsr: {
    O << "x.wrcsr";
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    Ops.sep();
    if (const CsrInfo *C = csrByAddr(imm(MI, 1)))
      O << C->Name;
    else
      O << imm(MI, 1);
    Ops.src(imm(MI, 2));
    break;
  }
  case Syntax::Ldesc: {
    O << "x.ldesc";
    XOps Ops(O);
    Ops.tag(imm(MI, 0));
    Ops.src(imm(MI, 1));
    Ops.num(imm(MI, 2) + 1);
    for (unsigned I = 3; I < N; ++I) {
      uint64_t T = static_cast<uint64_t>(imm(MI, I));
      O << "\n\t.pfdesc ";
      if (!(T & 1)) {
        if (T == 0)
          O << "valid=0";
        else
          O << "raw=0x" << Twine::utohexstr(T);
        continue;
      }
      int64_t Off = static_cast<int32_t>(T >> 32);
      int64_t Count = (T >> 20) & 0xFFF;
      int64_t Stride = static_cast<int16_t>((T >> 4) & 0xFFFF);
      int64_t Form = (T >> 2) & 3;
      O << "form=" << Form << ", stride=" << Stride;
      if (Form == 1)
        O << ", rows=" << (((Count >> 6) & 0x3F) + 1)
          << ", rowlen=" << ((Count & 0x3F) + 1);
      else
        O << ", count=" << (Count + 1);
      O << ", off=" << Off;
      if (T & 2)
        O << ", intent=rfo";
    }
    break;
  }
  }
  printAnnotation(O, Annot);
}
