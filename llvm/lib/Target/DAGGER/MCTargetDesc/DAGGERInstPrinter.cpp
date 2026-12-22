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
  if (S == SrcZero) { O << "zero"; return; }
  if (S == SrcFib) { O << "fib"; return; }
  if (S == SrcSp) { O << "sp"; return; }
  if (S == SrcLr) { O << "lr"; return; }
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
