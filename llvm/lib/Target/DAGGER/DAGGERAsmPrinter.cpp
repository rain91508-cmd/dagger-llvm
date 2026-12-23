//===-- DAGGERAsmPrinter.cpp - DAGGER Assembly Printer ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERInstrBuilder.h"
#include "DAGGERMCInstLower.h"
#include "MCTargetDesc/DAGGERInstPrinter.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "TargetInfo/DAGGERTargetInfo.h"
#include "llvm/CodeGen/AsmPrinter.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"

using namespace llvm;

namespace {

class DAGGERAsmPrinter : public AsmPrinter {
  std::unique_ptr<DAGGERMCInstLower> MCInstLowering;

public:
  explicit DAGGERAsmPrinter(TargetMachine &TM,
                            std::unique_ptr<MCStreamer> Streamer)
      : AsmPrinter(TM, std::move(Streamer)) {}

  StringRef getPassName() const override { return "DAGGER Assembly Printer"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    MCInstLowering = std::make_unique<DAGGERMCInstLower>(*this);
    return AsmPrinter::runOnMachineFunction(MF);
  }

  void emitInstruction(const MachineInstr *MI) override {
    if (MI->getOpcode() == DAGGER::RET) {
      // Return pseudo: jump through LR (JMP48, target src = lr, offset 0).
      MCInst Inst;
      Inst.setOpcode(DAGGER::JMP48);
      Inst.addOperand(MCOperand::createImm(dagger::srcLr()));
      Inst.addOperand(MCOperand::createImm(0));
      EmitToStreamer(*OutStreamer, Inst);
      return;
    }
    MCInst Inst;
    MCInstLowering->lower(MI, Inst);
    EmitToStreamer(*OutStreamer, Inst);
  }

  bool PrintAsmOperand(const MachineInstr *MI, unsigned OpNo,
                       const char *ExtraCode, raw_ostream &OS) override {
    return AsmPrinter::PrintAsmOperand(MI, OpNo, ExtraCode, OS);
  }
};

} // namespace

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeDAGGERAsmPrinter() {
  RegisterAsmPrinter<DAGGERAsmPrinter> X(getTheDAGGERTarget());
}
