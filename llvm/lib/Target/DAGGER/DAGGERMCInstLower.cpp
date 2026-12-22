//===-- DAGGERMCInstLower.cpp - DAGGER MCInst Lowering ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERMCInstLower.h"
#include "llvm/CodeGen/AsmPrinter.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineJumpTableInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

MCOperand DAGGERMCInstLower::lowerOperand(const MachineInstr *MI,
                                          unsigned OpIdx) const {
  const MachineOperand &MO = MI->getOperand(OpIdx);
  MCContext &Ctx = Printer.OutContext;
  switch (MO.getType()) {
  case MachineOperand::MO_Immediate:
    return MCOperand::createImm(MO.getImm());
  case MachineOperand::MO_MachineBasicBlock: {
    MCSymbol *Sym = MO.getMBB()->getSymbol();
    return MCOperand::createExpr(MCSymbolRefExpr::create(Sym, Ctx));
  }
  case MachineOperand::MO_GlobalAddress: {
    const GlobalValue *GV = MO.getGlobal();
    MCSymbol *Sym = Printer.getSymbol(GV);
    const MCExpr *Expr = MCSymbolRefExpr::create(Sym, Ctx);
    if (MO.getOffset())
      Expr = MCBinaryExpr::createAdd(
          Expr, MCConstantExpr::create(MO.getOffset(), Ctx), Ctx);
    return MCOperand::createExpr(Expr);
  }
  case MachineOperand::MO_ExternalSymbol: {
    MCSymbol *Sym = Ctx.getOrCreateSymbol(MO.getSymbolName());
    const MCExpr *Expr = MCSymbolRefExpr::create(Sym, Ctx);
    if (MO.getOffset())
      Expr = MCBinaryExpr::createAdd(
          Expr, MCConstantExpr::create(MO.getOffset(), Ctx), Ctx);
    return MCOperand::createExpr(Expr);
  }
  case MachineOperand::MO_MCSymbol:
    return MCOperand::createExpr(
        MCSymbolRefExpr::create(MO.getMCSymbol(), Ctx));
  case MachineOperand::MO_JumpTableIndex: {
    MCSymbol *Sym = Printer.GetJTISymbol(MO.getIndex());
    return MCOperand::createExpr(MCSymbolRefExpr::create(Sym, Ctx));
  }
  case MachineOperand::MO_ConstantPoolIndex: {
    MCSymbol *Sym = Printer.GetCPISymbol(MO.getIndex());
    return MCOperand::createExpr(MCSymbolRefExpr::create(Sym, Ctx));
  }
  case MachineOperand::MO_BlockAddress: {
    MCSymbol *Sym = Printer.GetBlockAddressSymbol(MO.getBlockAddress());
    const MCExpr *Expr = MCSymbolRefExpr::create(Sym, Ctx);
    if (MO.getOffset())
      Expr = MCBinaryExpr::createAdd(
          Expr, MCConstantExpr::create(MO.getOffset(), Ctx), Ctx);
    return MCOperand::createExpr(Expr);
  }
  default:
    llvm_unreachable("DAGGER: unexpected MachineOperand in MCInstLower");
  }
}

void DAGGERMCInstLower::lower(const MachineInstr *MI, MCInst &OutMI) const {
  OutMI.setOpcode(MI->getOpcode());
  for (unsigned I = 0, E = MI->getNumOperands(); I != E; ++I) {
    const MachineOperand &MO = MI->getOperand(I);
    if (MO.isReg() && MO.isImplicit())
      continue;
    OutMI.addOperand(lowerOperand(MI, I));
  }
}
