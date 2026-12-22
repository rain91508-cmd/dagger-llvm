//===-- DAGGERTargetMachine.cpp - DAGGER Target Machine -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Pass pipeline audit (ruling 34): descriptor/phase ordinal pairing and
// hand-distance binding are program-order facts, so no scheduling or
// reordering pass may run after selection. The default pipeline's
// MachineSSAOptimization (MachineLICM, MachineSinking, PeepholeOptimizer,
// MachineCSE, tail duplication, stack coloring), LocalStackSlotAllocation,
// register allocation (PHI elimination, coalescing, pre/post-RA
// scheduling), PostRAMachineSinking, ShrinkWrap, MachineLateOptimization
// (branch folding, tail duplication, copy propagation), ExpandPostRAPseudos,
// post-RA scheduler, and MachineBlockPlacement are all absent: this
// PassConfig replaces addMachinePasses wholesale with the Phase 4
// allocator (stage 4a: the scheduler, ruling D5) then PEI (prologue/
// epilogue insertion + frame pseudo expansion, both order-preserving).
// No second scheduling/reordering pass may run after the allocator.
// Selection itself is IRTranslator -> Legalizer -> RegBankSelect ->
// GlobalInstructionSelect with abort-on-failure (no SelectionDAG fallback:
// there is no DAG selector, and a silent fallback would be a miscompile).
//===----------------------------------------------------------------------===//

#include "DAGGERTargetMachine.h"
#include "DAGGERAlloc.h"
#include "DAGGERMachineFunctionInfo.h"
#include "TargetInfo/DAGGERTargetInfo.h"
#include "llvm/CodeGen/GlobalISel/IRTranslator.h"
#include "llvm/CodeGen/GlobalISel/InstructionSelect.h"
#include "llvm/CodeGen/GlobalISel/Legalizer.h"
#include "llvm/CodeGen/GlobalISel/RegBankSelect.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetLoweringObjectFileImpl.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"

using namespace llvm;

namespace {

class DAGGERPassConfig : public TargetPassConfig {
public:
  DAGGERPassConfig(DAGGERTargetMachine &TM, PassManagerBase &PM)
      : TargetPassConfig(TM, PM) {}

  bool addIRTranslator() override;
  bool addLegalizeMachineIR() override;
  bool addRegBankSelect() override;
  bool addGlobalInstructionSelect() override;
  bool addInstSelector() override { return false; }
  void addMachinePasses() override;
};

class DAGGERELFTargetObjectFile : public TargetLoweringObjectFileELF {
public:
  void Initialize(MCContext &Ctx, const TargetMachine &TM) override {
    TargetLoweringObjectFileELF::Initialize(Ctx, TM);
    InitializeELF(TM.Options.UseInitArray);
  }
};

} // namespace

bool DAGGERPassConfig::addIRTranslator() {
  addPass(new IRTranslator(getOptLevel()));
  return false;
}

bool DAGGERPassConfig::addLegalizeMachineIR() {
  addPass(new Legalizer());
  return false;
}

bool DAGGERPassConfig::addRegBankSelect() {
  addPass(new RegBankSelect());
  return false;
}

bool DAGGERPassConfig::addGlobalInstructionSelect() {
  addPass(new InstructionSelect(getOptLevel()));
  return false;
}

void DAGGERPassConfig::addMachinePasses() {
  // Phase 4 allocator (stage 4a) then PEI. See the pipeline audit at the
  // top of this file: every other default machine pass either reorders
  // instructions, rewrites branches, or allocates registers, all of which
  // break final-form templates. The allocator is the scheduler; no second
  // scheduling pass may run after it.
  addPass(createDAGGERAllocPass());
  addPass(createPrologEpilogInserterPass());
}

static Reloc::Model daggerRelocModel(std::optional<Reloc::Model> RM) {
  // No PIC/GOT model in the skeleton: absolute LI42 addressing (ruling 32
  // relocations). Position-independent code is a later phase.
  return RM.value_or(Reloc::Static);
}

static CodeModel::Model
daggerCodeModel(std::optional<CodeModel::Model> CM) {
  return CM.value_or(CodeModel::Small);
}

// Data layout ruling 39.
static const char *DAGGERDataLayout =
    "e-m:e-p:64:64-i64:64-i128:128-n64-S128";

DAGGERTargetMachine::DAGGERTargetMachine(const Target &T, const Triple &TT,
                                         StringRef CPU, StringRef FS,
                                         const TargetOptions &Options,
                                         std::optional<Reloc::Model> RM,
                                         std::optional<CodeModel::Model> CM,
                                         CodeGenOptLevel OL, bool JIT)
    : CodeGenTargetMachineImpl(T, DAGGERDataLayout, TT, CPU, FS, Options,
                               daggerRelocModel(RM),
                               daggerCodeModel(CM), OL),
      TLOF(std::make_unique<DAGGERELFTargetObjectFile>()),
      Subtarget(TT, CPU, FS, *this) {
  // GlobalISel always, abort loudly on unselected/unlegalized input.
  this->Options.EnableGlobalISel = true;
  this->Options.GlobalISelAbort = GlobalISelAbortMode::Enable;
  this->Options.EnableFastISel = false;
  initAsmInfo();
}

DAGGERTargetMachine::~DAGGERTargetMachine() = default;

const DAGGERSubtarget *
DAGGERTargetMachine::getSubtargetImpl(const Function &F) const {
  Attribute CPUAttr = F.getFnAttribute("target-cpu");
  Attribute FSAttr = F.getFnAttribute("target-features");
  std::string CPU = CPUAttr.isValid() ? CPUAttr.getValueAsString().str()
                                      : getTargetCPU().str();
  std::string FS = FSAttr.isValid() ? FSAttr.getValueAsString().str()
                                    : getTargetFeatureString().str();
  std::string Key = CPU + FS;
  auto &I = SubtargetMap[Key];
  if (!I)
    I = std::make_unique<DAGGERSubtarget>(getTargetTriple(), CPU, FS, *this);
  return I.get();
}

MachineFunctionInfo *DAGGERTargetMachine::createMachineFunctionInfo(
    BumpPtrAllocator &Allocator, const Function &F,
    const TargetSubtargetInfo *STI) const {
  return MachineFunctionInfo::create<DAGGERMachineFunctionInfo>(Allocator, F,
                                                                STI);
}

TargetPassConfig *DAGGERTargetMachine::createPassConfig(PassManagerBase &PM) {
  return new DAGGERPassConfig(*this, PM);
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeDAGGERTarget() {
  RegisterTargetMachine<DAGGERTargetMachine> X(getTheDAGGERTarget());
}
