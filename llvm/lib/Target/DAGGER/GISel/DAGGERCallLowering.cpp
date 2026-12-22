//===-- DAGGERCallLowering.cpp - DAGGER Call Lowering -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// ABI v1 slot assignment (ruling 36). Aggregates pack into slots by byte
// offset (little-endian); byval aggregates up to 16 bytes travel in slots,
// larger by pointer to a caller copy; sret is slot 0. This class emits
// only pseudos; the selector owns the templates and mailbox discipline.
//===----------------------------------------------------------------------===//

#include "DAGGERCallLowering.h"
#include "DAGGERRegisterBankInfo.h"
#include "../DAGGERISelLowering.h"
#include "../DAGGERMachineFunctionInfo.h"
#include "../MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/CodeGen/FunctionLoweringInfo.h"
#include "llvm/CodeGen/GlobalISel/MachineIRBuilder.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"

using namespace llvm;

namespace {

// One chunk of a value packed into one ABI slot. Variadic pseudo operand
// group: (Reg, ByteOffInSlot, WidthBits, Kind, RegSlotAddend).
struct Part {
  Register Reg;
  unsigned ByteOffInSlot = 0;
  unsigned WidthBits = 64;
  // 0 integer, 1 float32, 2 raw, 3 zero-extend (single part), 4 sign-extend
  // (single part; canonical slot form already sign-extended).
  int Kind = 2;
  unsigned RegSlotAddend = 0;
};

struct SlotAction {
  unsigned Slot = 0;
  int ArgIdx = -1; // original argument index (attack 3 identity)
  SmallVector<Part, 4> Parts;
  // Byval transport instead of Parts: copy bytes [ByValOff, +ByValSize).
  bool IsByVal = false;
  Register ByValPtr; // publish: source pointer vreg
  int ByValFI = -1;  // capture: frame copy object
  unsigned ByValOff = 0;
  unsigned ByValSize = 0;
};

bool isSupportedType(Type *Ty) {
  if (Ty->isVectorTy() || Ty->isScalableTy())
    return false;
  if (auto *ST = dyn_cast<StructType>(Ty))
    return all_of(ST->elements(), isSupportedType);
  if (auto *AT = dyn_cast<ArrayType>(Ty))
    return isSupportedType(AT->getElementType());
  return Ty->isIntegerTy() || Ty->isFloatTy() || Ty->isDoubleTy() ||
         Ty->isPointerTy() || Ty->isVoidTy();
}

int partKind(Type *Ty, const ISD::ArgFlagsTy &Flags) {
  if (Ty->isFloatTy())
    return 1;
  if (Ty->isDoubleTy() || Ty->isPointerTy())
    return 2;
  unsigned W = Ty->getIntegerBitWidth();
  if (W >= 64)
    return 2;
  if (Flags.isZExt())
    return 3;
  return 4; // sign-extend / unspecified: canonical slot form
}

} // namespace

DAGGERCallLowering::DAGGERCallLowering(const DAGGERTargetLowering &TLI)
    : CallLowering(&TLI) {}

bool DAGGERCallLowering::canLowerReturn(MachineFunction &MF,
                                        CallingConv::ID CallConv,
                                        SmallVectorImpl<BaseArgInfo> &Outs,
                                        bool IsVarArg) const {
  if (CallConv != CallingConv::C && CallConv != CallingConv::Fast)
    return false;
  const DataLayout &DL = MF.getDataLayout();
  // Simulate aggregate packing with natural alignment (parts arrive split,
  // without offsets; packed structs may demote to sret conservatively).
  uint64_t Offset = 0;
  for (const BaseArgInfo &Out : Outs) {
    if (!isSupportedType(Out.Ty))
      return false;
    if (Out.Flags[0].isSRet())
      continue;
    Offset = alignTo(Offset, DL.getABITypeAlign(Out.Ty));
    Offset += DL.getTypeAllocSize(Out.Ty);
  }
  return Offset <= 16;
}

// Assign ABI slots to Args. Capture=true for formal arguments / call
// returns (byval materializes a frame copy); false for call arguments /
// function returns (byval reads through the pointer). Returns false on
// unsupported shapes (diagnostic via GISel abort).
static bool assignSlots(const DAGGERCallLowering &CL, MachineIRBuilder &B,
                        ArrayRef<CallLowering::ArgInfo> Args, bool Capture,
                        CallingConv::ID CC,
                        SmallVectorImpl<SlotAction> &Actions,
                        unsigned &TotalSlots, Register &SRetReg) {
  MachineFunction &MF = B.getMF();
  const DataLayout &DL = MF.getDataLayout();
  unsigned NextSlot = 0;

  for (const CallLowering::ArgInfo &Arg : Args) {
    if (Arg.Ty->isVoidTy() || Arg.Regs.empty())
      continue;
    if (!isSupportedType(Arg.Ty))
      return false;
    const ISD::ArgFlagsTy &Flags = Arg.Flags[0];
    if (Flags.isInAlloca() || Flags.isPreallocated() || Flags.isByRef() ||
        Flags.isSwiftSelf() || Flags.isSwiftAsync() || Flags.isNest() ||
        Flags.isInReg())
      return false;

    if (Flags.isSRet()) {
      SlotAction A;
      A.ArgIdx = int(Arg.OrigArgIndex);
      A.Slot = NextSlot++;
      A.Parts.push_back({Arg.Regs[0], 0, 64, 2, 0});
      Actions.push_back(A);
      SRetReg = Arg.Regs[0];
      continue;
    }

    if (Flags.isByVal()) {
      uint64_t Size = Flags.getByValSize();
      if (Size > 16) {
        // Pointer to caller-made copy takes one slot.
        SlotAction A;
        A.ArgIdx = int(Arg.OrigArgIndex);
        A.Slot = NextSlot++;
        A.Parts.push_back({Arg.Regs[0], 0, 64, 2, 0});
        Actions.push_back(A);
        continue;
      }
      int CopyFI = -1;
      if (Capture) {
        Align A = Flags.getNonZeroByValAlign();
        CopyFI = MF.getFrameInfo().CreateStackObject(Size, A, false);
        // The formal argument value is the address of the copy.
        B.buildFrameIndex(Arg.Regs[0], CopyFI);
      }
      unsigned NumSlots = (Size + 7) / 8;
      for (unsigned I = 0; I < NumSlots; ++I) {
        SlotAction A;
        A.ArgIdx = int(Arg.OrigArgIndex);
        A.Slot = NextSlot++;
        A.IsByVal = true;
        A.ByValPtr = Arg.Regs[0];
        A.ByValFI = CopyFI;
        A.ByValOff = I * 8;
        A.ByValSize = std::min<uint64_t>(8, Size - I * 8);
        Actions.push_back(A);
      }
      continue;
    }

    uint64_t AllocSize = DL.getTypeAllocSize(Arg.Ty);
    if (AllocSize > 16)
      return false; // aggregate by value over 16B: byval/sret territory

    SmallVector<CallLowering::ArgInfo, 4> Split;
    SmallVector<TypeSize, 4> Offsets;
    CL.splitToValueTypes(Arg, Split, DL, CC, &Offsets);
    unsigned BaseSlot = NextSlot;
    unsigned NumSlots = std::max<uint64_t>(1, (AllocSize + 7) / 8);
    if (AllocSize == 0)
      NumSlots = 0;
    SmallVector<SlotAction, 2> Local(NumSlots);
    for (unsigned I = 0; I < NumSlots; ++I) {
      Local[I].Slot = BaseSlot + I;
      Local[I].ArgIdx = int(Arg.OrigArgIndex);
    }

    for (unsigned I = 0, E = Split.size(); I < E; ++I) {
      Type *PartTy = Split[I].Ty;
      Register Reg = Split[I].Regs[0];
      uint64_t ByteOff = Offsets[I].getFixedValue();
      unsigned Width = PartTy->isPointerTy()
                           ? 64
                           : DL.getTypeSizeInBits(PartTy).getFixedValue();
      int Kind = partKind(PartTy, Split[I].Flags[0]);
      // Decompose into chunks that fit one slot and one 64-bit half of
      // the vreg home slot (i128/i96 parts span two slots).
      unsigned Done = 0;
      while (Done < Width) {
        uint64_t ChunkByteOff = ByteOff + Done / 8;
        unsigned SlotIdx = ChunkByteOff / 8;
        unsigned InSlot = ChunkByteOff % 8;
        unsigned Chunk = std::min({Width - Done, 64 - InSlot * 8,
                                   64 - (Done % 64)});
        Part P;
        P.Reg = Reg;
        P.ByteOffInSlot = InSlot;
        P.WidthBits = Chunk;
        P.Kind = (Done == 0 && Chunk == Width) ? Kind : 0;
        P.RegSlotAddend = (Done / 64) * 8;
        Local[SlotIdx].Parts.push_back(P);
        Done += Chunk;
      }
    }
    // Extension kinds 3/4 only apply when the part is alone in its slot;
    // packed parts mask instead.
    for (SlotAction &A : Local) {
      if (A.Parts.size() != 1)
        for (Part &P : A.Parts)
          if (P.Kind == 3 || P.Kind == 4)
            P.Kind = 0;
      Actions.push_back(A);
    }
    NextSlot += NumSlots;
  }
  TotalSlots = NextSlot;
  return true;
}

static void addPartOperands(MachineInstrBuilder &MIB, const SlotAction &A,
                            bool IsDef,
                            DenseSet<Register> *SeenDefs = nullptr) {
  for (const Part &P : A.Parts) {
    // A wide part (i128) chunks across two slots with the same vreg:
    // only the first capture defines it, later chunks are uses.
    if (IsDef && (!SeenDefs || SeenDefs->insert(P.Reg).second))
      MIB.addDef(P.Reg);
    else
      MIB.addReg(P.Reg);
    MIB.addImm(P.ByteOffInSlot);
    MIB.addImm(P.WidthBits);
    MIB.addImm(P.Kind);
    MIB.addImm(P.RegSlotAddend);
  }
}

// RegBankSelect skips non-generic pseudos, so a vreg that only ever
// appears in capture/publish pseudos would have no bank. Assign the one
// bank here, where boundary vregs are materialized.
static void assignBank(MachineIRBuilder &B, ArrayRef<SlotAction> Actions) {
  MachineRegisterInfo &MRI = B.getMF().getRegInfo();
  const RegisterBank &Bank =
      B.getMF().getSubtarget().getRegBankInfo()->getRegBank(
          DAGGER::GPRRegBankID);
  for (const SlotAction &A : Actions) {
    for (const Part &P : A.Parts)
      if (P.Reg.isVirtual() && !MRI.getRegBankOrNull(P.Reg))
        MRI.setRegBank(P.Reg, Bank);
    if (A.ByValPtr.isVirtual() && !MRI.getRegBankOrNull(A.ByValPtr))
      MRI.setRegBank(A.ByValPtr, Bank);
  }
}

// Emit capture pseudos (mailbox slots in any order: captures never write
// hand 0; stack slots load from incoming area).
static void emitCaptures(MachineIRBuilder &B,
                         ArrayRef<SlotAction> Actions,
                         const Function *FormalF = nullptr) {
  assignBank(B, Actions);
  DenseSet<Register> SeenDefs;
  for (const SlotAction &A : Actions) {
    if (A.IsByVal) {
      unsigned Kind = A.Slot < 8 ? 0 : 1;
      int64_t SlotOrOff = A.Slot < 8 ? A.Slot : (A.Slot - 8) * 8;
      auto MIB = B.buildInstr(DAGGER::CAPTURE_BYVAL)
                     .addImm(SlotOrOff)
                     .addImm(Kind)
                     .addImm(A.ByValOff)
                     .addImm(A.ByValSize)
                     .addFrameIndex(A.ByValFI);
      (void)MIB;
      continue;
    }
    MachineInstrBuilder MIB;
    if (A.Slot < 8) {
      MIB = B.buildInstr(DAGGER::CAPTURE_MAILBOX).addImm(A.Slot);
    } else {
      MIB = B.buildInstr(DAGGER::CAPTURE_STACK).addImm((A.Slot - 8) * 8);
    }
    // Formal-argument identity for contract provenance (section 6.3
    // attack 3): only formal captures are tagged, never call returns.
    if (FormalF && A.ArgIdx >= 0) {
      bool NoAlias = FormalF->getAttributes().hasParamAttr(
          unsigned(A.ArgIdx), Attribute::NoAlias);
      B.getMF().getInfo<DAGGERMachineFunctionInfo>()->setFormalCapture(
          MIB.getInstr(), A.ArgIdx, NoAlias);
    }
    addPartOperands(MIB, A, /*IsDef=*/true, &SeenDefs);
  }
}

// Emit publish pseudos: stack slots first, then mailbox descending so
// slot i lands at h0.i with slot 0 published last as the anchor. Nothing
// between the first mailbox publish and the call/return writes hand 0
// (selector templates guarantee this; stack publishes precede them).
static void emitPublishes(MachineIRBuilder &B,
                          ArrayRef<SlotAction> Actions) {
  assignBank(B, Actions);
  for (const SlotAction &A : Actions) {
    if (A.Slot < 8)
      continue;
    if (A.IsByVal) {
      B.buildInstr(DAGGER::PUBLISH_BYVAL)
          .addImm((A.Slot - 8) * 8)
          .addImm(1)
          .addImm(A.ByValOff)
          .addImm(A.ByValSize)
          .addReg(A.ByValPtr);
    } else {
      auto MIB =
          B.buildInstr(DAGGER::PUBLISH_STACK).addImm((A.Slot - 8) * 8);
      addPartOperands(MIB, A, /*IsDef=*/false);
    }
  }
  for (int Slot = 7; Slot >= 0; --Slot) {
    for (const SlotAction &A : Actions) {
      if (A.Slot != unsigned(Slot))
        continue;
      if (A.IsByVal) {
        B.buildInstr(DAGGER::PUBLISH_BYVAL)
            .addImm(A.Slot)
            .addImm(0)
            .addImm(A.ByValOff)
            .addImm(A.ByValSize)
            .addReg(A.ByValPtr);
      } else {
        auto MIB = B.buildInstr(DAGGER::PUBLISH_MAILBOX).addImm(A.Slot);
        addPartOperands(MIB, A, /*IsDef=*/false);
      }
    }
  }
}

bool DAGGERCallLowering::lowerFormalArguments(
    MachineIRBuilder &B, const Function &F,
    ArrayRef<ArrayRef<Register>> VRegs, FunctionLoweringInfo &FLI) const {
  MachineFunction &MF = B.getMF();
  const DataLayout &DL = MF.getDataLayout();
  CallingConv::ID CC = F.getCallingConv();
  if (CC != CallingConv::C && CC != CallingConv::Fast)
    return false;

  SmallVector<ArgInfo, 8> Args;
  unsigned I = 0;
  for (const Argument &Arg : F.args()) {
    ArgInfo AI(VRegs[I], Arg.getType(), I);
    setArgFlags(AI, I + AttributeList::FirstArgIndex, DL, F);
    Args.push_back(AI);
    ++I;
  }
  if (!FLI.CanLowerReturn)
    insertSRetIncomingArgument(F, Args, FLI.DemoteRegister, MF.getRegInfo(),
                               DL);

  SmallVector<SlotAction, 8> Actions;
  unsigned TotalSlots = 0;
  Register SRetReg;
  if (!assignSlots(*this, B, Args, /*Capture=*/true, CC, Actions, TotalSlots,
                   SRetReg))
    return false;
  emitCaptures(B, Actions, &F);

  auto *Info = MF.getInfo<DAGGERMachineFunctionInfo>();
  if (SRetReg.isValid())
    Info->setSRetReg(SRetReg);
  if (F.isVarArg())
    Info->setVarArg(TotalSlots);
  return true;
}

bool DAGGERCallLowering::lowerCall(MachineIRBuilder &B,
                                   CallLoweringInfo &Info) const {
  MachineFunction &MF = B.getMF();
  if (Info.IsMustTailCall)
    return false; // musttail rejected (ABI permits, skeleton does not emit)
  if (Info.CallConv != CallingConv::C && Info.CallConv != CallingConv::Fast)
    return false;
  if (Info.SwiftErrorVReg.isValid() || Info.PAI)
    return false;

  MF.getInfo<DAGGERMachineFunctionInfo>()->setHasCalls();

  SmallVector<SlotAction, 8> ArgActions;
  unsigned TotalSlots = 0;
  Register SRetReg;
  if (!assignSlots(*this, B, Info.OrigArgs, /*Capture=*/false, Info.CallConv,
                   ArgActions, TotalSlots, SRetReg))
    return false;

  int64_t StackBytes = TotalSlots > 8 ? (TotalSlots - 8) * 8 : 0;
  if (StackBytes > 0) {
    MF.getFrameInfo().setAdjustsStack(true);
    B.buildInstr(DAGGER::ADJCALLSTACKDOWN).addImm(StackBytes).addImm(0);
  }
  emitPublishes(B, ArgActions);

  auto Call = B.buildInstr(DAGGER::CALL);
  Call.add(Info.Callee);

  if (StackBytes > 0)
    B.buildInstr(DAGGER::ADJCALLSTACKUP).addImm(StackBytes).addImm(0);

  if (!Info.CanLowerReturn) {
    insertSRetLoads(B, Info.OrigRet.Ty, Info.OrigRet.Regs, Info.DemoteRegister,
                    Info.DemoteStackIndex);
    return true;
  }
  if (!Info.OrigRet.Ty->isVoidTy() && !Info.OrigRet.Regs.empty()) {
    SmallVector<ArgInfo, 2> RetArgs;
    RetArgs.push_back(Info.OrigRet);
    SmallVector<SlotAction, 2> RetActions;
    unsigned RetSlots = 0;
    Register Dummy;
    if (!assignSlots(*this, B, RetArgs, /*Capture=*/true, Info.CallConv,
                     RetActions, RetSlots, Dummy))
      return false;
    emitCaptures(B, RetActions);
  }
  return true;
}

bool DAGGERCallLowering::lowerReturn(MachineIRBuilder &B, const Value *Val,
                                     ArrayRef<Register> VRegs,
                                     FunctionLoweringInfo &FLI) const {
  MachineFunction &MF = B.getMF();
  const Function &F = MF.getFunction();
  const DataLayout &DL = MF.getDataLayout();
  auto *Info = MF.getInfo<DAGGERMachineFunctionInfo>();

  if (!FLI.CanLowerReturn) {
    insertSRetStores(B, Val->getType(), VRegs, FLI.DemoteRegister);
    // Publish the sret pointer in h0.0.
    SlotAction A;
    A.Slot = 0;
    A.Parts.push_back({Info->getSRetReg(), 0, 64, 2, 0});
    emitPublishes(B, {A});
  } else if (Val && !VRegs.empty()) {
    ArgInfo RetInfo(VRegs, Val->getType(), 0);
    setArgFlags(RetInfo, AttributeList::ReturnIndex, DL, F);
    SmallVector<SlotAction, 2> Actions;
    unsigned TotalSlots = 0;
    Register Dummy;
    if (!assignSlots(*this, B, {RetInfo}, /*Capture=*/false,
                     F.getCallingConv(), Actions, TotalSlots, Dummy))
      return false;
    emitPublishes(B, Actions);
  } else if (Info->getSRetReg().isValid()) {
    // Void return with explicit sret: callee returns the sret pointer.
    SlotAction A;
    A.Slot = 0;
    A.Parts.push_back({Info->getSRetReg(), 0, 64, 2, 0});
    emitPublishes(B, {A});
  }
  B.buildInstr(DAGGER::RET);
  return true;
}
