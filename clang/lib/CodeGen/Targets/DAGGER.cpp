//===- DAGGER.cpp ---------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// DAGGER ABI v1 classification. The backend assigns unified 64-bit slots
// (mailbox slots 0-7, then stack) to whatever IR shape this classification
// produces, packing aggregates by byte offset; classification therefore
// only decides the IR shape, and it must mirror the backend's slot rules:
//
//   - scalars (integer, pointer, float, double) travel direct, one slot;
//     sub-64-bit integers carry signext/zeroext so the caller extends to
//     the full slot per the type's signedness;
//   - aggregates up to 16 bytes travel direct as aggregate values and
//     pack into one or two slots by byte offset;
//   - aggregates over 16 bytes are indirect: byval pointer as an
//     argument (one slot), sret pointer for a return (slot 0, shifting
//     explicit arguments by one);
//   - empty records consume no slot;
//   - varargs use the same slot assignment; va_list is a plain pointer
//     over the contiguous save-area/stack slot array, each va_arg
//     consuming ceil(size/8) slots (a pointer slot for indirect types).
//
//===----------------------------------------------------------------------===//

#include "ABIInfoImpl.h"
#include "TargetInfo.h"

using namespace clang;
using namespace clang::CodeGen;

namespace {
class DAGGERABIInfo : public DefaultABIInfo {
public:
  DAGGERABIInfo(CodeGen::CodeGenTypes &CGT) : DefaultABIInfo(CGT) {}

  void computeInfo(CGFunctionInfo &FI) const override {
    if (!getCXXABI().classifyReturnType(FI))
      FI.getReturnInfo() = classifyReturnType(FI.getReturnType());
    for (auto &Arg : FI.arguments())
      Arg.info = classifyArgumentType(Arg.type);
  }

  ABIArgInfo classifyReturnType(QualType RetTy) const;
  ABIArgInfo classifyArgumentType(QualType Ty) const;

  RValue EmitVAArg(CodeGenFunction &CGF, Address VAListAddr, QualType Ty,
                   AggValueSlot Slot) const override;
};
} // end anonymous namespace

ABIArgInfo DAGGERABIInfo::classifyReturnType(QualType RetTy) const {
  if (RetTy->isVoidType())
    return ABIArgInfo::getIgnore();
  if (isEmptyRecord(getContext(), RetTy, true))
    return ABIArgInfo::getIgnore();
  if (isAggregateTypeForABI(RetTy)) {
    // Up to 16 bytes: return slots. Over 16 bytes: sret in slot 0.
    if (getContext().getTypeSize(RetTy) <= 128)
      return ABIArgInfo::getDirect();
    return getNaturalAlignIndirect(RetTy, getDataLayout().getAllocaAddrSpace(),
                                   /*ByVal=*/false);
  }
  // Sub-64-bit integer returns are extended to the full slot.
  if (RetTy->isIntegralOrEnumerationType() &&
      getContext().getTypeSize(RetTy) < 64)
    return ABIArgInfo::getExtend(RetTy);
  return ABIArgInfo::getDirect();
}

ABIArgInfo DAGGERABIInfo::classifyArgumentType(QualType Ty) const {
  Ty = useFirstFieldIfTransparentUnion(Ty);

  // C++ non-trivial records travel by pointer, as the generic C++ ABI
  // requires; the pointer takes one slot.
  if (const RecordType *RT = Ty->getAsCanonical<RecordType>()) {
    CGCXXABI::RecordArgABI RAA = getRecordArgABI(RT, getCXXABI());
    if (RAA == CGCXXABI::RAA_Indirect)
      return getNaturalAlignIndirect(
          Ty, getDataLayout().getAllocaAddrSpace(), /*ByVal=*/false);
    if (RAA == CGCXXABI::RAA_DirectInMemory)
      return getNaturalAlignIndirect(
          Ty, getDataLayout().getAllocaAddrSpace(), /*ByVal=*/true);
    if (RT->getDecl()->getDefinitionOrSelf()->hasFlexibleArrayMember())
      return getNaturalAlignIndirect(
          Ty, getDataLayout().getAllocaAddrSpace(), /*ByVal=*/true);
  }

  // Empty records consume no slot.
  if (isEmptyRecord(getContext(), Ty, true))
    return ABIArgInfo::getIgnore();

  if (isAggregateTypeForABI(Ty)) {
    // Up to 16 bytes pack into slots by byte offset; larger aggregates
    // pass by pointer to a caller-made copy (byval, one slot).
    if (getContext().getTypeSize(Ty) <= 128)
      return ABIArgInfo::getDirect();
    return getNaturalAlignIndirect(Ty, getDataLayout().getAllocaAddrSpace(),
                                   /*ByVal=*/true);
  }

  // Treat an enum type as its underlying type.
  if (const auto *ED = Ty->getAsEnumDecl())
    Ty = ED->getIntegerType();

  // Sub-64-bit integers are extended by the caller to the full slot,
  // sign- or zero-extension per the type's signedness.
  if (Ty->isIntegralOrEnumerationType() &&
      getContext().getTypeSize(Ty) < 64)
    return ABIArgInfo::getExtend(Ty);

  // 64-bit scalars, float (low 32 bits of its slot, high zero), double
  // (whole slot), and __int128 (two slots) all travel direct.
  return ABIArgInfo::getDirect();
}

RValue DAGGERABIInfo::EmitVAArg(CodeGenFunction &CGF, Address VAListAddr,
                                QualType Ty, AggValueSlot Slot) const {
  // Empty records consume no slot.
  if (isEmptyRecord(getContext(), Ty, true))
    return Slot.asRValue();

  // Aggregates over 16 bytes arrive as a pointer to the caller's copy;
  // everything else is read directly from the slot array, one slot per
  // started 8 bytes.
  bool Indirect = isAggregateTypeForABI(Ty) &&
                  getContext().getTypeSize(Ty) > 128;
  return emitVoidPtrVAArg(CGF, VAListAddr, Ty, Indirect,
                          getContext().getTypeInfoInChars(Ty),
                          CharUnits::fromQuantity(8),
                          /*AllowHigherAlign=*/false, Slot);
}

namespace {
class DAGGERTargetCodeGenInfo : public TargetCodeGenInfo {
public:
  DAGGERTargetCodeGenInfo(CodeGen::CodeGenTypes &CGT)
      : TargetCodeGenInfo(std::make_unique<DAGGERABIInfo>(CGT)) {}
};
} // end anonymous namespace

std::unique_ptr<TargetCodeGenInfo>
CodeGen::createDAGGERTargetCodeGenInfo(CodeGenModule &CGM) {
  return std::make_unique<DAGGERTargetCodeGenInfo>(CGM.getTypes());
}
