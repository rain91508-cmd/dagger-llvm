//===-- DAGGERLegalizerInfo.cpp - DAGGER Legalizer Info -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Skeleton legality: s1/s8/s16/s32/s64/p0/f32/f64 core selected directly
// by the memory-home templates (narrow values live sign-extended in their
// 64-bit frame slots; the selector normalizes per operation). s128
// narrows to s64 pairs (merge/unmerge are slot copies). FP48 binary64
// arithmetic is selected directly; i128 div/rem and memory intrinsics
// go to libcalls under ABI v1.
// Vectors, atomics, dynamic stack allocation, and TLS are unsupported:
// the legalizer reports a diagnostic instead of miscompiling.
//===----------------------------------------------------------------------===//

#include "DAGGERLegalizerInfo.h"
#include "DAGGERSubtarget.h"
#include "llvm/CodeGen/GlobalISel/LegalizerInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"

using namespace llvm;

DAGGERLegalizerInfo::DAGGERLegalizerInfo(const DAGGERSubtarget &ST) {
  using namespace TargetOpcode;
  const LLT s1 = LLT::scalar(1);
  const LLT s8 = LLT::scalar(8);
  const LLT s16 = LLT::scalar(16);
  const LLT s32 = LLT::scalar(32);
  const LLT s64 = LLT::scalar(64);
  const LLT s128 = LLT::scalar(128);
  const LLT f32 = LLT::scalar(32);
  const LLT f64 = LLT::scalar(64);
  const LLT p0 = LLT::pointer(0, 64);

  // Integer arithmetic/logic/shifts: legal to s64, s128 narrows.
  getActionDefinitionsBuilder({G_ADD, G_SUB, G_MUL, G_AND, G_OR, G_XOR, G_SHL,
                               G_LSHR, G_ASHR, G_SMULH, G_UMULH})
      .legalFor({s1, s8, s16, s32, s64})
      .clampScalar(0, s1, s64);
  getActionDefinitionsBuilder({G_SDIV, G_UDIV, G_SREM, G_UREM})
      .legalFor({s1, s8, s16, s32, s64})
      .libcallFor({s128})
      .clampScalar(0, s1, s64);

  getActionDefinitionsBuilder(G_ICMP)
      .legalForCartesianProduct({s1}, {s1, s8, s16, s32, s64, p0})
      .clampScalar(1, s1, s64);
  getActionDefinitionsBuilder(G_SELECT)
      .legalForCartesianProduct({s1, s8, s16, s32, s64, f32, f64, p0}, {s1})
      .clampScalar(0, s1, s64);

  // Extensions/truncation between core widths; s128 narrows/widens via
  // merge/unmerge in the helper.
  getActionDefinitionsBuilder({G_SEXT, G_ZEXT, G_ANYEXT, G_TRUNC})
      .legalForCartesianProduct({s1, s8, s16, s32, s64},
                                {s1, s8, s16, s32, s64})
      .clampScalar(0, s1, s64)
      .clampScalar(1, s1, s64);
  getActionDefinitionsBuilder(G_SEXT_INREG)
      .legalFor({s1, s8, s16, s32, s64})
      .clampScalar(0, s1, s64);
  getActionDefinitionsBuilder(G_BITCAST)
      .legalForCartesianProduct({s32, s64, f32, f64, p0},
                                {s32, s64, f32, f64, p0});
  // Merge type 0 is the wide result, unmerge type 0 is the narrow
  // part; declare both directions (i128 <-> s64 pairs is the load-
  // bearing case for narrowed i128 arithmetic).
  getActionDefinitionsBuilder(G_MERGE_VALUES)
      .legalFor({{s64, s32}, {s128, s64}, {s32, s16}, {s16, s8},
                 {s64, s16}, {s64, s8}, {s128, s32}})
      .clampScalar(0, s8, s128);
  getActionDefinitionsBuilder(G_UNMERGE_VALUES)
      .legalFor({{s32, s64}, {s64, s128}, {s16, s32}, {s8, s16},
                 {s16, s64}, {s8, s64}, {s32, s128}})
      .clampScalar(1, s8, s128);
  getActionDefinitionsBuilder({G_EXTRACT, G_INSERT}).lower();

  getActionDefinitionsBuilder(G_CONSTANT)
      .legalFor({s1, s8, s16, s32, s64, p0})
      .clampScalar(0, s1, s64);
  getActionDefinitionsBuilder(G_FCONSTANT).legalFor({f32, f64});
  getActionDefinitionsBuilder({G_FRAME_INDEX, G_GLOBAL_VALUE, G_JUMP_TABLE,
                               G_CONSTANT_POOL, G_BLOCK_ADDR})
      .legalFor({p0});
  getActionDefinitionsBuilder(G_PTR_ADD).legalFor({{p0, s64}});
  getActionDefinitionsBuilder({G_PTRTOINT, G_INTTOPTR})
      .legalFor({{s64, p0}, {p0, s64}});
  getActionDefinitionsBuilder(G_PTRMASK).lower();

  // Loads/stores: value type and memory size agree, plus i1 in a byte.
  // s128 narrows to two s64 accesses. Atomic accesses are unsupported
  // (selector also diagnoses atomic MMOs).
  getActionDefinitionsBuilder({G_LOAD, G_STORE, G_SEXTLOAD, G_ZEXTLOAD})
      .legalForTypesWithMemDesc({{s1, p0, s8, 1},
                                 {s8, p0, s8, 1},
                                 {s16, p0, s16, 2},
                                 {s32, p0, s32, 4},
                                 {s64, p0, s64, 8},
                                 {p0, p0, s64, 8},
                                 {f32, p0, s32, 4},
                                 {f64, p0, s64, 8}})
      .clampScalar(0, s1, s64);

  // Control flow and SSA plumbing.
  getActionDefinitionsBuilder({G_BR, G_BRINDIRECT}).alwaysLegal();
  getActionDefinitionsBuilder(G_BRJT).legalFor({{p0, s64}});
  getActionDefinitionsBuilder(G_BRCOND).legalFor({s1});
  getActionDefinitionsBuilder(G_PHI)
      .legalFor({s1, s8, s16, s32, s64, s128, f32, f64, p0});
  // G_ASSERT_* are outside the pre-isel generic range; the legalizer
  // skips them and the selector copies through.
  getActionDefinitionsBuilder({G_IMPLICIT_DEF, G_FREEZE, G_PREFETCH, G_TRAP,
                               G_DEBUGTRAP, G_UBSANTRAP})
      .alwaysLegal();

  // Bit tricks and min/max/abs: lower to core ops or libcall.
  getActionDefinitionsBuilder({G_BSWAP, G_BITREVERSE, G_ROTL, G_ROTR, G_FSHL,
                               G_FSHR, G_SMIN, G_SMAX, G_UMIN, G_UMAX, G_ABS,
                               G_SCMP, G_UCMP, G_SBFX, G_UBFX})
      .lowerFor({s1, s8, s16, s32, s64, s128})
      .clampScalar(0, s1, s64);
  getActionDefinitionsBuilder(
      {G_CTPOP, G_CTLZ, G_CTLZ_ZERO_POISON})
      .libcallFor({s8, s16, s32, s64, s128});
  // No RTLIB cttz libcall; lower via bit-reverse + ctlz.
  getActionDefinitionsBuilder({G_CTTZ, G_CTTZ_ZERO_POISON})
      .lowerFor({s8, s16, s32, s64, s128});
  getActionDefinitionsBuilder({G_SADDO, G_UADDO, G_SSUBO, G_USUBO, G_SMULO,
                               G_UMULO, G_SADDSAT, G_UADDSAT, G_SSUBSAT,
                               G_USUBSAT, G_SSHLSAT, G_USHLSAT, G_SADDE,
                               G_UADDE, G_SSUBE, G_USUBE, G_SDIVREM, G_UDIVREM,
                               G_ABDS, G_ABDU, G_TRUNC_SSAT_S, G_TRUNC_SSAT_U,
                               G_TRUNC_USAT_U})
      .lower();

  // FP arithmetic/comparison/conversion: FP48 binary64 forms selected
  // directly (rm = DYN, fflags sticky). There are no binary32 forms:
  // f32 operations widen to binary64, compute, and narrow back, which is
  // exact under RNE (53 >= 2*24+2 significand bits). What FP48 has no
  // form for stays a libcall: frem, transcendentals, round-to-integral,
  // canonicalize, NaN-propagating min/max (FMIN/FMAX are the
  // NaN-suppressing minimumNum/maximumNum semantics), saturating
  // conversions, and i128 conversions.
  getActionDefinitionsBuilder({G_FADD, G_FSUB, G_FMUL, G_FDIV, G_FMA,
                               G_FMAD, G_FSQRT, G_FMAXNUM, G_FMINNUM})
      .legalFor({f32, f64});
  getActionDefinitionsBuilder({G_FREM, G_FSIN, G_FCOS, G_FEXP, G_FEXP2,
                               G_FLOG, G_FLOG2, G_FLOG10, G_FPOW, G_FCEIL,
                               G_FFLOOR, G_FRINT, G_FNEARBYINT,
                               G_FCANONICALIZE, G_FMAXIMUM, G_FMINIMUM})
      .libcallFor({f32, f64});
  getActionDefinitionsBuilder(G_FCMP)
      .legalForCartesianProduct({s1}, {f32, f64});
  getActionDefinitionsBuilder({G_FPTOSI, G_FPTOUI})
      .legalForCartesianProduct({s32, s64}, {f32, f64})
      .libcallForCartesianProduct({s128}, {f32, f64});
  getActionDefinitionsBuilder({G_FPTOSI_SAT, G_FPTOUI_SAT})
      .libcallForCartesianProduct({s32, s64, s128}, {f32, f64});
  getActionDefinitionsBuilder({G_SITOFP, G_UITOFP})
      .legalForCartesianProduct({f32, f64}, {s32, s64})
      .libcallForCartesianProduct({f32, f64}, {s128});
  getActionDefinitionsBuilder({G_FPEXT, G_FPTRUNC})
      .legalFor({{f64, f32}, {f32, f64}});
  getActionDefinitionsBuilder({G_FNEG, G_FABS, G_FCOPYSIGN}).lower();
  getActionDefinitionsBuilder(G_IS_FPCLASS).lower();

  // Memory intrinsics: libcalls (implementations in llvm/tests/libc.ll
  // for the execution tests; a real libc provides them later).
  getActionDefinitionsBuilder({G_MEMCPY, G_MEMMOVE, G_MEMSET, G_BZERO})
      .libcall();
  getActionDefinitionsBuilder({G_MEMCPY_INLINE, G_MEMSET_INLINE}).lower();

  // Varargs: va_list is a plain pointer to the slot array (ABI v1).
  getActionDefinitionsBuilder(G_VASTART).legalFor({p0});
  getActionDefinitionsBuilder(G_VAARG)
      .legalFor({s8, s16, s32, s64, p0, f32, f64});

  // Explicitly unsupported, loud diagnostics: atomics/FENCE (ruling 30),
  // dynamic stack allocation (fixed frames only), stack save/restore,
  // TLS, and any remaining intrinsic the translator did not lower.
  getActionDefinitionsBuilder({G_FENCE, G_DYN_STACKALLOC, G_STACKSAVE,
                               G_STACKRESTORE, G_INTRINSIC,
                               G_INTRINSIC_W_SIDE_EFFECTS,
                               G_INTRINSIC_CONVERGENT,
                               G_INTRINSIC_CONVERGENT_W_SIDE_EFFECTS})
      .unsupported();

}
