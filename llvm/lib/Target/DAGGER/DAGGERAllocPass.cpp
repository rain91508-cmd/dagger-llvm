//===-- DAGGERAllocPass.cpp - Phase 4 stage 4b allocator -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Single-lane CFG-wide allocation (docs/design/phase4-allocation.md
// sections 2-4, 7.1 stage 4b; stage 4a intra-block allocation widened
// across blocks). Input: virtual DAGGER pseudos (VOP, phis as PHI) from the
// selector. Segments (maximal VOP runs) are separated by skeleton
// template gaps (calls, s128/vararg/byval templates, unconditional
// branches); phis, conditional branches, and ABI capture/publish are
// virtual nodes the allocator places itself.
//
// Cross-block values (defined in one segment, used in another, or phi
// destinations) get a globally agreed (hand, distance): every segment
// entry sees the value at that distance on every path, and every
// predecessor segment establishes it at its exit -- by agreement where
// write counts already match, by PAD equalisation where they fall
// short, or by republish (the D6 baseline) where they overshoot or the
// value sits elsewhere (fiber/window/other hand). Loop invariants may
// take the reserved quiet hands h11/h12 (zero writes inside the loop,
// checker-verified); loop-carried phis republish at preheader and latch
// to the same agreed slot, which is the back-edge budget. No hand value
// survives a call (ABI v1, ruling 36): live-across-call values
// memory-home or rematerialise (constants/address arithmetic, D12);
// capture reads the mailbox before any publish and mailbox publishes
// sequence descending as one burst. Within a segment the allocator
// forms fibers by greedy critical-path path cover, assigns exported
// values to hands (soft partition, ruling D4), list-schedules
// breadth-first with per-use distance deadlines (ruling D5), relays or
// rematerialises before reach/window expiry, and chooses destination
// mode and encoding width last. Memory ops keep unknown-mode/class-0
// emission (ruling 37) with descriptor/phase ordinal constraints.
// Fallback is layered value -> block -> function (ruling D2);
// -dagger-alloc=off keeps the permanent memory-home baseline.
// Distance/ordinal checkers re-walk every emitted segment from its
// agreed entry state and verify exit agreement across the CFG; a
// checker rejection falls back rather than miscompiling.
//===----------------------------------------------------------------------===//

#include "DAGGERAlloc.h"
#include "DAGGERInstrBuilder.h"
#include "DAGGERMachineFunctionInfo.h"
#include "DAGGERSubtarget.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <map>
#include <set>

using namespace llvm;
using namespace llvm::daggeremit;
using namespace llvm::daggeralloc;

#define DEBUG_TYPE "dagger-alloc"

enum AllocModeKind { AllocOff, AllocOn };
static cl::opt<AllocModeKind> AllocMode(
    "dagger-alloc", cl::init(AllocOn),
    cl::desc("DAGGER Phase 4 allocation"),
    cl::values(clEnumValN(AllocOff, "off",
                          "memory-home baseline (permanent, ruling D2)"),
               clEnumValN(AllocOn, "on", "stage 4b layered fallback"),
               clEnumValN(AllocOn, "block", "alias for on in stage 4b"),
               clEnumValN(AllocOn, "function", "alias for on in stage 4b"),
               clEnumValN(AllocOn, "full", "alias for on in stage 4b")));
static cl::opt<bool> AllocStats("dagger-alloc-stats", cl::init(false),
                                cl::desc("Print DAGGER allocator statistics"));
enum CorruptKind { CorruptNone, CorruptDistance, CorruptOrdinal };
static cl::opt<CorruptKind> AllocCorrupt(
    "dagger-alloc-corrupt", cl::init(CorruptNone),
    cl::desc("Test hook: corrupt emitted segment to prove checkers fire"),
    cl::values(clEnumValN(CorruptNone, "none", "no corruption"),
               clEnumValN(CorruptDistance, "distance", "corrupt one encoded distance"),
               clEnumValN(CorruptOrdinal, "ordinal", "swap two phase instructions")));

namespace llvm {
namespace daggeralloc {
bool allocEnabled() { return AllocMode != AllocOff; }
bool allocStatsEnabled() { return AllocStats; }
int allocCorruptMode() { return int(AllocCorrupt); }
} // namespace daggeralloc
} // namespace llvm

namespace {

// Free general hands (soft partition, ruling D4). h0 mailbox, h3
// frame-address scratch for slot pseudos, h11/h12 reserved invariant
// hands (quiet inside loops in stage 4b), h13-15 memory phases.
constexpr int FreeHands[] = {1, 2, 4, 5, 6, 7, 8, 9, 10};
constexpr int Reach = 31;       // hand distance bound
constexpr int WindowReach = 95; // load-result combined distance bound

struct Stats {
  long Segments = 0, Nodes = 0, ChainLocal = 0, Exports = 0, Relays = 0;
  long Pads = 0, Setfs = 0, FibersMax = 0, FalseChains = 0;
  long ValueFallback = 0, BlockFallback = 0, FunctionFallback = 0;
  long FallbackReach = 0, FallbackFiber = 0, FallbackJoin = 0;
  long FallbackLoopDrift = 0, FallbackWindow = 0, FallbackCursor = 0;
  long CheckerRejected = 0, CheckerFailed = 0, Descriptors = 0;
  long Width16 = 0, Width32 = 0, Width48 = 0, Width64 = 0;
  long Delta0 = 0, Delta1 = 0, DeltaOther = 0, AbsForms = 0;
  long MaxHandDist = 0, MaxWindowDist = 0, BoundaryHomes = 0;
  long FoldedImm = 0, DeadDropped = 0;
  // Stage 4b cross-block statistics.
  long Joins = 0, Phis = 0, Republishes = 0, PadAmount = 0;
  long Agreements = 0, PadAgreements = 0, CrossValues = 0;
  long HandResident = 0, HomedValues = 0, Remats = 0;
  long InvariantExports = 0, InvariantLoopWrites = 0;
  long Captures = 0, Publishes = 0, PublishBursts = 0;
  long LoopHeaders = 0, BackedgePads = 0, BackedgeRepublishes = 0;
  long InductionChains = 0, CallLiveAcrossHomed = 0;
  long CallLiveAcrossRemat = 0;
  long BoundaryCall = 0, BoundaryBarrier = 0, BoundaryReach = 0;
  long BoundaryPhi = 0, BoundaryOther = 0;
};

struct Node {
  int Idx = 0; // original index in segment
  int64_t Kind = 0, Aux = 0, Imm = 0;
  Register Dst;
  SmallVector<Register, 3> Srcs;
  std::optional<MachineOperand> Extra;  // LIADDR global / FRAMEADDR FI / BRCOND true
  std::optional<MachineOperand> Extra2; // BRCOND false block
  bool RematClone = false;              // synthesised rematerialisation node
  DebugLoc DL;
  int Chain = -1, ChainPos = -1, ChainPred = -1, ChainSucc = -1;
  int Height = 1, Level = 0;
  bool Dropped = false, Folded = false, FoldedDrop = false;
  int DescOrdinal = -1;
  unsigned Op() const { return unsigned(Aux & 0xFFFF); }
  bool varLatency() const { return Aux & VFlagVarLatency; }
  bool isMem() const { return Kind == VK_LOAD || Kind == VK_STORE; }
  bool isBranch() const { return Kind == VK_BRCOND || Kind == VK_BRIND; }
};

struct Value {
  Register Rep;
  SmallVector<Register, 4> Members; // alias group (COPY chains)
  int Producer = -1; // node index; -1 = homed live-in, -3 = agreed entry
  SmallVector<int, 8> Consumers;    // node indices in segment
  bool LiveOut = false;
  bool BarrierUse = false; // used by a skeleton template outside the segment
  bool CrossUse = false;   // used by a VOP/VPHI outside the segment
  int CrossIdx = -1;       // cross-block value index, -1 = segment-local
  bool ExitUse = false;    // exit establishment reads this value
  SmallVector<Register, 4> LiveOutRegs;
  bool NeedsExport = false;
  int ExportHand = -1; // assigned at hand assignment, never mutated
  int Hand = -1;       // current location hand (relay updates)
  // Scheduling/emission location state.
  bool Produced = false;
  bool Readable = false; // window values: only after address phase
  int HandWriteIdx = -1; // write counter value at export/relay
  int WindowDescIdx = -1;
  int Relays = 0;
  bool Homed = false; // value fallback: stored to slot, reloaded at uses
  Register HomedSlot; // slot register written when homed
};

struct Chain {
  SmallVector<int, 16> Nodes;
  int Colour = 0;
  int PrevOnColour = -1;
};

// One exit establishment obligation of a segment: leave cross-block
// value Cross at its agreed (hand, distance) for successor entries, or
// (PhiHome) copy the source value into the phi destination's frame slot.
struct ExitTarget {
  int Cross = -1;    // target cross-block value (phi CV for phi edges)
  int SrcValue = -1; // segment value index naming the source
  Register SrcReg;
  bool PhiHome = false;
  int PhiIdx = -1;
  int TargetDist = 0; // agreed distance to establish at segment exit
};

struct Segment {
  MachineBasicBlock *MBB = nullptr;
  MachineBasicBlock::iterator Insert; // first gap instr after segment / end
  SmallVector<MachineInstr *, 32> VOPs;
  SmallVector<MachineInstr *, 8> GapBefore; // template instrs before segment
  SmallVector<MachineInstr *, 8> GapAfter;  // template instrs after segment
  SmallVector<Node, 32> Nodes;
  SmallVector<Value, 32> Values;
  std::map<Register, int> ValueOf; // reg -> value index
  SmallVector<Chain, 16> Chains;
  int BlockIdx = -1, SegIdx = -1;
  bool LastInBlock = false, FirstInBlock = false;
  SmallVector<int, 4> SuccSegs;
  std::set<int> LiveInCV, LiveOutCV; // cross-block values live at entry/exit
  SmallVector<ExitTarget, 8> ExitTargets;
  // Agreed entry values: (cross-block value, segment value index).
  SmallVector<std::pair<int, int>, 8> EntryCVs;
  // Entry distance per cross-block value (default: agreed distance;
  // a phi value live out of its latch to an exit block sits deeper by
  // the back-edge establishment writes to its hand).
  std::map<int, int> EntryDist;
  // Phi values live out of this segment whose old value is preserved
  // (not re-established) while the back edge republishes the new one.
  SmallVector<int, 4> PhiLiveOutCVs;
};

// A value that crosses a segment boundary: produced by a segment node
// (or a phi) and consumed in other segments, by a phi edge, or by a
// skeleton template. Hand-resident values carry a globally agreed
// (hand, distance) established by every predecessor segment.
struct CrossVal {
  Register Rep;
  SmallVector<Register, 4> Regs; // external registers naming the value
  int ProducerSeg = -1, ProducerVal = -1;
  int PhiIdx = -1; // phi index when the value is a phi destination
  SmallVector<int, 8> ConsumerSegs;
  std::set<int> LiveSegs; // segments where live-in or live-out
  bool BarrierUse = false;
  bool CrossesCall = false;
  bool Rematable = false;
  enum Residence { HandRes, HomedRes, RematRes } Res = HandRes;
  enum HomeClass { HomeNone, HomeCall, HomeBarrier, HomeReach, HomePhi,
                   HomeOther } Home = HomeNone;
  int AgreedHand = -1, AgreedDist = 0;
  bool Invariant = false;
  std::set<int> RematSegs; // consumer segments rematerialising the value
};

struct PhiInfo {
  Register Dst;
  MachineBasicBlock *Block = nullptr;
  MachineInstr *MI = nullptr;
  SmallVector<std::pair<Register, MachineBasicBlock *>, 4> Incoming;
  int CrossIdx = -1;
  int TempFI = -1; // parallel-copy temp slot for homed phis
};

struct LoopInfo {
  MachineBasicBlock *Header = nullptr;
  std::set<MachineBasicBlock *> Blocks;
  SmallVector<MachineBasicBlock *, 4> Latches;
  int Depth = 0;
};

int latencyOf(const Node &N) {
  switch (N.Kind) {
  case VK_LOAD: return 4;
  case VK_BINOP:
    if (N.Op() == DAGGER::DIV || N.Op() == DAGGER::DIVU ||
        N.Op() == DAGGER::REM || N.Op() == DAGGER::REMU)
      return 8;
    if (N.Op() == DAGGER::MUL || N.Op() == DAGGER::MULH ||
        N.Op() == DAGGER::MULHU)
      return 3;
    return 1;
  case VK_FP_BINOP: return N.Op() == DAGGER::FDIV ? 8 : 4;
  case VK_FP_UNOP: return 4;
  case VK_FMA: return 4;
  default: return 1;
  }
}

// RR48-class opcode -> RR32 form (0 = none), RI48 -> RI32, RI48 -> CHAIN.
unsigned rr32Of(unsigned Op) {
  switch (Op) {
  case DAGGER::ADD48: return DAGGER::ADD32;
  case DAGGER::SUB48: return DAGGER::SUB32;
  case DAGGER::AND48: return DAGGER::AND32;
  case DAGGER::OR48: return DAGGER::OR32;
  case DAGGER::XOR48: return DAGGER::XOR32;
  case DAGGER::SLL48: return DAGGER::SLL32;
  case DAGGER::SRL48: return DAGGER::SRL32;
  case DAGGER::SRA48: return DAGGER::SRA32;
  case DAGGER::SLT48: return DAGGER::SLT32;
  case DAGGER::SLTU48: return DAGGER::SLTU32;
  default: return 0;
  }
}
unsigned ri32Of(unsigned Op) {
  switch (Op) {
  case DAGGER::ADDI48: return DAGGER::ADDI32;
  case DAGGER::ANDI48: return DAGGER::ANDI32;
  case DAGGER::ORI48: return DAGGER::ORI32;
  case DAGGER::XORI48: return DAGGER::XORI32;
  case DAGGER::SLLI48: return DAGGER::SLLI32;
  case DAGGER::SRLI48: return DAGGER::SRLI32;
  case DAGGER::SRAI48: return DAGGER::SRAI32;
  case DAGGER::SLTI48: return DAGGER::SLTI32;
  case DAGGER::SLTIU48: return DAGGER::SLTIU32;
  default: return 0;
  }
}
unsigned chainOf(unsigned Op) {
  switch (Op) {
  case DAGGER::ADDI48: return DAGGER::CADD;
  case DAGGER::ANDI48: return DAGGER::CAND;
  case DAGGER::ORI48: return DAGGER::COR;
  case DAGGER::XORI48: return DAGGER::CXOR;
  case DAGGER::SLLI48: return DAGGER::CSLL;
  case DAGGER::SRLI48: return DAGGER::CSRL;
  case DAGGER::SRAI48: return DAGGER::CSRA;
  default: return 0;
  }
}
bool riImmFits(unsigned Op, int64_t Imm, int Bits) {
  if (Op == DAGGER::SLLI48 || Op == DAGGER::SRLI48 || Op == DAGGER::SRAI48)
    return Imm >= 0 && Imm <= 63 && (Bits == 16 || Imm < (1 << Bits));
  if (Op == DAGGER::ANDI48 || Op == DAGGER::ORI48 || Op == DAGGER::XORI48)
    return Imm >= 0 && Imm < (1LL << Bits);
  return Imm >= -(1LL << (Bits - 1)) && Imm < (1LL << (Bits - 1));
}
bool commutative(unsigned Op) {
  return Op == DAGGER::ADD48 || Op == DAGGER::AND48 || Op == DAGGER::OR48 ||
         Op == DAGGER::XOR48 || Op == DAGGER::MUL;
}

} // namespace

namespace {

struct Action {
  enum Type { NodeAct, DescAct, PhaseAct, SlotLoadAct, SlotStoreAct,
              RelayAct, RepublishAct, PadAct, RematAct } Ty;
  int Node = -1;  // node index (Node/Desc/Phase)
  int Value = -1; // value index (SlotLoad/SlotStore/Relay/Republish src)
  int PhaseHand = 0;
  int RelayHand = -1;
  Register SlotReg; // live-out member register for SlotStore
  bool SlotDef = false;
  int Cross = -1;      // target cross-block value (Republish)
  int Hand = -1;       // Pad hand / Republish target hand
  int Count = 0;       // Pad count
  int SlotFIOverride = -1; // phi temp slot for homed-phi edge copies
};

struct Allocator {
  MachineFunction &MF;
  const DAGGERSubtarget &STI;
  Stats &St;
  unsigned FiberBudget;
  // Function-level 4b state, rebuilt per fallback attempt.
  SmallVector<MachineBasicBlock *, 16> Blocks; // RPO order
  std::map<MachineBasicBlock *, int> BlockIdx;
  SmallVector<Segment, 32> Segments;
  SmallVector<PhiInfo, 16> Phis;
  SmallVector<CrossVal, 32> Cross;
  std::map<Register, int> CrossOfReg;
  SmallVector<LoopInfo, 8> Loops;
  std::map<MachineBasicBlock *, int> LoopDepth;
  std::set<Register> ForcedHomed;          // fallback escalation state
  std::set<MachineBasicBlock *> FallbackBlocks;
  int DummyFI = -1;

  explicit Allocator(MachineFunction &MF, Stats &St)
      : MF(MF), STI(MF.getSubtarget<DAGGERSubtarget>()), St(St),
        FiberBudget(STI.FiberBudget ? STI.FiberBudget : 32) {}

  int slotFI(Register R) {
    return MF.getInfo<DAGGERMachineFunctionInfo>()->getSlotFI(R);
  }
  int dummyFI() {
    if (DummyFI >= 0)
      return DummyFI;
    auto *Info = MF.getInfo<DAGGERMachineFunctionInfo>();
    DummyFI = Info->getDummyFI();
    if (DummyFI < 0) {
      DummyFI = MF.getFrameInfo().CreateFixedObject(8, 0, true);
      Info->setDummyFI(DummyFI);
    }
    return DummyFI;
  }
  bool inLoop(MachineBasicBlock *B) const {
    auto It = LoopDepth.find(B);
    return It != LoopDepth.end() && It->second > 0;
  }

  // Parse VOPs of a segment into nodes/values; alias COPYs; drop dead
  // pure nodes; fold single-use LI operands into RI form.
  bool buildSegment(Segment &S) {
    for (MachineInstr *MI : S.VOPs) {
      Node N;
      N.Idx = int(S.Nodes.size());
      N.Kind = MI->getOperand(0).getImm();
      N.Aux = MI->getOperand(1).getImm();
      N.Imm = MI->getOperand(2).getImm();
      N.DL = MI->getDebugLoc();
      unsigned O = 3;
      if (vopHasDst(N.Kind))
        N.Dst = MI->getOperand(O++).getReg();
      for (unsigned I = 0, E = vopNumSrcs(N.Kind); I < E; ++I)
        N.Srcs.push_back(MI->getOperand(O++).getReg());
      if (O < MI->getNumOperands())
        N.Extra = MI->getOperand(O++);
      if (O < MI->getNumOperands())
        N.Extra2 = MI->getOperand(O++);
      if (N.Kind == VK_LOAD || N.Kind == VK_STORE)
        N.DescOrdinal = int(N.Aux >> 16);
      S.Nodes.push_back(N);
    }
    // Alias COPY dst with src (union-find over registers in segment).
    std::map<Register, Register> Parent;
    std::function<Register(Register)> find = [&](Register R) {
      auto It = Parent.find(R);
      if (It == Parent.end() || It->second == R)
        return R;
      return Parent[R] = find(It->second);
    };
    for (Node &N : S.Nodes) {
      if (N.Dst.isValid())
        Parent.try_emplace(N.Dst, N.Dst);
      for (Register R : N.Srcs)
        Parent.try_emplace(R, R);
    }
    for (Node &N : S.Nodes)
      if (N.Kind == VK_COPY) {
        Register A = find(N.Dst), B = find(N.Srcs[0]);
        if (A != B)
          Parent[A] = B;
        N.Dropped = true;
      }
    auto valueFor = [&](Register R) {
      Register Rep = find(R);
      auto It = S.ValueOf.find(Rep);
      if (It != S.ValueOf.end()) {
        Value &V = S.Values[It->second];
        if (!llvm::is_contained(V.Members, R))
          V.Members.push_back(R);
        return It->second;
      }
      int Idx = int(S.Values.size());
      Value V;
      V.Rep = Rep;
      V.Members.push_back(R);
      if (Rep != R)
        V.Members.push_back(Rep);
      S.Values.push_back(V);
      S.ValueOf[Rep] = Idx;
      return Idx;
    };
    for (Node &N : S.Nodes) {
      if (N.Dropped)
        continue;
      if (N.Dst.isValid())
        S.Values[valueFor(N.Dst)].Producer = N.Idx;
      for (Register R : N.Srcs)
        S.Values[valueFor(R)].Consumers.push_back(N.Idx);
    }
    // Register COPY destinations as alias members (their outside uses
    // make the value live-out even though the COPY node is dropped).
    for (Node &N : S.Nodes)
      if (N.Kind == VK_COPY) {
        int Vi = valueFor(N.Srcs[0]);
        Value &V = S.Values[Vi];
        if (!llvm::is_contained(V.Members, N.Dst))
          V.Members.push_back(N.Dst);
      }
    // Live-out: any use of a member register outside this segment's VOPs.
    // Classify: VOP/VPHI uses are cross-block allocator uses (hand
    // residence possible); any other use is a skeleton-template barrier
    // use, which reads the frame slot and forces homing.
    std::set<MachineInstr *> InSeg(S.VOPs.begin(), S.VOPs.end());
    MachineRegisterInfo &MRI = MF.getRegInfo();
    for (Value &V : S.Values) {
      for (Register R : V.Members) {
        if (!R.isVirtual())
          continue;
        for (MachineOperand &Use : MRI.use_operands(R)) {
          MachineInstr *Parent = Use.getParent();
          if (!InSeg.count(Parent)) {
            V.LiveOut = true;
            unsigned Op = Parent->getOpcode();
            if (Op == DAGGER::VOP || Op == TargetOpcode::PHI)
              V.CrossUse = true;
            else
              V.BarrierUse = true;
            if (!llvm::is_contained(V.LiveOutRegs, R))
              V.LiveOutRegs.push_back(R);
          }
        }
      }
    }
    // Drop dead pure nodes iteratively.
    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (Node &N : S.Nodes) {
        if (N.Dropped || N.isMem() || !N.Dst.isValid())
          continue;
        Value &V = S.Values[S.ValueOf[find(N.Dst)]];
        bool Used = V.LiveOut;
        for (int C : V.Consumers)
          if (!S.Nodes[C].Dropped)
            Used = true;
        if (!Used) {
          N.Dropped = true;
          V.Producer = -2;
          St.DeadDropped++;
          Changed = true;
        }
      }
    }
    // Fold single-use LI into BINOP as RIOP where the immediate fits.
    for (Node &N : S.Nodes) {
      if (N.Dropped || N.Kind != VK_BINOP)
        continue;
      for (int Side = 0; Side < 2; ++Side) {
        Value &V = S.Values[S.ValueOf[find(N.Srcs[Side])]];
        if (V.Producer < 0 || V.LiveOut || V.Consumers.size() != 1)
          continue;
        Node &P = S.Nodes[V.Producer];
        if (P.Kind != VK_LI || P.Dropped)
          continue;
        unsigned RiOp = 0;
        int64_t Imm = P.Imm;
        switch (N.Op()) {
        case DAGGER::ADD48: RiOp = DAGGER::ADDI48; break;
        case DAGGER::SUB48:
          if (Side == 1) { RiOp = DAGGER::ADDI48; Imm = -Imm; }
          break;
        case DAGGER::AND48: RiOp = DAGGER::ANDI48; break;
        case DAGGER::OR48: RiOp = DAGGER::ORI48; break;
        case DAGGER::XOR48: RiOp = DAGGER::XORI48; break;
        case DAGGER::SLL48: if (Side == 1) RiOp = DAGGER::SLLI48; break;
        case DAGGER::SRL48: if (Side == 1) RiOp = DAGGER::SRLI48; break;
        case DAGGER::SRA48: if (Side == 1) RiOp = DAGGER::SRAI48; break;
        case DAGGER::SLT48: if (Side == 1) RiOp = DAGGER::SLTI48; break;
        case DAGGER::SLTU48: if (Side == 1) RiOp = DAGGER::SLTIU48; break;
        default: break;
        }
        if (!RiOp || !riImmFits(RiOp, Imm, 16))
          continue;
        if (Side == 0 && !commutative(N.Op()))
          continue;
        N.Kind = VK_RIOP;
        N.Aux = int64_t(RiOp) | VFlagChainable;
        N.Imm = Imm;
        N.Srcs = {N.Srcs[1 - Side]};
        N.Folded = true;
        P.Dropped = true;
        P.FoldedDrop = true;
        V.Producer = -2;
        St.FoldedImm++;
        break;
      }
    }
    recomputeDag(S);
    return true;
  }

  // Heights / levels over the DAG (producer -> consumer). Recomputed
  // after rematerialisation clones are appended to a segment.
  void recomputeDag(Segment &S) {
    for (Node &N : S.Nodes) {
      N.Level = 0;
      N.Height = latencyOf(N);
    }
    // Nodes are in program order with remat clones appended; iterate to
    // a fixed point so appended producers still level their consumers.
    for (int Iter = 0; Iter < int(S.Nodes.size()) + 2; ++Iter) {
      bool Changed = false;
      for (Node &N : S.Nodes) {
        if (N.Dropped)
          continue;
        int L = 0;
        for (Register R : N.Srcs) {
          int Vi = valueIdx(S, R);
          if (Vi < 0)
            continue;
          Value &V = S.Values[Vi];
          if (V.Producer >= 0 && !S.Nodes[V.Producer].Dropped)
            L = std::max(L, S.Nodes[V.Producer].Level + 1);
        }
        if (L != N.Level) {
          N.Level = L;
          Changed = true;
        }
      }
      if (!Changed)
        break;
    }
    for (int Iter = 0; Iter < int(S.Nodes.size()) + 2; ++Iter) {
      bool Changed = false;
      for (Node &N : S.Nodes) {
        if (N.Dropped || !N.Dst.isValid())
          continue;
        int Vi = valueIdx(S, N.Dst);
        if (Vi < 0)
          continue;
        Value &V = S.Values[Vi];
        int H = latencyOf(N);
        for (int C : V.Consumers)
          if (!S.Nodes[C].Dropped)
            H = std::max(H, latencyOf(N) + S.Nodes[C].Height);
        if (H != N.Height) {
          N.Height = H;
          Changed = true;
        }
      }
      if (!Changed)
        break;
    }
  }

  int valueIdx(Segment &S, Register R) {
    // Resolve through alias members.
    for (int I = 0, E = S.Values.size(); I < E; ++I)
      if (llvm::is_contained(S.Values[I].Members, R))
        return I;
    return -1;
  }

  static bool chainEligible(const Node &N) {
    // Producing compute nodes only: memory, publish, branch, and
    // window-producing capture-stack nodes are fiber-less actions.
    // Capture forms a singleton chain (colour assignment and
    // sequencing, but no chain edges below): chaining it into a
    // consumer chain creates chain-level dependency cycles
    // (capture -> adds -> sum chain containing the capture) that break
    // colouring order under fiber exhaustion, while a truly chainless
    // capture would write the fiber register at the cursor and could
    // clobber a live fiber value.
    return !N.isMem() && !N.isBranch() && N.Kind != VK_PUBLISH &&
           N.Kind != VK_PUBLISH_STACK && N.Kind != VK_CAPTURE_STACK &&
           N.Dst.isValid();
  }

  // Fiber formation: greedy critical-path path cover.
  void formFibers(Segment &S) {
    struct Edge { int Prod, Cons, Score; };
    SmallVector<Edge, 64> Edges;
    for (Node &N : S.Nodes) {
      if (N.Dropped || !chainEligible(N) || !(N.Aux & VFlagChainable) ||
          N.Kind == VK_CAPTURE)
        continue;
      for (Register R : N.Srcs) {
        int Vi = valueIdx(S, R);
        Value &V = S.Values[Vi];
        if (V.Producer < 0)
          continue;
        Node &P = S.Nodes[V.Producer];
        if (P.Dropped || !chainEligible(P) || P.varLatency() ||
            P.Kind == VK_CAPTURE)
          continue;
        Edges.push_back({P.Idx, N.Idx, N.Height * 1024 + P.Height});
      }
    }
    llvm::sort(Edges, [](const Edge &A, const Edge &B) {
      return A.Score > B.Score;
    });
    for (Edge &E : Edges) {
      Node &P = S.Nodes[E.Prod], &C = S.Nodes[E.Cons];
      if (P.ChainSucc >= 0 || C.ChainPred >= 0)
        continue;
      P.ChainSucc = C.Idx;
      C.ChainPred = P.Idx;
    }
    // Build chains from heads.
    for (Node &N : S.Nodes) {
      if (N.Dropped || !chainEligible(N) || N.ChainPred >= 0)
        continue;
      Chain Ch;
      int Cur = N.Idx, Pos = 0;
      while (Cur >= 0) {
        S.Nodes[Cur].Chain = int(S.Chains.size());
        S.Nodes[Cur].ChainPos = Pos++;
        Ch.Nodes.push_back(Cur);
        Cur = S.Nodes[Cur].ChainSucc;
      }
      S.Chains.push_back(Ch);
    }
    // Colour chains onto fiber registers (budget-parameterised, D3):
    // interval colouring in head order; reuse under overlap is false
    // chaining (sequencing constraint), counted as fiber pressure.
    // A false-chain colour edge prev -> chain must not close a data
    // dependency cycle chain -> ... -> prev, or the scheduler
    // deadlocks (the previous chain consumes this chain's values).
    SmallVector<SmallVector<int, 8>, 32> ChainConsumers(S.Chains.size());
    // Producer chains of a value, walking through chainless nodes
    // (loads, capture-stack): a colour edge that closes a cycle
    // through a memory node deadlocks just as a direct one does.
    std::function<void(int, int, std::set<int> &)> producerChains =
        [&](int Vi, int ConsumerChain, std::set<int> &Seen) {
          if (Vi < 0 || !Seen.insert(Vi).second)
            return;
          Value &V = S.Values[Vi];
          if (V.Producer < 0)
            return;
          Node &P = S.Nodes[V.Producer];
          if (P.Chain >= 0) {
            if (P.Chain != ConsumerChain &&
                !llvm::is_contained(ChainConsumers[P.Chain],
                                    ConsumerChain))
              ChainConsumers[P.Chain].push_back(ConsumerChain);
            return;
          }
          for (Register R : P.Srcs)
            producerChains(valueIdx(S, R), ConsumerChain, Seen);
        };
    for (Node &N : S.Nodes) {
      if (N.Dropped || N.Chain < 0)
        continue;
      for (Register R : N.Srcs) {
        std::set<int> Seen;
        producerChains(valueIdx(S, R), N.Chain, Seen);
      }
    }
    // Descriptor/phase ordinal order is also a chain precedence:
    // phases of a later memory node wait for earlier phases, whose
    // sources must be produced first. A colour edge closing a cycle
    // through ordinal order deadlocks the scheduler.
    {
      SmallVector<Node *, 16> Mem;
      for (Node &N : S.Nodes)
        if (!N.Dropped && N.isMem())
          Mem.push_back(&N);
      llvm::sort(Mem, [](Node *A, Node *B) {
        return A->DescOrdinal < B->DescOrdinal;
      });
      for (size_t I = 1; I < Mem.size(); ++I) {
        Node *Prev = Mem[I - 1], *Next = Mem[I];
        if (!Next->Dst.isValid())
          continue;
        int NextVi = valueIdx(S, Next->Dst);
        SmallVector<int, 4> ConsumerChains;
        for (int C : S.Values[NextVi].Consumers) {
          int CC = S.Nodes[C].Chain;
          if (CC >= 0 && !llvm::is_contained(ConsumerChains, CC))
            ConsumerChains.push_back(CC);
        }
        for (Register R : Prev->Srcs) {
          std::set<int> Seen;
          // Producer chains of Prev sources precede Next consumers:
          // reuse producerChains with a synthetic consumer per chain.
          for (int CC : ConsumerChains)
            producerChains(valueIdx(S, R), CC, Seen);
        }
      }
    }
    auto reaches = [&](int From, int To) {
      SmallVector<int, 32> Work{From};
      std::set<int> Seen;
      while (!Work.empty()) {
        int Cur = Work.pop_back_val();
        if (Cur == To)
          return true;
        if (!Seen.insert(Cur).second)
          continue;
        for (int Next : ChainConsumers[Cur])
          Work.push_back(Next);
      }
      return false;
    };
    SmallVector<int, 32> ColourTail(FiberBudget, -1);
    SmallVector<int, 32> ColourChain(FiberBudget, -1);
    // Colour in chain-dependency topological order (producers first):
    // a false-chain colour edge then always points from an earlier to
    // a later chain in that order and cannot close a data cycle.
    SmallVector<int, 32> ColourOrder;
    {
      SmallVector<int, 32> Indeg(S.Chains.size(), 0);
      for (auto &Consumers : ChainConsumers)
        for (int C : Consumers)
          Indeg[C]++;
      std::set<std::pair<int, int>> Ready; // (head idx, chain)
      for (int I = 0, E = S.Chains.size(); I < E; ++I)
        if (Indeg[I] == 0)
          Ready.insert({S.Nodes[S.Chains[I].Nodes.front()].Idx, I});
      while (!Ready.empty()) {
        int I = Ready.begin()->second;
        Ready.erase(Ready.begin());
        ColourOrder.push_back(I);
        for (int C : ChainConsumers[I])
          if (--Indeg[C] == 0)
            Ready.insert({S.Nodes[S.Chains[C].Nodes.front()].Idx, C});
      }
      // Data cycles cannot occur in a segment DAG; append any residue
      // in head order so colouring remains total.
      for (int I = 0, E = S.Chains.size(); I < E; ++I)
        if (!llvm::is_contained(ColourOrder, I))
          ColourOrder.push_back(I);
    }
    for (int I : ColourOrder) {
      Chain &Ch = S.Chains[I];
      int HeadIdx = S.Nodes[Ch.Nodes.front()].Idx;
      int TailIdx = S.Nodes[Ch.Nodes.back()].Idx;
      // A chain tail read at exit establishment (or live-out) keeps
      // its fiber register until the segment ends: colour reuse
      // before then would clobber it.
      Node &TailNode = S.Nodes[Ch.Nodes.back()];
      if (TailNode.Dst.isValid()) {
        int TVi = valueIdx(S, TailNode.Dst);
        if (TVi >= 0 && (S.Values[TVi].ExitUse || S.Values[TVi].LiveOut))
          TailIdx = int(S.Nodes.size()) + 1;
      }
      int Best = -1;
      for (unsigned C = 0; C < FiberBudget; ++C)
        if (ColourTail[C] < HeadIdx &&
            !(ColourChain[C] >= 0 && reaches(I, ColourChain[C]))) {
          Best = int(C);
          break;
        }
      if (Best < 0) {
        // Budget exhausted: false-chain onto the colour whose chain
        // ends earliest, skipping colours whose previous chain
        // (transitively) consumes this chain's values.
        Best = -1;
        for (unsigned C = 0; C < FiberBudget; ++C) {
          if (ColourChain[C] >= 0 && reaches(I, ColourChain[C]))
            continue;
          if (Best < 0 || ColourTail[C] < ColourTail[Best])
            Best = int(C);
        }
        if (Best < 0)
          Best = 0; // every colour cycles: scheduler falls back block
        St.FalseChains++;
        St.FallbackFiber++;
      }
      Ch.Colour = Best;
      Ch.PrevOnColour = ColourChain[Best];
      if (Ch.PrevOnColour >= 0)
        ChainConsumers[Ch.PrevOnColour].push_back(I); // colour edge
      ColourTail[Best] = TailIdx;
      ColourChain[Best] = I;
    }
    St.FibersMax = std::max(St.FibersMax,
                            long(std::min<size_t>(S.Chains.size(),
                                                  FiberBudget)));
  }

  // Export determination + hand assignment (write-density balancing).
  // Cross-block hand-resident values export to their agreed hand
  // (invariant values to h11/h12); segment-local exports use the free
  // pool, penalising hands that hold agreed entry values.
  void assignHands(Segment &S) {
    for (Value &V : S.Values) {
      if (V.Producer < 0)
        continue; // entry / live-in handled separately
      Node &P = S.Nodes[V.Producer];
      if (P.Kind == VK_LOAD || P.Kind == VK_CAPTURE_STACK)
        continue; // window-resident
      bool CrossFiber = false;
      for (int C : V.Consumers) {
        Node &CN = S.Nodes[C];
        if (CN.Dropped)
          continue;
        if (CN.ChainPred != P.Idx)
          CrossFiber = true;
      }
      bool HandCV = V.CrossIdx >= 0 &&
                    Cross[V.CrossIdx].Res == CrossVal::HandRes;
      bool NonTailLiveOut = V.LiveOut && P.ChainSucc >= 0;
      V.NeedsExport = CrossFiber || NonTailLiveOut || HandCV;
      if (!V.NeedsExport)
        St.ChainLocal++;
      else
        St.Exports++;
      if (HandCV) {
        V.ExportHand = Cross[V.CrossIdx].AgreedHand;
        V.Hand = V.ExportHand;
      }
    }
    // Greedy by live-interval length, minimising overlapping writes.
    SmallVector<int, 32> Order;
    for (int I = 0, E = S.Values.size(); I < E; ++I)
      if (S.Values[I].NeedsExport && S.Values[I].ExportHand < 0)
        Order.push_back(I);
    auto interval = [&](int Vi) {
      Value &V = S.Values[Vi];
      int Begin = S.Nodes[V.Producer].Idx, End = Begin;
      for (int C : V.Consumers)
        End = std::max(End, S.Nodes[C].Idx);
      if (V.LiveOut)
        End = int(S.Nodes.size());
      return std::pair<int, int>(Begin, End);
    };
    llvm::sort(Order, [&](int A, int B) {
      auto IA = interval(A), IB = interval(B);
      return (IA.second - IA.first) > (IB.second - IB.first);
    });
    std::map<int, SmallVector<std::pair<int, int>, 16>> HandIntervals;
    // Agreed entry/live-through values already occupy their hands for
    // the whole segment; writing those hands ages them toward expiry.
    std::map<int, int> EntryPenalty;
    for (Value &V : S.Values)
      if (V.Producer == -3 && V.CrossIdx >= 0)
        EntryPenalty[Cross[V.CrossIdx].AgreedHand]++;
    for (int Vi : Order) {
      auto Iv = interval(Vi);
      int BestHand = FreeHands[0], BestCost = INT_MAX;
      for (int H : FreeHands) {
        int Cost = 0;
        for (auto &Other : HandIntervals[H])
          if (Other.first > Iv.first && Other.first < Iv.second)
            Cost++;
        Cost = Cost * 1024 + EntryPenalty[H] * 64 +
               int(HandIntervals[H].size());
        if (Cost < BestCost) {
          BestCost = Cost;
          BestHand = H;
        }
      }
      S.Values[Vi].ExportHand = BestHand;
      S.Values[Vi].Hand = BestHand;
      HandIntervals[BestHand].push_back(Iv);
    }
  }
  // ---- Stage 4b function-level planning ----

  // Hands a template gap may write. Hand-resident values survive a gap
  // only on hands outside this set; a call writes everything (ABI v1).
  static std::set<int> gapWriteHands(ArrayRef<MachineInstr *> Gap,
                                     bool &HasCall) {
    std::set<int> Hands;
    HasCall = false;
    for (MachineInstr *MI : Gap) {
      unsigned Op = MI->getOpcode();
      if (Op == DAGGER::SETF || Op == DAGGER::ADJCALLSTACKDOWN ||
          Op == DAGGER::ADJCALLSTACKUP || Op == TargetOpcode::PHI ||
          Op == DAGGER::JMPX || Op == DAGGER::JMP48 || Op == DAGGER::BRNZ ||
          Op == DAGGER::LDOP16 || Op == DAGGER::STOP16)
        continue;
      if (Op == DAGGER::CALL || Op == DAGGER::CALLX ||
          Op == DAGGER::CALLR48) {
        HasCall = true;
        for (int H = 0; H < 16; ++H)
          Hands.insert(H);
        continue;
      }
      if (Op == DAGGER::PAD) {
        Hands.insert(int(MI->getOperand(0).getImm()));
        continue;
      }
      // Skeleton templates compute in h1, second operand h2, extra
      // scratch h4, frame address h3, mailbox h0 at ABI boundaries.
      for (int H : {0, 1, 2, 3, 4})
        Hands.insert(H);
    }
    return Hands;
  }

  void buildCFG() {
    // Reverse postorder from the entry block; unreachable blocks last.
    std::set<MachineBasicBlock *> Seen;
    SmallVector<MachineBasicBlock *, 16> Post;
    std::function<void(MachineBasicBlock *)> dfs =
        [&](MachineBasicBlock *B) {
          if (!Seen.insert(B).second)
            return;
          for (MachineBasicBlock *Succ : B->successors())
            dfs(Succ);
          Post.push_back(B);
        };
    dfs(&MF.front());
    Blocks.assign(Post.rbegin(), Post.rend());
    for (MachineBasicBlock &B : MF)
      if (!Seen.count(&B))
        Blocks.push_back(&B);
    for (int I = 0, E = Blocks.size(); I < E; ++I)
      BlockIdx[Blocks[I]] = I;

    // Dominators (iterative, reachable blocks) and natural loops.
    std::map<MachineBasicBlock *, std::set<MachineBasicBlock *>> Dom;
    std::set<MachineBasicBlock *> Reachable(Seen.begin(), Seen.end());
    for (MachineBasicBlock *B : Blocks)
      if (Reachable.count(B))
        Dom[B] = Reachable;
    Dom[&MF.front()] = {&MF.front()};
    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (MachineBasicBlock *B : Blocks) {
        if (B == &MF.front() || !Reachable.count(B))
          continue;
        std::set<MachineBasicBlock *> New = Reachable;
        bool First = true;
        for (MachineBasicBlock *Pred : B->predecessors()) {
          if (!Reachable.count(Pred))
            continue;
          if (First) {
            New = Dom[Pred];
            First = false;
          } else {
            std::set<MachineBasicBlock *> Inter;
            for (auto *D : New)
              if (Dom[Pred].count(D))
                Inter.insert(D);
            New = Inter;
          }
        }
        New.insert(B);
        if (New != Dom[B]) {
          Dom[B] = New;
          Changed = true;
        }
      }
    }
    std::map<MachineBasicBlock *, LoopInfo> LoopByHeader;
    for (MachineBasicBlock *B : Blocks) {
      if (!Reachable.count(B))
        continue;
      for (MachineBasicBlock *Succ : B->successors()) {
        if (!Dom[B].count(Succ))
          continue; // not a back edge
        LoopInfo &L = LoopByHeader[Succ];
        L.Header = Succ;
        L.Latches.push_back(B);
        // Natural loop: header plus blocks reaching the latch without
        // passing the header.
        std::set<MachineBasicBlock *> InLoop{Succ};
        SmallVector<MachineBasicBlock *, 16> Work{B};
        while (!Work.empty()) {
          MachineBasicBlock *Cur = Work.pop_back_val();
          if (!InLoop.insert(Cur).second)
            continue;
          for (MachineBasicBlock *Pred : Cur->predecessors())
            if (Reachable.count(Pred))
              Work.push_back(Pred);
        }
        L.Blocks.insert(InLoop.begin(), InLoop.end());
      }
    }
    for (auto &KV : LoopByHeader)
      Loops.push_back(KV.second);
    for (MachineBasicBlock *B : Blocks) {
      int Depth = 0;
      for (LoopInfo &L : Loops)
        if (L.Blocks.count(B))
          Depth++;
      LoopDepth[B] = Depth;
    }
    for (LoopInfo &L : Loops)
      L.Depth = LoopDepth[L.Header];
    St.LoopHeaders += Loops.size();
    for (MachineBasicBlock *B : Blocks) {
      int Preds = 0;
      for (auto *Pred : B->predecessors())
        (void)Pred, Preds++;
      bool HasPhi = false;
      for (MachineInstr &MI : *B)
        if (MI.getOpcode() == TargetOpcode::PHI)
          HasPhi = true;
      if (Preds >= 2 || HasPhi)
        St.Joins++;
    }

    // Phis.
    for (MachineBasicBlock *B : Blocks)
      for (MachineInstr &MI : *B)
        if (MI.getOpcode() == TargetOpcode::PHI) {
          PhiInfo Phi;
          Phi.Dst = MI.getOperand(0).getReg();
          Phi.Block = B;
          Phi.MI = &MI;
          for (unsigned I = 1, N = MI.getNumOperands(); I + 1 < N; I += 2)
            Phi.Incoming.push_back({MI.getOperand(I).getReg(),
                                    MI.getOperand(I + 1).getMBB()});
          Phis.push_back(Phi);
        }
    St.Phis += Phis.size();

    // Segments: maximal VOP runs per block, template gaps before/after.
    // Every block gets at least one segment so predecessor establishment
    // always has an insertion point.
    for (MachineBasicBlock *B : Blocks) {
      SmallVector<Segment, 4> BlockSegs;
      SmallVector<MachineInstr *, 32> CurVOPs;
      SmallVector<MachineInstr *, 8> GapBefore, Gap;
      MachineBasicBlock::iterator Insert = B->end();
      for (auto It = B->begin(), E = B->end(); It != E; ++It) {
        MachineInstr &MI = *It;
        if (MI.getOpcode() == DAGGER::VOP) {
          if (CurVOPs.empty()) {
            GapBefore = Gap;
            Gap.clear();
          }
          CurVOPs.push_back(&MI);
        } else {
          if (!CurVOPs.empty() && Gap.empty())
            Insert = It; // first gap instruction after the VOP run
          Gap.push_back(&MI);
          auto Next = std::next(It);
          if (!CurVOPs.empty() && Next != E &&
              Next->getOpcode() == DAGGER::VOP) {
            Segment Seg;
            Seg.MBB = B;
            Seg.BlockIdx = BlockIdx[B];
            Seg.VOPs = CurVOPs;
            Seg.GapBefore = GapBefore;
            Seg.GapAfter = Gap;
            Seg.Insert = Insert;
            BlockSegs.push_back(std::move(Seg));
            CurVOPs.clear();
            GapBefore.clear();
            Gap.clear();
            Insert = B->end();
          }
        }
      }
      if (!CurVOPs.empty()) {
        Segment Seg;
        Seg.MBB = B;
        Seg.BlockIdx = BlockIdx[B];
        Seg.VOPs = CurVOPs;
        Seg.GapBefore = GapBefore;
        Seg.GapAfter = Gap;
        Seg.Insert = Gap.empty() ? B->end() : Insert;
        BlockSegs.push_back(std::move(Seg));
      } else if (BlockSegs.empty()) {
        Segment Empty;
        Empty.MBB = B;
        Empty.BlockIdx = BlockIdx[B];
        Empty.GapBefore = Gap;
        Empty.Insert = B->end();
        for (MachineInstr &MI : *B)
          if (MI.isTerminator() || MI.getOpcode() == DAGGER::CALL ||
              MI.getOpcode() == DAGGER::RET) {
            Empty.Insert = MachineBasicBlock::iterator(MI);
            break;
          }
        BlockSegs.push_back(std::move(Empty));
      }
      for (size_t I = 0; I < BlockSegs.size(); ++I) {
        BlockSegs[I].FirstInBlock = I == 0;
        BlockSegs[I].LastInBlock = I + 1 == BlockSegs.size();
        BlockSegs[I].SegIdx = int(Segments.size());
        Segments.push_back(std::move(BlockSegs[I]));
      }
    }
    // Segment successors.
    std::map<MachineBasicBlock *, int> FirstSeg, LastSeg;
    for (Segment &S : Segments) {
      if (S.FirstInBlock)
        FirstSeg[S.MBB] = S.SegIdx;
      if (S.LastInBlock)
        LastSeg[S.MBB] = S.SegIdx;
    }
    for (Segment &S : Segments) {
      if (!S.LastInBlock) {
        S.SuccSegs.push_back(S.SegIdx + 1);
      } else {
        for (MachineBasicBlock *Succ : S.MBB->successors())
          S.SuccSegs.push_back(FirstSeg[Succ]);
      }
    }
    (void)LastSeg;
    for (Segment &S : Segments) {
      St.Segments++;
      buildSegment(S);
      St.Nodes += S.Nodes.size();
    }
  }

  int lastSegOf(MachineBasicBlock *B) {
    for (Segment &S : Segments)
      if (S.MBB == B && S.LastInBlock)
        return S.SegIdx;
    return -1;
  }
  int firstSegOf(MachineBasicBlock *B) {
    for (Segment &S : Segments)
      if (S.MBB == B && S.FirstInBlock)
        return S.SegIdx;
    return -1;
  }

  // Rematerialisable producer: constants and address arithmetic (D12).
  bool nodeRematable(Segment &S, Node &N, int Depth = 0) {
    if (Depth > 3 || N.Dropped)
      return false;
    switch (N.Kind) {
    case VK_LI:
    case VK_LIADDR:
    case VK_FRAMEADDR:
      return true;
    case VK_RDSPEC:
      return N.Aux == SrcSp; // SP is stable; LR is not rematerialised
    case VK_RIOP: {
      int Vi = valueIdx(S, N.Srcs[0]);
      if (Vi < 0)
        return false;
      Value &V = S.Values[Vi];
      if (V.Producer < 0)
        return false;
      return nodeRematable(S, S.Nodes[V.Producer], Depth + 1);
    }
    default:
      return false;
    }
  }

  void discoverCross() {
    // Producer cross-block values.
    for (Segment &S : Segments) {
      for (int Vi = 0, E = S.Values.size(); Vi < E; ++Vi) {
        Value &V = S.Values[Vi];
        if (V.Producer < 0 || (!V.CrossUse && !V.BarrierUse))
          continue;
        CrossVal CV;
        CV.Rep = V.LiveOutRegs.empty() ? V.Rep : V.LiveOutRegs[0];
        CV.Regs = V.LiveOutRegs;
        CV.ProducerSeg = S.SegIdx;
        CV.ProducerVal = Vi;
        CV.BarrierUse = V.BarrierUse;
        CV.Rematable = nodeRematable(S, S.Nodes[V.Producer]);
        int Idx = int(Cross.size());
        Cross.push_back(CV);
        V.CrossIdx = Idx;
        for (Register R : V.Members)
          CrossOfReg[R] = Idx;
      }
    }
    // Phi destination values.
    for (int Pi = 0, E = Phis.size(); Pi < E; ++Pi) {
      PhiInfo &Phi = Phis[Pi];
      CrossVal CV;
      CV.Rep = Phi.Dst;
      CV.Regs = {Phi.Dst};
      CV.PhiIdx = Pi;
      int Idx = int(Cross.size());
      Cross.push_back(CV);
      Phi.CrossIdx = Idx;
      CrossOfReg[Phi.Dst] = Idx;
    }
    // Consumer segments: live-in values naming a cross-block value.
    for (Segment &S : Segments) {
      for (Value &V : S.Values) {
        if (V.Producer >= 0)
          continue;
        for (Register R : V.Members) {
          auto It = CrossOfReg.find(R);
          if (It == CrossOfReg.end())
            continue;
          CrossVal &CV = Cross[It->second];
          if (CV.ProducerSeg == S.SegIdx)
            continue;
          if (!llvm::is_contained(CV.ConsumerSegs, S.SegIdx))
            CV.ConsumerSegs.push_back(S.SegIdx);
          V.CrossIdx = It->second;
        }
      }
    }
    // Liveness over the segment graph.
    auto phiSrcLiveOut = [&](Segment &S, std::set<int> &Out) {
      if (!S.LastInBlock)
        return;
      for (PhiInfo &Phi : Phis)
        for (auto &In : Phi.Incoming)
          if (In.second == S.MBB) {
            auto It = CrossOfReg.find(In.first);
            if (It != CrossOfReg.end() &&
                Cross[It->second].ProducerSeg != S.SegIdx)
              Out.insert(It->second);
          }
    };
    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (int I = int(Segments.size()) - 1; I >= 0; --I) {
        Segment &S = Segments[I];
        std::set<int> NewOut;
        for (int Succ : S.SuccSegs)
          for (int Ci : Segments[Succ].LiveInCV) {
            // Phi destinations are defined at the successor block's
            // entry and established by the edge, not live-out of the
            // predecessor as themselves (their sources are).
            if (Cross[Ci].PhiIdx >= 0 && Segments[Succ].FirstInBlock &&
                Phis[Cross[Ci].PhiIdx].Block == Segments[Succ].MBB)
              continue; // only at block entry; intra-block segment
                        // successors still carry the phi value live
            NewOut.insert(Ci);
          }
        phiSrcLiveOut(S, NewOut);
        // Barrier-use values are live-out of their producer segment.
        for (Value &V : S.Values)
          if (V.CrossIdx >= 0 && V.Producer >= 0 && V.BarrierUse)
            NewOut.insert(V.CrossIdx);
        std::set<int> NewIn;
        for (int Ci : NewOut) {
          CrossVal &CV = Cross[Ci];
          if (CV.ProducerSeg == S.SegIdx)
            continue;
          if (CV.PhiIdx >= 0 && S.FirstInBlock &&
              Phis[CV.PhiIdx].Block == S.MBB)
            continue; // defined at block entry
          NewIn.insert(Ci);
        }
        for (int Ci = 0, E = Cross.size(); Ci < E; ++Ci)
          if (llvm::is_contained(Cross[Ci].ConsumerSegs, S.SegIdx) &&
              Cross[Ci].ProducerSeg != S.SegIdx)
            NewIn.insert(Ci);
        if (NewOut != S.LiveOutCV || NewIn != S.LiveInCV) {
          S.LiveOutCV = NewOut;
          S.LiveInCV = NewIn;
          Changed = true;
        }
      }
    }
    for (Segment &S : Segments) {
      for (int Ci : S.LiveInCV)
        Cross[Ci].LiveSegs.insert(S.SegIdx);
      for (int Ci : S.LiveOutCV)
        Cross[Ci].LiveSegs.insert(S.SegIdx);
    }
    for (CrossVal &CV : Cross) {
      if (CV.ProducerSeg >= 0)
        CV.LiveSegs.insert(CV.ProducerSeg);
      for (int C : CV.ConsumerSegs)
        CV.LiveSegs.insert(C);
      if (CV.PhiIdx >= 0) {
        CV.LiveSegs.insert(firstSegOf(Phis[CV.PhiIdx].Block));
        // The phi slot is established in each predecessor's last
        // segment: it must not collide there with a live-out value
        // established in the same segment (e.g. the phi source live
        // out of a latch to an exit block).
        for (auto &In : Phis[CV.PhiIdx].Incoming)
          for (Segment &S : Segments)
            if (S.MBB == In.second && S.LastInBlock)
              CV.LiveSegs.insert(S.SegIdx);
      }
    }
    // Call crossing and gap-forbidden hands.
    for (CrossVal &CV : Cross) {
      for (Segment &S : Segments) {
        bool Call = false;
        if (S.LiveOutCV.count(int(&CV - &Cross[0]))) {
          gapWriteHands(S.GapAfter, Call);
          if (Call)
            CV.CrossesCall = true;
        }
        if (S.LiveInCV.count(int(&CV - &Cross[0]))) {
          gapWriteHands(S.GapBefore, Call);
          if (Call)
            CV.CrossesCall = true;
        }
      }
    }
    // Induction chains: phi value incremented into its own latch input.
    for (PhiInfo &Phi : Phis) {
      for (auto &In : Phi.Incoming) {
        auto It = CrossOfReg.find(In.first);
        if (It == CrossOfReg.end())
          continue;
        CrossVal &Src = Cross[It->second];
        if (Src.ProducerSeg < 0)
          continue;
        Segment &PS = Segments[Src.ProducerSeg];
        Node &PN = PS.Nodes[PS.Values[Src.ProducerVal].Producer];
        if (PN.Kind != VK_RIOP && PN.Kind != VK_BINOP)
          continue;
        for (Register R : PN.Srcs) {
          auto Jt = CrossOfReg.find(R);
          if (Jt != CrossOfReg.end() && Jt->second == Phi.CrossIdx)
            St.InductionChains++;
        }
      }
    }
  }

  std::set<int> forbiddenHands(CrossVal &CV) {
    std::set<int> Forbidden;
    int Ci = int(&CV - &Cross[0]);
    for (Segment &S : Segments) {
      bool Call = false;
      if (S.LiveOutCV.count(Ci)) {
        auto Hands = gapWriteHands(S.GapAfter, Call);
        Forbidden.insert(Hands.begin(), Hands.end());
      }
      if (S.LiveInCV.count(Ci)) {
        auto Hands = gapWriteHands(S.GapBefore, Call);
        Forbidden.insert(Hands.begin(), Hands.end());
      }
    }
    // Phi establishment crosses the predecessor gap and join entry gap.
    if (CV.PhiIdx >= 0) {
      PhiInfo &Phi = Phis[CV.PhiIdx];
      for (auto &In : Phi.Incoming) {
        Segment &Pred = Segments[lastSegOf(In.second)];
        bool Call = false;
        auto Hands = gapWriteHands(Pred.GapAfter, Call);
        Forbidden.insert(Hands.begin(), Hands.end());
      }
      Segment &Join = Segments[firstSegOf(Phi.Block)];
      bool Call = false;
      auto Hands = gapWriteHands(Join.GapBefore, Call);
      Forbidden.insert(Hands.begin(), Hands.end());
    }
    return Forbidden;
  }

  void decideResidence() {
    // Invariant candidates first: defined outside every loop, used
    // inside one, no call/barrier crossing. Top two take h11/h12.
    SmallVector<int, 8> InvCands;
    for (int Ci = 0, E = Cross.size(); Ci < E; ++Ci) {
      CrossVal &CV = Cross[Ci];
      if (CV.ProducerSeg < 0 || CV.BarrierUse || CV.CrossesCall)
        continue;
      MachineBasicBlock *ProdBlock = Segments[CV.ProducerSeg].MBB;
      if (inLoop(ProdBlock))
        continue;
      bool UsedInLoop = false;
      for (int C : CV.ConsumerSegs)
        if (inLoop(Segments[C].MBB))
          UsedInLoop = true;
      if (UsedInLoop && !ForcedHomed.count(CV.Rep))
        InvCands.push_back(Ci);
    }
    llvm::sort(InvCands, [&](int A, int B) {
      return Cross[A].ConsumerSegs.size() > Cross[B].ConsumerSegs.size();
    });
    for (size_t I = 0; I < InvCands.size() && I < 2; ++I) {
      CrossVal &CV = Cross[InvCands[I]];
      CV.Invariant = true;
      CV.AgreedHand = 11 + int(I);
      CV.AgreedDist = 0;
      CV.Res = CrossVal::HandRes;
      St.InvariantExports++;
    }
    for (CrossVal &CV : Cross) {
      if (CV.Invariant)
        continue;
      bool Forced = ForcedHomed.count(CV.Rep) > 0;
      if (CV.BarrierUse || Forced) {
        CV.Res = CrossVal::HomedRes;
        CV.Home = CV.BarrierUse ? CrossVal::HomeBarrier
                                : CrossVal::HomeReach;
        continue;
      }
      if (CV.CrossesCall) {
        if (CV.Rematable && CV.PhiIdx < 0) {
          CV.Res = CrossVal::RematRes;
          for (int C : CV.ConsumerSegs)
            CV.RematSegs.insert(C);
          St.CallLiveAcrossRemat++;
        } else {
          CV.Res = CrossVal::HomedRes;
          CV.Home = CrossVal::HomeCall;
          St.CallLiveAcrossHomed++;
        }
        continue;
      }
      // A value with no allocator consumer (dead phi, barrier-only)
      // needs no residence.
      if (CV.ConsumerSegs.empty() && CV.PhiIdx < 0) {
        CV.Res = CrossVal::HomedRes;
        CV.Home = CrossVal::HomeOther;
        continue;
      }
      CV.Res = CrossVal::HandRes;
    }
    // Agreed (hand, distance) assignment: greedy by live span, avoid
    // (hand, dist) collisions among simultaneously live values and
    // hands the value's gaps write.
    SmallVector<int, 32> Order;
    for (int Ci = 0, E = Cross.size(); Ci < E; ++Ci)
      if (Cross[Ci].Res == CrossVal::HandRes && !Cross[Ci].Invariant)
        Order.push_back(Ci);
    auto span = [&](int Ci) {
      if (Cross[Ci].LiveSegs.empty())
        return 0;
      return *Cross[Ci].LiveSegs.rbegin() - *Cross[Ci].LiveSegs.begin();
    };
    llvm::sort(Order, [&](int A, int B) { return span(A) > span(B); });
    for (int Ci : Order) {
      CrossVal &CV = Cross[Ci];
      std::set<int> Forbidden = forbiddenHands(CV);
      int BestHand = -1, BestDist = 0, BestCost = INT_MAX;
      for (int H : FreeHands) {
        if (Forbidden.count(H))
          continue;
        for (int D = 0; D <= 15; ++D) {
          int Cost = D * 16;
          bool Collision = false;
          for (CrossVal &Other : Cross) {
            if (&Other == &CV || Other.Res != CrossVal::HandRes ||
                Other.AgreedHand != H)
              continue;
            bool Overlap = false;
            for (int Seg : CV.LiveSegs)
              if (Other.LiveSegs.count(Seg))
                Overlap = true;
            if (!Overlap)
              continue;
            if (Other.AgreedDist == D)
              Collision = true;
            Cost += 8;
          }
          if (!Collision && Cost < BestCost) {
            BestCost = Cost;
            BestHand = H;
            BestDist = D;
          }
        }
      }
      if (BestHand < 0) {
        CV.Res = CrossVal::HomedRes;
        CV.Home = CrossVal::HomeBarrier;
      } else {
        CV.AgreedHand = BestHand;
        CV.AgreedDist = BestDist;
      }
    }
    for (CrossVal &CV : Cross) {
      St.CrossValues++;
      if (CV.Res == CrossVal::HandRes)
        St.HandResident++;
      else
        St.HomedValues++;
    }
  }

  // Clone a rematerialisable producer computation into a consumer
  // segment, producing DstReg. Returns the segment value index.
  int cloneRemat(Segment &Dst, Segment &Src, Node &N, Register DstReg) {
    Node Clone = N;
    Clone.Idx = int(Dst.Nodes.size());
    Clone.Dst = DstReg;
    Clone.Chain = Clone.ChainPred = Clone.ChainSucc = -1;
    Clone.ChainPos = -1;
    Clone.Dropped = false;
    Clone.Folded = Clone.FoldedDrop = false;
    Clone.RematClone = true;
    Clone.Srcs.clear();
    if (N.Kind == VK_RIOP) {
      int SrcVi = valueIdx(Src, N.Srcs[0]);
      Value &SV = Src.Values[SrcVi];
      Node &Prod = Src.Nodes[SV.Producer];
      // Intermediate register: reuse the source register name in the
      // consumer segment (internal node, no MIR def is emitted).
      Register MidReg = N.Srcs[0];
      cloneRemat(Dst, Src, Prod, MidReg);
      Clone.Srcs.push_back(MidReg);
      Clone.Idx = int(Dst.Nodes.size());
    }
    int NodeIdx = int(Dst.Nodes.size());
    Clone.Idx = NodeIdx;
    Dst.Nodes.push_back(Clone);
    int Vi = valueIdx(Dst, DstReg);
    if (Vi < 0) {
      Value V;
      V.Rep = DstReg;
      V.Members.push_back(DstReg);
      Vi = int(Dst.Values.size());
      Dst.Values.push_back(V);
    }
    Dst.Values[Vi].Producer = NodeIdx;
    for (Register R : Clone.Srcs) {
      int SVi = valueIdx(Dst, R);
      if (SVi >= 0)
        Dst.Values[SVi].Consumers.push_back(NodeIdx);
    }
    St.Remats++;
    return Vi;
  }

  // Prepare segments for scheduling: entry values, remat clones, exit
  // establishment targets.
  void prepareSegments() {
    for (Segment &S : Segments) {
      // Rematerialised consumers.
      for (CrossVal &CV : Cross) {
        if (!CV.RematSegs.count(S.SegIdx))
          continue;
        Segment &PS = Segments[CV.ProducerSeg];
        Node &PN = PS.Nodes[PS.Values[CV.ProducerVal].Producer];
        for (Value &V : S.Values) {
          if (V.CrossIdx != int(&CV - &Cross[0]) || V.Producer >= 0)
            continue;
          Register DstReg = V.Rep;
          for (Register R : V.Members)
            if (CrossOfReg.count(R) &&
                CrossOfReg[R] == int(&CV - &Cross[0]))
              DstReg = R;
          cloneRemat(S, PS, PN, DstReg);
        }
      }
      // Agreed entry values: live-in hand-resident values plus phi
      // destinations defined at this block's entry.
      std::set<int> EntrySet;
      for (int Ci : S.LiveInCV)
        if (Cross[Ci].Res == CrossVal::HandRes)
          EntrySet.insert(Ci);
      if (S.FirstInBlock)
        for (PhiInfo &Phi : Phis)
          if (Phi.Block == S.MBB &&
              Cross[Phi.CrossIdx].Res == CrossVal::HandRes &&
              (S.LiveOutCV.count(Phi.CrossIdx) ||
               llvm::is_contained(Cross[Phi.CrossIdx].ConsumerSegs,
                                  S.SegIdx)))
            EntrySet.insert(Phi.CrossIdx);
      for (int Ci : EntrySet) {
        CrossVal &CV = Cross[Ci];
        int Vi = -1;
        for (int I = 0, E = S.Values.size(); I < E; ++I)
          if (S.Values[I].CrossIdx == Ci && S.Values[I].Producer < 0)
            Vi = I;
        if (Vi < 0) {
          Value V;
          V.Rep = CV.Rep;
          V.Members = CV.Regs;
          V.CrossIdx = Ci;
          Vi = int(S.Values.size());
          S.Values.push_back(V);
        }
        S.Values[Vi].Producer = -3; // agreed entry state
        S.Values[Vi].LiveOut = S.LiveOutCV.count(Ci) > 0;
        S.EntryCVs.push_back({Ci, Vi});
      }
      // Exit targets: hand-resident live-out values, plus phi edges
      // from this block (last segment) to successor phis.
      std::set<int> Targeted;
      for (int Ci : S.LiveOutCV) {
        CrossVal &CV = Cross[Ci];
        if (CV.Res != CrossVal::HandRes)
          continue;
        int Vi = -1;
        for (int I = 0, E = S.Values.size(); I < E; ++I)
          if (S.Values[I].CrossIdx == Ci)
            Vi = I;
        if (Vi < 0)
          continue; // produced value dropped as dead; nothing to leave
        // A phi value live out of its own latch: the back-edge edge
        // target establishes the next iteration's value in the agreed
        // slot; the old value for exit successors is preserved deeper
        // in the ring and its final distance is recorded instead.
        if (CV.PhiIdx >= 0 && S.LastInBlock) {
          bool IsLatch = false;
          for (LoopInfo &L : Loops)
            if (L.Header == Phis[CV.PhiIdx].Block &&
                llvm::is_contained(L.Latches, S.MBB))
              IsLatch = true;
          if (IsLatch) {
            S.PhiLiveOutCVs.push_back(Ci);
            S.Values[Vi].ExitUse = true;
            continue;
          }
        }
        ExitTarget T;
        T.Cross = Ci;
        T.SrcValue = Vi;
        T.SrcReg = CV.Rep;
        T.TargetDist = CV.AgreedDist;
        S.ExitTargets.push_back(T);
        S.Values[Vi].ExitUse = true;
        Targeted.insert(Ci);
      }
      if (S.LastInBlock) {
        for (int Pi = 0, E = Phis.size(); Pi < E; ++Pi) {
          PhiInfo &Phi = Phis[Pi];
          for (auto &In : Phi.Incoming) {
            if (In.second != S.MBB)
              continue;
            CrossVal &PhiCV = Cross[Phi.CrossIdx];
            ExitTarget T;
            T.Cross = Phi.CrossIdx;
            T.PhiIdx = Pi;
            T.SrcReg = In.first;
            T.TargetDist = PhiCV.AgreedDist;
            T.PhiHome = PhiCV.Res != CrossVal::HandRes;
            // Source value in this segment.
            int Vi = -1;
            auto It = CrossOfReg.find(In.first);
            if (It != CrossOfReg.end()) {
              CrossVal &SrcCV = Cross[It->second];
              for (int I = 0, VE = S.Values.size(); I < VE; ++I)
                if (S.Values[I].CrossIdx == It->second)
                  Vi = I;
              if (SrcCV.Res == CrossVal::RematRes) {
                // The phi edge is a rematerialising consumer even when
                // the source value is produced in this segment: the
                // original producer is dropped below when every
                // consumer rematerialises, so establishment must read
                // the clone, not the dropped producer.
                Segment &PS = Segments[SrcCV.ProducerSeg];
                Node &PN = PS.Nodes[PS.Values[SrcCV.ProducerVal].Producer];
                Vi = cloneRemat(S, PS, PN, In.first);
                // Rematerialise directly into the phi's agreed slot:
                // establishment then agrees with zero extra writes.
                if (PhiCV.Res == CrossVal::HandRes)
                  S.Values[Vi].CrossIdx = Phi.CrossIdx;
              }
            }
            if (Vi < 0) {
              Vi = valueIdx(S, In.first);
            }
            if (Vi < 0) {
              // Homed source: slot-load it at establishment time.
              Value V;
              V.Rep = In.first;
              V.Members.push_back(In.first);
              V.Producer = -1;
              Vi = int(S.Values.size());
              S.Values.push_back(V);
            }
            T.SrcValue = Vi;
            S.ExitTargets.push_back(T);
            S.Values[Vi].ExitUse = true;
          }
        }
      }
      recomputeDag(S);
    }
    // Producer nodes whose value is rematerialised at every consumer
    // and has no other use are dead.
    for (CrossVal &CV : Cross) {
      if (CV.Res != CrossVal::RematRes || CV.ProducerSeg < 0)
        continue;
      Segment &PS = Segments[CV.ProducerSeg];
      Value &V = PS.Values[CV.ProducerVal];
      bool InternalUse = false;
      for (int C : V.Consumers)
        if (!PS.Nodes[C].Dropped)
          InternalUse = true;
      if (!InternalUse && !V.BarrierUse && V.Producer >= 0 &&
          !PS.Nodes[V.Producer].RematClone) {
        // A phi-edge remat clone in the producer segment reuses the
        // source value index: its producer is the clone, which must
        // survive for establishment.
        PS.Nodes[V.Producer].Dropped = true;
        V.Producer = -2;
        V.LiveOut = false;
      }
    }
  }
};
} // namespace

namespace {

// Hand writes an exported node performs (must match emission exactly).
int exportWrites(const Node &N) {
  if (N.Kind == VK_LI) {
    int64_t V = N.Imm;
    if (V >= -(1LL << 25) && V < (1LL << 25))
      return 1;
    if (V >= -(1LL << 41) && V < (1LL << 41))
      return 1;
    uint64_t U = static_cast<uint64_t>(V);
    int W = 1;
    for (int Shift = 32; Shift >= 0; Shift -= 16) {
      W++; // shift
      if ((U >> Shift) & 0xFFFF)
        W++; // or
    }
    return W;
  }
  if (N.Kind == VK_FRAMEADDR)
    return 2; // ADDR_SLOT_DST expansion: LI + ADD, always two writes
  return 1;
}

struct Scheduler {
  Allocator &A;
  Segment &S;
  Stats &St;
  SmallVector<Action, 128> Seq;
  std::set<int> DoneNodes;       // compute nodes scheduled
  std::set<int> DoneDesc;        // mem nodes with descriptor scheduled
  std::set<std::pair<int, int>> DonePhase; // (node, hand)
  std::map<int, int> HandCounter;          // hand -> writes so far
  int DescCounter = 0; // result-allocating descriptors scheduled
  std::map<int, int> RemainingUses; // value -> unscheduled uses
  std::set<int> SlotLoaded;         // values materialised from slot
  std::set<int> LiveOutStored;      // value*64+reg index done (by value)
  int CursorColour = 0;
  bool Failed = false;
  std::map<int, int> ExitDist; // final distance of preserved phi values

  bool needsSlotStore(Value &V) {
    return V.Producer >= 0 && V.LiveOut &&
           (V.BarrierUse || V.CrossIdx < 0 ||
            A.Cross[V.CrossIdx].Res == CrossVal::HomedRes);
  }
  int exitUseCount(int Vi) {
    int N = 0;
    for (ExitTarget &T : S.ExitTargets)
      if (T.SrcValue == Vi)
        N++;
    return N;
  }

  Scheduler(Allocator &A, Segment &S) : A(A), S(S), St(A.St) {
    for (int H = 0; H < 16; ++H)
      HandCounter[H] = 0;
    // Agreed entry state: counters offset so each entry value sits at
    // its agreed distance on its agreed hand.
    for (auto &Entry : S.EntryCVs) {
      CrossVal &CV = A.Cross[Entry.first];
      int Dist = S.EntryDist.count(Entry.first)
                     ? S.EntryDist[Entry.first]
                     : CV.AgreedDist;
      HandCounter[CV.AgreedHand] =
          std::max(HandCounter[CV.AgreedHand], Dist);
    }
    for (auto &Entry : S.EntryCVs) {
      CrossVal &CV = A.Cross[Entry.first];
      int Dist = S.EntryDist.count(Entry.first)
                     ? S.EntryDist[Entry.first]
                     : CV.AgreedDist;
      Value &V = S.Values[Entry.second];
      V.Produced = true;
      V.Readable = true;
      V.Hand = CV.AgreedHand;
      V.HandWriteIdx = HandCounter[CV.AgreedHand] - Dist;
    }
    for (Node &N : S.Nodes)
      if (!N.Dropped && N.Kind == VK_PUBLISH) {
        St.PublishBursts++;
        break;
      }
    for (int I = 0, E = S.Values.size(); I < E; ++I) {
      Value &V = S.Values[I];
      int Uses = 0;
      for (int C : V.Consumers)
        if (!S.Nodes[C].Dropped)
          Uses++;
      Uses += exitUseCount(I);
      if (needsSlotStore(V))
        Uses++;
      RemainingUses[I] = Uses;
    }
  }

  int valIdx(Register R) { return A.valueIdx(S, R); }

  bool producerDone(int Vi) {
    Value &V = S.Values[Vi];
    if (V.Homed)
      return SlotLoaded.count(Vi) > 0 ||
             (V.LiveOut && RemainingUses[Vi] == 1);
    if (V.Producer == -3)
      return true; // agreed entry value
    if (V.Producer < 0)
      return SlotLoaded.count(Vi) > 0; // homed live-in
    Node &P = S.Nodes[V.Producer];
    if (P.Kind == VK_LOAD)
      return DonePhase.count({P.Idx, 13}) > 0;
    return DoneNodes.count(P.Idx) > 0;
  }
  bool chainStarted(int NodeIdx) {
    Node &N = S.Nodes[NodeIdx];
    if (N.Chain < 0)
      return DoneDesc.count(NodeIdx) > 0;
    int Head = S.Chains[N.Chain].Nodes.front();
    return DoneNodes.count(Head) > 0;
  }
  int slackOf(int Vi) {
    Value &V = S.Values[Vi];
    if (!V.Produced || RemainingUses[Vi] == 0)
      return INT_MAX;
    if (V.HandWriteIdx >= 0)
      return Reach - (HandCounter[V.Hand] - V.HandWriteIdx);
    if (V.WindowDescIdx >= 0)
      return WindowReach - (DescCounter - V.WindowDescIdx);
    return INT_MAX;
  }

  // Relay (or home) every pending value that the next write to Hand
  // (or next result descriptor, Hand<0) would push out of reach.
  bool remedyBeforeWrite(int Hand, int Writes, int Exclude = -1) {
    for (int Iter = 0; Iter < 64; ++Iter) {
      int Victim = -1;
      for (int I = 0, E = S.Values.size(); I < E; ++I) {
        Value &V = S.Values[I];
        if (I == Exclude || !V.Produced || RemainingUses[I] == 0 ||
            V.Homed)
          continue;
        if (Hand >= 0 && V.HandWriteIdx >= 0 && V.Hand == Hand &&
            HandCounter[Hand] + Writes - V.HandWriteIdx > Reach)
          Victim = I;
        if (Hand < 0 && V.WindowDescIdx >= 0 &&
            DescCounter + 1 - V.WindowDescIdx > WindowReach)
          Victim = I;
        if (Victim >= 0)
          break;
      }
      if (Victim < 0)
        return true;
      if (!relayValue(Victim))
        return false;
    }
    return false;
  }

  bool relayValue(int Vi) {
    Value &V = S.Values[Vi];
    if (!V.Readable)
      return false; // load phase not yet scheduled; caller retries
    // Invariant values on h11/h12 never relay or home inside the loop:
    // those hands are written zero times there, so they cannot expire.
    if (V.CrossIdx >= 0 && A.Cross[V.CrossIdx].Invariant &&
        A.inLoop(S.MBB))
      return false;
    // Already expired: cannot even read it to relay. Block fallback.
    if (V.HandWriteIdx >= 0 &&
        HandCounter[V.Hand] - V.HandWriteIdx > Reach) {
      St.FallbackReach++;
      return false;
    }
    if (V.WindowDescIdx >= 0 && DescCounter - V.WindowDescIdx > WindowReach) {
      St.FallbackWindow++;
      return false;
    }
    // Cost model: after eight relays, memory-home the value instead
    // (remedy ladder, design section 3.4; a relay is one instruction,
    // homing is a store descriptor plus a reload descriptor).
    if (V.Relays >= 8 && V.LiveOutRegs.size() <= 1) {
      Action Act;
      Act.Ty = Action::SlotStoreAct;
      Act.Value = Vi;
      Act.SlotReg = V.LiveOutRegs.empty() ? V.Rep : V.LiveOutRegs[0];
      V.HomedSlot = Act.SlotReg;
      Act.SlotDef = false;
      Seq.push_back(Act);
      V.Homed = true;
      V.HandWriteIdx = -1;
      V.WindowDescIdx = -1;
      SlotLoaded.erase(Vi);
      St.ValueFallback++;
      St.FallbackReach++;
      St.BoundaryHomes++;
      return true;
    }
    // Quietest free hand as relay target, provided the relay write
    // itself expires no other pending value on that hand (otherwise
    // that value would become unreadable before its own relay).
    // Non-recursive by construction: remedyBeforeWrite loops.
    int BestHand = -1, BestScore = INT_MAX;
    for (int H : FreeHands) {
      if (H == V.Hand && V.HandWriteIdx >= 0)
        continue; // relaying onto the same hand does not restart reach
      int Pending = 0;
      bool ExpiresOther = false;
      for (int I = 0, E = S.Values.size(); I < E; ++I) {
        Value &O = S.Values[I];
        if (I == Vi || !O.Produced || RemainingUses[I] == 0 || O.Homed)
          continue;
        if (O.Hand == H && O.HandWriteIdx >= 0) {
          Pending++;
          if (HandCounter[H] + 1 - O.HandWriteIdx > Reach)
            ExpiresOther = true;
        }
      }
      if (ExpiresOther)
        continue;
      int Score = Pending * 1024 + HandCounter[H];
      if (Score < BestScore) {
        BestScore = Score;
        BestHand = H;
      }
    }
    if (BestHand < 0) {
      // Every hand would expire another value: memory-home instead.
      if (V.LiveOutRegs.size() > 1)
        return false;
      Action Act;
      Act.Ty = Action::SlotStoreAct;
      Act.Value = Vi;
      Act.SlotReg = V.LiveOutRegs.empty() ? V.Rep : V.LiveOutRegs[0];
      V.HomedSlot = Act.SlotReg;
      Act.SlotDef = false;
      Seq.push_back(Act);
      V.Homed = true;
      V.HandWriteIdx = -1;
      V.WindowDescIdx = -1;
      SlotLoaded.erase(Vi);
      St.ValueFallback++;
      St.FallbackReach++;
      St.BoundaryHomes++;
      return true;
    }
    // Rematerialisation in the remedy ladder (D12): constants and
    // address arithmetic recompute into the target hand instead of a
    // relay move when that is no more expensive.
    if (V.Producer >= 0) {
      Node &P = S.Nodes[V.Producer];
      if (P.Kind == VK_LI || P.Kind == VK_LIADDR ||
          (P.Kind == VK_RDSPEC && P.Aux == SrcSp)) {
        Action Act;
        Act.Ty = Action::RematAct;
        Act.Value = Vi;
        Act.Node = P.Idx;
        Act.RelayHand = BestHand;
        Seq.push_back(Act);
        HandCounter[BestHand] += exportWrites(P);
        V.Hand = BestHand;
        V.HandWriteIdx = HandCounter[BestHand];
        V.WindowDescIdx = -1;
        V.Relays++;
        St.Remats++;
        return true;
      }
    }
    Action Act;
    Act.Ty = Action::RelayAct;
    Act.Value = Vi;
    Act.RelayHand = BestHand;
    Seq.push_back(Act);
    HandCounter[BestHand]++;
    V.Hand = BestHand;
    V.HandWriteIdx = HandCounter[BestHand];
    V.WindowDescIdx = -1;
    V.Relays++;
    St.Relays++;
    return true;
  }

  bool scheduleNode(Node &N) {
    Value *DstV = nullptr;
    if (N.Dst.isValid())
      DstV = &S.Values[valIdx(N.Dst)];
    bool Export = DstV && DstV->NeedsExport;
    if (Export && !remedyBeforeWrite(DstV->ExportHand, exportWrites(N)))
      return false;
    // Homed / live-in sources materialise before the consumer.
    for (Register R : N.Srcs) {
      int Vi = valIdx(R);
      Value &V = S.Values[Vi];
      if ((V.Producer == -1 || V.Homed) && !SlotLoaded.count(Vi))
        if (!scheduleSlotLoad(Vi))
          return false;
    }
    // Atomic stack capture/publish descriptor actions must not
    // interleave a pending user descriptor/phase pair.
    if (N.Kind == VK_CAPTURE_STACK || N.Kind == VK_PUBLISH_STACK) {
      for (Node &M : S.Nodes) {
        if (M.Dropped || !DoneDesc.count(M.Idx))
          continue;
        if (M.Kind == VK_LOAD && !DonePhase.count({M.Idx, 13}))
          return false;
        if (M.Kind == VK_STORE &&
            (!DonePhase.count({M.Idx, 14}) || !DonePhase.count({M.Idx, 15})))
          return false;
      }
    }
    if (N.Kind == VK_CAPTURE_STACK && !remedyBeforeWrite(-1, 1))
      return false;
    Action Act;
    Act.Ty = Action::NodeAct;
    Act.Node = N.Idx;
    Seq.push_back(Act);
    DoneNodes.insert(N.Idx);
    if (N.Chain >= 0)
      CursorColour = S.Chains[N.Chain].Colour;
    if (N.Kind == VK_CAPTURE)
      St.Captures++;
    if (N.Kind == VK_PUBLISH || N.Kind == VK_PUBLISH_STACK)
      St.Publishes++;
    if (DstV) {
      DstV->Produced = true;
      DstV->Readable = true;
      if (N.Kind == VK_CAPTURE_STACK) {
        DescCounter++;
        DstV->WindowDescIdx = DescCounter;
        DstV->HandWriteIdx = -1;
        St.Descriptors++;
      } else if (Export) {
        HandCounter[DstV->ExportHand] += exportWrites(N);
        DstV->Hand = DstV->ExportHand;
        DstV->HandWriteIdx = HandCounter[DstV->ExportHand];
      }
    }
    for (Register R : N.Srcs)
      RemainingUses[valIdx(R)]--;
    return true;
  }

  bool scheduleSlotLoad(int Vi) {
    // Atomic descriptor+phase: must not interleave between a user load
    // descriptor and its address phase (ordinal binding).
    for (Node &N : S.Nodes) {
      if (N.Dropped || !DoneDesc.count(N.Idx))
        continue;
      if (N.Kind == VK_LOAD && !DonePhase.count({N.Idx, 13}))
        return false; // caller retries after phase
      if (N.Kind == VK_STORE &&
          (!DonePhase.count({N.Idx, 14}) || !DonePhase.count({N.Idx, 15})))
        return false;
    }
    if (!remedyBeforeWrite(-1, 1))
      return false;
    Value &V = S.Values[Vi];
    Action Act;
    Act.Ty = Action::SlotLoadAct;
    Act.Value = Vi;
    Act.SlotReg = V.Homed ? V.HomedSlot : V.Rep;
    Seq.push_back(Act);
    DescCounter++;
    V.Produced = true;
    V.Readable = true;
    V.WindowDescIdx = DescCounter;
    V.HandWriteIdx = -1;
    SlotLoaded.insert(Vi);
    St.Descriptors++;
    return true;
  }

  bool scheduleDesc(Node &N) {
    if (N.Kind == VK_LOAD && !remedyBeforeWrite(-1, 1))
      return false;
    Action Act;
    Act.Ty = Action::DescAct;
    Act.Node = N.Idx;
    Seq.push_back(Act);
    DoneDesc.insert(N.Idx);
    St.Descriptors++;
    if (N.Kind == VK_LOAD) {
      DescCounter++;
      Value &V = S.Values[valIdx(N.Dst)];
      V.Produced = true;
      V.WindowDescIdx = DescCounter;
    }
    return true;
  }

  bool schedulePhase(Node &N, int Hand, Register SrcReg) {
    int Vi = valIdx(SrcReg);
    Value &V = S.Values[Vi];
    if ((V.Producer == -1 || V.Homed) && !SlotLoaded.count(Vi))
      if (!scheduleSlotLoad(Vi))
        return false;
    Action Act;
    Act.Ty = Action::PhaseAct;
    Act.Node = N.Idx;
    Act.PhaseHand = Hand;
    Seq.push_back(Act);
    DonePhase.insert({N.Idx, Hand});
    if (N.Kind == VK_LOAD)
      S.Values[valIdx(N.Dst)].Readable = true;
    RemainingUses[Vi]--;
    if (N.Kind == VK_LOAD)
      CursorColour = cursorAfterPhase(N, SrcReg);
    return true;
  }
  int cursorAfterPhase(Node &N, Register SrcReg) {
    Value &V = S.Values[valIdx(SrcReg)];
    if (V.Producer >= 0 && !V.NeedsExport && V.HandWriteIdx < 0 &&
        V.WindowDescIdx < 0) {
      Node &P = S.Nodes[V.Producer];
      if (P.Chain >= 0)
        return S.Chains[P.Chain].Colour;
    }
    return CursorColour;
  }

  bool scheduleLiveOut(int Vi) {
    for (Node &N : S.Nodes) {
      if (N.Dropped || !DoneDesc.count(N.Idx))
        continue;
      if (N.Kind == VK_LOAD && !DonePhase.count({N.Idx, 13}))
        return false; // caller retries after phase
      if (N.Kind == VK_STORE &&
          (!DonePhase.count({N.Idx, 14}) || !DonePhase.count({N.Idx, 15})))
        return false;
    }
    Value &V = S.Values[Vi];
    if (V.Homed) {
      // Already in rep slot; copy to other member slots if needed.
      RemainingUses[Vi]--;
      LiveOutStored.insert(Vi);
      return true;
    }
    for (Register R : V.LiveOutRegs) {
      Action Act;
      Act.Ty = Action::SlotStoreAct;
      Act.Value = Vi;
      Act.SlotReg = R;
      Act.SlotDef = V.Producer >= 0;
      Seq.push_back(Act);
    }
    RemainingUses[Vi]--;
    LiveOutStored.insert(Vi);
    St.BoundaryHomes++;
    if (V.CrossIdx >= 0) {
      switch (A.Cross[V.CrossIdx].Home) {
      case CrossVal::HomeCall: St.BoundaryCall++; break;
      case CrossVal::HomeBarrier: St.BoundaryBarrier++; break;
      case CrossVal::HomeReach: St.BoundaryReach++; break;
      case CrossVal::HomePhi: St.BoundaryPhi++; break;
      default: St.BoundaryOther++; break;
      }
    } else {
      St.BoundaryBarrier++;
    }
    return true;
  }

  bool allDone() {
    for (Node &N : S.Nodes) {
      if (N.Dropped)
        continue;
      if (N.isMem()) {
        if (!DoneDesc.count(N.Idx))
          return false;
        if (N.Kind == VK_LOAD && !DonePhase.count({N.Idx, 13}))
          return false;
        if (N.Kind == VK_STORE &&
            (!DonePhase.count({N.Idx, 14}) || !DonePhase.count({N.Idx, 15})))
          return false;
      } else if (!N.isBranch() && !DoneNodes.count(N.Idx)) {
        return false;
      }
    }
    for (int I = 0, E = S.Values.size(); I < E; ++I)
      if (needsSlotStore(S.Values[I]) && !LiveOutStored.count(I))
        return false;
    return true;
  }

  bool run() {
    // Homed phi entry copies: temp slot to phi home slot, before any
    // consumer slot load in this segment.
    if (S.FirstInBlock) {
      for (PhiInfo &Phi : A.Phis) {
        if (Phi.Block != S.MBB ||
            A.Cross[Phi.CrossIdx].Res == CrossVal::HandRes)
          continue;
        if (Phi.TempFI < 0)
          Phi.TempFI = A.MF.getFrameInfo().CreateStackObject(
              8, Align(8), false);
        int Vi = A.valueIdx(S, Phi.Dst);
        if (Vi < 0) {
          Value V;
          V.Rep = Phi.Dst;
          V.Members.push_back(Phi.Dst);
          V.Producer = -1;
          Vi = int(S.Values.size());
          S.Values.push_back(V);
          RemainingUses[Vi] = 0;
        }
        Action Load;
        Load.Ty = Action::SlotLoadAct;
        Load.Value = Vi;
        Load.SlotReg = Phi.Dst;
        Load.SlotFIOverride = Phi.TempFI;
        Seq.push_back(Load);
        DescCounter++;
        Action Store;
        Store.Ty = Action::SlotStoreAct;
        Store.Value = Vi;
        Store.SlotReg = Phi.Dst;
        Store.SlotDef = true;
        Seq.push_back(Store);
      }
    }
    // Descriptor order (ordinal constraint) and per-hand phase order.
    SmallVector<int, 32> DescOrder;
    for (Node &N : S.Nodes)
      if (!N.Dropped && N.isMem())
        DescOrder.push_back(N.Idx);
    llvm::sort(DescOrder, [&](int A, int B) {
      return S.Nodes[A].DescOrdinal < S.Nodes[B].DescOrdinal;
    });
    auto prevDescDone = [&](int NodeIdx) {
      for (int D : DescOrder) {
        if (D == NodeIdx)
          return true;
        if (!DoneDesc.count(D))
          return false;
      }
      return true;
    };
    // Phases dispatch in descriptor order across kinds: an unknown-mode
    // load phase before an older store's phases would resolve against
    // stale memory in program order (Sail contract breach), and a store
    // phase before an older load's phase would change its result.
    // Descriptors still allocate early; only phases serialise.
    auto prevPhaseDone = [&](int NodeIdx, int Hand) {
      (void)Hand;
      for (int D : DescOrder) {
        if (D == NodeIdx)
          return true;
        Node &DN = S.Nodes[D];
        if (!DoneDesc.count(D))
          return false;
        if (DN.Kind == VK_LOAD && !DonePhase.count({D, 13}))
          return false;
        if (DN.Kind == VK_STORE &&
            (!DonePhase.count({D, 14}) || !DonePhase.count({D, 15})))
          return false;
      }
      return true;
    };
    auto chainColourFree = [&](Node &N) {
      if (N.Chain < 0 || N.ChainPos != 0)
        return true;
      int Prev = S.Chains[N.Chain].PrevOnColour;
      if (Prev < 0)
        return true;
      Chain &PC = S.Chains[Prev];
      // Previous chain on this colour must be finished, and its fib
      // live-out stores done, before the colour is reused.
      for (int PN : PC.Nodes)
        if (!DoneNodes.count(PN))
          return false;
      Node &Tail = S.Nodes[PC.Nodes.back()];
      if (Tail.Dst.isValid()) {
        int Vi = valIdx(Tail.Dst);
        if (needsSlotStore(S.Values[Vi]) &&
            !S.Values[Vi].NeedsExport && !LiveOutStored.count(Vi))
          return false;
      }
      return true;
    };

    for (int Guard = 0; Guard < 100000 && !allDone(); ++Guard) {
      struct Cand {
        int Kind; // 0 node, 1 desc, 2 phase, 3 slotload, 4 liveout
        int Node = -1, Value = -1, Hand = 0;
        int Slack = INT_MAX, Level = 0, Height = 0, Delta = 0, Idx = 0;
      };
      SmallVector<Cand, 64> Cands;
      auto deltaTo = [&](int Colour) {
        return (Colour - CursorColour + 32) % 32;
      };
      for (Node &N : S.Nodes) {
        if (N.Dropped)
          continue;
        if (!N.isMem() && !N.isBranch() && !DoneNodes.count(N.Idx)) {
          if (N.ChainPred >= 0 && !DoneNodes.count(N.ChainPred))
            continue;
          if (!chainColourFree(N))
            continue;
          // ABI boundary ordering (ruling 36): captures read the
          // mailbox before any publish writes it; stack publishes
          // precede the mailbox burst; mailbox publishes descend so
          // slot i lands at h0.i.
          if (N.Kind == VK_PUBLISH || N.Kind == VK_PUBLISH_STACK) {
            bool Blocked = false;
            for (Node &M : S.Nodes) {
              if (M.Dropped || DoneNodes.count(M.Idx))
                continue;
              if (M.Kind == VK_CAPTURE)
                Blocked = true;
              if (N.Kind == VK_PUBLISH && M.Kind == VK_PUBLISH_STACK)
                Blocked = true;
              if (N.Kind == VK_PUBLISH && M.Kind == VK_PUBLISH &&
                  (M.Aux & 0xFF) > (N.Aux & 0xFF))
                Blocked = true;
            }
            if (Blocked)
              continue;
          }
          bool Ready = true;
          int Slack = INT_MAX;
          for (Register R : N.Srcs) {
            int Vi = valIdx(R);
            Value &V = S.Values[Vi];
            if (V.Producer >= 0 && !V.Homed && !producerDone(Vi))
              Ready = false;
            Slack = std::min(Slack, slackOf(Vi));
          }
          if (!Ready)
            continue;
          Cand C;
          C.Kind = 0; C.Node = N.Idx; C.Slack = Slack;
          C.Level = N.Level; C.Height = N.Height; C.Idx = N.Idx;
          C.Delta = N.Chain >= 0 ? deltaTo(S.Chains[N.Chain].Colour) : 0;
          Cands.push_back(C);
        }
        if (N.isMem() && !DoneDesc.count(N.Idx) && prevDescDone(N.Idx)) {
          // Descriptor at address-computation start (section 5.1).
          bool Started = true;
          for (Register R : N.Srcs) {
            Value &V = S.Values[valIdx(R)];
            if (V.Producer >= 0 && !chainStarted(V.Producer) &&
                !producerDone(valIdx(R)))
              Started = false;
          }
          if (Started) {
            Cand C;
            C.Kind = 1; C.Node = N.Idx; C.Level = N.Level;
            C.Height = N.Height; C.Idx = N.Idx;
            Cands.push_back(C);
          }
        }
        if (N.isMem() && DoneDesc.count(N.Idx)) {
          SmallVector<std::pair<int, Register>, 2> Phases;
          if (N.Kind == VK_LOAD)
            Phases.push_back({13, N.Srcs[0]});
          else {
            Phases.push_back({14, N.Srcs[0]});
            Phases.push_back({15, N.Srcs[1]});
          }
          for (auto &Ph : Phases) {
            if (DonePhase.count({N.Idx, Ph.first}))
              continue;
            if (!prevPhaseDone(N.Idx, Ph.first))
              continue;
            int Vi = valIdx(Ph.second);
            Value &V = S.Values[Vi];
            if (V.Producer >= 0 && !V.Homed && !producerDone(Vi))
              continue;
            Cand C;
            C.Kind = 2; C.Node = N.Idx; C.Hand = Ph.first;
            C.Slack = slackOf(Vi); C.Level = N.Level;
            C.Height = N.Height; C.Idx = N.Idx;
            Cands.push_back(C);
          }
        }
      }
      // Live-in slot loads for values with pending consumers.
      for (int I = 0, E = S.Values.size(); I < E; ++I) {
        Value &V = S.Values[I];
        if (V.Producer == -1 && RemainingUses[I] > 0 &&
            !SlotLoaded.count(I)) {
          Cand C;
          C.Kind = 3; C.Value = I; C.Level = 0; C.Height = 64; C.Idx = -1;
          Cands.push_back(C);
        }
        if (needsSlotStore(V) && !LiveOutStored.count(I) &&
            producerDone(I) &&
            RemainingUses[I] == 1 + exitUseCount(I)) {
          Cand C;
          C.Kind = 4; C.Value = I; C.Slack = slackOf(I);
          C.Level = 100000; C.Idx = INT_MAX;
          Cands.push_back(C);
        }
      }
      if (Cands.empty()) {
        St.FallbackJoin++;
        return false; // deadlock: block fallback
      }
      // Pending exported values: producing far ahead of consumption
      // saturates hand reach (9 hands x 32 slots); under pressure,
      // consumers win over new exports (feasibility > issue shape).
      int PendingExports = 0;
      for (int I = 0, E = S.Values.size(); I < E; ++I)
        if (S.Values[I].Produced && S.Values[I].HandWriteIdx >= 0 &&
            RemainingUses[I] > 0)
          PendingExports++;
      auto producesExport = [&](const Cand &C) {
        if (C.Kind != 0)
          return false;
        Node &N = S.Nodes[C.Node];
        return N.Dst.isValid() &&
               S.Values[valIdx(N.Dst)].NeedsExport;
      };
      // Priority: feasibility (deadline slack) > issue shape
      // (breadth-first level, critical height) > cursor > width.
      llvm::sort(Cands, [&](const Cand &A, const Cand &B) {
        if (PendingExports > 180) {
          bool PA = producesExport(A), PB = producesExport(B);
          if (PA != PB)
            return PB;
        }
        int UA = A.Slack <= 16 ? A.Slack : INT_MAX;
        int UB = B.Slack <= 16 ? B.Slack : INT_MAX;
        if (UA != UB) return UA < UB;
        if (A.Level != B.Level) return A.Level < B.Level;
        if (A.Height != B.Height) return A.Height > B.Height;
        int DA = A.Delta == 1 ? 0 : A.Delta == 0 ? 1 : 2;
        int DB = B.Delta == 1 ? 0 : B.Delta == 0 ? 1 : 2;
        if (DA != DB) return DA < DB;
        return A.Idx < B.Idx;
      });
      Cand C = Cands.front();
      bool Ok = true;
      switch (C.Kind) {
      case 0: Ok = scheduleNode(S.Nodes[C.Node]); break;
      case 1: Ok = scheduleDesc(S.Nodes[C.Node]); break;
      case 2: {
        Node &N = S.Nodes[C.Node];
        Register Src = C.Hand == 15 ? N.Srcs[1] : N.Srcs[0];
        Ok = schedulePhase(N, C.Hand, Src);
        break;
      }
      case 3: Ok = scheduleSlotLoad(C.Value); break;
      case 4: Ok = scheduleLiveOut(C.Value); break;
      }
      if (!Ok) {
        // Slot load blocked by awaiting phase: schedule that phase's
        // node chain instead on next iteration; if the chosen action
        // was anything else, this is a genuine failure.
        if (C.Kind == 3 || C.Kind == 0 || C.Kind == 2) {
          // Force progress: try remaining candidates in order.
          bool Progressed = false;
          for (size_t I = 1; I < Cands.size() && !Progressed; ++I) {
            Cand D = Cands[I];
            switch (D.Kind) {
            case 0: Progressed = scheduleNode(S.Nodes[D.Node]); break;
            case 1: Progressed = scheduleDesc(S.Nodes[D.Node]); break;
            case 2: {
              Node &N = S.Nodes[D.Node];
              Register Src = D.Hand == 15 ? N.Srcs[1] : N.Srcs[0];
              Progressed = schedulePhase(N, D.Hand, Src);
              break;
            }
            case 3: Progressed = scheduleSlotLoad(D.Value); break;
            case 4: Progressed = scheduleLiveOut(D.Value); break;
            }
          }
          if (Progressed)
            continue;
        }
        return false;
      }
    }
    if (!allDone())
      return false;
    if (!planEstablishments())
      return false;
    // Branch node last, after exit establishments: its condition or
    // target is read from allocator placement at the block end.
    for (Node &N : S.Nodes) {
      if (N.Dropped || !N.isBranch())
        continue;
      int Vi = valIdx(N.Srcs[0]);
      Value &V = S.Values[Vi];
      if ((V.Producer == -1 || V.Homed) && !SlotLoaded.count(Vi))
        if (!scheduleSlotLoad(Vi))
          return false;
      if (!readableNow(Vi))
        return false;
      Action Act;
      Act.Ty = Action::NodeAct;
      Act.Node = N.Idx;
      Seq.push_back(Act);
      DoneNodes.insert(N.Idx);
      RemainingUses[Vi]--;
    }
    return true;
  }

  bool readableNow(int Vi) {
    Value &V = S.Values[Vi];
    if (V.Homed)
      return SlotLoaded.count(Vi) > 0;
    if (V.Producer == -1)
      return SlotLoaded.count(Vi) > 0;
    if (V.HandWriteIdx >= 0)
      return HandCounter[V.Hand] - V.HandWriteIdx <= Reach;
    if (V.WindowDescIdx >= 0)
      return DescCounter - V.WindowDescIdx <= WindowReach;
    return V.Producer >= 0 || V.Producer == -3; // fiber-resident / entry
  }

  // Exit establishment: leave every hand-resident live-out value and
  // phi edge target at its agreed (hand, distance). Per hand, the
  // establishment write sequence has W writes; a republished value at
  // position W-1-D ends at distance D, pad fills the other positions,
  // and a value already on the hand at distance d agrees without its
  // own write when d + W == D (PAD equalisation where write counts
  // diverge, agreement where they already match, republish baseline
  // otherwise -- ruling D6).
  bool planEstablishments() {
    bool IsLatch = false;
    for (LoopInfo &L : A.Loops)
      if (llvm::is_contained(L.Latches, S.MBB))
        IsLatch = true;
    // Homed phi edge copies first (parallel-copy temp slot).
    for (ExitTarget &T : S.ExitTargets) {
      if (!T.PhiHome)
        continue;
      int Vi = T.SrcValue;
      Value &V = S.Values[Vi];
      if ((V.Producer == -1 || V.Homed) && !SlotLoaded.count(Vi))
        if (!scheduleSlotLoad(Vi))
          return false;
      if (!readableNow(Vi))
        return false;
      PhiInfo &Phi = A.Phis[T.PhiIdx];
      if (Phi.TempFI < 0)
        Phi.TempFI = A.MF.getFrameInfo().CreateStackObject(
            8, Align(8), false);
      // Store to the parallel-copy temp only; the join block copies
      // temp to the phi home at entry, so other outgoing edges from
      // this predecessor keep the old phi value.
      Action Store;
      Store.Ty = Action::SlotStoreAct;
      Store.Value = Vi;
      Store.SlotReg = Phi.Dst;
      Store.SlotFIOverride = Phi.TempFI;
      Seq.push_back(Store);
      St.BoundaryHomes++;
      St.BoundaryPhi++;
      RemainingUses[Vi]--;
    }
    // Group hand targets.
    std::map<int, SmallVector<ExitTarget *, 8>> ByHand;
    for (ExitTarget &T : S.ExitTargets)
      if (!T.PhiHome)
        ByHand[A.Cross[T.Cross].AgreedHand].push_back(&T);
    // Decide W and modes per hand before emitting anything, so source
    // expiry under other hands' writes can be remedied by relay.
    struct GroupPlan {
      int Hand = -1, W = 0;
      SmallVector<ExitTarget *, 8> Targets;
      std::set<int> PadAgree; // cross indices agreeing without a write
    };
    SmallVector<GroupPlan, 8> Groups;
    for (auto &KV : ByHand) {
      GroupPlan G;
      G.Hand = KV.first;
      G.Targets = KV.second;
      std::set<int> Dists;
      int MaxD = 0;
      for (ExitTarget *T : G.Targets) {
        int D = T->TargetDist;
        if (!Dists.insert(D).second) {
          St.FallbackJoin++;
          return false;
        }
        MaxD = std::max(MaxD, D);
      }
      auto padAgreeDist = [&](ExitTarget *T, int &Dist) {
        Value &V = S.Values[T->SrcValue];
        if (V.CrossIdx != T->Cross || V.Homed || V.HandWriteIdx < 0 ||
            V.Hand != G.Hand)
          return false;
        Dist = HandCounter[G.Hand] - V.HandWriteIdx;
        return Dist <= T->TargetDist;
      };
      // Candidate W values: all-republish baseline, plus each
      // pad-agreement W. Prefer fewest writes, then most agreements.
      SmallVector<int, 8> CandW{MaxD + 1};
      for (ExitTarget *T : G.Targets) {
        int Dist;
        if (padAgreeDist(T, Dist))
          CandW.push_back(T->TargetDist - Dist);
      }
      int BestW = -1, BestScore = INT_MAX;
      std::set<int> BestAgree;
      for (int W : CandW) {
        std::set<int> Agree;
        bool Feasible = true;
        for (ExitTarget *T : G.Targets) {
          int D = T->TargetDist;
          int Dist;
          if (padAgreeDist(T, Dist) && D - Dist == W)
            Agree.insert(T->Cross);
          else if (D >= W && !(W == 0 && D == 0))
            Feasible = false;
          if (W == 0 && !Agree.count(T->Cross))
            Feasible = false;
        }
        if (!Feasible)
          continue;
        int Score = W * 16 - int(Agree.size()) * 4 +
                    int(G.Targets.size() - Agree.size());
        if (Score < BestScore) {
          BestScore = Score;
          BestW = W;
          BestAgree = Agree;
        }
      }
      if (BestW < 0) {
        St.FallbackJoin++;
        return false;
      }
      // Invariant hands inside a loop: agreement only, zero writes.
      if ((G.Hand == 11 || G.Hand == 12) && A.inLoop(S.MBB) &&
          BestW != 0) {
        St.FallbackLoopDrift++;
        return false;
      }
      G.W = BestW;
      G.PadAgree = BestAgree;
      Groups.push_back(G);
    }
    // Relay sources that establishment writes would expire.
    std::map<int, int> WritesByHand;
    for (GroupPlan &G : Groups)
      WritesByHand[G.Hand] = G.W;
    auto relayIfExpiring = [&](int Vi) {
      Value &V = S.Values[Vi];
      if (V.HandWriteIdx < 0 || V.Homed)
        return true;
      int Dist = HandCounter[V.Hand] - V.HandWriteIdx;
      if (Dist + WritesByHand[V.Hand] <= Reach)
        return true;
      return relayValue(Vi);
    };
    for (GroupPlan &G : Groups)
      for (ExitTarget *T : G.Targets)
        if (!G.PadAgree.count(T->Cross))
          if (!relayIfExpiring(T->SrcValue))
            return false;
    for (Node &N : S.Nodes)
      if (!N.Dropped && N.isBranch())
        if (!relayIfExpiring(valIdx(N.Srcs[0])))
          return false;
    // Emit group by group.
    for (GroupPlan &G : Groups) {
      // Position -> target (republish), other positions pad.
      std::map<int, ExitTarget *> AtPos;
      for (ExitTarget *T : G.Targets) {
        if (G.PadAgree.count(T->Cross)) {
          if (G.W == 0)
            St.Agreements++;
          else
            St.PadAgreements++;
          if (IsLatch && A.Cross[T->Cross].PhiIdx >= 0) {
            if (G.W == 0)
              ;
            else
              St.BackedgePads++;
          }
          RemainingUses[T->SrcValue]--;
          continue;
        }
        int D = T->TargetDist;
        AtPos[G.W - 1 - D] = T;
      }
      int Pos = 0;
      while (Pos < G.W) {
        auto It = AtPos.find(Pos);
        if (It == AtPos.end()) {
          int Count = 0;
          while (Pos < G.W && !AtPos.count(Pos)) {
            Count++;
            Pos++;
          }
          Action Pad;
          Pad.Ty = Action::PadAct;
          Pad.Hand = G.Hand;
          Pad.Count = Count;
          Seq.push_back(Pad);
          HandCounter[G.Hand] += Count;
          St.Pads++;
          St.PadAmount += Count;
          if (IsLatch)
            St.BackedgePads++;
          continue;
        }
        ExitTarget *T = It->second;
        int Vi = T->SrcValue;
        Value &V = S.Values[Vi];
        if ((V.Producer == -1 || V.Homed) && !SlotLoaded.count(Vi))
          if (!scheduleSlotLoad(Vi))
            return false;
        if (!readableNow(Vi)) {
          St.FallbackReach++;
          return false;
        }
        Action Act;
        Act.Ty = Action::RepublishAct;
        Act.Value = Vi;
        Act.Cross = T->Cross;
        Act.Hand = G.Hand;
        Seq.push_back(Act);
        HandCounter[G.Hand]++;
        if (V.CrossIdx == T->Cross) {
          V.Hand = G.Hand;
          V.HandWriteIdx = HandCounter[G.Hand];
          V.WindowDescIdx = -1;
        }
        St.Republishes++;
        if (IsLatch && A.Cross[T->Cross].PhiIdx >= 0)
          St.BackedgeRepublishes++;
        RemainingUses[Vi]--;
        Pos++;
      }
    }
    // Record final distances of preserved old phi values.
    for (int Ci : S.PhiLiveOutCVs) {
      int Vi = -1;
      for (int I = 0, E = S.Values.size(); I < E; ++I)
        if (S.Values[I].CrossIdx == Ci)
          Vi = I;
      if (Vi < 0)
        return false;
      Value &V = S.Values[Vi];
      if (V.Homed || V.HandWriteIdx < 0)
        return false;
      int Dist = HandCounter[V.Hand] - V.HandWriteIdx;
      if (Dist > Reach)
        return false;
      ExitDist[Ci] = Dist;
      RemainingUses[Vi]--;
    }
    return true;
  }
};
} // namespace

namespace {

// Allocator intent for one emitted instruction, checked by re-walking
// the emitted sequence (design section 2.5).
struct SrcIntent {
  int Operand = -1; // MI operand index, -1 = implicit chain value
  int Value = -1;
  int Kind = 0; // 0 full src, 1 short src, 2 fib, 3 special (skip)
};
struct Intent {
  SmallVector<SrcIntent, 3> Srcs;
  int DstValue = -1; // segment value, or -(cross+2) for phi targets
  int DstWrites = 1; // hand/fiber writes of DstValue (LI chunks, frameaddr)
  int Placement = -1; // fiber colour, -1 = fiber-less
  int DescId = -1;    // descriptor identity (node idx or ~value)
  bool DescIsLoad = false;
  int PhaseHand = 0;
  int PhaseDescId = -1;
  int CaptureSlot = -1; // mailbox slot read (checker: before publishes)
  int PublishSlot = -1; // mailbox slot written (checker: descending)
  int PadHand = -1, PadCount = 0;
};

struct Emitter {
  Allocator &A;
  Segment &S;
  Stats &St;
  MachineBasicBlock &MBB;
  MachineBasicBlock::iterator It;
  SmallVector<MachineInstr *, 128> Emitted;
  std::map<MachineInstr *, Intent> Intents;
  std::map<int, int> HandCounter;
  int DescCounter = 0;
  int Cursor = 0;
  bool Failed = false;
  // Emission-time value locations (mirror scheduler simulation).
  struct Loc {
    int Hand = -1, HandWrite = -1, WindowDesc = -1, FibColour = -1;
  };
  SmallVector<Loc, 32> Locs;

  Emitter(Allocator &A, Segment &S)
      : A(A), S(S), St(A.St), MBB(*S.MBB), It(S.Insert) {
    for (int H = 0; H < 16; ++H)
      HandCounter[H] = 0;
    Locs.resize(S.Values.size());
    // Agreed entry state, mirroring the scheduler simulation.
    for (auto &Entry : S.EntryCVs) {
      CrossVal &CV = A.Cross[Entry.first];
      int Dist = S.EntryDist.count(Entry.first)
                     ? S.EntryDist[Entry.first]
                     : CV.AgreedDist;
      HandCounter[CV.AgreedHand] =
          std::max(HandCounter[CV.AgreedHand], Dist);
    }
    for (auto &Entry : S.EntryCVs) {
      CrossVal &CV = A.Cross[Entry.first];
      int Dist = S.EntryDist.count(Entry.first)
                     ? S.EntryDist[Entry.first]
                     : CV.AgreedDist;
      Loc &L = Locs[Entry.second];
      L.Hand = CV.AgreedHand;
      L.HandWrite = HandCounter[CV.AgreedHand] - Dist;
    }
  }
  int valIdx(Register R) { return A.valueIdx(S, R); }
  const MCInstrDesc &desc(unsigned Op) {
    return MBB.getParent()->getSubtarget().getInstrInfo()->get(Op);
  }
  MachineInstrBuilder build(unsigned Op, const DebugLoc &DL,
                            Intent In = Intent()) {
    MachineInstrBuilder MIB = BuildMI(MBB, It, DL, desc(Op));
    Emitted.push_back(MIB.getInstr());
    Intents[MIB.getInstr()] = In;
    int Size = desc(Op).getSize();
    if (Size == 2) St.Width16++;
    else if (Size == 4) St.Width32++;
    else if (Size == 6) St.Width48++;
    else if (Size == 8) St.Width64++;
    return MIB;
  }
  void emitSetf(int Colour) {
    if (Cursor == Colour)
      return;
    Intent In;
    In.Placement = Colour;
    build(DAGGER::SETF, DebugLoc(), In).addImm(Colour);
    Cursor = Colour;
    St.Setfs++;
  }
  int deltaTo(int Colour) { return (Colour - Cursor + 32) % 32; }
  void noteDelta(int D) {
    if (D == 0) St.Delta0++;
    else if (D == 1) St.Delta1++;
    else St.DeltaOther++;
  }

  // Packed full source operand naming value Vi for a consumer; records
  // intent. ChainFib=true when the consumer continues the producer fiber.
  int64_t srcOperand(int Vi, bool ChainFib, Intent &In, int OperandIdx) {
    Loc &L = Locs[Vi];
    SrcIntent SI;
    SI.Operand = OperandIdx;
    SI.Value = Vi;
    if (ChainFib) {
      SI.Kind = 2;
      In.Srcs.push_back(SI);
      return SrcFib;
    }
    if (L.HandWrite >= 0) {
      int Dist = HandCounter[L.Hand] - L.HandWrite;
      St.MaxHandDist = std::max(St.MaxHandDist, long(Dist));
      if (Dist < 0 || Dist > Reach)
        Failed = true;
      SI.Kind = 0;
      In.Srcs.push_back(SI);
      return srcHand(L.Hand, Dist);
    }
    if (L.WindowDesc >= 0) {
      int Dist = DescCounter - L.WindowDesc;
      St.MaxWindowDist = std::max(St.MaxWindowDist, long(Dist));
      if (Dist < 0 || Dist > WindowReach)
        Failed = true;
      SI.Kind = 0;
      In.Srcs.push_back(SI);
      return srcHand(13 + Dist / 32, Dist % 32);
    }
    // Fiber-resident (chain tail read by phase / live-out store).
    SI.Kind = 2;
    In.Srcs.push_back(SI);
    return SrcFib;
  }
  bool shortable(int Vi, int &Hand, int &Dist) {
    Loc &L = Locs[Vi];
    if (L.HandWrite >= 0) {
      Dist = HandCounter[L.Hand] - L.HandWrite;
      Hand = L.Hand;
      return Dist >= 0 && Dist <= 7;
    }
    if (L.WindowDesc >= 0) {
      Dist = DescCounter - L.WindowDesc;
      Hand = 13;
      return Dist >= 0 && Dist <= 7;
    }
    return false;
  }
  int64_t dstField(int Vi, bool Export, int Hand) {
    if (!Export)
      return daggeremit::DstFiber;
    Node &P = S.Nodes[S.Values[Vi].Producer];
    return P.ChainSucc >= 0 ? dstDual(Hand) : dstHand(Hand);
  }
  void noteDst(int Vi, bool Export, int Hand, int Writes, int Colour) {
    Loc &L = Locs[Vi];
    if (Export) {
      HandCounter[Hand] += Writes;
      L.Hand = Hand;
      L.HandWrite = HandCounter[Hand];
      L.WindowDesc = -1;
    }
    // Fiber register written unless this is a hand-only export.
    // Chainless producers (capture) place at the current cursor.
    Node &P = S.Nodes[S.Values[Vi].Producer];
    if (!Export || P.ChainSucc >= 0)
      L.FibColour = Colour;
    else
      L.FibColour = -1;
  }

  void emitNode(Node &N) {
    int Colour = N.Chain >= 0 ? S.Chains[N.Chain].Colour : Cursor;
    int DstVi = N.Dst.isValid() ? valIdx(N.Dst) : -1;
    bool Export = DstVi >= 0 && S.Values[DstVi].NeedsExport;
    int Hand = Export ? S.Values[DstVi].ExportHand : -1;
    int64_t Dst = DstVi >= 0 ? dstField(DstVi, Export, Hand) : daggeremit::DstFiber;
    Intent In;
    In.DstValue = DstVi;
    In.Placement = Colour;
    auto chainFib = [&](Register R) {
      int Vi = valIdx(R);
      Value &V = S.Values[Vi];
      // A chain producer that exports to a hand (non-tail live-out)
      // leaves the fiber register unchanged: the successor must read
      // the hand, not the stale fiber value.
      return V.Producer >= 0 && N.ChainPred == V.Producer &&
             !V.NeedsExport;
    };
    switch (N.Kind) {
    case VK_LI: {
      int64_t V = N.Imm;
      In.DstWrites = exportWrites(N);
      if (V >= -64 && V <= 63 && deltaTo(Colour) <= 3) {
        SrcIntent SI;
        SI.Operand = 2; SI.Kind = 3;
        In.Srcs.push_back(SI);
        noteDelta(deltaTo(Colour));
        build(DAGGER::ADDI32, N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(SrcZero).addImm(V);
      } else if (V >= -32768 && V <= 32767) {
        SrcIntent SI;
        SI.Operand = 2; SI.Kind = 3;
        In.Srcs.push_back(SI);
        build(DAGGER::ADDI48, N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(SrcZero).addImm(V);
      } else if (V >= -(1LL << 25) && V < (1LL << 25)) {
        build(DAGGER::LI48, N.DL, In).addImm(Colour).addImm(Dst).addImm(V);
      } else if (V >= -(1LL << 41) && V < (1LL << 41)) {
        build(DAGGER::LI64, N.DL, In).addImm(Colour).addImm(Dst).addImm(V);
      } else {
        // Chunk synthesis in the placement fiber; intermediate writes
        // carry the destination value identity for the checker.
        uint64_t U = static_cast<uint64_t>(V);
        Intent Step = In;
        Step.DstWrites = 1;
        build(DAGGER::LI48, N.DL, Step)
            .addImm(Colour).addImm(Dst)
            .addImm(static_cast<int64_t>(static_cast<int16_t>(U >> 48)));
        Cursor = Colour;
        for (int Shift = 32; Shift >= 0; Shift -= 16) {
          Intent Sh = In;
          Sh.DstWrites = 1;
          SrcIntent SI;
          SI.Operand = 2; SI.Value = DstVi; SI.Kind = Export ? 0 : 2;
          Sh.Srcs.push_back(SI);
          int64_t Back = Export ? srcHand(Hand, 0) : SrcFib;
          build(DAGGER::SLLI32, N.DL, Sh)
              .addImm(0).addImm(Dst).addImm(Back).addImm(16);
          uint64_t Chunk = (U >> Shift) & 0xFFFF;
          if (Chunk) {
            Intent Or = In;
            Or.DstWrites = 1;
            Or.Srcs.push_back(SI);
            build(DAGGER::ORI48, N.DL, Or)
                .addImm(Colour).addImm(Dst).addImm(Back)
                .addImm(static_cast<int64_t>(Chunk));
          }
        }
      }
      Cursor = Colour;
      St.AbsForms++;
      if (DstVi >= 0)
        noteDst(DstVi, Export, Hand, exportWrites(N), Colour);
      break;
    }
    case VK_LIADDR:
      build(DAGGER::LI64, N.DL, In).addImm(Colour).addImm(Dst).add(*N.Extra);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    case VK_FRAMEADDR: {
      In.DstWrites = 2;
      MachineInstrBuilder MIB = build(DAGGER::ADDR_SLOT_DST, N.DL, In);
      MIB.add(*N.Extra).addImm(0).addImm(Colour).addImm(Dst);
      Cursor = Colour;
      noteDst(DstVi, Export, Hand, 2, Colour);
      break;
    }
    case VK_RDSPEC: {
      SrcIntent SI;
      SI.Operand = 2; SI.Kind = 3;
      In.Srcs.push_back(SI);
      if (deltaTo(Colour) <= 3) {
        noteDelta(deltaTo(Colour));
        build(DAGGER::ADDI32, N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(N.Aux).addImm(0);
      } else {
        build(DAGGER::ADDI48, N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(N.Aux).addImm(0);
        St.AbsForms++;
      }
      Cursor = Colour;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_COPY: {
      int SrcVi = valIdx(N.Srcs[0]);
      bool Fib = chainFib(N.Srcs[0]);
      if (Fib && Export && deltaTo(Colour) <= 1) {
        // TAP.S: export the chain value without computing.
        SrcIntent SI;
        SI.Operand = -1; SI.Value = SrcVi; SI.Kind = 2;
        In.Srcs.push_back(SI);
        noteDelta(deltaTo(Colour));
        build(DAGGER::TAP_S, N.DL, In).addImm(deltaTo(Colour)).addImm(Hand);
      } else {
        int64_t Src = srcOperand(SrcVi, Fib, In, 2);
        if (deltaTo(Colour) <= 3) {
          noteDelta(deltaTo(Colour));
          build(DAGGER::ADDI32, N.DL, In)
              .addImm(deltaTo(Colour)).addImm(Dst).addImm(Src).addImm(0);
        } else {
          build(DAGGER::ADDI48, N.DL, In)
              .addImm(Colour).addImm(Dst).addImm(Src).addImm(0);
          St.AbsForms++;
        }
      }
      Cursor = Colour;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_BINOP: {
      int AVi = valIdx(N.Srcs[0]), BVi = valIdx(N.Srcs[1]);
      bool AFib = chainFib(N.Srcs[0]), BFib = chainFib(N.Srcs[1]);
      unsigned Op32 = rr32Of(N.Op());
      int SH = -1, SD = -1;
      bool Use32 = false, Swap = false;
      if (Op32 && deltaTo(Colour) <= 3) {
        if (!BFib && shortable(BVi, SH, SD))
          Use32 = true;
        else if (!AFib && commutative(N.Op()) && shortable(AVi, SH, SD)) {
          Use32 = true;
          Swap = true;
        }
      }
      if (Use32) {
        int FullVi = Swap ? BVi : AVi;
        bool FullFib = Swap ? BFib : AFib;
        int64_t Full = srcOperand(FullVi, FullFib, In, 2);
        SrcIntent SI;
        SI.Operand = 3; SI.Value = Swap ? AVi : BVi; SI.Kind = 1;
        In.Srcs.push_back(SI);
        noteDelta(deltaTo(Colour));
        build(Op32, N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(Full)
            .addImm((SH << 3) | SD);
      } else {
        int64_t A = srcOperand(AVi, AFib, In, 2);
        int64_t B = srcOperand(BVi, BFib, In, 3);
        build(N.Op(), N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(A).addImm(B);
        St.AbsForms++;
      }
      Cursor = Colour;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_RIOP: {
      int SrcVi = valIdx(N.Srcs[0]);
      bool Fib = chainFib(N.Srcs[0]);
      unsigned ChainOp = chainOf(N.Op());
      bool ChainImm = ChainOp && Fib && !Export &&
          ((N.Op() == DAGGER::ADDI48 && N.Imm >= -16 && N.Imm <= 15) ||
           (N.Op() != DAGGER::ADDI48 && N.Imm >= 0 && N.Imm <= 31));
      if (ChainImm) {
        if (deltaTo(Colour) > 1)
          emitSetf(Colour);
        SrcIntent SI;
        SI.Operand = -1; SI.Value = SrcVi; SI.Kind = 2;
        In.Srcs.push_back(SI);
        noteDelta(deltaTo(Colour));
        build(ChainOp, N.DL, In).addImm(deltaTo(Colour)).addImm(N.Imm);
      } else if (ri32Of(N.Op()) && deltaTo(Colour) <= 3 &&
                 riImmFits(N.Op(), N.Imm, 7)) {
        int64_t Src = srcOperand(SrcVi, Fib, In, 2);
        noteDelta(deltaTo(Colour));
        build(ri32Of(N.Op()), N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(Src).addImm(N.Imm);
      } else {
        int64_t Src = srcOperand(SrcVi, Fib, In, 2);
        build(N.Op(), N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(Src).addImm(N.Imm);
        St.AbsForms++;
      }
      Cursor = Colour;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_FP_BINOP: {
      int64_t A = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2);
      int64_t B = srcOperand(valIdx(N.Srcs[1]), chainFib(N.Srcs[1]), In, 3);
      build(N.Op(), N.DL, In)
          .addImm(Colour).addImm(Dst).addImm(A).addImm(B).addImm(7);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_FP_UNOP: {
      int64_t A = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2);
      if (N.Op() == DAGGER::FSQRT)
        build(N.Op(), N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(A).addImm(0).addImm(7);
      else
        build(N.Op(), N.DL, In).addImm(Colour).addImm(Dst).addImm(A);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_FMA: {
      int64_t A = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2);
      int64_t B = srcOperand(valIdx(N.Srcs[1]), chainFib(N.Srcs[1]), In, 3);
      int64_t C = srcOperand(valIdx(N.Srcs[2]), chainFib(N.Srcs[2]), In, 4);
      // RR3 placement field is a 3-bit delta, not absolute.
      if (deltaTo(Colour) > 7)
        emitSetf(Colour);
      noteDelta(deltaTo(Colour));
      build(DAGGER::FMA, N.DL, In)
          .addImm(deltaTo(Colour)).addImm(Dst).addImm(A).addImm(B).addImm(C);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_SEL: {
      int64_t C = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2);
      int64_t T = srcOperand(valIdx(N.Srcs[1]), chainFib(N.Srcs[1]), In, 3);
      int64_t F = srcOperand(valIdx(N.Srcs[2]), chainFib(N.Srcs[2]), In, 4);
      // RR3 placement field is a 3-bit delta, not absolute.
      if (deltaTo(Colour) > 7)
        emitSetf(Colour);
      noteDelta(deltaTo(Colour));
      build(DAGGER::SEL3, N.DL, In)
          .addImm(deltaTo(Colour)).addImm(Dst).addImm(C).addImm(T).addImm(F);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_CAPTURE: {
      int Slot = int(N.Aux & 0xFF);
      In.CaptureSlot = Slot;
      SrcIntent SI;
      SI.Operand = 2; SI.Kind = 3;
      In.Srcs.push_back(SI);
      if (deltaTo(Colour) <= 3) {
        noteDelta(deltaTo(Colour));
        build(DAGGER::ADDI32, N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(srcHand(0, Slot))
            .addImm(0);
      } else {
        build(DAGGER::ADDI48, N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(srcHand(0, Slot)).addImm(0);
        St.AbsForms++;
      }
      Cursor = Colour;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_PUBLISH: {
      int Slot = int(N.Aux & 0xFF);
      int SrcVi = valIdx(N.Srcs[0]);
      Loc &L = Locs[SrcVi];
      bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 && L.FibColour >= 0;
      Colour = Fib ? L.FibColour : Cursor;
      In.Placement = Colour;
      In.DstValue = -1;
      In.PublishSlot = Slot;
      int64_t Src = srcOperand(SrcVi, Fib, In, 2);
      if (deltaTo(Colour) <= 3) {
        noteDelta(deltaTo(Colour));
        build(DAGGER::ADDI32, N.DL, In)
            .addImm(deltaTo(Colour)).addImm(dstHand(0)).addImm(Src)
            .addImm(0);
      } else {
        build(DAGGER::ADDI48, N.DL, In)
            .addImm(Colour).addImm(dstHand(0)).addImm(Src).addImm(0);
        St.AbsForms++;
      }
      Cursor = Colour;
      break;
    }
    case VK_CAPTURE_STACK: {
      In.DescId = ~DstVi;
      In.DescIsLoad = true;
      In.Placement = Cursor;
      MachineInstrBuilder MIB =
          build(DAGGER::LOAD_INCOMING2, N.DL, In);
      MIB.addFrameIndex(A.dummyFI()).addImm(N.Aux).addImm(Cursor);
      DescCounter++;
      Loc &L = Locs[DstVi];
      L.WindowDesc = DescCounter;
      L.HandWrite = -1;
      break;
    }
    case VK_PUBLISH_STACK: {
      int SrcVi = valIdx(N.Srcs[0]);
      Loc &L = Locs[SrcVi];
      bool Fib = L.HandWrite < 0 && L.WindowDesc < 0;
      Colour = Fib && L.FibColour >= 0 ? L.FibColour : Cursor;
      In.Placement = Colour;
      In.DescId = ~SrcVi;
      In.DescIsLoad = false;
      In.PhaseHand = 15;
      In.PhaseDescId = ~SrcVi;
      In.DstValue = -1;
      int64_t Src = srcOperand(SrcVi, Fib, In, 2);
      emitSetf(Colour);
      MachineInstrBuilder MIB =
          build(DAGGER::STORE_OUTGOING2, N.DL, In);
      MIB.addFrameIndex(A.dummyFI()).addImm(N.Aux).addImm(Src)
          .addImm(Colour);
      Cursor = Colour;
      break;
    }
    case VK_BRCOND: {
      int SrcVi = valIdx(N.Srcs[0]);
      Loc &L = Locs[SrcVi];
      bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 && L.FibColour >= 0;
      Colour = Fib ? L.FibColour : Cursor;
      In.Placement = -1;
      In.DstValue = -1;
      if (Fib)
        emitSetf(Colour); // BRNZ fib source reads the cursor fiber
      int64_t Src = srcOperand(SrcVi, Fib, In, 0);
      build(DAGGER::BRNZ, N.DL, In).addImm(Src).addImm(6);
      Intent Jmp;
      Jmp.Placement = 0;
      build(DAGGER::JMPX, N.DL, Jmp)
          .addImm(0).addImm(SrcZero).add(*N.Extra2);
      build(DAGGER::JMPX, N.DL, Jmp)
          .addImm(0).addImm(SrcZero).add(*N.Extra);
      Cursor = 0;
      break;
    }
    case VK_BRIND: {
      int SrcVi = valIdx(N.Srcs[0]);
      Loc &L = Locs[SrcVi];
      bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 && L.FibColour >= 0;
      Colour = Fib ? L.FibColour : Cursor;
      In.Placement = -1;
      In.DstValue = -1;
      if (Fib)
        emitSetf(Colour);
      int64_t Src = srcOperand(SrcVi, Fib, In, 0);
      build(DAGGER::JMP48, N.DL, In).addImm(Src).addImm(0);
      Cursor = 0;
      break;
    }
    default:
      Failed = true;
      break;
    }
  }

  void emitDesc(Node &N) {
    Intent In;
    In.DescId = N.Idx;
    In.DescIsLoad = N.Kind == VK_LOAD;
    unsigned Bytes = unsigned(N.Aux & 0xFF);
    if (N.Kind == VK_LOAD) {
      int Kind = int((N.Aux >> 8) & 0xFF);
      In.DstValue = valIdx(N.Dst);
      build(DAGGER::LDOP16, N.DL, In)
          .addImm(sizeCode(Bytes)).addImm(1).addImm(0).addImm(Kind);
      DescCounter++;
      Loc &L = Locs[In.DstValue];
      L.WindowDesc = DescCounter;
      L.HandWrite = -1;
    } else {
      build(DAGGER::STOP16, N.DL, In)
          .addImm(sizeCode(Bytes)).addImm(0).addImm(0);
    }
  }

  void emitPhase(Node &N, int Hand) {
    Register SrcReg = Hand == 15 ? N.Srcs[1] : N.Srcs[0];
    int Vi = valIdx(SrcReg);
    Loc &L = Locs[Vi];
    bool Fib = L.HandWrite < 0 && L.WindowDesc < 0;
    int Colour = Fib ? L.FibColour : Cursor;
    if (Colour < 0)
      Colour = Cursor;
    Intent In;
    In.Placement = Colour;
    In.PhaseHand = Hand;
    In.PhaseDescId = N.Idx;
    int64_t Src = srcOperand(Vi, Fib, In, 2);
    if (deltaTo(Colour) <= 3) {
      noteDelta(deltaTo(Colour));
      build(DAGGER::ADDI32, N.DL, In)
          .addImm(deltaTo(Colour)).addImm(dstHand(Hand)).addImm(Src)
          .addImm(0);
    } else {
      build(DAGGER::ADDI48, N.DL, In)
          .addImm(Colour).addImm(dstHand(Hand)).addImm(Src).addImm(0);
      St.AbsForms++;
    }
    Cursor = Colour;
  }

  void emitRelay(Action &Act) {
    int Vi = Act.Value;
    Loc &L = Locs[Vi];
    bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 && L.FibColour >= 0;
    Intent In;
    In.DstValue = Vi;
    if (Fib && deltaTo(L.FibColour) <= 1) {
      In.Placement = L.FibColour;
      SrcIntent SI;
      SI.Operand = -1; SI.Value = Vi; SI.Kind = 2;
      In.Srcs.push_back(SI);
      noteDelta(deltaTo(L.FibColour));
      build(DAGGER::TAP_S, DebugLoc(), In)
          .addImm(deltaTo(L.FibColour)).addImm(Act.RelayHand);
      Cursor = L.FibColour;
    } else {
      int Colour = Fib ? L.FibColour : Cursor;
      In.Placement = Colour;
      int64_t Src = srcOperand(Vi, Fib, In, 2);
      if (deltaTo(Colour) <= 3) {
        noteDelta(deltaTo(Colour));
        // HAND destination: relay must not clobber the placement
        // fiber's chain value.
        build(DAGGER::ADDI32, DebugLoc(), In)
            .addImm(deltaTo(Colour)).addImm(dstHand(Act.RelayHand))
            .addImm(Src).addImm(0);
      } else {
        build(DAGGER::ADDI48, DebugLoc(), In)
            .addImm(Colour).addImm(dstHand(Act.RelayHand)).addImm(Src)
            .addImm(0);
        St.AbsForms++;
      }
      Cursor = Colour;
    }
    HandCounter[Act.RelayHand]++;
    L.Hand = Act.RelayHand;
    L.HandWrite = HandCounter[Act.RelayHand];
    L.WindowDesc = -1;
  }

  void emitSlotLoad(Action &Act) {
    int Vi = Act.Value;
    Intent In;
    In.DescId = ~Vi;
    In.DescIsLoad = true;
    In.DstValue = Vi;
    In.Placement = Cursor;
    MachineInstrBuilder MIB = build(DAGGER::LOAD_SLOT2, DebugLoc(), In);
    MIB.addFrameIndex(Act.SlotFIOverride >= 0 ? Act.SlotFIOverride
                                              : A.slotFI(Act.SlotReg))
        .addImm(0).addImm(Cursor);
    MIB.addUse(S.Values[Vi].Rep, RegState::Implicit);
    DescCounter++;
    Loc &L = Locs[Vi];
    L.WindowDesc = DescCounter;
    L.HandWrite = -1;
  }

  void emitSlotStore(Action &Act) {
    int Vi = Act.Value;
    Loc &L = Locs[Vi];
    bool Fib = L.HandWrite < 0 && L.WindowDesc < 0;
    int Colour = Fib && L.FibColour >= 0 ? L.FibColour : Cursor;
    Intent In;
    In.DescId = ~Vi;
    In.DescIsLoad = false;
    In.PhaseHand = 15;
    In.PhaseDescId = ~Vi;
    In.Placement = Colour;
    int64_t Src = srcOperand(Vi, Fib, In, 2);
    emitSetf(Colour); // STORE_SLOT2 data phase is delta-0 form
    MachineInstrBuilder MIB = build(DAGGER::STORE_SLOT2, DebugLoc(), In);
    MIB.addFrameIndex(Act.SlotFIOverride >= 0 ? Act.SlotFIOverride
                                              : A.slotFI(Act.SlotReg))
        .addImm(0).addImm(Src).addImm(Colour);
    if (Act.SlotDef)
      MIB.addDef(Act.SlotReg, RegState::Implicit);
    else
      MIB.addUse(Act.SlotReg, RegState::Implicit);
    Cursor = Colour;
  }

  void emitRepublish(Action &Act) {
    int Vi = Act.Value;
    Loc &L = Locs[Vi];
    bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 && L.FibColour >= 0;
    Intent In;
    // Destination identity: the segment value itself when the target is
    // this value, else the phi cross-block identity -(cross+2).
    In.DstValue = S.Values[Vi].CrossIdx == Act.Cross ? Vi : -(Act.Cross + 2);
    if (Fib && deltaTo(L.FibColour) <= 1) {
      In.Placement = L.FibColour;
      SrcIntent SI;
      SI.Operand = -1; SI.Value = Vi; SI.Kind = 2;
      In.Srcs.push_back(SI);
      noteDelta(deltaTo(L.FibColour));
      build(DAGGER::TAP_S, DebugLoc(), In)
          .addImm(deltaTo(L.FibColour)).addImm(Act.Hand);
      Cursor = L.FibColour;
    } else {
      int Colour = Fib ? L.FibColour : Cursor;
      In.Placement = Colour;
      int64_t Src = srcOperand(Vi, Fib, In, 2);
      if (deltaTo(Colour) <= 3) {
        noteDelta(deltaTo(Colour));
        build(DAGGER::ADDI32, DebugLoc(), In)
            .addImm(deltaTo(Colour)).addImm(dstHand(Act.Hand)).addImm(Src)
            .addImm(0);
      } else {
        build(DAGGER::ADDI48, DebugLoc(), In)
            .addImm(Colour).addImm(dstHand(Act.Hand)).addImm(Src).addImm(0);
        St.AbsForms++;
      }
      Cursor = Colour;
    }
    HandCounter[Act.Hand]++;
    if (S.Values[Vi].CrossIdx == Act.Cross) {
      L.Hand = Act.Hand;
      L.HandWrite = HandCounter[Act.Hand];
      L.WindowDesc = -1;
    }
  }

  void emitPad(Action &Act) {
    Intent In;
    In.Placement = -1;
    In.PadHand = Act.Hand;
    In.PadCount = Act.Count;
    build(DAGGER::PAD, DebugLoc(), In).addImm(Act.Hand).addImm(Act.Count);
    HandCounter[Act.Hand] += Act.Count;
  }

  void emitRemat(Action &Act) {
    int Vi = Act.Value;
    Node &N = S.Nodes[Act.Node];
    Intent In;
    In.DstValue = Vi;
    In.Placement = Cursor;
    In.DstWrites = exportWrites(N);
    int64_t Dst = dstHand(Act.RelayHand);
    if (N.Kind == VK_LI) {
      int64_t V = N.Imm;
      if (V >= -(1LL << 25) && V < (1LL << 25)) {
        build(DAGGER::LI48, N.DL, In).addImm(Cursor).addImm(Dst).addImm(V);
      } else if (V >= -(1LL << 41) && V < (1LL << 41)) {
        build(DAGGER::LI64, N.DL, In).addImm(Cursor).addImm(Dst).addImm(V);
      } else {
        uint64_t U = static_cast<uint64_t>(V);
        Intent Step = In;
        Step.DstWrites = 1;
        build(DAGGER::LI48, N.DL, Step)
            .addImm(Cursor).addImm(Dst)
            .addImm(static_cast<int64_t>(static_cast<int16_t>(U >> 48)));
        for (int Shift = 32; Shift >= 0; Shift -= 16) {
          Intent Sh = In;
          Sh.DstWrites = 1;
          SrcIntent SI;
          SI.Operand = 2; SI.Value = Vi; SI.Kind = 0;
          Sh.Srcs.push_back(SI);
          build(DAGGER::SLLI32, N.DL, Sh)
              .addImm(0).addImm(Dst).addImm(srcHand(Act.RelayHand, 0))
              .addImm(16);
          HandCounter[Act.RelayHand]++;
          uint64_t Chunk = (U >> Shift) & 0xFFFF;
          if (Chunk) {
            Intent Or = In;
            Or.DstWrites = 1;
            Or.Srcs.push_back(SI);
            build(DAGGER::ORI48, N.DL, Or)
                .addImm(Cursor).addImm(Dst)
                .addImm(srcHand(Act.RelayHand, 0))
                .addImm(static_cast<int64_t>(Chunk));
            HandCounter[Act.RelayHand]++;
          }
        }
        HandCounter[Act.RelayHand]++; // initial LI write
      }
    } else if (N.Kind == VK_LIADDR) {
      build(DAGGER::LI64, N.DL, In).addImm(Cursor).addImm(Dst).add(*N.Extra);
    } else if (N.Kind == VK_RDSPEC) {
      SrcIntent SI;
      SI.Operand = 2; SI.Kind = 3;
      In.Srcs.push_back(SI);
      build(DAGGER::ADDI48, N.DL, In)
          .addImm(Cursor).addImm(Dst).addImm(N.Aux).addImm(0);
    } else {
      Failed = true;
      return;
    }
    if (!(N.Kind == VK_LI && (N.Imm < -(1LL << 41) ||
                              N.Imm >= (1LL << 41))))
      HandCounter[Act.RelayHand] += exportWrites(N);
    Loc &L = Locs[Vi];
    L.Hand = Act.RelayHand;
    L.HandWrite = HandCounter[Act.RelayHand];
    L.WindowDesc = -1;
  }

  bool emit(SmallVector<Action, 128> &Seq) {
    bool Branched = false;
    for (Action &Act : Seq) {
      switch (Act.Ty) {
      case Action::NodeAct:
        if (S.Nodes[Act.Node].isBranch())
          Branched = true;
        emitNode(S.Nodes[Act.Node]);
        break;
      case Action::DescAct: emitDesc(S.Nodes[Act.Node]); break;
      case Action::PhaseAct:
        emitPhase(S.Nodes[Act.Node], Act.PhaseHand);
        break;
      case Action::RelayAct: emitRelay(Act); break;
      case Action::SlotLoadAct: emitSlotLoad(Act); break;
      case Action::SlotStoreAct: emitSlotStore(Act); break;
      case Action::RepublishAct: emitRepublish(Act); break;
      case Action::PadAct: emitPad(Act); break;
      case Action::RematAct: emitRemat(Act); break;
      }
      if (Failed)
        return false;
    }
    if (!Branched)
      emitSetf(0);
    return !Failed;
  }
};
} // namespace

namespace {

// Distance + ordinal checker (design section 2.5): independently
// re-walks the emitted segment, simulating hand stacks, the load-result
// window, fiber registers, cursor, and descriptor/phase ordinal queues,
// and asserts every encoded operand names the intended definition.
bool checkSegment(Emitter &E,
                  std::map<int, std::pair<int, int>> &ExitState) {
  std::map<int, SmallVector<int, 64>> HandStack;
  SmallVector<int, 128> Window;
  int FiberVal[32];
  for (int &F : FiberVal)
    F = -2;
  std::map<int, SmallVector<int, 32>> PhaseQueue;
  int Cursor = 0;
  // Agreed entry state: entry values at their agreed distances, other
  // ring slots unknown (-1).
  {
    std::map<int, int> MaxDist;
    auto entryDist = [&](int Ci) {
      return E.S.EntryDist.count(Ci) ? E.S.EntryDist.at(Ci)
                                     : E.A.Cross[Ci].AgreedDist;
    };
    for (auto &Entry : E.S.EntryCVs) {
      CrossVal &CV = E.A.Cross[Entry.first];
      MaxDist[CV.AgreedHand] =
          std::max(MaxDist[CV.AgreedHand], entryDist(Entry.first));
    }
    for (auto &KV : MaxDist)
      HandStack[KV.first].assign(KV.second + 1, -1);
    for (auto &Entry : E.S.EntryCVs) {
      CrossVal &CV = E.A.Cross[Entry.first];
      auto &Stack = HandStack[CV.AgreedHand];
      Stack[Stack.size() - 1 - entryDist(Entry.first)] = Entry.second;
    }
  }
  int LastPublishSlot = INT_MAX;
  long InvariantWrites = 0;
  auto noteHandWrite = [&](int Hand) {
    if ((Hand == 11 || Hand == 12) && E.A.inLoop(E.S.MBB))
      InvariantWrites++;
  };
  auto checkSrc = [&](int64_t Packed, const SrcIntent &SI, int Placement) {
    if (SI.Kind == 3)
      return true;
    if (SI.Kind == 2)
      return Placement >= 0 && FiberVal[Placement] == SI.Value;
    int Hand, Dist;
    if (SI.Kind == 1) {
      Hand = int(Packed >> 3) & 15;
      Dist = int(Packed) & 7;
    } else {
      Hand = int(Packed >> 5) & 15;
      Dist = int(Packed) & 31;
    }
    if (Hand >= 13) {
      int Combined = (Hand - 13) * 32 + Dist;
      return Combined < int(Window.size()) &&
             Window[Window.size() - 1 - Combined] == SI.Value;
    }
    if (Hand == 0 && Dist >= 28) {
      if (Dist == 30)
        return Placement >= 0 && FiberVal[Placement] == SI.Value;
      return true; // SP/LR/zero specials
    }
    auto &Stack = HandStack[Hand];
    return Dist < int(Stack.size()) &&
           Stack[Stack.size() - 1 - Dist] == SI.Value;
  };
  for (MachineInstr *MI : E.Emitted) {
    Intent &In = E.Intents[MI];
    unsigned Op = MI->getOpcode();
    int Size = MI->getDesc().getSize();
    int Placement = -1;
    if (Op == DAGGER::SETF) {
      Placement = int(MI->getOperand(0).getImm());
      Cursor = Placement;
    } else if (Op == DAGGER::LDOP16 || Op == DAGGER::STOP16 ||
               Op == DAGGER::PAD || Op == DAGGER::BRNZ ||
               Op == DAGGER::JMP48) {
      Placement = -1;
    } else if (Op == DAGGER::LOAD_SLOT2 ||
               Op == DAGGER::LOAD_INCOMING2) {
      Placement = Cursor;
    } else if (Op == DAGGER::STORE_SLOT2 ||
               Op == DAGGER::STORE_OUTGOING2) {
      Placement = int(MI->getOperand(3).getImm());
    } else if (Op == DAGGER::ADDR_SLOT_DST) {
      Placement = int(MI->getOperand(2).getImm());
    } else if (Size == 2 || Size == 4 || Op == DAGGER::SEL3 ||
               Op == DAGGER::FMA) {
      // Delta placement forms (RR3 SEL/FMA included).
      Placement = (Cursor + int(MI->getOperand(0).getImm())) % 32;
    } else {
      Placement = int(MI->getOperand(0).getImm()) & 31;
    }
    if (In.Placement >= 0 && Placement != In.Placement)
      return false;
    // ABI boundary order: captures before publishes, publishes
    // descending (ruling 36).
    if (In.CaptureSlot >= 0 && LastPublishSlot != INT_MAX)
      return false;
    if (In.PublishSlot >= 0) {
      if (In.PublishSlot >= LastPublishSlot)
        return false;
      LastPublishSlot = In.PublishSlot;
    }
    // Source operands read pre-instruction state. Branch sources are
    // operand 0 and may name the placement fiber through SrcFib.
    for (SrcIntent &SI : In.Srcs) {
      int64_t Packed = SI.Operand >= 0 ? MI->getOperand(SI.Operand).getImm()
                                       : 0;
      int SrcPlacement = Placement;
      if (SI.Kind == 2 && Placement < 0) {
        // Fiber source of a branch/republish: the value must sit in
        // some fiber register; the emitter chose the cursor fiber.
        SrcPlacement = Cursor;
      }
      if (!checkSrc(Packed, SI, SrcPlacement))
        return false;
    }
    // Descriptor / phase ordinal pairing.
    if (Op == DAGGER::LDOP16) {
      PhaseQueue[13].push_back(In.DescId);
      Window.push_back(In.DstValue);
    } else if (Op == DAGGER::STOP16) {
      PhaseQueue[14].push_back(In.DescId);
      PhaseQueue[15].push_back(In.DescId);
    } else if (Op == DAGGER::LOAD_SLOT2 ||
               Op == DAGGER::LOAD_INCOMING2) {
      PhaseQueue[13].push_back(In.DescId);
      if (PhaseQueue[13].front() != In.DescId)
        return false;
      PhaseQueue[13].erase(PhaseQueue[13].begin());
      Window.push_back(In.DstValue);
      HandStack[3].push_back(-1);
    } else if (Op == DAGGER::STORE_SLOT2 ||
               Op == DAGGER::STORE_OUTGOING2) {
      PhaseQueue[14].push_back(In.DescId);
      PhaseQueue[15].push_back(In.DescId);
      if (PhaseQueue[15].front() != In.DescId ||
          PhaseQueue[14].front() != In.DescId)
        return false;
      PhaseQueue[15].erase(PhaseQueue[15].begin());
      PhaseQueue[14].erase(PhaseQueue[14].begin());
      HandStack[3].push_back(-1);
    } else if (In.PhaseHand != 0) {
      auto &Q = PhaseQueue[In.PhaseHand];
      if (Q.empty() || Q.front() != In.PhaseDescId)
        return false;
      Q.erase(Q.begin());
      int64_t Dst = MI->getOperand(1).getImm();
      if ((Dst >> 4) != 2 || (Dst & 15) != In.PhaseHand)
        return false;
    }
    // PAD: null writes advancing the hand frontier.
    if (Op == DAGGER::PAD) {
      int Hand = int(MI->getOperand(0).getImm());
      int Count = int(MI->getOperand(1).getImm());
      if (Hand != In.PadHand || Count != In.PadCount || Hand >= 13)
        return false;
      for (int I = 0; I < Count; ++I) {
        HandStack[Hand].push_back(-1);
        noteHandWrite(Hand);
      }
    }
    // Destination write.
    if (In.DstValue != -1 && Op != DAGGER::LDOP16 &&
        Op != DAGGER::LOAD_SLOT2 && Op != DAGGER::LOAD_INCOMING2) {
      if (Op == DAGGER::TAP_S) {
        int Hand = int(MI->getOperand(1).getImm());
        HandStack[Hand].push_back(In.DstValue);
        noteHandWrite(Hand);
      } else if (Size == 2) { // CHAIN forms: fiber register only
        if (Placement >= 0)
          FiberVal[Placement] = In.DstValue;
      } else {
        int DstOp = Op == DAGGER::ADDR_SLOT_DST ? 3 : 1;
        int64_t Dst = MI->getOperand(DstOp).getImm();
        int Mode = int(Dst >> 4), Payload = int(Dst & 15);
        for (int W = 0; W < In.DstWrites; ++W) {
          if (Mode == 0 || Mode == 1) {
            if (Placement >= 0)
              FiberVal[Placement] = In.DstValue;
          }
          if (Mode == 1 || Mode == 2) {
            HandStack[Payload].push_back(In.DstValue);
            noteHandWrite(Payload);
          }
        }
      }
    }
    if (Placement >= 0 && Op != DAGGER::LOAD_SLOT2 &&
        Op != DAGGER::LOAD_INCOMING2)
      Cursor = Placement;
  }
  E.St.InvariantLoopWrites += InvariantWrites;
  if (InvariantWrites > 0)
    return false;
  // Exit agreement: every hand target sits at its agreed slot.
  for (ExitTarget &T : E.S.ExitTargets) {
    if (T.PhiHome)
      continue;
    CrossVal &CV = E.A.Cross[T.Cross];
    auto &Stack = HandStack[CV.AgreedHand];
    int Identity = E.S.Values[T.SrcValue].CrossIdx == T.Cross
                       ? T.SrcValue
                       : -(T.Cross + 2);
    if (T.TargetDist >= int(Stack.size()) ||
        Stack[Stack.size() - 1 - T.TargetDist] != Identity)
      return false;
    ExitState[T.Cross] = {CV.AgreedHand, T.TargetDist};
  }
  return true;
}

// Memory-home expansion of one virtual node (block/function fallback and
// the layered-fallback floor): skeleton template shape, h1 compute.
void expandNodeMemoryHome(Allocator &A, Segment &S, Node &N,
                          MachineBasicBlock::iterator It) {
  MachineBasicBlock &MBB = *S.MBB;
  DebugLoc DL = N.DL;
  auto loadToHand = [&](Register R, int Hand) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                         DAGGER::LOAD_SLOT));
    MIB.addFrameIndex(A.slotFI(R)).addImm(0);
    MIB.addUse(R, RegState::Implicit);
    emitMoveToHand(MBB, It, DL, Hand, srcWindow());
  };
  auto loadWindow = [&](Register R) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                         DAGGER::LOAD_SLOT));
    MIB.addFrameIndex(A.slotFI(R)).addImm(0);
    MIB.addUse(R, RegState::Implicit);
  };
  auto storeHand = [&](Register R, int Hand) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                         DAGGER::STORE_SLOT));
    MIB.addFrameIndex(A.slotFI(R)).addImm(0).addImm(srcHand(Hand, 0));
    MIB.addDef(R, RegState::Implicit);
  };
  auto storeWindow = [&](Register R) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                         DAGGER::STORE_SLOT));
    MIB.addFrameIndex(A.slotFI(R)).addImm(0).addImm(srcWindow());
    MIB.addDef(R, RegState::Implicit);
  };
  switch (N.Kind) {
  case VK_LI:
    emitLi(MBB, It, DL, 1, N.Imm);
    storeHand(N.Dst, 1);
    break;
  case VK_LIADDR:
    BuildMI(MBB, It, DL,
            MBB.getParent()->getSubtarget().getInstrInfo()->get(
                DAGGER::LI64))
        .addImm(0).addImm(dstDual(1)).add(*N.Extra);
    storeHand(N.Dst, 1);
    break;
  case VK_FRAMEADDR: {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                         DAGGER::ADDR_SLOT));
    MIB.add(*N.Extra).addImm(0);
    storeHand(N.Dst, 1);
    break;
  }
  case VK_RDSPEC:
    emitMoveToHand(MBB, It, DL, 1, N.Aux);
    storeHand(N.Dst, 1);
    break;
  case VK_COPY:
    loadWindow(N.Srcs[0]);
    storeWindow(N.Dst);
    break;
  case VK_BINOP:
    loadToHand(N.Srcs[0], 1);
    loadWindow(N.Srcs[1]);
    emit(MBB, It, DL, N.Op(), {0, dstDual(1), srcHand(1, 0), srcWindow()});
    storeHand(N.Dst, 1);
    break;
  case VK_RIOP:
    loadToHand(N.Srcs[0], 1);
    emit(MBB, It, DL, N.Op(), {0, dstDual(1), srcHand(1, 0), N.Imm});
    storeHand(N.Dst, 1);
    break;
  case VK_FP_BINOP:
    loadToHand(N.Srcs[0], 1);
    loadWindow(N.Srcs[1]);
    emit(MBB, It, DL, N.Op(),
         {0, dstDual(1), srcHand(1, 0), srcWindow(), 7});
    storeHand(N.Dst, 1);
    break;
  case VK_FP_UNOP:
    loadToHand(N.Srcs[0], 1);
    if (N.Op() == DAGGER::FSQRT)
      emit(MBB, It, DL, N.Op(), {0, dstDual(1), srcHand(1, 0), 0, 7});
    else
      emit(MBB, It, DL, N.Op(), {0, dstDual(1), srcHand(1, 0)});
    storeHand(N.Dst, 1);
    break;
  case VK_FMA:
    loadToHand(N.Srcs[0], 1);
    loadToHand(N.Srcs[1], 2);
    loadWindow(N.Srcs[2]);
    emit(MBB, It, DL, DAGGER::FMA,
         {0, dstDual(1), srcHand(1, 0), srcHand(2, 0), srcWindow()});
    storeHand(N.Dst, 1);
    break;
  case VK_SEL:
    loadToHand(N.Srcs[2], 1);
    loadToHand(N.Srcs[1], 2);
    loadWindow(N.Srcs[0]);
    emit(MBB, It, DL, DAGGER::SEL3,
         {0, dstDual(1), srcWindow(), srcHand(2, 0), srcHand(1, 0)});
    storeHand(N.Dst, 1);
    break;
  case VK_LOAD: {
    unsigned Bytes = unsigned(N.Aux & 0xFF);
    int Kind = int((N.Aux >> 8) & 0xFF);
    loadToHand(N.Srcs[0], 1);
    emitLoadDesc(MBB, It, DL, Bytes, Kind);
    emitPhase(MBB, It, DL, 13, srcHand(1, 0));
    storeWindow(N.Dst);
    break;
  }
  case VK_STORE: {
    unsigned Bytes = unsigned(N.Aux & 0xFF);
    loadToHand(N.Srcs[0], 1);
    loadToHand(N.Srcs[1], 2);
    emitStoreDesc(MBB, It, DL, Bytes);
    emitPhase(MBB, It, DL, 14, srcHand(1, 0));
    emitPhase(MBB, It, DL, 15, srcHand(2, 0));
    break;
  }
  case VK_CAPTURE:
    emitMoveToHand(MBB, It, DL, 1, srcHand(0, int(N.Aux & 0xFF)));
    storeHand(N.Dst, 1);
    break;
  case VK_PUBLISH:
    loadWindow(N.Srcs[0]);
    emitAddi(MBB, It, DL, dstDual(0), srcWindow(), 0);
    break;
  case VK_CAPTURE_STACK: {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                         DAGGER::LOAD_INCOMING));
    MIB.addFrameIndex(A.dummyFI()).addImm(N.Aux);
    emitMoveToHand(MBB, It, DL, 1, srcWindow());
    storeHand(N.Dst, 1);
    break;
  }
  case VK_PUBLISH_STACK: {
    loadToHand(N.Srcs[0], 1);
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                         DAGGER::STORE_OUTGOING));
    MIB.addFrameIndex(A.dummyFI()).addImm(N.Aux).addImm(srcHand(1, 0));
    break;
  }
  case VK_BRCOND:
    loadWindow(N.Srcs[0]);
    emit(MBB, It, DL, DAGGER::BRNZ, {srcWindow(), 6});
    BuildMI(MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                             DAGGER::JMPX))
        .addImm(0).addImm(SrcZero).add(*N.Extra2);
    BuildMI(MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                             DAGGER::JMPX))
        .addImm(0).addImm(SrcZero).add(*N.Extra);
    break;
  case VK_BRIND:
    loadToHand(N.Srcs[0], 1);
    emit(MBB, It, DL, DAGGER::JMP48, {srcHand(1, 0), 0});
    break;
  }
}

// Homed-phi edge copy in a fallback block: source slot -> temp slot ->
// phi destination slot (parallel-copy safe).
void expandPhiEdgeHome(Allocator &A, Segment &S, PhiInfo &Phi,
                       Register SrcReg) {
  MachineBasicBlock &MBB = *S.MBB;
  auto It = S.Insert;
  DebugLoc DL;
  if (Phi.TempFI < 0)
    Phi.TempFI =
        A.MF.getFrameInfo().CreateStackObject(8, Align(8), false);
  auto loadSlotFI = [&](int FI, Register R, bool Def) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                         DAGGER::LOAD_SLOT));
    MIB.addFrameIndex(FI).addImm(0);
    if (Def)
      MIB.addDef(R, RegState::Implicit);
    else
      MIB.addUse(R, RegState::Implicit);
  };
  auto storeSlotFI = [&](int FI, Register R, bool Def) {
    MachineInstrBuilder MIB = BuildMI(
        MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                         DAGGER::STORE_SLOT));
    MIB.addFrameIndex(FI).addImm(0).addImm(srcWindow());
    if (Def)
      MIB.addDef(R, RegState::Implicit);
    else
      MIB.addUse(R, RegState::Implicit);
  };
  loadSlotFI(A.slotFI(SrcReg), SrcReg, false);
  storeSlotFI(Phi.TempFI, Phi.Dst, false);
}

// Homed-phi entry copy in a fallback join block: temp slot to phi home.
void expandPhiEntryHome(Allocator &A, Segment &S, PhiInfo &Phi) {
  MachineBasicBlock &MBB = *S.MBB;
  auto It = S.Insert;
  DebugLoc DL;
  if (Phi.TempFI < 0)
    Phi.TempFI =
        A.MF.getFrameInfo().CreateStackObject(8, Align(8), false);
  MachineInstrBuilder Load = BuildMI(
      MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                       DAGGER::LOAD_SLOT));
  Load.addFrameIndex(Phi.TempFI).addImm(0);
  Load.addUse(Phi.Dst, RegState::Implicit);
  MachineInstrBuilder Store = BuildMI(
      MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                       DAGGER::STORE_SLOT));
  Store.addFrameIndex(A.slotFI(Phi.Dst)).addImm(0).addImm(srcWindow());
  Store.addDef(Phi.Dst, RegState::Implicit);
}

struct DAGGERAllocPass : public MachineFunctionPass {
  static char ID;
  DAGGERAllocPass() : MachineFunctionPass(ID) {}
  StringRef getPassName() const override { return "DAGGER allocation 4b"; }
  bool runOnMachineFunction(MachineFunction &MF) override;
};
char DAGGERAllocPass::ID = 0;

bool DAGGERAllocPass::runOnMachineFunction(MachineFunction &MF) {
  if (!allocEnabled())
    return false;
  Stats St;
  // Layered fallback state (ruling D2): value homing first, then block
  // memory-home expansion, then whole-function expansion. Each attempt
  // replans the function; only the final attempt's code and statistics
  // (plus cumulative fallback/checker counters) survive.
  std::set<Register> ForcedHomed;
  std::set<MachineBasicBlock *> FallbackBlocks;
  bool FunctionFallback = false;
  bool Corrupted = false;
  long CumulativeValueFallback = 0, CumulativeBlockFallback = 0;
  long CumulativeFunctionFallback = 0, CumulativeCheckerRejected = 0;
  long CumulativeCheckerFailed = 0;

  for (int Attempt = 0; Attempt < 512; ++Attempt) {
    Stats AttemptSt;
    Allocator A(MF, AttemptSt);
    A.ForcedHomed = ForcedHomed;
    A.FallbackBlocks = FallbackBlocks;
    A.buildCFG();
    A.discoverCross();
    A.decideResidence();
    A.prepareSegments();

    struct Plan {
      bool Ok = false;
      SmallVector<Action, 128> Seq;
      std::map<int, int> ExitDist;
    };
    SmallVector<Plan, 32> Plans(A.Segments.size());
    int FailedSeg = -1;
    for (Segment &S : A.Segments) {
      if (FunctionFallback || FallbackBlocks.count(S.MBB))
        continue;
      // Phi values live out of a latch sit deeper at exit-block entry
      // by the back-edge establishment writes (recorded by the latch
      // segment's plan, scheduled earlier in RPO).
      for (auto &Entry : S.EntryCVs) {
        CrossVal &CV = A.Cross[Entry.first];
        if (CV.PhiIdx < 0 || A.Phis[CV.PhiIdx].Block == S.MBB)
          continue;
        for (Segment &Pred : A.Segments) {
          if (!llvm::is_contained(Pred.SuccSegs, S.SegIdx))
            continue;
          auto It = Plans[Pred.SegIdx].ExitDist.find(Entry.first);
          if (It != Plans[Pred.SegIdx].ExitDist.end())
            S.EntryDist[Entry.first] = It->second;
        }
      }
      A.formFibers(S);
      A.assignHands(S);
      Scheduler Sch(A, S);
      Plans[S.SegIdx].Ok = Sch.run();
      Plans[S.SegIdx].Seq = Sch.Seq;
      Plans[S.SegIdx].ExitDist = Sch.ExitDist;
      if (!Plans[S.SegIdx].Ok && FailedSeg < 0)
        FailedSeg = S.SegIdx;
    }

    auto escalate = [&](int SegIdx) {
      // Home cross-block values touching the failing segment; if none
      // remain, fall back its block; if that is already done, the
      // whole function.
      if (SegIdx >= 0) {
        Segment &S = A.Segments[SegIdx];
        bool HomedAny = false;
        auto tryHome = [&](int Ci) {
          if (Ci < 0)
            return;
          CrossVal &CV = A.Cross[Ci];
          if (CV.Res == CrossVal::HandRes &&
              !ForcedHomed.count(CV.Rep)) {
            ForcedHomed.insert(CV.Rep);
            HomedAny = true;
          }
        };
        for (int Ci : S.LiveInCV)
          tryHome(Ci);
        for (int Ci : S.LiveOutCV)
          tryHome(Ci);
        for (ExitTarget &T : S.ExitTargets)
          tryHome(T.Cross);
        for (Value &V : S.Values)
          tryHome(V.CrossIdx);
        if (HomedAny) {
          CumulativeValueFallback++;
          return;
        }
        if (!FallbackBlocks.count(S.MBB)) {
          FallbackBlocks.insert(S.MBB);
          CumulativeBlockFallback++;
          // Values crossing a fallback block must home: its expansion
          // stores slots, and consumers must read slots.
          for (CrossVal &CV : A.Cross)
            if (CV.Res == CrossVal::HandRes)
              for (int Seg : CV.LiveSegs)
                if (A.Segments[Seg].MBB == S.MBB)
                  ForcedHomed.insert(CV.Rep);
          return;
        }
      }
      if (!FunctionFallback) {
        FunctionFallback = true;
        CumulativeFunctionFallback++;
      }
    };

    if (FailedSeg >= 0 && !FunctionFallback) {
      escalate(FailedSeg);
      continue;
    }

    // Emit allocated segments; expand fallback blocks memory-home.
    SmallVector<Emitter *, 32> Emitters(A.Segments.size(), nullptr);
    bool EmitOk = true;
    int EmitFailedSeg = -1;
    for (Segment &S : A.Segments) {
      if (FunctionFallback || FallbackBlocks.count(S.MBB))
        continue;
      Emitter *E = new Emitter(A, S);
      Emitters[S.SegIdx] = E;
      if (!E->emit(Plans[S.SegIdx].Seq)) {
        EmitOk = false;
        EmitFailedSeg = S.SegIdx;
      }
    }
    if (!EmitOk) {
      for (Emitter *E : Emitters)
        if (E) {
          for (MachineInstr *MI : E->Emitted)
            MI->eraseFromParent();
          delete E;
        }
      escalate(EmitFailedSeg);
      continue;
    }
    if (allocCorruptMode() != 0 && !Corrupted) {
      // Deliberately corrupt the first allocated segment where the
      // corruption applies; the checker must fire and the block falls
      // back (design section 7.2).
      for (Emitter *E : Emitters) {
        if (!E || E->Emitted.empty())
          continue;
        if (allocCorruptMode() == 1) {
          bool Done = false;
          for (MachineInstr *MI : E->Emitted) {
            for (SrcIntent &SI : E->Intents[MI].Srcs) {
              if (SI.Kind == 0 && SI.Operand >= 0) {
                int64_t P = MI->getOperand(SI.Operand).getImm();
                int Hand = int(P >> 5) & 15, Dist = int(P) & 31;
                if (Hand < 13 && Dist < 31) {
                  MI->getOperand(SI.Operand).setImm(srcHand(Hand, 31));
                  Done = true;
                  Corrupted = true;
                  break;
                }
              }
            }
            if (Done)
              break;
          }
        } else {
          SmallVector<MachineInstr *, 8> Phases;
          for (MachineInstr *MI : E->Emitted)
            if (E->Intents[MI].PhaseHand != 0 &&
                MI->getOpcode() != DAGGER::STORE_SLOT2 &&
                MI->getOpcode() != DAGGER::STORE_OUTGOING2)
              Phases.push_back(MI);
          MachineInstr *X = nullptr, *Y = nullptr;
          for (size_t I = 0; I < Phases.size() && !Y; ++I)
            for (size_t J = I + 1; J < Phases.size(); ++J)
              if (E->Intents[Phases[I]].PhaseHand ==
                      E->Intents[Phases[J]].PhaseHand &&
                  E->Intents[Phases[I]].PhaseDescId !=
                      E->Intents[Phases[J]].PhaseDescId) {
                X = Phases[I];
                Y = Phases[J];
                break;
              }
          if (X && Y) {
            X->removeFromParent();
            Y->getParent()->insertAfter(
                MachineBasicBlock::iterator(Y), X);
            auto &Vec = E->Emitted;
            std::swap(*llvm::find(Vec, X), *llvm::find(Vec, Y));
            Corrupted = true;
          }
        }
        if (Corrupted)
          break;
      }
    }
    // Checkers: per-segment distance/ordinal re-walk from agreed entry
    // state, exit agreement, and cross-block agreement between every
    // predecessor exit and successor entry.
    bool CheckOk = true;
    int CheckFailedSeg = -1;
    SmallVector<std::map<int, std::pair<int, int>>, 32> ExitStates(
        A.Segments.size());
    for (Segment &S : A.Segments) {
      Emitter *E = Emitters[S.SegIdx];
      if (!E)
        continue;
      if (!checkSegment(*E, ExitStates[S.SegIdx])) {
        CheckOk = false;
        if (CheckFailedSeg < 0)
          CheckFailedSeg = S.SegIdx;
      }
    }
    if (CheckOk) {
      for (Segment &S : A.Segments) {
        if (FunctionFallback || FallbackBlocks.count(S.MBB))
          continue;
        for (int Ci : S.LiveInCV) {
          CrossVal &CV = A.Cross[Ci];
          if (CV.Res != CrossVal::HandRes)
            continue;
          // Every predecessor segment that establishes this value must
          // leave it at the agreed slot (phi values are established by
          // edge targets in predecessor blocks, checked there).
          for (Segment &Pred : A.Segments) {
            if (!llvm::is_contained(Pred.SuccSegs, S.SegIdx))
              continue;
            if (FunctionFallback || FallbackBlocks.count(Pred.MBB))
              continue;
            auto It = ExitStates[Pred.SegIdx].find(Ci);
            if (It != ExitStates[Pred.SegIdx].end() &&
                It->second != std::pair<int, int>(CV.AgreedHand,
                                                  CV.AgreedDist)) {
              CheckOk = false;
              CheckFailedSeg = Pred.SegIdx;
            }
          }
        }
      }
    }
    if (!CheckOk) {
      if (allocCorruptMode() != 0 && Corrupted)
        CumulativeCheckerRejected++;
      else
        CumulativeCheckerFailed++;
      for (Emitter *E : Emitters)
        if (E) {
          for (MachineInstr *MI : E->Emitted)
            MI->eraseFromParent();
          delete E;
        }
      if (allocCorruptMode() != 0 && CheckFailedSeg >= 0 &&
          !FallbackBlocks.count(A.Segments[CheckFailedSeg].MBB)) {
        // Corruption test signature: block fallback, as in 4a.
        MachineBasicBlock *B = A.Segments[CheckFailedSeg].MBB;
        FallbackBlocks.insert(B);
        CumulativeBlockFallback++;
        for (CrossVal &CV : A.Cross)
          if (CV.Res == CrossVal::HandRes)
            for (int Seg : CV.LiveSegs)
              if (A.Segments[Seg].MBB == B)
                ForcedHomed.insert(CV.Rep);
      } else {
        escalate(CheckFailedSeg);
      }
      continue;
    }
    for (Emitter *E : Emitters)
      delete E;

    // Fallback expansion for marked blocks (or the whole function):
    // every virtual node memory-home in program order, phi edge copies
    // before any branch expansion.
    for (Segment &S : A.Segments) {
      if (!FunctionFallback && !FallbackBlocks.count(S.MBB))
        continue;
      if (S.FirstInBlock)
        for (PhiInfo &Phi : A.Phis)
          if (Phi.Block == S.MBB &&
              A.Cross[Phi.CrossIdx].Res != CrossVal::HandRes)
            expandPhiEntryHome(A, S, Phi);
      for (Node &N : S.Nodes)
        if (!N.FoldedDrop && !N.isBranch())
          expandNodeMemoryHome(A, S, N, S.Insert);
      if (S.LastInBlock)
        for (PhiInfo &Phi : A.Phis)
          for (auto &In : Phi.Incoming)
            if (In.second == S.MBB)
              expandPhiEdgeHome(A, S, Phi, In.first);
      for (Node &N : S.Nodes)
        if (!N.FoldedDrop && N.isBranch())
          expandNodeMemoryHome(A, S, N, S.Insert);
    }
    // Erase virtual pseudos.
    for (Segment &S : A.Segments)
      for (MachineInstr *MI : S.VOPs)
        MI->eraseFromParent();
    for (PhiInfo &Phi : A.Phis)
      Phi.MI->eraseFromParent();

    St = AttemptSt;
    St.ValueFallback += CumulativeValueFallback;
    St.BlockFallback += CumulativeBlockFallback;
    St.FunctionFallback += CumulativeFunctionFallback;
    St.CheckerRejected += CumulativeCheckerRejected;
    St.CheckerFailed += CumulativeCheckerFailed;
    if (allocStatsEnabled()) {
      errs() << "DAGGER-ALLOC-STATS fn=" << MF.getName()
             << " segments=" << St.Segments << " nodes=" << St.Nodes
             << " chain_local=" << St.ChainLocal
             << " exports=" << St.Exports << " relays=" << St.Relays
             << " pads=" << St.Pads << " setfs=" << St.Setfs
             << " fibers_max=" << St.FibersMax
             << " false_chains=" << St.FalseChains
             << " value_fallback=" << St.ValueFallback
             << " block_fallback=" << St.BlockFallback
             << " function_fallback=" << St.FunctionFallback
             << " fb_reach=" << St.FallbackReach
             << " fb_fiber=" << St.FallbackFiber
             << " fb_join=" << St.FallbackJoin
             << " fb_loopdrift=" << St.FallbackLoopDrift
             << " fb_window=" << St.FallbackWindow
             << " fb_cursor=" << St.FallbackCursor
             << " checker_rejected=" << St.CheckerRejected
             << " checker_failed=" << St.CheckerFailed
             << " descriptors=" << St.Descriptors
             << " w16=" << St.Width16 << " w32=" << St.Width32
             << " w48=" << St.Width48 << " w64=" << St.Width64
             << " delta0=" << St.Delta0 << " delta1=" << St.Delta1
             << " delta_other=" << St.DeltaOther
             << " abs=" << St.AbsForms
             << " max_hand_dist=" << St.MaxHandDist
             << " max_window_dist=" << St.MaxWindowDist
             << " boundary_homes=" << St.BoundaryHomes
             << " folded_imm=" << St.FoldedImm
             << " dead_dropped=" << St.DeadDropped
             << " joins=" << St.Joins << " phis=" << St.Phis
             << " republishes=" << St.Republishes
             << " pad_amount=" << St.PadAmount
             << " agreements=" << St.Agreements
             << " pad_agreements=" << St.PadAgreements
             << " cross_values=" << St.CrossValues
             << " hand_resident=" << St.HandResident
             << " homed_values=" << St.HomedValues
             << " remats=" << St.Remats
             << " invariant_exports=" << St.InvariantExports
             << " invariant_loop_writes=" << St.InvariantLoopWrites
             << " captures=" << St.Captures
             << " publishes=" << St.Publishes
             << " publish_bursts=" << St.PublishBursts
             << " loop_headers=" << St.LoopHeaders
             << " backedge_pads=" << St.BackedgePads
             << " backedge_republishes=" << St.BackedgeRepublishes
             << " induction_chains=" << St.InductionChains
             << " call_live_across_homed=" << St.CallLiveAcrossHomed
             << " call_live_across_remat=" << St.CallLiveAcrossRemat
             << " boundary_call=" << St.BoundaryCall
             << " boundary_barrier=" << St.BoundaryBarrier
             << " boundary_reach=" << St.BoundaryReach
             << " boundary_phi=" << St.BoundaryPhi
             << " boundary_other=" << St.BoundaryOther << "\n";
    }
    break;
  }

  return true;
}

} // namespace

FunctionPass *llvm::createDAGGERAllocPass() {
  return new DAGGERAllocPass();
}
