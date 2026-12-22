//===-- DAGGERAllocPass.cpp - Phase 4 stage 4a allocator -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Single-lane intra-block allocation (docs/design/phase4-allocation.md
// sections 2-3, 7.1 stage 4a). Input: virtual DAGGER pseudos (VOP) from
// the selector, segmented by skeleton-template barriers (calls, phis,
// branches, ABI transport): block-entry state is skeleton state, so values
// crossing a segment boundary are memory-homed in frame slots and
// republished at the boundary. Within a segment the allocator forms
// fibers by greedy critical-path path cover (variable-latency producers
// and control are tails; cross-fiber operands are consumed at heads,
// checked at promotion), assigns exported values to hands (soft partition:
// h0 mailbox, h3 frame-address, h11/h12 invariant-reserved, h13-15 memory
// phases; free pool h1,h2,h4-h10), list-schedules breadth-first with
// per-use distance deadlines (feasibility > issue shape > cursor > width,
// ruling D5), relays values before reach/window expiry, and chooses
// destination mode (FIBER/DUAL/HAND) and encoding width last.
// Memory ops keep unknown-mode/class-0 emission (ruling 37) with
// descriptor/phase ordinal constraints respected by sequencing: user
// descriptors may dispatch before their phases, phases bind oldest-first
// per hand. Fallback is layered value -> block in 4a (ruling D2, ruling 62);
// -dagger-alloc=off keeps the permanent memory-home baseline (the
// selector then emits skeleton templates and this pass is a no-op).
// Distance and ordinal checkers re-walk every emitted segment against
// allocator intent; a checker rejection falls back to memory-home for
// the block rather than miscompiling.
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
               clEnumValN(AllocOn, "on", "stage 4a layered fallback"),
               clEnumValN(AllocOn, "block", "alias for on in stage 4a"),
               clEnumValN(AllocOn, "function", "alias for on in stage 4a"),
               clEnumValN(AllocOn, "full", "alias for on in stage 4a")));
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
};

struct Node {
  int Idx = 0; // original index in segment
  int64_t Kind = 0, Aux = 0, Imm = 0;
  Register Dst;
  SmallVector<Register, 3> Srcs;
  std::optional<MachineOperand> Extra; // LIADDR global / FRAMEADDR FI
  DebugLoc DL;
  int Chain = -1, ChainPos = -1, ChainPred = -1, ChainSucc = -1;
  int Height = 1, Level = 0;
  bool Dropped = false, Folded = false, FoldedDrop = false;
  int DescOrdinal = -1;
  unsigned Op() const { return unsigned(Aux & 0xFFFF); }
  bool varLatency() const { return Aux & VFlagVarLatency; }
  bool isMem() const { return Kind == VK_LOAD || Kind == VK_STORE; }
};

struct Value {
  Register Rep;
  SmallVector<Register, 4> Members; // alias group (COPY chains)
  int Producer = -1;                // node index, -1 = live-in
  SmallVector<int, 8> Consumers;    // node indices in segment
  bool LiveOut = false;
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

struct Segment {
  MachineBasicBlock *MBB = nullptr;
  MachineBasicBlock::iterator Insert; // first barrier after segment / end
  SmallVector<MachineInstr *, 32> VOPs;
  SmallVector<Node, 32> Nodes;
  SmallVector<Value, 32> Values;
  std::map<Register, int> ValueOf; // reg -> value index
  SmallVector<Chain, 16> Chains;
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
              RelayAct } Ty;
  int Node = -1;  // node index (Node/Desc/Phase)
  int Value = -1; // value index (SlotLoad/SlotStore/Relay)
  int PhaseHand = 0;
  int RelayHand = -1;
  Register SlotReg; // live-out member register for SlotStore
  bool SlotDef = false;
};

struct Allocator {
  MachineFunction &MF;
  const DAGGERSubtarget &STI;
  Stats &St;
  unsigned FiberBudget;
  explicit Allocator(MachineFunction &MF, Stats &St)
      : MF(MF), STI(MF.getSubtarget<DAGGERSubtarget>()), St(St),
        FiberBudget(STI.FiberBudget ? STI.FiberBudget : 32) {}

  int slotFI(Register R) {
    return MF.getInfo<DAGGERMachineFunctionInfo>()->getSlotFI(R);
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
        N.Extra = MI->getOperand(O);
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
    // Live-out: any use of a member register outside this segment's VOPs
    // (barrier templates, other blocks, phi edge copies).
    std::set<MachineInstr *> InSeg(S.VOPs.begin(), S.VOPs.end());
    MachineRegisterInfo &MRI = MF.getRegInfo();
    for (Value &V : S.Values) {
      for (Register R : V.Members) {
        if (!R.isVirtual())
          continue;
        for (MachineOperand &Use : MRI.use_operands(R)) {
          if (!InSeg.count(Use.getParent())) {
            V.LiveOut = true;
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
    // Heights / levels over the DAG (producer -> consumer).
    for (Node &N : S.Nodes) {
      if (N.Dropped)
        continue;
      int L = 0;
      for (Register R : N.Srcs) {
        Value &V = S.Values[S.ValueOf[find(R)]];
        if (V.Producer >= 0)
          L = std::max(L, S.Nodes[V.Producer].Level + 1);
      }
      N.Level = L;
    }
    for (int I = int(S.Nodes.size()) - 1; I >= 0; --I) {
      Node &N = S.Nodes[I];
      if (N.Dropped || !N.Dst.isValid())
        continue;
      Value &V = S.Values[S.ValueOf[find(N.Dst)]];
      int H = latencyOf(N);
      for (int C : V.Consumers)
        if (!S.Nodes[C].Dropped)
          H = std::max(H, latencyOf(N) + S.Nodes[C].Height);
      N.Height = H;
    }
    return true;
  }

  int valueIdx(Segment &S, Register R) {
    // Resolve through alias members.
    for (int I = 0, E = S.Values.size(); I < E; ++I)
      if (llvm::is_contained(S.Values[I].Members, R))
        return I;
    return -1;
  }

  // Fiber formation: greedy critical-path path cover.
  void formFibers(Segment &S) {
    struct Edge { int Prod, Cons, Score; };
    SmallVector<Edge, 64> Edges;
    for (Node &N : S.Nodes) {
      if (N.Dropped || N.isMem() || !(N.Aux & VFlagChainable))
        continue;
      for (Register R : N.Srcs) {
        int Vi = valueIdx(S, R);
        Value &V = S.Values[Vi];
        if (V.Producer < 0)
          continue;
        Node &P = S.Nodes[V.Producer];
        if (P.Dropped || P.isMem() || P.varLatency())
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
      if (N.Dropped || N.isMem() || N.ChainPred >= 0)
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
    for (Node &N : S.Nodes) {
      if (N.Dropped || N.Chain < 0)
        continue;
      for (Register R : N.Srcs) {
        Value &V = S.Values[valueIdx(S, R)];
        if (V.Producer < 0)
          continue;
        int PC = S.Nodes[V.Producer].Chain;
        if (PC >= 0 && PC != N.Chain &&
            !llvm::is_contained(ChainConsumers[PC], N.Chain))
          ChainConsumers[PC].push_back(N.Chain);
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
      int Best = -1;
      for (unsigned C = 0; C < FiberBudget; ++C)
        if (ColourTail[C] < HeadIdx) { Best = int(C); break; }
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
  void assignHands(Segment &S) {
    for (Value &V : S.Values) {
      if (V.Producer < 0)
        continue; // live-in / load window handled separately
      Node &P = S.Nodes[V.Producer];
      if (P.Kind == VK_LOAD)
        continue; // window-resident
      bool Cross = false;
      for (int C : V.Consumers) {
        Node &CN = S.Nodes[C];
        if (CN.Dropped)
          continue;
        if (CN.ChainPred != P.Idx)
          Cross = true;
      }
      bool NonTailLiveOut = V.LiveOut && P.ChainSucc >= 0;
      V.NeedsExport = Cross || NonTailLiveOut;
      if (!V.NeedsExport)
        St.ChainLocal++;
      else
        St.Exports++;
    }
    // Greedy by live-interval length, minimising overlapping writes.
    SmallVector<int, 32> Order;
    for (int I = 0, E = S.Values.size(); I < E; ++I)
      if (S.Values[I].NeedsExport)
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
    for (int Vi : Order) {
      auto Iv = interval(Vi);
      int BestHand = FreeHands[0], BestCost = INT_MAX;
      for (int H : FreeHands) {
        int Cost = 0;
        for (auto &Other : HandIntervals[H])
          if (Other.first > Iv.first && Other.first < Iv.second)
            Cost++;
        Cost = Cost * 1024 + int(HandIntervals[H].size());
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

  Scheduler(Allocator &A, Segment &S) : A(A), S(S), St(A.St) {
    for (int H : FreeHands)
      HandCounter[H] = 0;
    for (int I = 0, E = S.Values.size(); I < E; ++I) {
      Value &V = S.Values[I];
      int Uses = 0;
      for (int C : V.Consumers)
        if (!S.Nodes[C].Dropped)
          Uses++;
      if (V.LiveOut)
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
    if (V.Producer < 0)
      return SlotLoaded.count(Vi) > 0; // live-in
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
      if ((V.Producer < 0 || V.Homed) && !SlotLoaded.count(Vi))
        if (!scheduleSlotLoad(Vi))
          return false;
    }
    Action Act;
    Act.Ty = Action::NodeAct;
    Act.Node = N.Idx;
    Seq.push_back(Act);
    DoneNodes.insert(N.Idx);
    if (N.Chain >= 0)
      CursorColour = S.Chains[N.Chain].Colour;
    if (DstV) {
      DstV->Produced = true;
      DstV->Readable = true;
      if (Export) {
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
    if ((V.Producer < 0 || V.Homed) && !SlotLoaded.count(Vi))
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
    for (Node &N : S.Nodes)
      if (!N.Dropped && N.Kind == VK_LOAD && DoneDesc.count(N.Idx) &&
          !DonePhase.count({N.Idx, 13}))
        return false; // caller retries after phase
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
      } else if (!DoneNodes.count(N.Idx)) {
        return false;
      }
    }
    for (int I = 0, E = S.Values.size(); I < E; ++I)
      if (S.Values[I].LiveOut && !LiveOutStored.count(I))
        return false;
    return true;
  }

  bool run() {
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
        if (S.Values[Vi].LiveOut && !S.Values[Vi].NeedsExport &&
            !LiveOutStored.count(Vi))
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
        if (!N.isMem() && !DoneNodes.count(N.Idx)) {
          if (N.ChainPred >= 0 && !DoneNodes.count(N.ChainPred))
            continue;
          if (!chainColourFree(N))
            continue;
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
        if (V.Producer < 0 && RemainingUses[I] > 0 &&
            !SlotLoaded.count(I)) {
          Cand C;
          C.Kind = 3; C.Value = I; C.Level = 0; C.Height = 64; C.Idx = -1;
          Cands.push_back(C);
        }
        if (V.LiveOut && !LiveOutStored.count(I) && producerDone(I) &&
            RemainingUses[I] == 1) {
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
    return allDone();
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
  int DstValue = -1;
  int DstWrites = 1; // hand/fiber writes of DstValue (LI chunks, frameaddr)
  int Placement = -1; // fiber colour, -1 = fiber-less
  int DescId = -1;    // descriptor identity (node idx or ~value)
  bool DescIsLoad = false;
  int PhaseHand = 0;
  int PhaseDescId = -1;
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
    for (int H : FreeHands)
      HandCounter[H] = 0;
    Locs.resize(S.Values.size());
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
  void noteDst(int Vi, bool Export, int Hand, int Writes) {
    Loc &L = Locs[Vi];
    if (Export) {
      HandCounter[Hand] += Writes;
      L.Hand = Hand;
      L.HandWrite = HandCounter[Hand];
      L.WindowDesc = -1;
    }
    Node &P = S.Nodes[S.Values[Vi].Producer];
    if (P.Chain >= 0)
      L.FibColour = S.Chains[P.Chain].Colour;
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
      return V.Producer >= 0 && N.ChainPred == V.Producer;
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
        noteDst(DstVi, Export, Hand, exportWrites(N));
      break;
    }
    case VK_LIADDR:
      build(DAGGER::LI64, N.DL, In).addImm(Colour).addImm(Dst).add(*N.Extra);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1);
      break;
    case VK_FRAMEADDR: {
      In.DstWrites = 2;
      MachineInstrBuilder MIB = build(DAGGER::ADDR_SLOT_DST, N.DL, In);
      MIB.add(*N.Extra).addImm(0).addImm(Colour).addImm(Dst);
      Cursor = Colour;
      noteDst(DstVi, Export, Hand, 2);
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
      noteDst(DstVi, Export, Hand, 1);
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
      noteDst(DstVi, Export, Hand, 1);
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
      noteDst(DstVi, Export, Hand, 1);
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
      noteDst(DstVi, Export, Hand, 1);
      break;
    }
    case VK_FP_BINOP: {
      int64_t A = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2);
      int64_t B = srcOperand(valIdx(N.Srcs[1]), chainFib(N.Srcs[1]), In, 3);
      build(N.Op(), N.DL, In)
          .addImm(Colour).addImm(Dst).addImm(A).addImm(B).addImm(7);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1);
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
      noteDst(DstVi, Export, Hand, 1);
      break;
    }
    case VK_FMA: {
      int64_t A = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2);
      int64_t B = srcOperand(valIdx(N.Srcs[1]), chainFib(N.Srcs[1]), In, 3);
      int64_t C = srcOperand(valIdx(N.Srcs[2]), chainFib(N.Srcs[2]), In, 4);
      build(DAGGER::FMA, N.DL, In)
          .addImm(Colour).addImm(Dst).addImm(A).addImm(B).addImm(C);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1);
      break;
    }
    case VK_SEL: {
      int64_t C = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2);
      int64_t T = srcOperand(valIdx(N.Srcs[1]), chainFib(N.Srcs[1]), In, 3);
      int64_t F = srcOperand(valIdx(N.Srcs[2]), chainFib(N.Srcs[2]), In, 4);
      build(DAGGER::SEL3, N.DL, In)
          .addImm(Colour).addImm(Dst).addImm(C).addImm(T).addImm(F);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1);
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
    MIB.addFrameIndex(A.slotFI(Act.SlotReg)).addImm(0).addImm(Cursor);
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
    MIB.addFrameIndex(A.slotFI(Act.SlotReg))
        .addImm(0).addImm(Src).addImm(Colour);
    if (Act.SlotDef)
      MIB.addDef(Act.SlotReg, RegState::Implicit);
    else
      MIB.addUse(Act.SlotReg, RegState::Implicit);
    Cursor = Colour;
  }

  bool emit(SmallVector<Action, 128> &Seq) {
    for (Action &Act : Seq) {
      switch (Act.Ty) {
      case Action::NodeAct: emitNode(S.Nodes[Act.Node]); break;
      case Action::DescAct: emitDesc(S.Nodes[Act.Node]); break;
      case Action::PhaseAct:
        emitPhase(S.Nodes[Act.Node], Act.PhaseHand);
        break;
      case Action::RelayAct: emitRelay(Act); break;
      case Action::SlotLoadAct: emitSlotLoad(Act); break;
      case Action::SlotStoreAct: emitSlotStore(Act); break;
      }
      if (Failed)
        return false;
    }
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
bool checkSegment(Emitter &E) {
  std::map<int, SmallVector<int, 64>> HandStack;
  SmallVector<int, 128> Window;
  int FiberVal[32];
  for (int &F : FiberVal)
    F = -2;
  std::map<int, SmallVector<int, 32>> PhaseQueue;
  int Cursor = 0;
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
    } else if (Op == DAGGER::LDOP16 || Op == DAGGER::STOP16) {
      Placement = -1;
    } else if (Op == DAGGER::LOAD_SLOT2) {
      Placement = Cursor;
    } else if (Op == DAGGER::STORE_SLOT2) {
      Placement = int(MI->getOperand(3).getImm());
    } else if (Op == DAGGER::ADDR_SLOT_DST) {
      Placement = int(MI->getOperand(2).getImm());
    } else if (Size == 2 || Size == 4) {
      Placement = (Cursor + int(MI->getOperand(0).getImm())) % 32;
    } else {
      Placement = int(MI->getOperand(0).getImm()) & 31;
    }
    if (In.Placement >= 0 && Placement != In.Placement)
      return false;
    // Source operands read pre-instruction state.
    for (SrcIntent &SI : In.Srcs) {
      int64_t Packed = SI.Operand >= 0 ? MI->getOperand(SI.Operand).getImm()
                                       : 0;
      if (!checkSrc(Packed, SI, Placement))
        return false;
    }
    // Descriptor / phase ordinal pairing.
    if (Op == DAGGER::LDOP16) {
      PhaseQueue[13].push_back(In.DescId);
      Window.push_back(In.DstValue);
    } else if (Op == DAGGER::STOP16) {
      PhaseQueue[14].push_back(In.DescId);
      PhaseQueue[15].push_back(In.DescId);
    } else if (Op == DAGGER::LOAD_SLOT2) {
      PhaseQueue[13].push_back(In.DescId);
      if (PhaseQueue[13].front() != In.DescId)
        return false;
      PhaseQueue[13].erase(PhaseQueue[13].begin());
      Window.push_back(In.DstValue);
      HandStack[3].push_back(-1);
    } else if (Op == DAGGER::STORE_SLOT2) {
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
    // Destination write.
    if (In.DstValue >= 0 && Op != DAGGER::LDOP16 &&
        Op != DAGGER::LOAD_SLOT2) {
      if (Op == DAGGER::TAP_S) {
        HandStack[int(MI->getOperand(1).getImm())].push_back(In.DstValue);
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
          if (Mode == 1 || Mode == 2)
            HandStack[Payload].push_back(In.DstValue);
        }
      }
    }
    if (Placement >= 0 && Op != DAGGER::LOAD_SLOT2)
      Cursor = Placement;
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
  }
}

struct DAGGERAllocPass : public MachineFunctionPass {
  static char ID;
  DAGGERAllocPass() : MachineFunctionPass(ID) {}
  StringRef getPassName() const override { return "DAGGER allocation 4a"; }
  bool runOnMachineFunction(MachineFunction &MF) override;
};
char DAGGERAllocPass::ID = 0;

bool DAGGERAllocPass::runOnMachineFunction(MachineFunction &MF) {
  if (!allocEnabled())
    return false;
  Stats St;
  Allocator A(MF, St);
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    // Segment the block by skeleton-template barriers.
    SmallVector<Segment, 8> Segments;
    Segment Cur;
    Cur.MBB = &MBB;
    auto flush = [&](MachineBasicBlock::iterator Insert) {
      if (!Cur.VOPs.empty()) {
        Cur.Insert = Insert;
        Segments.push_back(std::move(Cur));
        Cur = Segment();
        Cur.MBB = &MBB;
      }
    };
    for (MachineInstr &MI : MBB) {
      if (MI.getOpcode() == DAGGER::VOP)
        Cur.VOPs.push_back(&MI);
      else if (MI.getOpcode() != DAGGER::SETF)
        flush(MachineBasicBlock::iterator(MI));
    }
    flush(MBB.end());
    if (Segments.empty())
      continue;
    // Plan all segments first; any failure falls back the whole block
    // (layered fallback, ruling D2).
    struct Plan {
      bool Ok = false;
      SmallVector<Action, 128> Seq;
    };
    SmallVector<Plan, 8> Plans(Segments.size());
    bool BlockOk = true;
    for (size_t I = 0; I < Segments.size(); ++I) {
      Segment &S = Segments[I];
      St.Segments++;
      A.buildSegment(S);
      St.Nodes += S.Nodes.size();
      A.formFibers(S);
      A.assignHands(S);
      Scheduler Sch(A, S);
      Plans[I].Ok = Sch.run();
      Plans[I].Seq = Sch.Seq;
      if (!Plans[I].Ok)
        BlockOk = false;
    }
    SmallVector<Emitter *, 8> Emitters;
    if (BlockOk) {
      for (size_t I = 0; I < Segments.size(); ++I) {
        Emitter *E = new Emitter(A, Segments[I]);
        Emitters.push_back(E);
        if (!E->emit(Plans[I].Seq))
          BlockOk = false;
      }
    }
    if (BlockOk && allocCorruptMode() != 0) {
      // Deliberately corrupt the first segment; the checker must fire.
      Emitter *E = Emitters.front();
      if (allocCorruptMode() == 1) {
        for (MachineInstr *MI : E->Emitted) {
          bool Done = false;
          for (SrcIntent &SI : E->Intents[MI].Srcs) {
            if (SI.Kind == 0 && SI.Operand >= 0) {
              int64_t P = MI->getOperand(SI.Operand).getImm();
              int Hand = int(P >> 5) & 15, Dist = int(P) & 31;
              if (Hand < 13 && Dist < 31) {
                // Distance 31: names a different (or nonexistent)
                // definition even where double-write accounting puts
                // the same value at distance+1.
                MI->getOperand(SI.Operand).setImm(srcHand(Hand, 31));
                Done = true;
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
              MI->getOpcode() != DAGGER::STORE_SLOT2)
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
          // Keep emitted order in sync for the checker walk.
          auto &Vec = E->Emitted;
          std::swap(*llvm::find(Vec, X), *llvm::find(Vec, Y));
        }
      }
    }
    if (BlockOk) {
      for (Emitter *E : Emitters)
        if (!checkSegment(*E)) {
          BlockOk = false;
          if (allocCorruptMode() != 0)
            St.CheckerRejected++;
          else
            St.CheckerFailed++;
        }
    }
    if (!BlockOk) {
      St.BlockFallback++;
      for (Emitter *E : Emitters) {
        for (MachineInstr *MI : E->Emitted)
          MI->eraseFromParent();
        delete E;
      }
      Emitters.clear();
      // Memory-home expansion of every virtual node in the block, in
      // original program order per segment.
      for (Segment &S : Segments)
        for (Node &N : S.Nodes)
          if (!N.FoldedDrop)
            expandNodeMemoryHome(A, S, N, S.Insert);
    } else {
      for (Emitter *E : Emitters)
        delete E;
    }
    for (Segment &S : Segments)
      for (MachineInstr *MI : S.VOPs)
        MI->eraseFromParent();
    Changed = true;
  }
  if (allocStatsEnabled()) {
    errs() << "DAGGER-ALLOC-STATS fn=" << MF.getName()
           << " segments=" << St.Segments << " nodes=" << St.Nodes
           << " chain_local=" << St.ChainLocal << " exports=" << St.Exports
           << " relays=" << St.Relays << " pads=" << St.Pads
           << " setfs=" << St.Setfs << " fibers_max=" << St.FibersMax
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
           << " delta_other=" << St.DeltaOther << " abs=" << St.AbsForms
           << " max_hand_dist=" << St.MaxHandDist
           << " max_window_dist=" << St.MaxWindowDist
           << " boundary_homes=" << St.BoundaryHomes
           << " folded_imm=" << St.FoldedImm
           << " dead_dropped=" << St.DeadDropped << "\n";
  }
  return Changed;
}

} // namespace

FunctionPass *llvm::createDAGGERAllocPass() {
  return new DAGGERAllocPass();
}
