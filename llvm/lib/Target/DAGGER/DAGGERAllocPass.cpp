//===-- DAGGERAllocPass.cpp - Phase 4 stage 4e allocator -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// CFG-wide allocation (docs/design/phase4-allocation.md sections
// 2-6, 7.1 stage 4e; stage 4a intra-block allocation widened
// across blocks in 4b, memory-contract selection added in 4c,
// multi-lane partitioning added in 4d, prefetch-stream emission
// added in 4e).
// Input: virtual DAGGER pseudos (VOP, phis as PHI) from the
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
// mode and encoding width last. Stage 4c adds memory-contract
// selection (section 5): a first schedule fixes descriptor allocation
// order and STA/LDA counts, a backend provenance analysis (not
// MemorySSA: the final descriptor stream includes slot/gap/PEI
// accesses MemorySSA never sees, and STA positions are scheduling
// facts) proves guaranteed/chained/none modes or downgrades to the
// unknown floor (D7: proof or guard, never profile), assigns alias
// classes and store links, selects reuse+offset chaining, and
// equalises STA counts at joins with PAD 14; a second schedule then
// places phases by operand readiness under per-hand ordinal order,
// with consumers gated on contract resolution inputs. Descriptor
// allocation order is identical in both schedules, so dep distances
// and links computed from the first remain exact in the second.
// Stage 4e adds compiler-configured prefetch streams (section 6.2,
// ruling D9): machine-level affine loop analysis in the allocator
// (no SCEV/LoopAccessAnalysis survives the GISel pipeline to this
// pass, and the selector discards IR load identity), LDESC-first
// region configuration with PFCONF for singles and unrelated bases,
// PUSH/POP window discipline with edge-split POPs on shared exits,
// trigger stream fields on demand loads, and kind=3 one-off
// prefetches where an address is known a segment before its demand
// load. Restraint is proof-shaped: only affine patterns with a
// proven trip count (or a known-size global object) over ranges the
// program could legitimately touch, above trip/footprint
// thresholds, never volatile/MMIO or frame-resident. Sail is
// functional: stream benefit is not measurable there, only
// correctness (checked trigger/granularity state) and emission
// cost. Fallback is layered value -> block -> function (ruling D2),
// with stream-plan removal as the first escalation step;
// -dagger-alloc=off keeps the permanent memory-home baseline.
// Distance/ordinal checkers re-walk every emitted segment from its
// agreed entry state and verify exit agreement across the CFG; a
// checker rejection falls back rather than miscompiling.
//===----------------------------------------------------------------------===//

#include "DAGGERAlloc.h"
#include "DAGGERInstrBuilder.h"
#include "DAGGERMachineFunctionInfo.h"
#include "DAGGERSubtarget.h"
#include "MCTargetDesc/DAGGERExpConfig.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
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
static cl::opt<bool> AllocDumpContract(
    "dagger-alloc-dump-contract", cl::init(false),
    cl::desc("Dump per-load contract census lines (section 6.3)"));
static cl::opt<bool> AllocDumpDag(
    "dagger-alloc-dump-dag", cl::init(false),
    cl::desc("Dump segment DAGs for lane cut-vs-k measurement (4d)"));
enum CorruptKind { CorruptNone, CorruptDistance, CorruptOrdinal,
                   CorruptContract, CorruptLane, CorruptCapture,
                   CorruptStream };
static cl::opt<CorruptKind> AllocCorrupt(
    "dagger-alloc-corrupt", cl::init(CorruptNone),
    cl::desc("Test hook: corrupt emitted segment to prove checkers fire"),
    cl::values(clEnumValN(CorruptNone, "none", "no corruption"),
               clEnumValN(CorruptDistance, "distance", "corrupt one encoded distance"),
               clEnumValN(CorruptOrdinal, "ordinal", "swap two phase instructions"),
               clEnumValN(CorruptContract, "contract",
                          "corrupt one contract field (dep/class/link/reuse)"),
               clEnumValN(CorruptLane, "lane",
                          "corrupt one remote-operand lane (stage 4d)"),
               clEnumValN(CorruptCapture, "capture",
                          "move one mailbox capture after a lane-0 "
                          "hand-0 write (capture-slot shift)"),
               clEnumValN(CorruptStream, "stream",
                          "corrupt one trigger stream field / LDESC "
                          "template (stage 4e)")));
static cl::opt<unsigned> AllocLanes(
    "dagger-alloc-lanes", cl::init(2),
    cl::desc("DAGGER stage 4d lane count (default 2, ruling D8; "
             "capped by -mattr=+lanesN, 1 = single-lane)"));
enum ContractModeKind { ContractOff, ContractOn };
static cl::opt<ContractModeKind> AllocContract(
    "dagger-alloc-contract", cl::init(ContractOn),
    cl::desc("DAGGER stage 4c memory-contract selection"),
    cl::values(clEnumValN(ContractOff, "off",
                          "unknown-mode/class-0 bisection"),
               clEnumValN(ContractOn, "on", "contract selection")));
enum StreamsModeKind { StreamsOff, StreamsOn };
static cl::opt<StreamsModeKind> AllocStreams(
    "dagger-alloc-streams", cl::init(StreamsOn),
    cl::desc("DAGGER stage 4e prefetch-stream emission"),
    cl::values(clEnumValN(StreamsOff, "off",
                          "no stream configuration (bisection)"),
               clEnumValN(StreamsOn, "on", "stream emission (D9)")));
// Restraint thresholds (section 6.2: set from corpus data, not
// guessed). Corpus census at stage 4e: affine constant-trip loops
// are mem.c 32/64/50 iterations over 128/128/64/50-byte footprints;
// unknown-trip byte loops (string/libc) decline on range proof, not
// threshold. A single-stream region costs 12 bytes (PUSH+PFCONF+
// POP) and an LDESC region 10+8n; trip >= 16 keeps configuration
// under one byte per covered element for a single stream, and
// footprint >= 64 bytes (one cache line) keeps the configured
// pattern from describing less than a line of traffic. Both are
// flags so the census can be re-run at other thresholds.
static cl::opt<unsigned> AllocStreamMinTrip(
    "dagger-alloc-stream-min-trip", cl::init(16),
    cl::desc("DAGGER stage 4e minimum proven trip count for a stream"));
static cl::opt<unsigned> AllocStreamMinFootprint(
    "dagger-alloc-stream-min-footprint", cl::init(64),
    cl::desc("DAGGER stage 4e minimum pattern footprint in bytes"));
// Section 19 compiler recovery of the 2-lane relay copies
// (experimental-encoding.md section 18.3 items 2-3). Relay charge:
// predicted fork/import relay copies are charged in the partition
// objective and acceptance gate, scaled by loop depth (dynamic
// weight), so hot-relay segments decline or re-place when the relay
// traffic exceeds the parallelism gain. Remote agreed: agreed
// (capture/entry/cross-block) residence prefers remote-readable
// hands at assignment time, and a fork-export that still fires
// targets a remote-readable non-hand-0 hand instead of hand 0
// (no mailbox capture-slot shift). Flags are bisection switches in
// the contract/streams pattern; defaults are the section 19 form.
static cl::opt<bool> AllocRelayCharge(
    "dagger-alloc-relay-charge", cl::init(true),
    cl::desc("DAGGER section 19: charge predicted relay copies in "
             "the lane partition objective/gate"));
static cl::opt<int> AllocRelayFreeForks(
    "dagger-alloc-relay-free-forks", cl::init(0),
    cl::desc("DAGGER section 19: predicted fork copies per "
             "segment charged at zero (density threshold)"));
static cl::opt<double> AllocRelayWeight(
    "dagger-alloc-relay-weight", cl::init(1.0),
    cl::desc("DAGGER section 19: relay-charge weight per predicted "
             "fork copy (import copies charge half)"));
static cl::opt<bool> AllocRemoteAgreed(
    "dagger-alloc-remote-agreed", cl::init(true),
    cl::desc("DAGGER section 19: prefer remote-readable hands for "
             "agreed cross-block residence"));
static cl::opt<int> AllocRemoteAgreedPenalty(
    "dagger-alloc-remote-agreed-penalty", cl::init(64),
    cl::desc("DAGGER section 19: agreed-assignment cost penalty "
             "for a non-remote-readable hand"));
static cl::opt<bool> AllocForkRemoteHand(
    "dagger-alloc-fork-remote-hand", cl::init(true),
    cl::desc("DAGGER section 19: fork-export to a remote-readable "
             "non-hand-0 hand when one exists"));
static cl::opt<bool> AllocDumpPartition(
    "dagger-alloc-dump-partition", cl::init(false),
    cl::desc("Dump per-segment partition gate lines (section 19)"));

namespace llvm {
namespace daggeralloc {
bool allocEnabled() { return AllocMode != AllocOff; }
bool allocStatsEnabled() { return AllocStats; }
bool contractEnabled() {
  return AllocMode != AllocOff && AllocContract == ContractOn;
}
bool streamsEnabled() {
  return AllocMode != AllocOff && AllocStreams == StreamsOn;
}
int allocCorruptMode() { return int(AllocCorrupt); }
} // namespace daggeralloc
} // namespace llvm

namespace {

// Free general hands (soft partition, ruling D4). h0 mailbox, h3
// frame-address scratch for slot pseudos, h11/h12 reserved invariant
// hands (quiet inside loops in stage 4b), h13-15 memory phases.
constexpr int FreeHandsBase[] = {1, 2, 4, 5, 6, 7, 8, 9, 10};

// Allocator view of the experimental limit knobs
// (docs/design/experimental-encoding.md). With the experimental
// encoding off every field holds the current-ISA constant, so the
// baseline allocator is unchanged. Real allocator knobs: lanes
// (cap), hands (free pool), fibers (budget cap), reach, remote,
// alias, stream, result, dep, link, offset. Emission-only:
// mailbox (ABI still 8 slots in call/frame lowering and crt0;
// the knob is parsed and validated but not yet exploited),
// dest, remotewrite (never emitted),
// loadwin/storewin/descwin (descriptor capacities the allocator
// does not directly control; current behaviour is inside the
// current capacities and the endpoint only raises them).
struct AllocLimits {
  bool Exp = false;
  int LanesCap = 8;
  int Hands = 16;
  int FibersCap = 32;
  int ReachMax = 31;    // max hand distance (hand 0: 27 current)
  int Remote = 1;       // 0 none, 1 hand-0 only, 2 any hand
  int RemoteHands = 1;  // remote-readable count when Remote==2
  int Alias = 16;       // alias classes (frame = Alias-1)
  int Stream = 7;       // stream slots (region cap min(Stream,29))
  int ResultMax = 95;   // max load-result distance
  int DepMax = 63;
  int LinkMax = 63;
  int OffsetMax = 256;  // reuse offset in [-OffsetMax, OffsetMax)
  int Mailbox = 8;
  SmallVector<int, 32> FreeHands;
};
const AllocLimits &lim() {
  static const AllocLimits L = [] {
    AllocLimits A;
    A.FreeHands.assign(std::begin(FreeHandsBase), std::end(FreeHandsBase));
    if (expEnabled()) {
      const ExpLimits &E = expLimits();
      A.Exp = true;
      A.LanesCap = E.Lanes;
      A.Hands = E.Hands;
      A.FibersCap = E.Fibers;
      A.ReachMax = E.Reach - 1;
      A.Remote = E.Remote;
      A.RemoteHands = E.RemoteHands;
      A.Alias = E.Alias;
      A.Stream = E.Stream;
      A.ResultMax = E.Result - 1;
      A.DepMax = E.Dep;
      A.LinkMax = E.Link;
      A.OffsetMax = E.Offset;
      A.Mailbox = E.Mailbox;
      for (int H = 16; H < E.Hands; ++H)
        A.FreeHands.push_back(H);
      if (int(A.FreeHands.size()) > E.FreeHands)
        A.FreeHands.resize(E.FreeHands);
      for (int H : A.FreeHands)
        if (H >= E.Hands)
          report_fatal_error(
              "dagger experimental encoding: freehands pool "
              "exceeds hands limit");
      if (E.Mailbox > E.Reach)
        report_fatal_error(
            "dagger experimental encoding: mailbox exceeds reach "
            "(capture distance mailbox-1 must be < reach)");
    }
    return A;
  }();
  return L;
}
int reachMax() { return lim().ReachMax; }
int windowMax() { return lim().ResultMax; }
int reachOfHand(int Hand) {
  // Current ISA: hand 0 rotating depth 28 (specials at 28-31).
  // Experimental: specials are kind-2 sources, every hand reaches
  // ReachMax (current-limits preset: 31, not the current 27 --
  // the recorded reach-knob inexactness).
  return !lim().Exp && Hand == 0 ? 27 : lim().ReachMax;
}
bool remoteReadableHand(int Hand) {
  if (!lim().Exp) return Hand == 0;
  ExpLimits E; E.Remote = lim().Remote; E.RemoteHands = lim().RemoteHands;
  return remoteReadable(E, Hand);
}
bool anyRemoteReadableFreeHand() {
  for (int H : lim().FreeHands) if (remoteReadableHand(H)) return true;
  return false;
}
int streamCap() { return std::min(lim().Stream, 29); }

struct Stats {
  long Segments = 0, Nodes = 0, ChainLocal = 0, Exports = 0, Relays = 0;
  long Pads = 0, Setfs = 0, FibersMax = 0, FalseChains = 0;
  long MaxHand = 0;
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
  // Stage 4c contract statistics.
  long ModeNone = 0, ModeUnknown = 0, ModeGuaranteed = 0, ModeChained = 0;
  long ModeNoneNV = 0, ModeUnknownNV = 0, ModeGuaranteedNV = 0;
  long ModeChainedNV = 0; // non-volatile subset (section 6.3 headline)
  long StoreClass0 = 0, StoreClassN = 0, ClassesUsed = 0;
  long ClassOverflow = 0, ReuseLoads = 0, ReuseStores = 0;
  long ReuseChainMax = 0, DepMax = 0, WalkMax = 0, WalkSum = 0;
  long DescLeadSum = 0, DescLeadMax = 0, DescLeadCount = 0;
  long StaPads = 0, StaPadAmount = 0, LdaPads = 0, LdaPadAmount = 0;
  long CondLoadPads = 0, PhaseRelaxSkipped = 0;
  long DowngradeNoProof = 0, DowngradeDep = 0, DowngradeCallGap = 0;
  long AlignedGuaranteed = 0, AlignedChained = 0; // section 6.3 attack 2
  long DowngradeLink = 0, DowngradeVolatile = 0, DowngradeClass = 0;
  long ContractCheckerRejected = 0;
  // Stage 4d multi-lane statistics. Cut/imbalance/load are scaled
  // integers (x1000 / x100 / x100) for the merge-by-sum stats path.
  long SegmentsMulti = 0, SegmentsDeclined = 0, LaneFallback = 0;
  // Decline-reason split (section 17 diagnosis; primary reason in
  // gate order, counters only, no acceptance change).
  long DeclineNoOfflane = 0, DeclineInfeasible = 0;
  long DeclineMakespan = 0, DeclineImbalance = 0, DeclineRelay = 0;
  long RemoteReads = 0, Imports = 0, ForkExports = 0, Hand0Exports = 0;
  // Section 19: predicted relays on accepted segments (plain and
  // activity-weighted by 10^min(depth,3)), agreed residence split.
  long PredFork = 0, PredImport = 0;
  long PredForkAct = 0, PredImportAct = 0;
  long AgreedRemote = 0, AgreedNonRemote = 0;
  long CutMilli = 0, ImbalanceCenti = 0, LaneLoad0Centi = 0;
  long LaneLoad1Centi = 0, LaneLoadOtherCenti = 0, LanesUsedMax = 0;
  long LaneActivity = 0;
  // Stage 4e stream statistics. Candidates are affine load patterns
  // identified before restraint; declines classify the restraint or
  // shape reason a candidate (or region) was not configured.
  long StreamCandidates = 0, StreamRegions = 0, Streams = 0;
  long StreamTriggers = 0, StreamLdesc = 0, StreamPfconf = 0;
  long StreamPush = 0, StreamPop = 0, StreamSparse = 0;
  long StreamKind3 = 0, StreamConfigBytes = 0, StreamConfigInsns = 0;
  long StreamSplitEdges = 0, StreamFallback = 0;
  long StreamCheckerRejected = 0, StreamLoops = 0;
  long StreamDeclineVolatile = 0, StreamDeclineFrame = 0;
  long StreamDeclineUnknownTrip = 0, StreamDeclineShortTrip = 0;
  long StreamDeclineFootprint = 0, StreamDeclineNonaffine = 0;
  long StreamDeclineShape = 0, StreamDeclineWindow = 0;
  long StreamDeclineBase = 0, StreamDeclineStride = 0;
  long StreamDeclineStoreOnly = 0;
};

struct Node {
  int Idx = 0; // original index in segment
  int64_t Kind = 0, Aux = 0, Imm = 0;
  Register Dst;
  SmallVector<Register, 8> Srcs; // config nodes carry several bases
  std::optional<MachineOperand> Extra;  // LIADDR global / FRAMEADDR FI / BRCOND true
  std::optional<MachineOperand> Extra2; // BRCOND false block
  bool RematClone = false;              // synthesised rematerialisation node
  DebugLoc DL;
  int Chain = -1, ChainPos = -1, ChainPred = -1, ChainSucc = -1;
  int Height = 1, Level = 0;
  bool Dropped = false, Folded = false, FoldedDrop = false;
  int DescOrdinal = -1;
  // Stage 4c contract selection (set by analysis between schedules).
  int MemIdx = -1;       // index into Allocator::MemOps
  int Mode = 1;          // load contract: 0 none 1 unknown 2 guar 3 chained
  int Dep = 0;           // guaranteed dep / chained class
  int StoreClass = 0, StoreLink = 0;
  bool Reuse = false;
  int ReuseOffset = 0, ReusePred = -1; // predecessor node idx in segment
  int ProducerNode = -1; // guaranteed named store node idx in segment
  SmallVector<int, 8> WalkNodes; // chained walk store nodes in segment
  int WalkLen = 0;
  bool Volatile = false;
  // Section 6.3 attack 3 alias metadata ids (0 = no claim).
  int ScopeId = 0, NoAliasId = 0, TbaaId = 0;
  // Stage 4e stream assignment: trigger load stream id (0 = none,
  // window-relative at the trigger block), region/descriptor plan
  // indices for synthetic config/pop nodes and trigger loads.
  int StreamId = 0, StreamRegion = -1, StreamDesc = -1;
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
  bool CrossLaneExport = false;
  int ExportHand = -1; // assigned at hand assignment, never mutated
  int ExportLane = 0;  // lane of ExportHand (stage 4d)
  int Hand = -1;       // current location hand (relay updates)
  int HandLane = 0;    // lane of current location hand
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
  int Colour = 0; // fiber within Lane
  int Lane = 0;   // stage 4d partition assignment
  int PrevOnColour = -1;
  int absFiber() const { return colourOf(Lane, Colour); }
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
  // Stage 4c equalisation pads appended at segment exit (before the
  // branch): PAD 14 null store pairs equalising STA counts at joins,
  // PAD 13 null load entries for conditional-load joins.
  int StaPad = 0, LdaPad = 0;
  bool MultiLane = false; // stage 4d partition accepted for segment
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

// Stage 4e stream plan (design section 6.2, isa-encoding.md
// sections 7.7/7.10). One region per configured loop: config in the
// preheader segment, POP on every edge leaving the region scope
// (edge-split where the exit is shared), descriptors in window
// slots 1..N at region entry. A descriptor's base is a register
// value available in the config segment plus a static offset, or a
// global object materialised there; LDESC templates carry the
// offset from the group base, PFCONF bases are materialised
// exactly. Trigger loads carry the window-relative id at their
// block (outer regions renumber by inner region widths).
struct StreamDescPlan {
  int Slot = 0;          // 1..7 at region entry
  int Form = 0;          // 0 affine 1D, 1 2D tiled
  int64_t Stride = 0;    // signed byte stride (row stride for 2D)
  int CountField = 0;    // value-1 encoding (section 7.7)
  int Intent = 0;        // 0 demand, 1 read-for-ownership
  int Bytes = 0;         // trigger element size (granularity)
  Register BaseReg;      // base value register (config segment)
  const GlobalValue *BaseGV = nullptr; // or global object base
  int64_t BaseOff = 0;   // static offset from BaseReg/BaseGV
  bool ViaLdesc = false; // configured by LDESC template, else PFCONF
  int Trip = 0;          // proven iteration count covered
  int64_t Footprint = 0; // pattern byte span covered
  SmallVector<std::pair<int, int>, 4> Triggers; // (segment, node)
};
struct StreamRegionPlan {
  int LoopIdx = -1;
  MachineBasicBlock *Header = nullptr;
  MachineBasicBlock *Preheader = nullptr;
  int ConfigSeg = -1;
  int N = 0; // window slots pushed (valid + sparse)
  SmallVector<StreamDescPlan, 8> Descs;
  SmallVector<int, 8> PopSegs;
  bool UseLdesc = false;
  Register GroupBaseReg;
  const GlobalValue *GroupGV = nullptr;
  int64_t GroupOff = 0;
  long ConfigBytes = 0, ConfigInsns = 0;
};

// Stage 4c address provenance: the object an address value provably
// points into, plus a static offset when known. Unknown base may
// alias any global and any escaped frame object; a non-escaped frame
// object is disjoint from unknown accesses and from every other
// object (distinct frame indices / globals, alias-resolved).
struct Prov {
  enum BaseKind { Unknown, Frame, Global } Base = Unknown;
  int FI = 0;
  const GlobalValue *GV = nullptr;
  bool OffKnown = false;
  int64_t Off = 0;
  bool Wild = false; // loop-phi self-reference wildcard (join helper)
  // Section 6.3 attack 3 identity for unknown bases: Id names the
  // base value (formal argument index + 1, or a load-result node id
  // offset by 100000); BasedOnArg is the formal argument the value
  // is based on (-1 = not provably based on one argument), NoAlias
  // its restrict/noalias parameter flag. Identity alone proves
  // same-object offset reasoning; noalias disjointness is claimed
  // only against known objects and other arguments, never against
  // a loaded pointer that could have been based on the argument.
  int Id = -1;
  int BasedOnArg = -1;
  bool NoAlias = false;
};

struct MemOp {
  int Seg = -1, Node = -1, Ordinal = -1;
  bool IsLoad = false;
  int Bytes = 8;
  Prov P;
  bool Volatile = false;
  int ScopeId = 0, NoAliasId = 0, TbaaId = 0; // attack 3 metadata
  int Class = 0;      // alias class (store class / load component class)
  int Mode = 1, Dep = 0, Link = 0, LinkTarget = -1, Producer = -1;
  // Downgrade reason (census, section 6.3): 0 proved, 1 volatile,
  // 2 call/gap, 3 no-proof, 4 link/head, 5 dep overflow, 6 class.
  int Reason = 0;
  bool Aligned = false; // aligned producer-set proof (attack 2)
  SmallVector<int, 8> Walk; // chained visited store MemOp indices
  bool Reuse = false;
  int ReuseOff = 0, ReusePred = -1;
  // STA position: (StaBase, StaOff) with StaOff the count of store
  // descriptors allocated before this descriptor in its region.
  // Distances are exact only within one StaBase region.
  int StaBase = -1, StaOff = -1;
  int SeqPos = -1; // action index in first schedule of its segment
};

// A skeleton-template gap region between segments: descriptor counts
// where static, may-alias store / call taint where not.
struct GapRegion {
  MachineBasicBlock *Block = nullptr;
  int Seg = -1;  // segment it follows (Pos=1) or precedes (Pos=0)
  int Pos = 1;
  int StoreCount = 0, LoadCount = 0;
  bool UnknownCount = false; // call / dynamic template
  bool MayStore = false;     // unknown-address store descriptor(s)
  bool Call = false;
  bool Fallback = false;     // fallback-block expansion region
  // Section 6.3 attack 4 gap refinement: a va_start-only gap writes
  // only frame save area / the va_list alloca; a single direct call
  // gap carries its callee for summary-based clobber queries. Any
  // other may-store template keeps the conservative reading.
  bool VaStart = false;
  bool OtherMayStore = false;
  int CallCount = 0;
  const Function *Callee = nullptr;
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
  int RelayLane = 0; // stage 4d: lane of relay/import target hand
  Register SlotReg; // live-out member register for SlotStore
  bool SlotDef = false;
  int Cross = -1;      // target cross-block value (Republish)
  int Hand = -1;       // Pad hand / Republish target hand
  int Count = 0;       // Pad count
  int SlotFIOverride = -1; // phi temp slot for homed-phi edge copies
  int64_t DescKey = 0; // descriptor allocation identity (stage 4c order)
};

// Descriptor allocation keys: the second (relaxed) schedule must
// allocate descriptors in exactly the first schedule's order so STA
// dep distances / links / anchors computed from the first stay exact.
inline int64_t descKeyUser(int Node) { return (int64_t(1) << 56) | Node; }
inline int64_t descKeySlotLoad(int Value) {
  return (int64_t(2) << 56) | Value;
}
inline int64_t descKeySlotStore(int Value, Register R) {
  return (int64_t(3) << 56) | (int64_t(Value) << 32) | R.id();
}
inline int64_t descKeyStack(int Node) { return (int64_t(4) << 56) | Node; }
inline int64_t descKeyRelayHome(int Value) {
  return (int64_t(5) << 56) | Value;
}
inline int64_t descKeyPrefetch(int Node) {
  return (int64_t(6) << 56) | Node;
}
inline bool isStreamNode(const Node &N) {
  return N.Kind == VK_STREAMCFG || N.Kind == VK_STREAMPOP ||
         N.Kind == VK_PREFETCH;
}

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
  std::set<int> ForcedSingleSegs; // stage 4d lane fallback by segment
  unsigned LaneCount = 1;         // effective lanes (flag capped)
  // Stage 4e stream plan for this attempt, plus edge-split state
  // persisted across attempts by the pass driver (split blocks are
  // real CFG blocks once created; the plan is rebuilt per attempt).
  SmallVector<StreamRegionPlan, 8> StreamRegions;
  bool StreamsPlanned = false;
  SmallVector<std::pair<MachineBasicBlock *, MachineBasicBlock *>, 8>
      NeedEdgeSplits;
  std::set<MachineBasicBlock *> StreamPopBlocks;
  std::map<MachineBasicBlock *, MachineBasicBlock *> StreamPopPred;
  int DummyFI = -1;
  // Stage 4c analysis state, rebuilt per fallback attempt.
  std::map<MachineBasicBlock *, std::set<MachineBasicBlock *>> Dom;
  std::map<MachineBasicBlock *, std::set<MachineBasicBlock *>> Reach;
  SmallVector<MemOp, 32> MemOps;
  SmallVector<GapRegion, 32> Gaps;
  std::set<int> EscapedFrame; // frame indices whose address escapes

  explicit Allocator(MachineFunction &MF, Stats &St)
      : MF(MF), STI(MF.getSubtarget<DAGGERSubtarget>()), St(St),
        FiberBudget(STI.FiberBudget ? STI.FiberBudget : 32) {
    // Experimental caps: fibers/lanes knobs bound the budgets
    // (allocator lane count itself stays -dagger-alloc-lanes,
    // default 2, so endpoint measurement at 2 lanes is comparable
    // and endpoint lanes are opt-in). remote=0 forces one lane:
    // no value can be read cross-lane.
    FiberBudget = std::min(FiberBudget, unsigned(lim().FibersCap));
    unsigned Limit = STI.LaneLimit ? STI.LaneLimit : 8;
    LaneCount = std::max(
        1u, std::min({AllocLanes.getValue(), Limit, 8u,
                       unsigned(lim().LanesCap)}));
    if (lim().Remote == 0)
      LaneCount = 1;
  }
  // Lane of a node: chain lane, else pinned lane 0 (capture/publish/
  // branch/memory descriptor; phases follow their source instead).
  int nodeLane(Segment &S, Node &N) {
    return N.Chain >= 0 ? S.Chains[N.Chain].Lane : 0;
  }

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
      if (N.Kind == VK_LOAD || N.Kind == VK_STORE) {
        N.DescOrdinal = int((N.Aux >> 16) & 0xFFFFFFLL);
        N.Volatile = (N.Aux >> 60) & 1;
        N.ScopeId = int((N.Aux >> 40) & 0xFF);
        N.NoAliasId = int((N.Aux >> 48) & 0xFF);
        N.TbaaId = int((N.Aux >> 56) & 0xF);
      }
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


  // Stage 4d lane partitioning (design section 6.1, D8 amended):
  // greedy assignment + FM refinement over chains (the placement
  // unit) under the mixed-hypergraph objective decided before
  // measurement: export 1.0 once per cross-lane value, per
  // consuming lane min(1.0, 0.5*consumers) (import-once cap),
  // rematerialisation cap, slack-weighted balance, scalarisation
  // J = cut + 0.5*max(0, maxload-meanload). reachMax() is a feasibility
  // constraint: a partition whose estimated hand-0 export span for
  // any cross-lane value exceeds the rotating window is rejected,
  // never priced. A segment splits only where the predicted
  // makespan proxy (max slack load + cut) beats single-lane total
  // load by >=15% with imbalance <= 1.4; otherwise it declines to
  // single-lane (the measurement acceptance rule).
  void partitionSegment(Segment &S) {
    for (Chain &Ch : S.Chains)
      Ch.Lane = 0;
    S.MultiLane = false;
    int K = int(LaneCount);
    int Live = 0;
    for (Node &N : S.Nodes)
      if (!N.Dropped)
        Live++;
    if (K < 2 || S.Chains.size() < 2 || Live < 8 ||
        ForcedSingleSegs.count(S.SegIdx))
      return;
    int CP = 1;
    for (Node &N : S.Nodes)
      if (!N.Dropped && !isStreamNode(N))
        CP = std::max(CP, N.Level + N.Height);
    auto nodeWeight = [&](Node &N) {
      double Slack = double(CP - (N.Level + N.Height));
      return latencyOf(N) * (2.0 - Slack / (Slack + 4.0));
    };
    int NC = int(S.Chains.size());
    SmallVector<double, 32> ChainW(NC, 0.0);
    SmallVector<bool, 32> Pinned(NC, false);
    double Pinned0 = 0.0;
    for (Node &N : S.Nodes) {
      if (N.Dropped)
        continue;
      if (N.Chain >= 0) {
        ChainW[N.Chain] += nodeWeight(N);
        if (N.Kind == VK_CAPTURE)
          Pinned[N.Chain] = true; // mailbox is lane 0 (ABI v1)
      } else if (!N.isMem() && !isStreamNode(N)) {
        Pinned0 += nodeWeight(N); // publish/branch: lane 0
      }
    }
    // Chains consuming an invariant entry value inside a loop pin
    // to lane 0 (see feasible()).
    if (inLoop(S.MBB))
      for (Value &V : S.Values) {
        if (V.Producer != -3 || V.CrossIdx < 0 ||
            !Cross[V.CrossIdx].Invariant ||
            remoteReadableHand(Cross[V.CrossIdx].AgreedHand))
          continue;
        for (int C : V.Consumers)
          if (!S.Nodes[C].Dropped && S.Nodes[C].Chain >= 0)
            Pinned[S.Nodes[C].Chain] = true;
      }
    // Value hyperedges: producer unit (chain, -1 = lane-0 source),
    // consumer units with counts, rematerialisable flag, and the
    // producer/last-consumer node indices for reach feasibility.
    struct Edge {
      int Prod;
      SmallVector<std::pair<int, int>, 4> Cons;
      bool Remat;
      int ProdIdx, LastConsIdx;
      // Section 19 relay prediction. ForkResidence: the value's
      // lane-0 residence is not remote-readable (agreed/entry hand
      // above the remote set, or a capture value when no
      // remote-readable free hand exists), so cross-lane
      // consumption from a lane-0 producer forces a fork-export
      // copy. LiveJoin: a lane-0 join use remains, which blocks
      // the scheduler import-once copy.
      bool ForkResidence = false;
      bool LiveJoin = false;
    };
    SmallVector<Edge, 64> Edges;
    for (Value &V : S.Values) {
      if (V.Producer >= 0) {
        Node &P = S.Nodes[V.Producer];
        if (P.Dropped || P.Kind == VK_LOAD ||
            P.Kind == VK_CAPTURE_STACK)
          continue; // load-result window is global: free any lane
      }
      Edge E;
      E.Prod = -1;
      E.ProdIdx = V.Producer >= 0 ? V.Producer : -1;
      E.LastConsIdx = E.ProdIdx;
      E.Remat = V.Producer >= 0 &&
                nodeRematable(S, S.Nodes[V.Producer]);
      if (V.Producer >= 0 && S.Nodes[V.Producer].Chain >= 0)
        E.Prod = S.Nodes[V.Producer].Chain;
      std::map<int, int> Cons;
      for (int C : V.Consumers) {
        Node &CN = S.Nodes[C];
        if (CN.Dropped || CN.isMem() || isStreamNode(CN))
          continue; // phase/config placement follows the source lane
        Cons[CN.Chain >= 0 ? CN.Chain : -1]++;
        E.LastConsIdx = std::max(E.LastConsIdx, C);
      }
      if (V.LiveOut || V.CrossIdx >= 0 || V.ExitUse)
        Cons[-1]++; // join back to agreed lane-0 residence
      // Import-once is blocked only by a remaining lane-0 use
      // (exit establishment / live-out store), not by agreed
      // residence alone (Scheduler::remainingConsumerLanes).
      E.LiveJoin = V.LiveOut || V.ExitUse;
      // Section 19: residence the consumer would read from.
      if (V.CrossIdx >= 0 &&
          Cross[V.CrossIdx].Res == CrossVal::HandRes &&
          !remoteReadableHand(Cross[V.CrossIdx].AgreedHand))
        E.ForkResidence = true; // entry/agreed hand not readable
      else if (V.Producer >= 0 &&
               S.Nodes[V.Producer].Kind == VK_CAPTURE &&
               !anyRemoteReadableFreeHand())
        E.ForkResidence = true; // capture cannot export to hand 0
      if (Cons.empty())
        continue;
      for (auto &KV : Cons)
        E.Cons.push_back(KV);
      Edges.push_back(E);
    }
    auto laneOf = [&](const SmallVector<int, 32> &Assign, int Unit) {
      return Unit < 0 ? 0 : Assign[Unit];
    };
    auto cutOf = [&](const SmallVector<int, 32> &Assign) {
      double Cut = 0.0;
      for (Edge &E : Edges) {
        int PL = laneOf(Assign, E.Prod);
        std::map<int, int> PerLane;
        for (auto &C : E.Cons) {
          int L = laneOf(Assign, C.first);
          if (L != PL)
            PerLane[L] += C.second;
        }
        if (PerLane.empty())
          continue;
        double Cost = 1.0;
        for (auto &KV : PerLane)
          Cost += std::min(1.0, 0.5 * KV.second);
        if (E.Remat)
          Cost = std::min(Cost, 1.0);
        Cut += Cost;
      }
      return Cut;
    };
    // Section 19: predicted relay copies under an assignment.
    // Fork: cross-lane consumption of a value whose lane-0
    // residence is not remote-readable (producer on lane 0; a
    // producer placed off lane 0 exports to a readable hand on
    // its own lane instead). Import: every consumer on one other
    // lane, at least two of them, no lane-0 join remaining -- the
    // scheduler import-once copy (scheduleNode). Rematerialisable
    // values recompute instead of importing and are not charged.
    auto relayOf = [&](const SmallVector<int, 32> &Assign) {
      int Fork = 0, Import = 0;
      for (Edge &E : Edges) {
        int PL = laneOf(Assign, E.Prod);
        std::map<int, int> PerLane;
        for (auto &C : E.Cons) {
          int L = laneOf(Assign, C.first);
          if (L != PL)
            PerLane[L] += C.second;
        }
        if (PerLane.empty())
          continue;
        if (E.ForkResidence && PL == 0)
          Fork++;
        int ConsUnits = 0;
        for (auto &C : E.Cons)
          if (C.first >= 0)
            ConsUnits++;
        if (!E.Remat && !E.LiveJoin && PerLane.size() == 1 &&
            PerLane.begin()->second >= 2 && ConsUnits == 1)
          Import++;
      }
      return std::pair<int, int>(Fork, Import);
    };
    // Dynamic weight: a relay copy in a hot segment executes per
    // iteration and consumes the global fetch/dispatch width the
    // makespan proxy does not price (section 17: dispatch/fetch
    // are the top drains at 2 lanes), so the charge scales with
    // loop depth. Fork copies are pure extra instructions;
    // import copies replace at least two remote reads and charge
    // half.
    int Depth = LoopDepth[S.MBB];
    double HotFactor = 1.0 + std::min(Depth, 2);
    auto relayCharge = [&](const SmallVector<int, 32> &Assign) {
      if (!AllocRelayCharge)
        return 0.0;
      auto R = relayOf(Assign);
      int ChargedFork = std::max(0, R.first - AllocRelayFreeForks);
      return AllocRelayWeight * HotFactor *
             (ChargedFork + 0.5 * R.second);
    };
    auto loadsOf = [&](const SmallVector<int, 32> &Assign) {
      SmallVector<double, 8> Loads(K, 0.0);
      Loads[0] += Pinned0;
      for (int I = 0; I < NC; ++I)
        Loads[Assign[I]] += ChainW[I];
      return Loads;
    };
    auto objectiveMode = [&](const SmallVector<int, 32> &Assign,
                             bool Charge) {
      auto Loads = loadsOf(Assign);
      double Total = 0.0, Max = 0.0;
      for (double L : Loads) {
        Total += L;
        Max = std::max(Max, L);
      }
      return cutOf(Assign) + (Charge ? relayCharge(Assign) : 0.0) +
             0.5 * std::max(0.0, Max - Total / K);
    };
    auto objective = [&](const SmallVector<int, 32> &Assign) {
      return objectiveMode(Assign, true);
    };
    // reachMax() feasibility estimate: intervening hand-0 exports on the
    // producer lane between producer and last consumer (node order
    // approximates schedule order) must leave the export within
    // the 28-slot rotating window (remote distance <= 27).
    auto feasible = [&](const SmallVector<int, 32> &Assign) {
      // Invariant entry values (h11/h12, lane 0) may not be consumed
      // cross-lane inside a loop: fork-export would move the value
      // location and force an in-loop establishment write.
      if (inLoop(S.MBB))
        for (Value &V : S.Values) {
          if (V.Producer != -3 || V.CrossIdx < 0 ||
              !Cross[V.CrossIdx].Invariant ||
              remoteReadableHand(Cross[V.CrossIdx].AgreedHand))
            continue;
          for (int C : V.Consumers) {
            Node &CN = S.Nodes[C];
            if (!CN.Dropped && !CN.isMem() && CN.Chain >= 0 &&
                Assign[CN.Chain] != 0)
              return false;
          }
        }
      for (Edge &E : Edges) {
        int PL = laneOf(Assign, E.Prod);
        bool Cross = false;
        for (auto &C : E.Cons)
          if (laneOf(Assign, C.first) != PL)
            Cross = true;
        if (!Cross || E.Remat)
          continue;
        int Span = 0;
        for (Edge &O : Edges) {
          if (&O == &E || laneOf(Assign, O.Prod) != PL)
            continue;
          bool OCross = false;
          for (auto &C : O.Cons)
            if (laneOf(Assign, C.first) != PL)
              OCross = true;
          if (OCross && O.ProdIdx > E.ProdIdx &&
              O.ProdIdx <= E.LastConsIdx)
            Span++;
        }
        // Span bound: 24 of the 28-slot hand-0 window currently;
        // the reach bound less the same margin experimentally
        // (remote=2 exports spread over the free-hand pool, so
        // this stays a conservative feasibility estimate).
        if (Span > (lim().Exp ? reachMax() - 3 : 24))
          return false;
      }
      return true;
    };
    // Greedy assignment, heaviest chain first, then FM
    // refinement: best feasible single-chain move until none
    // improves J. reachMax()-violating moves are rejected
    // outright. Two seeds (section 19): the relay charge makes
    // the first chain move off lane 0 look expensive in
    // isolation, so greedy+FM under the full objective can
    // stick at the all-lane-0 local optimum even when the
    // split objective is far lower (the wide-DAG directed
    // test: split J 26 vs all-lane-0 J 42, greedy found
    // neither). Seed B optimises cut+imbalance only, then FM
    // refines under the full objective; the better full
    // objective wins.
    SmallVector<int, 32> Order;
    for (int I = 0; I < NC; ++I)
      if (!Pinned[I])
        Order.push_back(I);
    llvm::sort(Order, [&](int A, int B) { return ChainW[A] > ChainW[B]; });
    auto fmRefine = [&](SmallVector<int, 32> Assign, bool Charge) {
      double CurJ = objectiveMode(Assign, Charge);
      for (int Pass = 0; Pass < 64; ++Pass) {
        int BestChain = -1, BestLane = -1;
        double BestJ = CurJ;
        for (int C : Order) {
          int Orig = Assign[C];
          for (int L = 0; L < K; ++L) {
            if (L == Orig)
              continue;
            Assign[C] = L;
            double J = objectiveMode(Assign, Charge);
            if (J < BestJ - 1e-9 && feasible(Assign)) {
              BestJ = J;
              BestChain = C;
              BestLane = L;
            }
          }
          Assign[C] = Orig;
        }
        if (BestChain < 0)
          break;
        Assign[BestChain] = BestLane;
        CurJ = BestJ;
      }
      return Assign;
    };
    auto greedySeed = [&](bool Charge) {
      SmallVector<int, 32> Assign(NC, 0);
      for (int C : Order) {
        int BestLane = 0;
        double BestJ = 1e100;
        for (int L = 0; L < K; ++L) {
          Assign[C] = L;
          double J = objectiveMode(Assign, Charge);
          if (J < BestJ) {
            BestJ = J;
            BestLane = L;
          }
        }
        Assign[C] = BestLane;
      }
      return fmRefine(Assign, Charge);
    };
    SmallVector<int, 32> Assign = greedySeed(true);
    if (AllocRelayCharge) {
      SmallVector<int, 32> SeedB = fmRefine(greedySeed(false), true);
      if (objective(SeedB) < objective(Assign) - 1e-9)
        Assign = SeedB;
    }
    auto Loads = loadsOf(Assign);
    double Total = 0.0, Max = 0.0;
    int Used = 0;
    for (double L : Loads) {
      Total += L;
      Max = std::max(Max, L);
      if (L > Pinned0 || &L != &Loads[0])
        if (L > 0)
          Used++;
    }
    double Cut = cutOf(Assign);
    double Mean = Total / K;
    bool AnyOffLane0 = false;
    for (int L : Assign)
      if (L > 0)
        AnyOffLane0 = true;
    long Activity = 1;
    for (int I = 0, D = std::min(LoopDepth[S.MBB], 3); I < D; ++I)
      Activity *= 10;
    double Relay = relayCharge(Assign);
    auto Pred = relayOf(Assign);
    if (AllocDumpPartition)
      errs() << "DAGGER-PART fn=" << MF.getName() << " seg=" << S.SegIdx
             << " depth=" << Depth << " total=" << Total
             << " max=" << Max << " cut=" << Cut
             << " fork=" << Pred.first << " import=" << Pred.second
             << " charge=" << Relay
             << " offlane=" << (AnyOffLane0 ? 1 : 0)
             << " feasible=" << (feasible(Assign) ? 1 : 0) << "\n";
    if (!AnyOffLane0 || !feasible(Assign) ||
        Max + Cut + Relay > 0.85 * Total ||
        (Mean > 0 && Max / Mean > 1.4)) {
      St.SegmentsDeclined++;
      if (!AnyOffLane0)
        St.DeclineNoOfflane++;
      else if (!feasible(Assign))
        St.DeclineInfeasible++;
      else if (Max + Cut > 0.85 * Total)
        St.DeclineMakespan++;
      else if (Max + Cut + Relay > 0.85 * Total)
        St.DeclineRelay++; // would pass without the relay charge
      else
        St.DeclineImbalance++;
      return;
    }
    St.PredFork += Pred.first;
    St.PredImport += Pred.second;
    St.PredForkAct += Activity * Pred.first;
    St.PredImportAct += Activity * Pred.second;
    for (int I = 0; I < NC; ++I)
      S.Chains[I].Lane = Assign[I];
    S.MultiLane = true;
    St.SegmentsMulti++;
    St.LaneActivity += Activity;
    St.CutMilli += long(Activity * Cut * 1000.0);
    if (Mean > 0)
      St.ImbalanceCenti += long(Activity * (Max / Mean) * 100.0);
    St.LaneLoad0Centi += long(Activity * Loads[0] * 100.0);
    if (K > 1)
      St.LaneLoad1Centi += long(Activity * Loads[1] * 100.0);
    for (int L = 2; L < K; ++L)
      St.LaneLoadOtherCenti += long(Activity * Loads[L] * 100.0);
    St.LanesUsedMax = std::max(St.LanesUsedMax, long(K));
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
    partitionSegment(S);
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
    SmallVector<int, 64> ColourTail(LaneCount * FiberBudget, -1);
    SmallVector<int, 64> ColourChain(LaneCount * FiberBudget, -1);
    // Colour in chain-dependency topological order (producers first):
    // a false-chain colour edge then always points from an earlier to
    // a later chain in that order and cannot close a data cycle.
    SmallVector<int, 32> ColourOrder;
    {
      SmallVector<int, 32> Indeg(S.Chains.size(), 0);
      for (auto &Consumers : ChainConsumers)
        for (int C : Consumers)
          Indeg[C]++;
      // Section 16 fix 2: singleton rematerialisable exports
      // colour last. They gain nothing from fiber identity (no
      // follower; value exports to a hand or rematerialises), so
      // under colour pressure they take released colours instead
      // of forcing real chains into false chaining.
      auto deferSingleton = [&](int I) {
        Chain &Ch = S.Chains[I];
        if (Ch.Nodes.size() != 1)
          return 0;
        Node &N = S.Nodes[Ch.Nodes.front()];
        if (!N.Dst.isValid() || !nodeRematable(S, N))
          return 0;
        int Vi = valueIdx(S, N.Dst);
        if (Vi < 0)
          return 0;
        Value &V = S.Values[Vi];
        return (V.LiveOut || V.ExitUse || V.CrossIdx >= 0) ? 1 : 0;
      };
      // (defer, head idx, chain)
      std::set<std::tuple<int, int, int>> Ready;
      for (int I = 0, E = S.Chains.size(); I < E; ++I)
        if (Indeg[I] == 0)
          Ready.insert({deferSingleton(I),
                        S.Nodes[S.Chains[I].Nodes.front()].Idx, I});
      while (!Ready.empty()) {
        int I = std::get<2>(*Ready.begin());
        Ready.erase(Ready.begin());
        ColourOrder.push_back(I);
        for (int C : ChainConsumers[I])
          if (--Indeg[C] == 0)
            Ready.insert({deferSingleton(C),
                          S.Nodes[S.Chains[C].Nodes.front()].Idx, C});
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
        if (TVi >= 0 && (S.Values[TVi].ExitUse || S.Values[TVi].LiveOut)) {
          // Section 16 fix 1: hold the colour to segment end only
          // when the tail stays fiber-resident. A tail that exports
          // to a hand (cross-fiber consumer, agreed hand residence,
          // or join back from a non-zero lane -- the assignHands
          // NeedsExport predicate) is safe in the hand once its
          // producing write lands, so the colour releases at the
          // tail node. Holding exported tails inflated colour
          // demand (singleton constant exports, section 15.2).
          Value &TV = S.Values[TVi];
          bool Exports = TV.CrossIdx >= 0 &&
                         Cross[TV.CrossIdx].Res == CrossVal::HandRes;
          if (Ch.Lane != 0)
            Exports = true;
          for (int C : TV.Consumers)
            if (!S.Nodes[C].Dropped &&
                S.Nodes[C].ChainPred != TailNode.Idx)
              Exports = true;
          if (!Exports)
            TailIdx = int(S.Nodes.size()) + 1;
        }
      }
      int LaneBase = Ch.Lane * int(FiberBudget);
      int Best = -1;
      // Prefer a never-used colour over reusing a released one:
      // reuse adds a PrevOnColour sequencing edge, so under an
      // ample budget fresh colours preserve the parallelism the
      // old segment-end hold forced; released colours are taken
      // only when no fresh colour remains (section 16).
      for (unsigned C = 0; C < FiberBudget && Best < 0; ++C)
        if (ColourChain[LaneBase + C] < 0)
          Best = int(C);
      for (unsigned C = 0; C < FiberBudget && Best < 0; ++C)
        if (ColourTail[LaneBase + C] < HeadIdx &&
            !(ColourChain[LaneBase + C] >= 0 &&
              reaches(I, ColourChain[LaneBase + C])))
          Best = int(C);
      if (Best < 0) {
        // Budget exhausted: false-chain onto the colour whose chain
        // ends earliest, skipping colours whose previous chain
        // (transitively) consumes this chain's values.
        Best = -1;
        for (unsigned C = 0; C < FiberBudget; ++C) {
          if (ColourChain[LaneBase + C] >= 0 &&
              reaches(I, ColourChain[LaneBase + C]))
            continue;
          if (Best < 0 ||
              ColourTail[LaneBase + C] < ColourTail[LaneBase + Best])
            Best = int(C);
        }
        if (Best < 0)
          Best = 0; // every colour cycles: scheduler falls back block
        St.FalseChains++;
        St.FallbackFiber++;
      }
      Ch.Colour = Best;
      Ch.PrevOnColour = ColourChain[LaneBase + Best];
      if (Ch.PrevOnColour >= 0)
        ChainConsumers[Ch.PrevOnColour].push_back(I); // colour edge
      ColourTail[LaneBase + Best] = TailIdx;
      ColourChain[LaneBase + Best] = I;
    }
    St.FibersMax = std::max(St.FibersMax,
                            long(std::min<size_t>(S.Chains.size(),
                                                  FiberBudget)));
  }

  // Export determination + hand assignment (write-density balancing).
  // Cross-block hand-resident values export to their agreed hand
  // (invariant values to h11/h12); segment-local exports use the free
  // pool, penalising hands that hold agreed entry values. Stage 4d:
  // a value consumed on another lane (or joining back to lane-0
  // agreed residence from another lane) exports to its producer
  // lane's hand 0, the only cross-lane-readable slot; capture values
  // are the exception (exporting into the mailbox would shift
  // pending capture slots), they fork-export by relay at first
  // cross-lane use after captures complete.
  void assignHands(Segment &S) {
    for (Value &V : S.Values) {
      if (V.Producer < 0)
        continue; // entry / live-in handled separately
      Node &P = S.Nodes[V.Producer];
      if (P.Kind == VK_LOAD || P.Kind == VK_CAPTURE_STACK)
        continue; // window-resident
      int ProdLane = nodeLane(S, P);
      bool CrossFiber = false;
      bool CrossLane = false;
      for (int C : V.Consumers) {
        Node &CN = S.Nodes[C];
        if (CN.Dropped)
          continue;
        if (CN.ChainPred != P.Idx)
          CrossFiber = true;
        // Stream config/prefetch placement follows the source
        // lane (descriptor window is global, section 7.10), so a
        // stream consumer never forces a lane-0 export by itself.
        if (!CN.isMem() && !isStreamNode(CN) &&
            nodeLane(S, CN) != ProdLane)
          CrossLane = true;
      }
      if ((V.LiveOut || V.CrossIdx >= 0 || V.ExitUse) && ProdLane != 0)
        CrossLane = true; // join back to lane-0 agreed residence
      bool HandCV = V.CrossIdx >= 0 &&
                    Cross[V.CrossIdx].Res == CrossVal::HandRes;
      bool NonTailLiveOut = V.LiveOut && P.ChainSucc >= 0;
      V.NeedsExport = CrossFiber || NonTailLiveOut || HandCV || CrossLane;
      V.CrossLaneExport = CrossLane;
      if (!V.NeedsExport)
        St.ChainLocal++;
      else
        St.Exports++;
      V.ExportLane = ProdLane;
      if (HandCV && ProdLane == 0) {
        V.ExportHand = Cross[V.CrossIdx].AgreedHand;
        V.Hand = V.ExportHand;
        V.HandLane = 0;
      } else if (CrossLane && P.Kind != VK_CAPTURE &&
                 !anyRemoteReadableFreeHand()) {
        V.ExportHand = 0; // producer lane hand 0: remote-readable
                          // (remote=2 exports to a free hand instead)
        V.Hand = 0;
        V.HandLane = ProdLane;
        St.Hand0Exports++;
      }
    }
    // Section 16 fix 3: a chain tail read at exit establishment
    // whose colour a later chain reuses must export to a hand;
    // otherwise the reuse clobbers the fiber register before
    // establishment reads it (the section 15.2 checker failure
    // at >=3 false-chain reuses). Export makes reuse sound at
    // any reuse count instead of falling back the whole block.
    {
      std::set<int> ReusedChains;
      for (Chain &Ch : S.Chains)
        if (Ch.PrevOnColour >= 0)
          ReusedChains.insert(Ch.PrevOnColour);
      for (int Ci : ReusedChains) {
        Chain &Ch = S.Chains[Ci];
        Node &Tail = S.Nodes[Ch.Nodes.back()];
        if (!Tail.Dst.isValid())
          continue;
        int Vi = valueIdx(S, Tail.Dst);
        if (Vi < 0)
          continue;
        Value &V = S.Values[Vi];
        if ((V.ExitUse || V.LiveOut) && !V.NeedsExport &&
            V.Producer >= 0) {
          V.NeedsExport = true;
          V.ExportLane = nodeLane(S, S.Nodes[V.Producer]);
          St.ChainLocal--;
          St.Exports++;
        }
      }
    }
    // Greedy by live-interval length, minimising overlapping writes
    // per (lane, hand).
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
    // Agreed entry/live-through values already occupy their lane-0
    // hands for the whole segment; writing those hands ages them
    // toward expiry.
    std::map<int, int> EntryPenalty;
    for (Value &V : S.Values)
      if (V.Producer == -3 && V.CrossIdx >= 0)
        EntryPenalty[Cross[V.CrossIdx].AgreedHand]++;
    for (int Vi : Order) {
      auto Iv = interval(Vi);
      int Lane = S.Values[Vi].ExportLane;
      int BestHand = lim().FreeHands[0], BestCost = INT_MAX;
      for (int H : lim().FreeHands) {
        int Key = Lane * 64 + H;
        int Cost = 0;
        for (auto &Other : HandIntervals[Key])
          if (Other.first > Iv.first && Other.first < Iv.second)
            Cost++;
        Cost = Cost * 1024 +
               (Lane == 0 ? EntryPenalty[H] * 64 : 0) +
               int(HandIntervals[Key].size()) +
               (S.Values[Vi].CrossLaneExport && !remoteReadableHand(H)
                    ? 1 << 20 : 0);
        if (Cost < BestCost) {
          BestCost = Cost;
          BestHand = H;
        }
      }
      S.Values[Vi].ExportHand = BestHand;
      S.Values[Vi].Hand = BestHand;
      S.Values[Vi].HandLane = Lane;
      HandIntervals[Lane * 64 + BestHand].push_back(Iv);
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
          Op == DAGGER::LDOP16 || Op == DAGGER::STOP16 ||
          Op == DAGGER::LDOPX || Op == DAGGER::STOPX)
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
    auto &Dom = this->Dom;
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
      return N.Aux == srcSp(); // SP is stable; LR is not rematerialised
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
    // Section 19 cross-lane demand estimate, computed before
    // partitioning exists: a value consumed in a hot segment
    // large enough to partition (live nodes >= 8, the gate
    // eligibility floor) may be read cross-lane there, so its
    // agreed residence should be remote-readable. Forcing every
    // agreed value remote concentrates agreed writes on the
    // remote-readable hands and pays establishment
    // republishes/pads exceeding the fork copies saved
    // (measured, section 19); demand values assign first and
    // take the penalty, the rest spread over all free hands.
    auto crossDemand = [&](int Ci) {
      if (!AllocRemoteAgreed || LaneCount < 2)
        return false;
      CrossVal &CV = Cross[Ci];
      SmallVector<int, 8> Segs(CV.ConsumerSegs.begin(),
                               CV.ConsumerSegs.end());
      if (CV.ProducerSeg >= 0)
        Segs.push_back(CV.ProducerSeg);
      for (int Si : Segs) {
        Segment &S = Segments[Si];
        if (LoopDepth[S.MBB] < 1)
          continue;
        int Live = 0;
        for (Node &N : S.Nodes)
          if (!N.Dropped)
            Live++;
        if (Live < 8)
          continue;
        for (Value &V : S.Values)
          if (V.CrossIdx == Ci && !V.Consumers.empty())
            return true;
      }
      return false;
    };
    std::map<int, bool> Demand;
    for (int Ci : Order)
      Demand[Ci] = crossDemand(Ci);
    // Capacity scaling: with few remote-readable free hands the
    // demand penalty concentrates agreed writes on them and
    // establishment republishes exceed the fork copies saved
    // (remotehands=4 measured, section 19), so the effective
    // penalty scales with the remote-readable free pool, full
    // at the candidate pool of nine.
    int RemoteFree = 0;
    for (int H : lim().FreeHands)
      if (remoteReadableHand(H))
        RemoteFree++;
    int EffectivePenalty =
        AllocRemoteAgreedPenalty * std::min(RemoteFree, 9) / 9;
    llvm::sort(Order, [&](int A, int B) {
      if (Demand[A] != Demand[B])
        return Demand[A];
      return span(A) > span(B);
    });
    for (int Ci : Order) {
      CrossVal &CV = Cross[Ci];
      std::set<int> Forbidden = forbiddenHands(CV);
      int BestHand = -1, BestDist = 0, BestCost = INT_MAX;
      for (int H : lim().FreeHands) {
        if (Forbidden.count(H))
          continue;
        // Section 16: cap agreed distance by reach; searching
        // 0..15 uncapped emitted distances the encoder rejects
        // below reach=8 (section 15.1). No slot -> homed below.
        for (int D = 0; D <= std::min(15, reachMax()); ++D) {
          int Cost = D * 16;
          // Section 19: agreed residence on a non-remote-readable
          // hand forces a fork-export copy at every cross-lane
          // consumption (section 18); stacking distance on a
          // remote-readable hand is free at the producer (DUAL
          // destination). The penalty (64 at the candidate
          // pool, capacity-scaled below) outweighs stacking
          // distance up to 4 on a remote-readable hand. Inert at
          // the endpoint (all hands readable), at one lane, and
          // under the current encoding (every free hand is
          // non-readable, so the penalty is uniform).
          if (Demand[Ci] && !remoteReadableHand(H))
            Cost += EffectivePenalty;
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
        if (remoteReadableHand(BestHand))
          St.AgreedRemote++;
        else
          St.AgreedNonRemote++;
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

  //=== Stage 4e prefetch-stream planning (section 6.2, D9) ===//
  //
  // Machine-level affine analysis in the allocator: the GISel
  // pipeline preserves no SCEV/LoopAccessAnalysis to this pass and
  // the selector discards IR load identity into VOPs, so induction
  // variables, trip counts and affine address forms are
  // reconstructed from the VOP DAG, phis and cross-value provenance
  // the allocator already owns (the stage 4c precedent, ruling 74).
  // The pattern class is deliberately narrower than LAA: single
  // induction variable per dimension, constant step, constant
  // bound, address = base + coeff*iv + const. Anything else is a
  // restraint decline, never a guess: a stream descriptor is a
  // claim about a range the program could legitimately touch.
  //
  // Regions are natural loops. Config executes in the preheader
  // segment (unique outside predecessor of the header); POP
  // executes on every edge leaving the region scope, edge-split
  // where the exit predecessor branches conditionally (shared
  // cleanup exits are the corpus norm, mem.c). Nested regions
  // compose through the descriptor stack: a trigger id is the
  // descriptor slot plus the widths of strictly inner active
  // regions. Balance is verified by CFG depth dataflow before any
  // node is synthesised, and again by the stream checker re-walk
  // over the emitted instructions.
  //
  // Returns false when edge splits are needed: the driver splits
  // the CFG and restarts the attempt (split blocks persist).

  struct Induction {
    int PhiIdx = -1;
    Register PhiReg;
    bool Pointer = false; // phi itself is the walking pointer
    Register EntryReg;    // pointer entry value / index entry reg
    bool EntryConst = false;
    int64_t EntryVal = 0; // index initial value
    int64_t Step = 0;     // per-iteration delta (bytes if Pointer)
    Register NextReg;     // latch value register (phi + step)
  };
  struct AffineForm {
    bool Ok = false;
    Register BaseReg; // invariant base value (may be invalid)
    const GlobalValue *BaseGV = nullptr;
    bool FrameBase = false;
    int64_t Coeff = 0;  // coefficient of the induction variable
    int64_t Const = 0;  // static offset from base + coeff*iv
    bool BaseOnly = false; // no induction term (base + const)
  };

  // Producer node/value for a register anywhere in the function.
  bool producerOfReg(Register R, int &SegIdx, int &NodeIdx) {
    for (Segment &S : Segments) {
      int Vi = valueIdx(S, R);
      if (Vi >= 0 && S.Values[Vi].Producer >= 0 &&
          !S.Nodes[S.Values[Vi].Producer].Dropped) {
        SegIdx = S.SegIdx;
        NodeIdx = S.Values[Vi].Producer;
        return true;
      }
    }
    // Cross-block value: follow to its producer segment/node even
    // when the register name differs per segment (rematerialised
    // row-base values in nested loops).
    auto It = CrossOfReg.find(R);
    if (It != CrossOfReg.end()) {
      CrossVal &CV = Cross[It->second];
      // Phi cross values: the recorded producer is an incoming
      // edge value, not the phi itself; following it would drop
      // the loop-carried term (outer pointer phi in 2D nests).
      if (CV.PhiIdx < 0 && CV.ProducerSeg >= 0 &&
          CV.ProducerVal >= 0) {
        Segment &PS = Segments[CV.ProducerSeg];
        int Prod = PS.Values[CV.ProducerVal].Producer;
        if (Prod >= 0 && !PS.Nodes[Prod].Dropped) {
          SegIdx = CV.ProducerSeg;
          NodeIdx = Prod;
          return true;
        }
      }
    }
    return false;
  }
  bool constOfReg(Register R, int64_t &Val) {
    int Si, Ni;
    if (!producerOfReg(R, Si, Ni))
      return false;
    Node &N = Segments[Si].Nodes[Ni];
    if (N.Kind == VK_LI) {
      Val = N.Imm;
      return true;
    }
    return false;
  }
  // Induction variables of a loop: header phis whose latch incoming
  // value is phi + constant step. Index form (constant entry) and
  // pointer form (register entry, byte step) both qualify.
  SmallVector<Induction, 4> inductionsOf(LoopInfo &L) {
    SmallVector<Induction, 4> Out;
    for (int Pi = 0, E = Phis.size(); Pi < E; ++Pi) {
      PhiInfo &Phi = Phis[Pi];
      if (Phi.Block != L.Header)
        continue;
      Register EntryReg, LatchReg;
      bool Shape = true;
      for (auto &In : Phi.Incoming) {
        if (L.Blocks.count(In.second)) {
          if (LatchReg.isValid() && LatchReg != In.first)
            Shape = false;
          LatchReg = In.first;
        } else {
          if (EntryReg.isValid() && EntryReg != In.first)
            Shape = false;
          EntryReg = In.first;
        }
      }
      if (!Shape || !EntryReg.isValid() || !LatchReg.isValid())
        continue;
      // Latch value must be phi + const (RIOP addi, or add of LI).
      int Si, Ni;
      if (!producerOfReg(LatchReg, Si, Ni))
        continue;
      Node &N = Segments[Si].Nodes[Ni];
      int64_t Step = 0;
      bool StepOk = false;
      if (N.Kind == VK_RIOP && N.Op() == DAGGER::ADDI48 &&
          N.Srcs[0] == Phi.Dst) {
        Step = N.Imm;
        StepOk = true;
      } else if (N.Kind == VK_BINOP && N.Op() == DAGGER::ADD48) {
        int64_t C;
        if (N.Srcs[0] == Phi.Dst && constOfReg(N.Srcs[1], C)) {
          Step = C;
          StepOk = true;
        } else if (N.Srcs[1] == Phi.Dst && constOfReg(N.Srcs[0], C)) {
          Step = C;
          StepOk = true;
        }
      }
      if (!StepOk || Step == 0)
        continue;
      Induction Ind;
      Ind.PhiIdx = Pi;
      Ind.PhiReg = Phi.Dst;
      Ind.Step = Step;
      Ind.NextReg = LatchReg;
      int64_t EntryVal;
      if (constOfReg(EntryReg, EntryVal)) {
        Ind.EntryConst = true;
        Ind.EntryVal = EntryVal;
        Ind.EntryReg = EntryReg;
      } else {
        Ind.Pointer = true;
        Ind.EntryReg = EntryReg;
      }
      Out.push_back(Ind);
    }
    return Out;
  }
  // Trip count from an exit comparison against a constant bound.
  // Selector compare shapes: SLT/SLTU binop, XORI 1 inversion,
  // eq = SLTIU(sub,1), ne = SLTU(0,sub), RIOP SLTI/SLTIU.
  // Returns -1 when no proven bound exists.
  int64_t tripCountOf(LoopInfo &L, Induction &Ind) {
    if (Ind.Pointer || !Ind.EntryConst)
      return -1;
    struct Cmp {
      Register Lhs;     // compared register (iv or iv-next)
      int64_t Bound = 0;
      int Rel = 0;      // 0:< 1:<= 2:!= 3:== 4:> 5:>= (lhs rel bound)
      bool Unsigned = false;
    };
    auto traceCmp = [&](Register Cond, Cmp &C) -> bool {
      int Si, Ni;
      if (!producerOfReg(Cond, Si, Ni))
        return false;
      Node &N = Segments[Si].Nodes[Ni];
      if (N.Kind == VK_RIOP && N.Op() == DAGGER::XORI48 && N.Imm == 1) {
        if (!producerOfReg(N.Srcs[0], Si, Ni))
          return false;
        Node &M = Segments[Si].Nodes[Ni];
        if (M.Kind == VK_BINOP &&
            (M.Op() == DAGGER::SLT48 || M.Op() == DAGGER::SLTU48)) {
          int64_t B;
          if (!constOfReg(M.Srcs[1], B))
            return false;
          C = {M.Srcs[0], B, 5, M.Op() == DAGGER::SLTU48};
          return true;
        }
        return false;
      }
      if (N.Kind == VK_RIOP && N.Op() == DAGGER::SLTIU48 && N.Imm == 1) {
        int S2, N2;
        if (!producerOfReg(N.Srcs[0], S2, N2))
          return false;
        Node &M = Segments[S2].Nodes[N2];
        if (M.Kind == VK_BINOP && M.Op() == DAGGER::SUB48) {
          int64_t B;
          if (constOfReg(M.Srcs[1], B)) {
            C = {M.Srcs[0], B, 3, false};
            return true;
          }
        }
        return false;
      }
      if (N.Kind == VK_BINOP &&
          (N.Op() == DAGGER::SLT48 || N.Op() == DAGGER::SLTU48)) {
        int64_t B;
        if (constOfReg(N.Srcs[1], B)) {
          // ne shape: SLTU(0, sub(iv, bound)).
          int64_t Z;
          if (constOfReg(N.Srcs[0], Z) && Z == 0) {
            int S2, N2;
            if (producerOfReg(N.Srcs[1], S2, N2)) {
              Node &M = Segments[S2].Nodes[N2];
              int64_t B2;
              if (M.Kind == VK_BINOP && M.Op() == DAGGER::SUB48 &&
                  constOfReg(M.Srcs[1], B2)) {
                C = {M.Srcs[0], B2, 2, false};
                return true;
              }
            }
          }
          C = {N.Srcs[0], B, 0, N.Op() == DAGGER::SLTU48};
          return true;
        }
        if (constOfReg(N.Srcs[0], B)) {
          C = {N.Srcs[1], B, 4, N.Op() == DAGGER::SLTU48};
          return true;
        }
        return false;
      }
      if (N.Kind == VK_RIOP &&
          (N.Op() == DAGGER::SLTI48 || N.Op() == DAGGER::SLTIU48)) {
        C = {N.Srcs[0], N.Imm, 0, N.Op() == DAGGER::SLTIU48};
        return true;
      }
      return false;
    };
    int64_t Best = -1;
    for (MachineBasicBlock *B : L.Blocks) {
      for (Segment &S : Segments) {
        if (S.MBB != B)
          continue;
        for (Node &N : S.Nodes) {
          if (N.Kind != VK_BRCOND || N.Dropped)
            continue;
          MachineBasicBlock *TrueB = N.Extra->getMBB();
          MachineBasicBlock *FalseB = N.Extra2->getMBB();
          bool TrueIn = L.Blocks.count(TrueB) > 0;
          bool FalseIn = L.Blocks.count(FalseB) > 0;
          if (TrueIn == FalseIn)
            continue; // not an exit branch
          Cmp C;
          if (!traceCmp(N.Srcs[0], C))
            continue;
          bool OnNext = C.Lhs == Ind.NextReg;
          if (!OnNext && C.Lhs != Ind.PhiReg)
            continue;
          int Rel = C.Rel;
          if (!TrueIn) {
            // Continue predicate is the negation.
            switch (Rel) {
            case 0: Rel = 5; break;
            case 5: Rel = 0; break;
            case 1: Rel = 4; break;
            case 4: Rel = 1; break;
            case 2: Rel = 3; break;
            case 3: Rel = 2; break;
            }
          }
          // Continue while the compared value Rel Bound. When the
          // comparison is on the next value (inext == N exit), the
          // body has already executed for iv = N-Step, so the trip
          // count formulas below apply to Bound directly (inext
          // != 32 from 0 is 32 iterations, not 31), with a minimum
          // of one iteration for inequality bounds.
          int64_t I0 = Ind.EntryVal, Step = Ind.Step;
          int64_t Bnd = C.Bound;
          int64_t Trip = -1;
          if (Step > 0) {
            if (Rel == 0) // iv < Bnd
              Trip = Bnd > I0 ? (Bnd - I0 + Step - 1) / Step : 0;
            else if (Rel == 1) // iv <= Bnd
              Trip = Bnd >= I0 ? (Bnd - I0) / Step + 1 : 0;
            else if (Rel == 2 && Bnd >= I0 && (Bnd - I0) % Step == 0)
              Trip = (Bnd - I0) / Step;
          } else {
            int64_t S = -Step;
            if (Rel == 4) // iv > Bnd
              Trip = I0 > Bnd ? (I0 - Bnd + S - 1) / S : 0;
            else if (Rel == 5) // iv >= Bnd
              Trip = I0 >= Bnd ? (I0 - Bnd) / S + 1 : 0;
            else if (Rel == 2 && I0 >= Bnd && (I0 - Bnd) % S == 0)
              Trip = (I0 - Bnd) / S;
          }
          if (OnNext && Trip == 0 && Rel != 2)
            Trip = 1; // do-while shape: body runs before compare
          if (Trip >= 0 && (Best < 0 || Trip < Best))
            Best = Trip;
        }
      }
    }
    return Best;
  }
  // Affine trace of an address register against one induction
  // variable: base + coeff*iv + const, where base is a register
  // value not depending on this iv (it may depend on an outer iv,
  // which is what makes inner-loop row streams work), a global
  // object, or a frame object (declined later). Pointer induction:
  // the phi itself is base + step*iteration.
  AffineForm traceAffine(Register R, Induction &Ind, int Depth = 0) {
    AffineForm F;
    if (Depth > 8)
      return F;
    if (R == Ind.PhiReg) {
      F.Ok = true;
      if (Ind.Pointer) {
        F.BaseReg = Ind.EntryReg;
        F.Coeff = Ind.Step; // per-iteration byte delta, iv = count
      } else {
        F.Coeff = 1;
      }
      return F;
    }
    int Si, Ni;
    if (!producerOfReg(R, Si, Ni)) {
      // A value with no producer in the function (capture, phi of
      // another loop, agreed entry): an opaque invariant base.
      F.Ok = true;
      F.BaseReg = R;
      F.BaseOnly = true;
      return F;
    }
    Node &N = Segments[Si].Nodes[Ni];
    switch (N.Kind) {
    case VK_LI:
      F.Ok = true;
      F.Const = N.Imm;
      F.BaseOnly = true;
      return F;
    case VK_LIADDR:
      if (N.Extra && N.Extra->isGlobal()) {
        F.Ok = true;
        F.BaseGV = N.Extra->getGlobal();
        F.BaseOnly = true;
        return F;
      }
      return F;
    case VK_FRAMEADDR:
      F.Ok = true;
      F.FrameBase = true;
      F.BaseOnly = true;
      return F;
    case VK_RIOP: {
      if (N.Op() == DAGGER::ADDI48) {
        F = traceAffine(N.Srcs[0], Ind, Depth + 1);
        if (F.Ok)
          F.Const += N.Imm;
        return F;
      }
      if (N.Op() == DAGGER::SLLI48 && N.Imm >= 0 && N.Imm < 32) {
        AffineForm A = traceAffine(N.Srcs[0], Ind, Depth + 1);
        if (!A.Ok || A.BaseReg.isValid() || A.BaseGV || A.FrameBase)
          return F;
        A.Coeff <<= N.Imm;
        A.Const <<= N.Imm;
        return A;
      }
      if (N.Op() == DAGGER::SRAI48 && N.Imm == 32) {
        // Sign-extension idiom SRAI(SLLI(x,32),32): identity for
        // the bounded index values a proven trip count admits.
        int S2, N2;
        if (producerOfReg(N.Srcs[0], S2, N2)) {
          Node &M = Segments[S2].Nodes[N2];
          if (M.Kind == VK_RIOP && M.Op() == DAGGER::SLLI48 &&
              M.Imm == 32)
            return traceAffine(M.Srcs[0], Ind, Depth + 1);
        }
        return F;
      }
      return F;
    }
    case VK_BINOP: {
      if (N.Op() == DAGGER::ADD48 || N.Op() == DAGGER::SUB48) {
        AffineForm A = traceAffine(N.Srcs[0], Ind, Depth + 1);
        AffineForm B = traceAffine(N.Srcs[1], Ind, Depth + 1);
        if (!A.Ok || !B.Ok)
          return F;
        int64_t Sign = N.Op() == DAGGER::SUB48 ? -1 : 1;
        if (Sign < 0 && (B.BaseReg.isValid() || B.BaseGV || B.FrameBase))
          return F;
        // At most one side carries a base.
        bool ABase = A.BaseReg.isValid() || A.BaseGV || A.FrameBase;
        bool BBase = B.BaseReg.isValid() || B.BaseGV || B.FrameBase;
        if (ABase && BBase)
          return F;
        F.Ok = true;
        F.BaseReg = ABase ? A.BaseReg : B.BaseReg;
        F.BaseGV = ABase ? A.BaseGV : B.BaseGV;
        F.FrameBase = A.FrameBase || B.FrameBase;
        F.Coeff = A.Coeff + Sign * B.Coeff;
        F.Const = A.Const + Sign * B.Const;
        F.BaseOnly = F.Coeff == 0;
        return F;
      }
      if (N.Op() == DAGGER::MUL) {
        int64_t C;
        Register Other;
        if (constOfReg(N.Srcs[1], C))
          Other = N.Srcs[0];
        else if (constOfReg(N.Srcs[0], C))
          Other = N.Srcs[1];
        else
          return F;
        AffineForm A = traceAffine(Other, Ind, Depth + 1);
        if (!A.Ok || A.BaseReg.isValid() || A.BaseGV || A.FrameBase)
          return F;
        A.Coeff *= C;
        A.Const *= C;
        return A;
      }
      if (N.Op() == DAGGER::SLL48) {
        int64_t C;
        if (!constOfReg(N.Srcs[1], C) || C < 0 || C >= 32)
          return F;
        AffineForm A = traceAffine(N.Srcs[0], Ind, Depth + 1);
        if (!A.Ok || A.BaseReg.isValid() || A.BaseGV || A.FrameBase)
          return F;
        A.Coeff <<= C;
        A.Const <<= C;
        return A;
      }
      return F;
    }
    case VK_CAPTURE:
    case VK_CAPTURE_STACK:
    case VK_LOAD:
      // Opaque invariant base value (argument, loaded pointer).
      F.Ok = true;
      F.BaseReg = R;
      F.BaseOnly = true;
      return F;
    default:
      return F;
    }
  }
  // Is a base register value available to read in a segment?
  // Produced there, an agreed entry value, or a homed live-in the
  // scheduler can slot-load. Rematerialised values are cloned by
  // prepareSegments only into consumer segments; a config consumer
  // added afterwards cannot rely on a clone, so remat bases other
  // than globals decline (the LIADDR clone is synthesised here).
  bool baseAvailableIn(Register R, int SegIdx) {
    Segment &S = Segments[SegIdx];
    int Vi = valueIdx(S, R);
    if (Vi >= 0) {
      Value &V = S.Values[Vi];
      if (V.Producer >= 0 && !S.Nodes[V.Producer].Dropped)
        return true;
      if (V.Producer == -3)
        return true; // agreed entry hand
      if (V.Producer == -1 && V.CrossIdx >= 0 &&
          Cross[V.CrossIdx].Res == CrossVal::HomedRes)
        return true; // slot-loadable live-in
    }
    auto It = CrossOfReg.find(R);
    if (It != CrossOfReg.end()) {
      CrossVal &CV = Cross[It->second];
      if (CV.Res == CrossVal::HomedRes && CV.LiveSegs.count(SegIdx))
        return true;
      if (CV.Res == CrossVal::HandRes && S.LiveInCV.count(It->second))
        return true;
    }
    return false;
  }
  int addSyntheticNode(Segment &S, int64_t Kind,
                       ArrayRef<Register> Srcs, int Region) {
    Node N;
    N.Idx = int(S.Nodes.size());
    N.Kind = Kind;
    N.StreamRegion = Region;
    for (Register R : Srcs) {
      if (!llvm::is_contained(N.Srcs, R))
        N.Srcs.push_back(R);
    }
    S.Nodes.push_back(N);
    int Ni = int(S.Nodes.size()) - 1;
    for (Register R : S.Nodes[Ni].Srcs) {
      int Vi = valueIdx(S, R);
      if (Vi < 0) {
        Value V;
        V.Rep = R;
        V.Members.push_back(R);
        auto It = CrossOfReg.find(R);
        if (It != CrossOfReg.end())
          V.CrossIdx = It->second;
        Vi = int(S.Values.size());
        S.Values.push_back(V);
      }
      if (!llvm::is_contained(S.Values[Vi].Consumers, Ni))
        S.Values[Vi].Consumers.push_back(Ni);
    }
    return Ni;
  }
  // Materialise base+offset (or a global base) in the config
  // segment as a fresh value; returns its register.
  Register materialiseBase(Segment &S, Register BaseReg,
                           const GlobalValue *GV, int64_t Off) {
    Register Dst = MF.getRegInfo().createVirtualRegister(
        &DAGGER::GPR64RegClass);
    Node N;
    N.Idx = int(S.Nodes.size());
    if (GV) {
      N.Kind = VK_LIADDR;
      MachineOperand MO = MachineOperand::CreateGA(
          const_cast<GlobalValue *>(GV), Off, 0);
      N.Extra = MO;
    } else {
      N.Kind = VK_RIOP;
      N.Aux = int64_t(DAGGER::ADDI48) | VFlagChainable;
      N.Imm = Off;
      N.Srcs.push_back(BaseReg);
    }
    N.Dst = Dst;
    S.Nodes.push_back(N);
    int Ni = int(S.Nodes.size()) - 1;
    Value V;
    V.Rep = Dst;
    V.Members.push_back(Dst);
    V.Producer = Ni;
    S.Values.push_back(V);
    if (!GV) {
      int Vi = valueIdx(S, BaseReg);
      if (Vi >= 0 &&
          !llvm::is_contained(S.Values[Vi].Consumers, Ni))
        S.Values[Vi].Consumers.push_back(Ni);
    }
    return Dst;
  }

  bool planStreams() {
    St.StreamLoops += Loops.size();
    if (Loops.empty()) {
      planKind3();
      StreamsPlanned = St.StreamKind3 > 0;
      return true;
    }
    // Loop parentage by block containment.
    int NL = Loops.size();
    SmallVector<int, 8> Parent(NL, -1);
    for (int I = 0; I < NL; ++I)
      for (int J = 0; J < NL; ++J) {
        if (I == J || Loops[J].Blocks.size() <= Loops[I].Blocks.size())
          continue;
        bool Contains = true;
        for (MachineBasicBlock *B : Loops[I].Blocks)
          if (!Loops[J].Blocks.count(B))
            Contains = false;
        if (Contains &&
            (Parent[I] < 0 ||
             Loops[J].Blocks.size() < Loops[Parent[I]].Blocks.size()))
          Parent[I] = J;
      }
    // Overlapping non-nested loops: decline both (window discipline
    // assumes a loop forest).
    std::set<int> Overlap;
    for (int I = 0; I < NL; ++I)
      for (int J = I + 1; J < NL; ++J) {
        bool Inter = false, IinJ = true, JinI = true;
        for (MachineBasicBlock *B : Loops[I].Blocks) {
          if (Loops[J].Blocks.count(B))
            Inter = true;
          else
            IinJ = false;
        }
        for (MachineBasicBlock *B : Loops[J].Blocks)
          if (!Loops[I].Blocks.count(B))
            JinI = false;
        if (Inter && !IinJ && !JinI) {
          Overlap.insert(I);
          Overlap.insert(J);
        }
      }
    struct Candidate {
      int LoopIdx;
      StreamDescPlan Desc;
      int FirstSeg, FirstNode;
    };
    SmallVector<Candidate, 16> Cands;
    std::set<std::pair<int, int>> ClaimedLoads; // 2D claims first
    // 2D tiled candidates first (outer region), then 1D.
    for (int Pass = 0; Pass < 2; ++Pass) {
      for (int Li = 0; Li < NL; ++Li) {
        LoopInfo &L = Loops[Li];
        auto Inds = inductionsOf(L);
        for (Induction &Ind : Inds) {
          int64_t Trip = Ind.Pointer ? -1 : tripCountOf(L, Ind);
          for (MachineBasicBlock *B : L.Blocks) {
            for (Segment &S : Segments) {
              if (S.MBB != B)
                continue;
              for (Node &N : S.Nodes) {
                if (N.Kind != VK_LOAD || N.Dropped)
                  continue;
                if (ClaimedLoads.count({S.SegIdx, N.Idx}))
                  continue;
                int Bytes = int(N.Aux & 0xFF);
                AffineForm F = traceAffine(N.Srcs[0], Ind);
                if (!F.Ok || F.Coeff == 0) {
                  if (Pass == 1)
                    St.StreamDeclineNonaffine++;
                  continue;
                }
                if (Pass == 0) {
                  // 2D: this loop is the inner loop, base depends
                  // on the parent loop induction, inner stride is
                  // the element size, both trips fit 64x64.
                  int Pi = Parent[Li];
                  if (Pi < 0 || Ind.Pointer)
                    continue;
                  int64_t InnerStride = F.Coeff * Ind.Step;
                  if (InnerStride != Bytes)
                    continue;
                  if (!F.BaseReg.isValid())
                    continue;
                  auto PInds = inductionsOf(Loops[Pi]);
                  bool Done = false;
                  for (Induction &PInd : PInds) {
                    if (Done)
                      continue;
                    AffineForm PF = traceAffine(F.BaseReg, PInd);
                    if (!PF.Ok || PF.Coeff == 0)
                      continue;
                    // Pointer outer induction (loop strength
                    // reduction shape): coeff is already the byte
                    // row stride, rows bounded by the global
                    // object the pointer walks.
                    int64_t RowStride =
                        PInd.Pointer ? PF.Coeff : PF.Coeff * PInd.Step;
                    int64_t Rows = -1;
                    if (PInd.Pointer) {
                      int Si, Ni;
                      const GlobalValue *GV = PF.BaseGV;
                      int64_t Off = PF.Const;
                      if (!GV && producerOfReg(PInd.EntryReg, Si, Ni)) {
                        Node &EN = Segments[Si].Nodes[Ni];
                        if (EN.Kind == VK_LIADDR && EN.Extra &&
                            EN.Extra->isGlobal()) {
                          GV = EN.Extra->getGlobal();
                          Off += EN.Extra->getOffset();
                        }
                      }
                      if (GV) {
                        if (auto *GVar =
                                dyn_cast<GlobalVariable>(GV)) {
                          const DataLayout &DL =
                              MF.getFunction().getParent()
                                  ->getDataLayout();
                          uint64_t Sz = DL.getTypeAllocSize(
                              GVar->getValueType());
                          if (RowStride > 0 && int64_t(Sz) > Off)
                            Rows = (int64_t(Sz) - Off) / RowStride;
                        }
                      }
                      PF.BaseGV = GV;
                      PF.BaseReg = Register();
                      PF.Const = Off;
                    } else {
                      Rows = tripCountOf(Loops[Pi], PInd);
                    }
                    if (Rows <= 0 || Rows > 64 || Trip <= 0 ||
                        Trip > 64)
                      continue;
                    if (RowStride < -32768 || RowStride > 32767)
                      continue;
                    St.StreamCandidates++;
                    Candidate C;
                    C.LoopIdx = Pi;
                    C.FirstSeg = S.SegIdx;
                    C.FirstNode = N.Idx;
                    StreamDescPlan &D = C.Desc;
                    D.Form = 1;
                    D.Stride = RowStride;
                    D.CountField =
                        int(((Rows - 1) << 6) | (Trip - 1));
                    D.Bytes = Bytes;
                    D.BaseReg = PF.BaseReg;
                    D.BaseGV = PF.BaseGV;
                    D.BaseOff = PF.Const + PF.Coeff * PInd.EntryVal +
                                F.Const + F.Coeff * Ind.EntryVal;
                    D.Trip = int(Rows * Trip);
                    D.Footprint =
                        (Rows - 1) * (RowStride >= 0 ? RowStride
                                                     : -RowStride) +
                        Trip * Bytes;
                    if (N.Volatile) {
                      St.StreamDeclineVolatile++;
                      ClaimedLoads.insert({S.SegIdx, N.Idx});
                      Done = true;
                      continue;
                    }
                    if (PF.FrameBase) {
                      St.StreamDeclineFrame++;
                      ClaimedLoads.insert({S.SegIdx, N.Idx});
                      Done = true;
                      continue;
                    }
                    Cands.push_back(C);
                    ClaimedLoads.insert({S.SegIdx, N.Idx});
                    Done = true;
                  }
                  continue;
                }
                // 1D candidate.
                St.StreamCandidates++;
                if (N.Volatile) {
                  St.StreamDeclineVolatile++;
                  continue;
                }
                if (F.FrameBase) {
                  St.StreamDeclineFrame++;
                  continue;
                }
                int64_t Stride, Count, BaseOff;
                Register BaseReg = F.BaseReg;
                const GlobalValue *BaseGV = F.BaseGV;
                if (Ind.Pointer) {
                  Stride = F.Coeff; // byte step already
                  BaseOff = F.Const;
                  // Count from a known-size global object only:
                  // the pointer walks the object, so the object
                  // size bounds the legitimate range.
                  Count = -1;
                  int Si, Ni;
                  if (producerOfReg(Ind.EntryReg, Si, Ni)) {
                    Node &EN = Segments[Si].Nodes[Ni];
                    if (EN.Kind == VK_LIADDR && EN.Extra &&
                        EN.Extra->isGlobal()) {
                      BaseGV = EN.Extra->getGlobal();
                      BaseReg = Register();
                      BaseOff += EN.Extra->getOffset();
                    }
                  }
                  if (BaseGV) {
                    if (auto *GV = dyn_cast<GlobalVariable>(BaseGV)) {
                      const DataLayout &DL =
                          MF.getFunction().getParent()->getDataLayout();
                      uint64_t Sz = DL.getTypeAllocSize(
                          GV->getValueType());
                      int64_t Remain = int64_t(Sz) - BaseOff;
                      if (Stride > 0 && Remain > 0)
                        Count = Remain / Stride;
                    }
                  }
                  if (Count <= 0) {
                    St.StreamDeclineUnknownTrip++;
                    continue;
                  }
                } else {
                  Stride = F.Coeff * Ind.Step;
                  BaseOff = F.Const + F.Coeff * Ind.EntryVal;
                  Count = Trip;
                  if (Count < 0) {
                    // Unknown trip: a known-size global object
                    // still bounds the legitimate range.
                    if (BaseGV) {
                      if (auto *GV =
                              dyn_cast<GlobalVariable>(BaseGV)) {
                        const DataLayout &DL = MF.getFunction()
                                                   .getParent()
                                                   ->getDataLayout();
                        uint64_t Sz = DL.getTypeAllocSize(
                            GV->getValueType());
                        int64_t Remain = int64_t(Sz) - BaseOff;
                        if (Stride > 0 && Remain > 0)
                          Count = Remain / Stride;
                      }
                    }
                    if (Count < 0) {
                      St.StreamDeclineUnknownTrip++;
                      continue;
                    }
                  }
                }
                if (Stride == 0 || Stride < -32768 || Stride > 32767) {
                  St.StreamDeclineStride++;
                  continue;
                }
                int64_t Footprint =
                    (Count - 1) * (Stride >= 0 ? Stride : -Stride) +
                    Bytes;
                if (Count < int64_t(AllocStreamMinTrip)) {
                  St.StreamDeclineShortTrip++;
                  continue;
                }
                if (Footprint < int64_t(AllocStreamMinFootprint)) {
                  St.StreamDeclineFootprint++;
                  continue;
                }
                Candidate C;
                C.LoopIdx = Li;
                C.FirstSeg = S.SegIdx;
                C.FirstNode = N.Idx;
                StreamDescPlan &D = C.Desc;
                D.Form = 0;
                D.Stride = Stride;
                D.CountField = int(std::min<int64_t>(Count, 4096) - 1);
                D.Bytes = Bytes;
                D.BaseReg = BaseReg;
                D.BaseGV = BaseGV;
                D.BaseOff = BaseOff;
                D.Trip = int(Count);
                D.Footprint = Footprint;
                D.Triggers.push_back({S.SegIdx, N.Idx});
                Cands.push_back(C);
              }
            }
          }
        }
      }
    }
    // Store-only affine patterns have no trigger in v1 (intent is
    // load-triggered only); count them for the census, and mark
    // RFO intent where a store walks the same pattern as a stream.
    for (int Li = 0; Li < NL; ++Li) {
      LoopInfo &L = Loops[Li];
      auto Inds = inductionsOf(L);
      for (Induction &Ind : Inds) {
        for (MachineBasicBlock *B : L.Blocks)
          for (Segment &S : Segments) {
            if (S.MBB != B)
              continue;
            for (Node &N : S.Nodes) {
              if (N.Kind != VK_STORE || N.Dropped || N.Volatile)
                continue;
              AffineForm F = traceAffine(N.Srcs[0], Ind);
              if (!F.Ok || F.Coeff == 0 || F.FrameBase)
                continue;
              int64_t Stride = Ind.Pointer ? F.Coeff
                                           : F.Coeff * Ind.Step;
              int64_t BaseOff =
                  Ind.Pointer ? F.Const
                              : F.Const + F.Coeff * Ind.EntryVal;
              bool Matched = false;
              for (Candidate &C : Cands) {
                if (C.LoopIdx != Li || C.Desc.Form != 0)
                  continue;
                if (C.Desc.Stride == Stride &&
                    C.Desc.BaseOff == BaseOff &&
                    C.Desc.BaseReg == F.BaseReg &&
                    C.Desc.BaseGV == F.BaseGV) {
                  C.Desc.Intent = 1; // read-for-ownership
                  Matched = true;
                }
              }
              if (!Matched)
                St.StreamDeclineStoreOnly++;
            }
          }
      }
    }
    if (Cands.empty()) {
      planKind3();
      StreamsPlanned = St.StreamKind3 > 0;
      return true;
    }
    // Group candidates into regions per loop; merge identical
    // patterns (same base/stride/offset/form/bytes) into one
    // descriptor with several triggers. Different element sizes
    // on the same pattern stay separate descriptors: granularity
    // latches per descriptor and triggers must agree.
    std::map<int, SmallVector<Candidate, 8>> ByLoop;
    for (Candidate &C : Cands)
      ByLoop[C.LoopIdx].push_back(C);
    struct RegionDraft {
      StreamRegionPlan Plan;
      MachineBasicBlock *Preheader = nullptr;
      SmallVector<std::pair<MachineBasicBlock *, MachineBasicBlock *>,
                  8>
          PopEdges; // (pred, succ); pred may be a split block
      bool Ok = false;
    };
    std::map<int, RegionDraft> Drafts;
    for (auto &KV : ByLoop) {
      int Li = KV.first;
      LoopInfo &L = Loops[Li];
      RegionDraft &RD = Drafts[Li];
      RD.Plan.LoopIdx = Li;
      RD.Plan.Header = L.Header;
      if (Overlap.count(Li)) {
        St.StreamDeclineShape += KV.second.size();
        continue;
      }
      // Preheader: unique outside predecessor of the header,
      // dominating it.
      MachineBasicBlock *Pre = nullptr;
      bool ShapeOk = true;
      for (MachineBasicBlock *Pred : L.Header->predecessors()) {
        if (L.Blocks.count(Pred))
          continue;
        if (Pre && Pre != Pred)
          ShapeOk = false;
        Pre = Pred;
      }
      if (!Pre || !Dom[Pre].count(Pre) || !Dom[L.Header].count(Pre))
        ShapeOk = false;
      // No return/indirect branch inside the region scope: pfsp
      // balance across a return would need POP on that edge, and
      // an indirect branch defeats edge accounting.
      for (MachineBasicBlock *B : L.Blocks)
        for (Segment &S : Segments) {
          if (S.MBB != B)
            continue;
          for (Node &N : S.Nodes)
            if (!N.Dropped && N.Kind == VK_BRIND)
              ShapeOk = false;
          for (MachineInstr *MI : S.GapAfter)
            if (MI->getOpcode() == DAGGER::RET)
              ShapeOk = false;
        }
      if (FallbackBlocks.count(Pre))
        ShapeOk = false;
      for (MachineBasicBlock *B : L.Blocks)
        if (FallbackBlocks.count(B))
          ShapeOk = false;
      if (!ShapeOk) {
        St.StreamDeclineShape += KV.second.size();
        continue;
      }
      RD.Preheader = Pre;
      RD.Plan.Preheader = Pre;
      RD.Plan.ConfigSeg = lastSegOf(Pre);
      // Merge candidates.
      SmallVector<StreamDescPlan, 8> Descs;
      for (Candidate &C : KV.second) {
        bool Merged = false;
        for (StreamDescPlan &D : Descs) {
          if (D.Form == C.Desc.Form && D.Stride == C.Desc.Stride &&
              D.CountField == C.Desc.CountField &&
              D.Bytes == C.Desc.Bytes && D.BaseReg == C.Desc.BaseReg &&
              D.BaseGV == C.Desc.BaseGV && D.BaseOff == C.Desc.BaseOff) {
            for (auto &T : C.Desc.Triggers)
              D.Triggers.push_back(T);
            D.Intent |= C.Desc.Intent;
            Merged = true;
            break;
          }
        }
        if (!Merged)
          Descs.push_back(C.Desc);
      }
      // 2D candidates arrive with triggers unset (claimed load).
      for (Candidate &C : KV.second)
        if (C.Desc.Form == 1)
          for (StreamDescPlan &D : Descs)
            if (D.Form == 1 && D.Stride == C.Desc.Stride &&
                D.CountField == C.Desc.CountField &&
                D.BaseOff == C.Desc.BaseOff &&
                D.BaseReg == C.Desc.BaseReg)
              D.Triggers.push_back({C.FirstSeg, C.FirstNode});
      // Slot order by first trigger program order (descriptor
      // ordinal), so ids are stable and deterministic.
      auto firstOrd = [&](StreamDescPlan &D) {
        int64_t Best = INT64_MAX;
        for (auto &T : D.Triggers) {
          Node &N = Segments[T.first].Nodes[T.second];
          Best = std::min(Best, int64_t(N.DescOrdinal));
        }
        return Best;
      };
      llvm::sort(Descs, [&](StreamDescPlan &A, StreamDescPlan &B) {
        return firstOrd(A) < firstOrd(B);
      });
      if (int(Descs.size()) > streamCap()) {
        St.StreamDeclineWindow += Descs.size() - 7;
        Descs.resize(7);
      }
      // Base availability in the config segment.
      SmallVector<StreamDescPlan, 8> Kept;
      for (StreamDescPlan &D : Descs) {
        if (!D.BaseGV && D.BaseReg.isValid() &&
            !baseAvailableIn(D.BaseReg, RD.Plan.ConfigSeg)) {
          St.StreamDeclineBase++;
          continue;
        }
        if (!D.BaseGV && !D.BaseReg.isValid()) {
          St.StreamDeclineBase++;
          continue;
        }
        Kept.push_back(D);
      }
      if (Kept.empty())
        continue;
      RD.Plan.Descs = Kept;
      // POP edges: every edge from the scope (preheader + loop
      // blocks, split blocks inherit their predecessor's scope)
      // to outside the loop, except preheader->header. A
      // conditional predecessor needs an edge split so POP runs
      // only on the leaving edge.
      auto inScope = [&](MachineBasicBlock *B) {
        if (B == Pre || L.Blocks.count(B) > 0)
          return true;
        // Split blocks inherit their predecessor's scope.
        auto It = StreamPopPred.find(B);
        return It != StreamPopPred.end() &&
               (It->second == Pre || L.Blocks.count(It->second) > 0);
      };
      for (MachineBasicBlock *B : Blocks) {
        if (!inScope(B))
          continue;
        bool IsSplit = StreamPopBlocks.count(B) > 0;
        for (MachineBasicBlock *Succ : B->successors()) {
          if (L.Blocks.count(Succ))
            continue;
          if (B == Pre && Succ == L.Header)
            continue;
          // Already-split edge: POP lives in the split block.
          auto SP = StreamPopPred.find(Succ);
          if (SP != StreamPopPred.end() && SP->second == B)
            continue;
          if (IsSplit) {
            // Split block leaving the loop: this is the POP edge
            // for its region only if its predecessor was in this
            // scope; checked by depth dataflow below.
            RD.PopEdges.push_back({B, Succ});
            continue;
          }
          unsigned SuccCount = 0;
          for (MachineBasicBlock *S2 : B->successors())
            (void)S2, SuccCount++;
          if (SuccCount > 1)
            NeedEdgeSplits.push_back({B, Succ});
          else
            RD.PopEdges.push_back({B, Succ});
        }
      }
      RD.Ok = true;
    }
    if (!NeedEdgeSplits.empty())
      return false; // driver splits and restarts the attempt
    // Window visibility: trigger id = slot + widths of strictly
    // inner regions containing the trigger block must be <= 7.
    // Region width is decided by grouping below (LDESC sparse
    // slots included), so compute widths first.
    for (auto &KV : Drafts) {
      RegionDraft &RD = KV.second;
      if (!RD.Ok)
        continue;
      // Grouping (D9): LDESC-first for regions. The largest
      // same-base group of >= 2 configures by LDESC; remaining
      // descriptors take sparse LDESC slots filled by PFCONF.
      // A single stream, or a region with no same-base pair, is
      // PUSH n + PFCONF per stream (PFCONF for singles).
      std::map<std::pair<Register, const GlobalValue *>, int> Groups;
      for (StreamDescPlan &D : RD.Plan.Descs)
        Groups[{D.BaseReg, D.BaseGV}]++;
      int BestGroup = 0;
      std::pair<Register, const GlobalValue *> BestKey;
      for (auto &G : Groups)
        if (G.second > BestGroup) {
          BestGroup = G.second;
          BestKey = G.first;
        }
      RD.Plan.N = int(RD.Plan.Descs.size());
      if (BestGroup >= 2) {
        RD.Plan.UseLdesc = true;
        RD.Plan.GroupBaseReg = BestKey.first;
        RD.Plan.GroupGV = BestKey.second;
        // Group base offset: minimum descriptor offset in group,
        // so template offsets stay small and non-negative where
        // the pattern allows.
        int64_t MinOff = INT64_MAX;
        for (StreamDescPlan &D : RD.Plan.Descs)
          if (D.BaseReg == BestKey.first && D.BaseGV == BestKey.second)
            MinOff = std::min(MinOff, D.BaseOff);
        RD.Plan.GroupOff = MinOff;
        for (StreamDescPlan &D : RD.Plan.Descs)
          D.ViaLdesc = D.BaseReg == BestKey.first &&
                       D.BaseGV == BestKey.second;
      }
      for (int I = 0, E = RD.Plan.Descs.size(); I < E; ++I)
        RD.Plan.Descs[I].Slot = I + 1;
    }
    // Drop regions whose triggers would be invisible, innermost
    // first is wrong (outer width is what spills); drop the region
    // whose own trigger exceeds the window, then recheck.
    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (auto &KV : Drafts) {
        RegionDraft &RD = KV.second;
        if (!RD.Ok)
          continue;
        for (StreamDescPlan &D : RD.Plan.Descs) {
          for (auto &T : D.Triggers) {
            MachineBasicBlock *TB = Segments[T.first].MBB;
            int Offset = 0;
            for (auto &KV2 : Drafts) {
              if (KV2.first == KV.first || !KV2.second.Ok)
                continue;
              LoopInfo &IL = Loops[KV2.first];
              if (IL.Blocks.count(TB) &&
                  Loops[KV.first].Blocks.count(IL.Header))
                Offset += KV2.second.Plan.N;
            }
            if (D.Slot + Offset > streamCap()) {
              St.StreamDeclineWindow++;
              RD.Ok = false;
              Changed = true;
            }
          }
        }
      }
    }
    // Depth dataflow balance per region: config block +1, POP
    // blocks -1, header/body depth 1, returns depth 0, joins agree.
    for (auto &KV : Drafts) {
      RegionDraft &RD = KV.second;
      if (!RD.Ok)
        continue;
      LoopInfo &L = Loops[KV.first];
      std::map<MachineBasicBlock *, int> Delta;
      Delta[RD.Preheader] += 1;
      std::set<MachineBasicBlock *> PopBlocks;
      for (auto &E : RD.PopEdges) {
        // POP executes in the predecessor's last segment (split
        // block or unconditional predecessor).
        PopBlocks.insert(E.first);
      }
      for (MachineBasicBlock *B : PopBlocks)
        Delta[B] -= 1;
      std::map<MachineBasicBlock *, int> DepthIn;
      DepthIn[&MF.front()] = 0;
      bool Bad = false;
      for (int Iter = 0; Iter < 64 && !Bad; ++Iter) {
        bool Any = false;
        for (MachineBasicBlock *B : Blocks) {
          auto It = DepthIn.find(B);
          if (It == DepthIn.end())
            continue;
          int Out = It->second + Delta[B];
          if (Out < 0 || Out > 1)
            Bad = true;
          for (MachineBasicBlock *Succ : B->successors()) {
            auto SIt = DepthIn.find(Succ);
            if (SIt == DepthIn.end()) {
              DepthIn[Succ] = Out;
              Any = true;
            } else if (SIt->second != Out) {
              // Split blocks of other regions sit on edges; a
              // depth disagreement here is a real imbalance.
              Bad = true;
            }
          }
        }
        if (!Any)
          break;
      }
      if (!Bad) {
        if (DepthIn[RD.Preheader] != 0 || DepthIn[L.Header] != 1)
          Bad = true;
        for (MachineBasicBlock *B : L.Blocks)
          if (DepthIn[B] != 1)
            Bad = true;
        for (MachineBasicBlock *B : Blocks)
          for (MachineInstr &MI : *B)
            if (MI.getOpcode() == DAGGER::RET && DepthIn[B] != 0)
              Bad = true;
      }
      if (Bad) {
        St.StreamDeclineShape += RD.Plan.Descs.size();
        RD.Ok = false;
      }
    }
    // Materialise accepted regions: synthetic config/POP nodes,
    // trigger ids, statistics.
    int RegionIdx = 0;
    for (auto &KV : Drafts) {
      RegionDraft &RD = KV.second;
      if (!RD.Ok)
        continue;
      StreamRegionPlan &P = RD.Plan;
      Segment &CS = Segments[P.ConfigSeg];
      SmallVector<Register, 8> ConfigSrcs;
      auto configSrcFor = [&](Register BaseReg,
                              const GlobalValue *GV,
                              int64_t Off) -> Register {
        if (GV && Off == 0) {
          Register R = materialiseBase(CS, Register(), GV, 0);
          ConfigSrcs.push_back(R);
          return R;
        }
        if (GV) {
          Register R = materialiseBase(CS, Register(), GV, Off);
          ConfigSrcs.push_back(R);
          return R;
        }
        if (Off == 0) {
          ConfigSrcs.push_back(BaseReg);
          return BaseReg;
        }
        Register R = materialiseBase(CS, BaseReg, nullptr, Off);
        ConfigSrcs.push_back(R);
        return R;
      };
      if (P.UseLdesc) {
        int64_t OrigGroupOff = P.GroupOff;
        Register GR = configSrcFor(P.GroupBaseReg, P.GroupGV,
                                   P.GroupOff);
        P.GroupBaseReg = GR;
        P.GroupGV = nullptr;
        P.GroupOff = 0;
        // Descriptor offsets become template offsets from the
        // materialised group base; record the materialised base
        // register on group descriptors for the checker.
        for (StreamDescPlan &D : P.Descs)
          if (D.ViaLdesc) {
            D.BaseOff -= OrigGroupOff;
            D.BaseReg = GR;
            D.BaseGV = nullptr;
          }
      }
      for (StreamDescPlan &D : P.Descs) {
        if (D.ViaLdesc)
          continue;
        Register R = configSrcFor(D.BaseReg, D.BaseGV, D.BaseOff);
        D.BaseReg = R;
        D.BaseGV = nullptr;
        D.BaseOff = 0;
      }
      int CfgNode = addSyntheticNode(CS, VK_STREAMCFG, ConfigSrcs,
                                     RegionIdx);
      CS.Nodes[CfgNode].Level = 100000; // after segment descriptors
      recomputeDag(CS);
      CS.Nodes[CfgNode].Level = 100000;
      std::set<int> PopSegSet;
      for (auto &E : RD.PopEdges) {
        int SegIdx = lastSegOf(E.first);
        if (SegIdx < 0 || PopSegSet.count(SegIdx))
          continue;
        PopSegSet.insert(SegIdx);
        Segment &PS = Segments[SegIdx];
        int PopNode = addSyntheticNode(PS, VK_STREAMPOP, {}, RegionIdx);
        // POP after the segment's trigger descriptors (their ids
        // are pre-POP window ids), inner regions first.
        int PopLevel = 90000 - Loops[KV.first].Depth * 1000;
        PS.Nodes[PopNode].Level = PopLevel;
        recomputeDag(PS);
        PS.Nodes[PopNode].Level = PopLevel;
        P.PopSegs.push_back(SegIdx);
      }
      // Trigger ids with inner-region renumbering.
      for (int Di = 0, E = P.Descs.size(); Di < E; ++Di) {
        StreamDescPlan &D = P.Descs[Di];
        for (auto &T : D.Triggers) {
          MachineBasicBlock *TB = Segments[T.first].MBB;
          int Offset = 0;
          for (auto &KV2 : Drafts) {
            if (KV2.first == KV.first || !KV2.second.Ok)
              continue;
            LoopInfo &IL = Loops[KV2.first];
            if (IL.Blocks.count(TB) &&
                Loops[KV.first].Blocks.count(IL.Header))
              Offset += KV2.second.Plan.N;
          }
          Node &TN = Segments[T.first].Nodes[T.second];
          TN.StreamId = D.Slot + Offset;
          TN.StreamRegion = RegionIdx;
          TN.StreamDesc = Di;
          St.StreamTriggers++;
        }
      }
      long Bytes = 0, Insns = 0;
      if (P.UseLdesc) {
        Bytes += 8 + 8L * P.N;
        Insns += 1;
        St.StreamLdesc++;
        for (StreamDescPlan &D : P.Descs) {
          if (!D.ViaLdesc) {
            Bytes += 8;
            Insns += 1;
            St.StreamPfconf++;
            St.StreamSparse++;
          }
        }
      } else {
        Bytes += 2;
        Insns += 1;
        St.StreamPush++;
        for (StreamDescPlan &D : P.Descs) {
          (void)D;
          Bytes += 8;
          Insns += 1;
          St.StreamPfconf++;
        }
      }
      Bytes += 2L * long(P.PopSegs.size());
      Insns += long(P.PopSegs.size());
      St.StreamPop += P.PopSegs.size();
      P.ConfigBytes = Bytes;
      P.ConfigInsns = Insns;
      St.StreamConfigBytes += Bytes;
      St.StreamConfigInsns += Insns;
      St.StreamRegions++;
      St.Streams += P.Descs.size();
      StreamRegions.push_back(P);
      RegionIdx++;
    }
    StreamsPlanned = RegionIdx > 0 || St.StreamKind3 > 0;
    planKind3();
    return true;
  }

  // Kind=3 one-off prefetch: address known in an earlier segment
  // of the same block than its unconditional demand load (the
  // call-gap shape: capture address, call, load). The prefetch
  // descriptor allocates in the address segment, so the fill can
  // start across the gap; it allocates no result slot and drops
  // on fault. Conditional or cross-block demand declines: the
  // range must be one the program will legitimately touch.
  void planKind3() {
    for (Segment &S : Segments) {
      if (!S.FirstInBlock || FallbackBlocks.count(S.MBB))
        continue;
      // Demand loads in later segments of this block.
      for (Segment &LS : Segments) {
        if (LS.MBB != S.MBB || LS.SegIdx <= S.SegIdx)
          continue;
        for (Node &N : LS.Nodes) {
          if (N.Kind != VK_LOAD || N.Dropped || N.Volatile ||
              N.StreamId != 0)
            continue;
          Register Addr = N.Srcs[0];
          if (!baseAvailableIn(Addr, S.SegIdx))
            continue;
          // Address must not be frame-resident.
          int Si, Ni;
          if (producerOfReg(Addr, Si, Ni) &&
              Segments[Si].Nodes[Ni].Kind == VK_FRAMEADDR)
            continue;
          if (inLoop(S.MBB))
            continue; // loop loads are stream territory
          int Pn = addSyntheticNode(S, VK_PREFETCH, {Addr}, -1);
          S.Nodes[Pn].Aux = N.Aux & 0xFF; // element size
          S.Nodes[Pn].Level = -50000;
          recomputeDag(S);
          S.Nodes[Pn].Level = -50000;
          St.StreamKind3++;
          St.StreamConfigBytes += 6; // LDOP16 + phase
          St.StreamConfigInsns += 2;
        }
      }
    }
  }

  // Stage 4c contract analysis helpers (defined below Scheduler).
  Prov provOfValue(Segment &S, int Vi, std::set<Register> &Visited);
  Prov provOfReg(Register R, std::set<Register> &Visited);
  bool mayAliasProv(const Prov &A, int BytesA, const Prov &B, int BytesB);
  bool accessibleProv(const Prov &P);
  void analyzeContract(
      const SmallVector<SmallVector<Action, 128>, 32> &FirstSeqs,
      const SmallVector<int, 32> &MainStarts,
      const SmallVector<int, 32> &MainEnds, bool FunctionFallback);
};
} // namespace

namespace {

// Hand writes an exported node performs (must match emission exactly).
int exportWrites(const Node &N) {
  if (N.Kind == VK_LI && lim().Exp)
    return 1; // single LI imm64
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
  // Stage 4c second schedule: phases by operand readiness under
  // per-hand ordinal order, descriptor allocation order fixed to the
  // first schedule's (DescOrder), consumers gated on contract
  // resolution inputs, relay homing forbidden (it would insert a
  // store descriptor the contract analysis did not count).
  bool Relaxed = false;
  const SmallVector<int64_t, 64> *DescOrder = nullptr;
  size_t DescPos = 0;
  std::map<int64_t, int> DescOrderPos;
  std::set<int> DoneSlotLoads, DoneSlotStores;
  int RelayHomed = 0;
  int MainStart = 0, MainEnd = 0;
  bool InEstablishment = false;
  SmallVector<Action, 128> Seq;
  std::set<int> DoneNodes;       // compute nodes scheduled
  std::set<int> DoneDesc;        // mem nodes with descriptor scheduled
  std::set<std::pair<int, int>> DonePhase; // (node, hand)
  std::map<int, int> HandCounter;          // hand -> writes so far
  int DescCounter = 0; // result-allocating descriptors scheduled
  std::map<int, int> RemainingUses; // value -> unscheduled uses
  std::set<int> SlotLoaded;         // values materialised from slot
  std::set<int> LiveOutStored;      // value*64+reg index done (by value)
  int CursorAbs = 0; // cursor absolute fiber (colour)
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

  Scheduler(Allocator &A, Segment &S, Stats &StRef, bool Relaxed = false,
            const SmallVector<int64_t, 64> *DescOrder = nullptr)
      : A(A), S(S), St(StRef), Relaxed(Relaxed), DescOrder(DescOrder) {
    if (DescOrder)
      for (int I = 0, E = DescOrder->size(); I < E; ++I)
        DescOrderPos[(*DescOrder)[I]] = I;
    for (int L = 0; L < 8; ++L)
      for (int H = 0; H < 16; ++H)
        HandCounter[L * 64 + H] = 0;
    // Agreed entry state (lane 0 residence): counters offset so each
    // entry value sits at its agreed distance on its agreed hand.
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
      V.HandLane = 0;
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

  bool nextDescIs(int64_t Key) {
    return !DescOrder ||
           (DescPos < DescOrder->size() && (*DescOrder)[DescPos] == Key);
  }
  bool consumeDesc(int64_t Key) {
    if (!DescOrder || InEstablishment)
      return true;
    if (!nextDescIs(Key))
      return false;
    DescPos++;
    return true;
  }
  int descOrderOf(int64_t Key) {
    auto It = DescOrderPos.find(Key);
    return It == DescOrderPos.end() ? INT_MAX : It->second;
  }

  // Contract resolution readiness (stage 4c): a load result slot may
  // be read only once the inputs its contract mode waits for have
  // been scheduled in program order (Sail sequential readiness:
  // reading an unresolved slot is a contract breach). Unknown mode
  // drains to its anchor: every older store's phases plus every
  // older load's resolution. Guaranteed waits for the named store;
  // chained for the walk stores; none for nothing but its address.
  bool loadResolved(Node &N, int Depth = 0) {
    if (!Relaxed)
      return DonePhase.count({N.Idx, 13}) > 0;
    if (Depth > 512)
      return false;
    // Address arrived: own phase, or reuse predecessor's phase.
    if (N.Reuse) {
      if (N.ReusePred < 0)
        return false;
      Node &Pred = S.Nodes[N.ReusePred];
      if (Pred.Reuse) {
        if (!loadResolved(Pred, Depth + 1) && Pred.Kind == VK_LOAD)
          return false;
      } else if (!DonePhase.count({Pred.Idx, 13}))
        return false;
    } else if (!DonePhase.count({N.Idx, 13})) {
      return false;
    }
    switch (N.Mode) {
    case 0: // none
      return true;
    case 2: // guaranteed: named store phases (same segment only;
            // an earlier segment's phases are all scheduled by exit)
      if (N.ProducerNode < 0)
        return true;
      return DonePhase.count({N.ProducerNode, 14}) &&
             DonePhase.count({N.ProducerNode, 15});
    case 3: // chained: walk store phases
      for (int W : N.WalkNodes)
        if (!DonePhase.count({W, 14}) || !DonePhase.count({W, 15}))
          return false;
      return true;
    default: // unknown: drain to anchor
      for (Node &M : S.Nodes) {
        if (M.Dropped || !M.isMem() || M.DescOrdinal >= N.DescOrdinal)
          continue;
        if (M.Kind == VK_STORE) {
          if (!DoneDesc.count(M.Idx))
            return false; // descriptor order: cannot happen if older
          if (M.Reuse) {
            if (!DonePhase.count({M.Idx, 15}))
              return false;
          } else if (!DonePhase.count({M.Idx, 14}) ||
                     !DonePhase.count({M.Idx, 15})) {
            return false;
          }
        } else if (!loadResolved(M, Depth + 1)) {
          return false;
        }
      }
      // Slot/stack store descriptors allocated before this load are
      // in its anchor: they must be scheduled (descriptor order
      // guarantees this once the load descriptor itself scheduled).
      return DoneDesc.count(N.Idx) > 0;
    }
  }
  // Unknown-mode frame slot / capture-stack load resolution: drains
  // to the anchor snapshot at its descriptor allocation point.
  bool slotResolved(int64_t Key) {
    if (!Relaxed)
      return true;
    int Pos = descOrderOf(Key);
    for (Node &M : S.Nodes) {
      if (M.Dropped || !M.isMem())
        continue;
      if (descOrderOf(descKeyUser(M.Idx)) >= Pos)
        continue;
      if (M.Kind == VK_STORE) {
        if (!DoneDesc.count(M.Idx))
          return false;
        if (M.Reuse) {
          if (!DonePhase.count({M.Idx, 15}))
            return false;
        } else if (!DonePhase.count({M.Idx, 14}) ||
                   !DonePhase.count({M.Idx, 15})) {
          return false;
        }
      } else if (!loadResolved(M)) {
        return false;
      }
    }
    return true;
  }

  bool producerDone(int Vi) {
    Value &V = S.Values[Vi];
    if (V.Homed)
      return (SlotLoaded.count(Vi) > 0 &&
              slotResolved(descKeySlotLoad(Vi))) ||
             (V.LiveOut && RemainingUses[Vi] == 1);
    if (V.Producer == -3)
      return true; // agreed entry value
    if (V.Producer < 0)
      return SlotLoaded.count(Vi) > 0 &&
             slotResolved(descKeySlotLoad(Vi)); // homed live-in
    Node &P = S.Nodes[V.Producer];
    if (P.Kind == VK_LOAD)
      return loadResolved(P);
    if (P.Kind == VK_CAPTURE_STACK)
      return DoneNodes.count(P.Idx) > 0 &&
             slotResolved(descKeyStack(P.Idx));
    return DoneNodes.count(P.Idx) > 0;
  }
  // Refresh Readable for window values after a phase/descriptor
  // schedules: relay and consumer paths key off it.
  void refreshReadable() {
    if (!Relaxed)
      return;
    for (int I = 0, E = S.Values.size(); I < E; ++I) {
      Value &V = S.Values[I];
      if (!V.Produced || V.Readable)
        continue;
      if (V.Producer >= 0 && S.Nodes[V.Producer].Kind == VK_LOAD)
        V.Readable = loadResolved(S.Nodes[V.Producer]);
      else if (V.Producer >= 0 &&
               S.Nodes[V.Producer].Kind == VK_CAPTURE_STACK)
        V.Readable = slotResolved(descKeyStack(V.Producer));
      else if (SlotLoaded.count(I))
        V.Readable = slotResolved(descKeySlotLoad(I));
    }
  }
  bool chainStarted(int NodeIdx) {
    Node &N = S.Nodes[NodeIdx];
    if (N.Chain < 0)
      return DoneDesc.count(NodeIdx) > 0;
    int Head = S.Chains[N.Chain].Nodes.front();
    return DoneNodes.count(Head) > 0;
  }
  static int reachOf(int Hand) { return reachOfHand(Hand); }
  int slackOf(int Vi) {
    Value &V = S.Values[Vi];
    if (!V.Produced || RemainingUses[Vi] == 0)
      return INT_MAX;
    if (V.HandWriteIdx >= 0)
      return reachOf(V.Hand) -
             (HandCounter[V.HandLane * 64 + V.Hand] - V.HandWriteIdx);
    if (V.WindowDescIdx >= 0)
      return windowMax() - (DescCounter - V.WindowDescIdx);
    return INT_MAX;
  }

  // Relay (or home) every pending value that the next write to
  // (Lane, Hand) (or next result descriptor, Hand<0) would push out
  // of reach.
  bool remedyBeforeWrite(int Lane, int Hand, int Writes,
                         int Exclude = -1) {
    for (int Iter = 0; Iter < 64; ++Iter) {
      int Victim = -1;
      for (int I = 0, E = S.Values.size(); I < E; ++I) {
        Value &V = S.Values[I];
        if (I == Exclude || !V.Produced || RemainingUses[I] == 0 ||
            V.Homed)
          continue;
        if (Hand >= 0 && V.HandWriteIdx >= 0 && V.Hand == Hand &&
            V.HandLane == Lane &&
            HandCounter[Lane * 64 + Hand] + Writes - V.HandWriteIdx >
                reachOf(Hand))
          Victim = I;
        if (Hand < 0 && V.WindowDescIdx >= 0 &&
            DescCounter + 1 - V.WindowDescIdx > windowMax())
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

  // Lanes of remaining (unscheduled) consumers of a value, plus
  // lane 0 when an exit/live-out use remains. Memory-phase consumers
  // follow the source lane and do not count.
  std::set<int> remainingConsumerLanes(int Vi) {
    std::set<int> Lanes;
    Value &V = S.Values[Vi];
    for (int C : V.Consumers) {
      Node &CN = S.Nodes[C];
      if (CN.Dropped || CN.isMem() || isStreamNode(CN) ||
          DoneNodes.count(C))
        continue;
      Lanes.insert(A.nodeLane(S, CN));
    }
    if (exitUseCount(Vi) > 0 ||
        (needsSlotStore(V) && !LiveOutStored.count(Vi)))
      Lanes.insert(0);
    return Lanes;
  }

  // Relay / import / fork-export / rematerialise a value to a fresh
  // hand slot before reach expiry, or proactively for import-once.
  // Target selection (stage 4d): if every remaining consumer sits
  // on one other lane, import there (rematerialising instead when
  // the producer is rematerialisable, D12 priced against the
  // import); if cross-lane consumers remain on multiple lanes,
  // refresh the hand-0 export on the current lane; an entry or
  // capture value consumed cross-lane fork-exports to lane-0 hand 0
  // first. Otherwise relay within the current lane as in 4a-4c.
  // Mailbox captures read fixed hand-0 distances (slot i at h0.i,
  // ruling 36): any lane-0 hand-0 write before a pending capture
  // shifts its slot. Stage 4d hand-0 exports (cross-lane values
  // produced on lane 0) are such writes and originally were not
  // ordered against captures -- only publishes were -- so a
  // capture could read an exported constant instead of its
  // argument (private CoreMark crc16 misexecution, 2026-12-22).
  // Generalised rule: no lane-0 hand-0 write (export, relay /
  // fork-export, publish) schedules while a capture is pending.
  bool pendingCapture() {
    for (Node &M : S.Nodes)
      if (!M.Dropped && M.Kind == VK_CAPTURE && !DoneNodes.count(M.Idx))
        return true;
    return false;
  }

  bool relayValue(int Vi) {
    Value &V = S.Values[Vi];
    if (!V.Readable)
      return false; // load phase not yet scheduled; caller retries
    // Invariant values on h11/h12 never relay or home inside the loop:
    // those hands are written zero times there, so they cannot expire.
    // (Fork-export reads the invariant hand, writing hand 0; that is
    // not a relay of the invariant slot itself and is allowed.)
    if (V.CrossIdx >= 0 && A.Cross[V.CrossIdx].Invariant &&
        A.inLoop(S.MBB) && V.Hand != 0)
      return false; // partition keeps invariant consumers on lane 0
                    // inside loops (fork-export would force an
                    // in-loop establishment write to h11/h12)
    // Already expired: cannot even read it to relay. Block fallback.
    if (V.HandWriteIdx >= 0 &&
        HandCounter[V.HandLane * 64 + V.Hand] - V.HandWriteIdx >
            reachOf(V.Hand)) {
      St.FallbackReach++;
      return false;
    }
    if (V.WindowDescIdx >= 0 && DescCounter - V.WindowDescIdx > windowMax()) {
      St.FallbackWindow++;
      return false;
    }
    // Cost model: after eight relays, memory-home the value instead
    // (remedy ladder, design section 3.4; a relay is one instruction,
    // homing is a store descriptor plus a reload descriptor).
    auto homeValue = [&]() {
      if (Relaxed)
        return false; // homing would insert an uncounted descriptor
      RelayHomed++;
      Action Act;
      Act.Ty = Action::SlotStoreAct;
      Act.DescKey = descKeyRelayHome(Vi);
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
    };
    if (V.Relays >= 8 && V.LiveOutRegs.size() <= 1)
      return homeValue();
    std::set<int> ConsLanes = remainingConsumerLanes(Vi);
    int CurLane = V.HandWriteIdx >= 0 ? V.HandLane : 0;
    // Decide target lane/hand class.
    int TargetLane = CurLane;
    bool ToHand0 = false;
    bool Import = false;
    bool RemoteAny = remoteReadableHand(V.Hand); // value remote-readable
    if (ConsLanes.size() == 1 && *ConsLanes.begin() != CurLane &&
        (RemoteAny || V.HandWriteIdx < 0 ||
         V.Producer == -3 ||
         (V.Producer >= 0 &&
          S.Nodes[V.Producer].Kind == VK_CAPTURE))) {
      // All remaining consumers on one other lane. Import directly
      // when the value is remote-readable (hand 0, or any hand at
      // remote=2) or window/fiber resident; entry/capture values
      // fork-export first (below).
      if (RemoteAny || V.HandWriteIdx < 0) {
        TargetLane = *ConsLanes.begin();
        Import = true;
      } else {
        ToHand0 = true; // fork-export; import happens at next relay
      }
    } else if (!RemoteAny &&
               (ConsLanes.size() > 1 ||
                (ConsLanes.size() == 1 &&
                 *ConsLanes.begin() != CurLane))) {
      ToHand0 = true; // refresh / establish hand-0 export
    }
    int BestHand = -1;
    if (ToHand0) {
      TargetLane = CurLane;
      // Section 19: fork to a remote-readable non-hand-0 hand
      // when one exists -- the copy is still paid, but it does
      // not shift pending mailbox capture slots, does not queue
      // behind captures, and does not age the hand-0 ring.
      // Quietest such hand, expiring no other pending value.
      if (AllocForkRemoteHand && anyRemoteReadableFreeHand()) {
        int BestScore = INT_MAX;
        for (int H : lim().FreeHands) {
          if (!remoteReadableHand(H))
            continue;
          if (TargetLane == CurLane && H == V.Hand &&
              V.HandWriteIdx >= 0)
            continue;
          int Pending = 0;
          bool ExpiresOther = false;
          for (int I = 0, E = S.Values.size(); I < E; ++I) {
            Value &O = S.Values[I];
            if (I == Vi || !O.Produced || RemainingUses[I] == 0 ||
                O.Homed)
              continue;
            if (O.Hand == H && O.HandLane == TargetLane &&
                O.HandWriteIdx >= 0) {
              Pending++;
              if (HandCounter[TargetLane * 64 + H] + 1 -
                      O.HandWriteIdx >
                  reachOf(H))
                ExpiresOther = true;
            }
          }
          if (ExpiresOther)
            continue;
          int Score = Pending * 1024 + HandCounter[TargetLane * 64 + H];
          if (Score < BestScore) {
            BestScore = Score;
            BestHand = H;
          }
        }
      }
      if (BestHand < 0) {
        BestHand = 0;
        if (TargetLane == 0 && pendingCapture())
          return false; // would shift pending mailbox capture slots
      }
    } else {
      // Quietest free hand on the target lane, provided the relay
      // write itself expires no other pending value on that hand.
      int BestScore = INT_MAX;
      for (int H : lim().FreeHands) {
        if (TargetLane == CurLane && H == V.Hand &&
            V.HandWriteIdx >= 0)
          continue;
        int Pending = 0;
        bool ExpiresOther = false;
        for (int I = 0, E = S.Values.size(); I < E; ++I) {
          Value &O = S.Values[I];
          if (I == Vi || !O.Produced || RemainingUses[I] == 0 || O.Homed)
            continue;
          if (O.Hand == H && O.HandLane == TargetLane &&
              O.HandWriteIdx >= 0) {
            Pending++;
            if (HandCounter[TargetLane * 64 + H] + 1 - O.HandWriteIdx >
                reachOf(H))
              ExpiresOther = true;
          }
        }
        if (ExpiresOther)
          continue;
        int Score = Pending * 1024 + HandCounter[TargetLane * 64 + H] +
                    (ConsLanes.size() > 1 && !remoteReadableHand(H)
                         ? 1 << 20 : 0);
        if (Score < BestScore) {
          BestScore = Score;
          BestHand = H;
        }
      }
      if (BestHand < 0) {
        if (V.LiveOutRegs.size() > 1)
          return false;
        return homeValue();
      }
    }
    // Rematerialisation in the remedy ladder (D12): constants and
    // address arithmetic recompute into the target hand instead of a
    // relay move when that is no more expensive. Cross-lane, this
    // is the rematerialise-vs-remote choice priced in section 6.1.
    if (V.Producer >= 0 && !ToHand0) {
      Node &P = S.Nodes[V.Producer];
      if (P.Kind == VK_LI || P.Kind == VK_LIADDR ||
          P.Kind == VK_FRAMEADDR || P.Kind == VK_RIOP ||
          (P.Kind == VK_RDSPEC && P.Aux == srcSp())) {
        Action Act;
        Act.Ty = Action::RematAct;
        Act.Value = Vi;
        Act.Node = P.Idx;
        Act.RelayHand = BestHand;
        Act.RelayLane = TargetLane;
        Seq.push_back(Act);
        // RIOP address arithmetic rematerialises as LIADDR+RIOP:
        // two hand writes (exportWrites counts the node alone).
        HandCounter[TargetLane * 64 + BestHand] +=
            P.Kind == VK_RIOP ? 2 : exportWrites(P);
        V.Hand = BestHand;
        V.HandLane = TargetLane;
        V.HandWriteIdx = HandCounter[TargetLane * 64 + BestHand];
        V.WindowDescIdx = -1;
        V.Relays++;
        St.Remats++;
        if (Import)
          St.Imports++;
        return true;
      }
    }
    Action Act;
    Act.Ty = Action::RelayAct;
    Act.Value = Vi;
    Act.RelayHand = BestHand;
    Act.RelayLane = TargetLane;
    Seq.push_back(Act);
    HandCounter[TargetLane * 64 + BestHand]++;
    V.Hand = BestHand;
    V.HandLane = TargetLane;
    V.HandWriteIdx = HandCounter[TargetLane * 64 + BestHand];
    V.WindowDescIdx = -1;
    V.Relays++;
    St.Relays++;
    if (Import)
      St.Imports++;
    if (ToHand0)
      St.ForkExports++;
    return true;
  }

  bool scheduleNode(Node &N) {
    Value *DstV = nullptr;
    if (N.Dst.isValid())
      DstV = &S.Values[valIdx(N.Dst)];
    bool Export = DstV && DstV->NeedsExport;
    // Lane-0 hand-0 export before pending captures shifts their
    // mailbox slots (see pendingCapture); retry after captures.
    if (Export && DstV->ExportLane == 0 && DstV->ExportHand == 0 &&
        pendingCapture())
      return false;
    if (Export && !remedyBeforeWrite(DstV->ExportLane, DstV->ExportHand,
                                    exportWrites(N)))
      return false;
    // Homed / live-in sources materialise before the consumer.
    for (Register R : N.Srcs) {
      int Vi = valIdx(R);
      Value &V = S.Values[Vi];
      if ((V.Producer == -1 || V.Homed) && !SlotLoaded.count(Vi))
        if (!scheduleSlotLoad(Vi))
          return false;
    }
    // Stage 4d cross-lane source handling: fork-export entry/capture
    // values consumed on another lane; import-once when at least two
    // remaining consumers sit on this lane and none elsewhere
    // (priced in section 6.1: import 1.0 vs remote 0.5 per read,
    // and import frees the hand-0 window).
    if (!isStreamNode(N)) {
      int ConsLane = A.nodeLane(S, N);
      for (Register R : N.Srcs) {
        int Vi = valIdx(R);
        Value &V = S.Values[Vi];
        if (V.Homed || V.HandWriteIdx < 0 || V.HandLane == ConsLane)
          continue;
        if (!remoteReadableHand(V.Hand)) {
          // Entry/capture value on a lane-0 free/agreed hand:
          // fork-export to hand 0, then read remotely (or import
          // on a later consumer once exported). At remote=2 the
          // consumer reads the agreed/free hand directly.
          if (!relayValue(Vi))
            return false;
          continue;
        }
        std::set<int> Lanes = remainingConsumerLanes(Vi);
        int Here = 0;
        for (int C : V.Consumers) {
          Node &CN = S.Nodes[C];
          if (!CN.Dropped && !CN.isMem() && !DoneNodes.count(C) &&
              A.nodeLane(S, CN) == ConsLane)
            Here++;
        }
        if (Here >= 2 && Lanes.size() == 1 && !N.isMem())
          if (!relayValue(Vi))
            return false;
      }
    }
    // Atomic stack capture/publish descriptor actions must not
    // interleave a pending user descriptor/phase pair. A kind=3
    // prefetch descriptor+phase is likewise atomic against a
    // pending load descriptor awaiting its address phase (the
    // phase would bind to the older descriptor).
    if (N.Kind == VK_CAPTURE_STACK || N.Kind == VK_PUBLISH_STACK ||
        N.Kind == VK_PREFETCH) {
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
    if (N.Kind == VK_CAPTURE_STACK && !remedyBeforeWrite(0, -1, 1))
      return false;
    if ((N.Kind == VK_CAPTURE_STACK || N.Kind == VK_PUBLISH_STACK) &&
        !consumeDesc(descKeyStack(N.Idx)))
      return false;
    if (N.Kind == VK_PREFETCH && !consumeDesc(descKeyPrefetch(N.Idx)))
      return false;
    Action Act;
    Act.Ty = Action::NodeAct;
    Act.Node = N.Idx;
    if (N.Kind == VK_CAPTURE_STACK || N.Kind == VK_PUBLISH_STACK)
      Act.DescKey = descKeyStack(N.Idx);
    if (N.Kind == VK_PREFETCH)
      Act.DescKey = descKeyPrefetch(N.Idx);
    Seq.push_back(Act);
    DoneNodes.insert(N.Idx);
    if (N.Chain >= 0)
      CursorAbs = S.Chains[N.Chain].absFiber();
    if (N.Kind == VK_PUBLISH)
      HandCounter[0]++; // mailbox write shifts hand-0 distances
    if (N.Kind == VK_CAPTURE)
      St.Captures++;
    if (N.Kind == VK_PUBLISH || N.Kind == VK_PUBLISH_STACK)
      St.Publishes++;
    if (DstV) {
      DstV->Produced = true;
      DstV->Readable = N.Kind != VK_CAPTURE_STACK || !Relaxed;
      if (N.Kind == VK_CAPTURE_STACK) {
        DescCounter++;
        DstV->WindowDescIdx = DescCounter;
        DstV->HandWriteIdx = -1;
        St.Descriptors++;
      } else if (Export) {
        int Key = DstV->ExportLane * 64 + DstV->ExportHand;
        HandCounter[Key] += exportWrites(N);
        DstV->Hand = DstV->ExportHand;
        DstV->HandLane = DstV->ExportLane;
        DstV->HandWriteIdx = HandCounter[Key];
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
    if (!remedyBeforeWrite(0, -1, 1))
      return false;
    if (!consumeDesc(descKeySlotLoad(Vi)))
      return false;
    Value &V = S.Values[Vi];
    Action Act;
    Act.Ty = Action::SlotLoadAct;
    Act.Value = Vi;
    Act.SlotReg = V.Homed ? V.HomedSlot : V.Rep;
    Act.DescKey = descKeySlotLoad(Vi);
    Seq.push_back(Act);
    DescCounter++;
    DoneSlotLoads.insert(Vi);
    V.Produced = true;
    V.Readable = slotResolved(descKeySlotLoad(Vi));
    V.WindowDescIdx = DescCounter;
    V.HandWriteIdx = -1;
    SlotLoaded.insert(Vi);
    St.Descriptors++;
    return true;
  }

  bool scheduleDesc(Node &N) {
    if (N.Kind == VK_LOAD && !remedyBeforeWrite(0, -1, 1))
      return false;
    if (!consumeDesc(descKeyUser(N.Idx)))
      return false;
    Action Act;
    Act.Ty = Action::DescAct;
    Act.Node = N.Idx;
    Act.DescKey = descKeyUser(N.Idx);
    Seq.push_back(Act);
    DoneDesc.insert(N.Idx);
    St.Descriptors++;
    if (N.Kind == VK_LOAD) {
      DescCounter++;
      Value &V = S.Values[valIdx(N.Dst)];
      V.Produced = true;
      V.WindowDescIdx = DescCounter;
    }
    if (N.Reuse) {
      // No address phase: binds to the predecessor descriptor's
      // address + offset. The address value use is discharged here
      // (the computation itself still schedules; only the phase is
      // saved). Mark the address phase done for ordinal accounting;
      // resolution still waits for the predecessor's phase.
      DonePhase.insert({N.Idx, N.Kind == VK_LOAD ? 13 : 14});
      RemainingUses[valIdx(N.Srcs[0])]--;
      refreshReadable();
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
      S.Values[valIdx(N.Dst)].Readable = loadResolved(N);
    refreshReadable();
    RemainingUses[Vi]--;
    if (N.Kind == VK_LOAD)
      CursorAbs = cursorAfterPhase(N, SrcReg);
    return true;
  }
  int cursorAfterPhase(Node &N, Register SrcReg) {
    Value &V = S.Values[valIdx(SrcReg)];
    if (V.Producer >= 0 && !V.NeedsExport && V.HandWriteIdx < 0 &&
        V.WindowDescIdx < 0) {
      Node &P = S.Nodes[V.Producer];
      if (P.Chain >= 0)
        return S.Chains[P.Chain].absFiber();
    }
    if (V.HandWriteIdx >= 0)
      return colourOf(V.HandLane, fiberOfColour(CursorAbs));
    return CursorAbs;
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
      if (!consumeDesc(descKeySlotStore(Vi, R)))
        return false;
      Action Act;
      Act.Ty = Action::SlotStoreAct;
      Act.Value = Vi;
      Act.SlotReg = R;
      Act.SlotDef = V.Producer >= 0;
      Act.DescKey = descKeySlotStore(Vi, R);
      Seq.push_back(Act);
    }
    DoneSlotStores.insert(Vi);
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
    MainStart = int(Seq.size());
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
    // Phase order. First schedule (serial): phases dispatch in
    // descriptor order across kinds, the 4b discipline. Second
    // schedule (relaxed, stage 4c): phases bind by ordinal per hand,
    // so only same-hand order is architectural; cross-hand/cross-kind
    // phases place by operand readiness, and consumers gate on
    // contract resolution inputs (loadResolved), which is what makes
    // the relaxation sound under every contract mode.
    auto prevPhaseDone = [&](int NodeIdx, int Hand) {
      for (int D : DescOrder) {
        if (D == NodeIdx)
          return true;
        Node &DN = S.Nodes[D];
        if (!DoneDesc.count(D))
          return false;
        if (Relaxed) {
          // Same hand only: h13 phases in load order, h14/h15 in
          // store order. Reuse descriptors consume no address phase.
          if (Hand == 13 && DN.Kind == VK_LOAD &&
              !DonePhase.count({D, 13}))
            return false;
          if (Hand != 13 && DN.Kind == VK_STORE &&
              !DonePhase.count({D, Hand}))
            return false;
          continue;
        }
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
        // Fiber-resident exit tail: reuse would clobber it before
        // establishment. assignHands force-exports such tails
        // (section 16 fix 3), so this is a safety gate only.
        if ((S.Values[Vi].ExitUse || S.Values[Vi].LiveOut) &&
            !S.Values[Vi].NeedsExport &&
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
      auto deltaTo = [&](int Abs) {
        if (laneOfColour(Abs) != laneOfColour(CursorAbs))
          return 8; // cross-lane: absolute form / SETF
        int F = lim().FibersCap;
        return (fiberOfColour(Abs) - fiberOfColour(CursorAbs) + F) % F;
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
          // A capture value consumed cross-lane fork-exports into
          // the mailbox hand; that must wait until every capture
          // has read its slot.
          if (A.nodeLane(S, N) != 0)
            for (Register R : N.Srcs) {
              Value &V = S.Values[valIdx(R)];
              if (V.Producer >= 0 &&
                  S.Nodes[V.Producer].Kind == VK_CAPTURE &&
                  V.Hand != 0)
                for (Node &M : S.Nodes)
                  if (!M.Dropped && M.Kind == VK_CAPTURE &&
                      !DoneNodes.count(M.Idx))
                    Ready = false;
            }
          for (Register R : N.Srcs) {
            int Vi = valIdx(R);
            Value &V = S.Values[Vi];
            if (V.Producer >= 0 && !V.Homed && !producerDone(Vi))
              Ready = false;
            // A homed/live-in source materialises by slot load inside
            // scheduleNode; under descriptor-order constraint that
            // load must be the next descriptor to allocate.
            if (Relaxed && (V.Producer == -1 || V.Homed) &&
                !SlotLoaded.count(Vi) &&
                !nextDescIs(descKeySlotLoad(Vi)))
              Ready = false;
            Slack = std::min(Slack, slackOf(Vi));
          }
          if ((N.Kind == VK_CAPTURE_STACK ||
               N.Kind == VK_PUBLISH_STACK) &&
              !nextDescIs(descKeyStack(N.Idx)))
            Ready = false;
          if (N.Kind == VK_PREFETCH &&
              !nextDescIs(descKeyPrefetch(N.Idx)))
            Ready = false;
          // Stream config/POP sequence after the segment's
          // trigger descriptors (trigger ids are window-relative
          // to the pre-config / pre-POP window) and after mailbox
          // captures/publishes (ruling 89 ordering discipline:
          // config writes no hand, but it must not interleave the
          // capture/publish burst).
          if (N.Kind == VK_STREAMCFG || N.Kind == VK_STREAMPOP) {
            for (Node &M : S.Nodes) {
              if (M.Dropped)
                continue;
              if (M.isMem() && !DoneDesc.count(M.Idx))
                Ready = false;
              if ((M.Kind == VK_CAPTURE || M.Kind == VK_PUBLISH ||
                   M.Kind == VK_PUBLISH_STACK) &&
                  !DoneNodes.count(M.Idx))
                Ready = false;
            }
          }
          if (!Ready)
            continue;
          Cand C;
          C.Kind = 0; C.Node = N.Idx; C.Slack = Slack;
          C.Level = N.Level; C.Height = N.Height; C.Idx = N.Idx;
          C.Delta = N.Chain >= 0 ? deltaTo(S.Chains[N.Chain].absFiber()) : 0;
          Cands.push_back(C);
        }
        if (N.isMem() && !DoneDesc.count(N.Idx) && prevDescDone(N.Idx) &&
            nextDescIs(descKeyUser(N.Idx))) {
          // Descriptor at address-computation start (section 5.1);
          // a reuse descriptor needs no address value at all.
          bool Started = true;
          for (Register R : N.Srcs) {
            if (N.Reuse)
              break;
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
            if (Relaxed && (V.Producer == -1 || V.Homed) &&
                !SlotLoaded.count(Vi) &&
                !nextDescIs(descKeySlotLoad(Vi)))
              continue;
            Cand C;
            C.Kind = 2; C.Node = N.Idx; C.Hand = Ph.first;
            C.Slack = slackOf(Vi);
            // A phase that resolves a pending window value inherits
            // that value's deadline urgency.
            if (Relaxed)
              for (int I = 0, E = S.Values.size(); I < E; ++I)
                if (S.Values[I].Produced && !S.Values[I].Readable &&
                    RemainingUses[I] > 0)
                  C.Slack = std::min(C.Slack, slackOf(I));
            C.Level = N.Level;
            C.Height = N.Height; C.Idx = N.Idx;
            Cands.push_back(C);
          }
        }
      }
      // Live-in slot loads for values with pending consumers.
      for (int I = 0, E = S.Values.size(); I < E; ++I) {
        Value &V = S.Values[I];
        if (V.Producer == -1 && RemainingUses[I] > 0 &&
            !SlotLoaded.count(I) && nextDescIs(descKeySlotLoad(I))) {
          Cand C;
          C.Kind = 3; C.Value = I; C.Level = 0; C.Height = 64; C.Idx = -1;
          Cands.push_back(C);
        }
        if (needsSlotStore(V) && !LiveOutStored.count(I) &&
            producerDone(I) &&
            RemainingUses[I] == 1 + exitUseCount(I) &&
            (V.LiveOutRegs.empty() ||
             nextDescIs(descKeySlotStore(I, V.LiveOutRegs[0])))) {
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
      // Load-result window pressure: a pending window value near its
      // 96-descriptor deadline makes consumers/phases win over new
      // descriptor allocation (window remedy ladder, section 5.1).
      int WindowSlack = INT_MAX;
      for (int I = 0, E = S.Values.size(); I < E; ++I)
        if (S.Values[I].Produced && S.Values[I].WindowDescIdx >= 0 &&
            RemainingUses[I] > 0)
          WindowSlack = std::min(WindowSlack, slackOf(I));
      llvm::sort(Cands, [&](const Cand &A, const Cand &B) {
        if (WindowSlack <= 8 && (A.Kind == 1) != (B.Kind == 1))
          return B.Kind == 1;
        if (PendingExports > 180) {
          bool PA = producesExport(A), PB = producesExport(B);
          if (PA != PB)
            return PB;
        }
        // Section 16: urgency threshold scales with reach. The
        // absolute 16 made every value permanently urgent at
        // reach<=16 (reachMax=15), degenerating order to
        // expiry-first (section 15.1). Half of reachMax, capped
        // at the historical 16, floored at 1.
        int Urgent = lim().Exp ? std::min(16, std::max(1, reachMax() / 2)) : 16;
        int UA = A.Slack <= Urgent ? A.Slack : INT_MAX;
        int UB = B.Slack <= Urgent ? B.Slack : INT_MAX;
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
    MainEnd = int(Seq.size());
    InEstablishment = true;
    if (!planEstablishments())
      return false;
    InEstablishment = false;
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
    if (Relaxed && V.Produced && !V.Readable &&
        (V.WindowDescIdx >= 0 || SlotLoaded.count(Vi)))
      return false; // contract inputs not yet scheduled
    if (V.Homed)
      return SlotLoaded.count(Vi) > 0;
    if (V.Producer == -1)
      return SlotLoaded.count(Vi) > 0;
    if (V.HandWriteIdx >= 0)
      return HandCounter[V.HandLane * 64 + V.Hand] - V.HandWriteIdx <=
             reachOf(V.Hand);
    if (V.WindowDescIdx >= 0)
      return DescCounter - V.WindowDescIdx <= windowMax();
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
            V.Hand != G.Hand || V.HandLane != 0)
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
      // Establishment writes are lane-0 agreed hands; a value on
      // another lane's hand 0 only needs its current distance in
      // reach (republish reads it remotely).
      int Dist = HandCounter[V.HandLane * 64 + V.Hand] - V.HandWriteIdx;
      int Extra = V.HandLane == 0 ? WritesByHand[V.Hand] : 0;
      if (Dist + Extra <= reachOf(V.Hand))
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
          V.HandLane = 0;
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
    // Stage 4c equalisation pads at segment exit, after every
    // establishment read and before the branch: PAD 14 null store
    // pairs (STA count invariance at joins) and PAD 13 null load
    // entries (conditional-load LDA invariance). Null entries are
    // born ready, consume no phase ordinal, and PAD 14 updates no
    // alias-class frontier (section 7.6).
    for (int HandCount : {14, 13}) {
      int Count = HandCount == 14 ? S.StaPad : S.LdaPad;
      while (Count > 0) {
        int Chunk = std::min(Count, lim().Exp ? 255 : 31);
        Action Pad;
        Pad.Ty = Action::PadAct;
        Pad.Hand = HandCount;
        Pad.Count = Chunk;
        Seq.push_back(Pad);
        HandCounter[HandCount] += Chunk;
        if (HandCount == 14) {
          St.StaPads++;
          St.StaPadAmount += Chunk;
        } else {
          St.LdaPads++;
          St.LdaPadAmount += Chunk;
        }
        Count -= Chunk;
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
      if (V.Homed || V.HandWriteIdx < 0 || V.HandLane != 0)
        return false;
      int Dist = HandCounter[V.Hand] - V.HandWriteIdx;
      if (Dist > reachMax())
        return false;
      ExitDist[Ci] = Dist;
      RemainingUses[Vi]--;
    }
    return true;
  }
};
} // namespace

//=== Stage 4c contract analysis (design section 5) ===
//
// Analysis lives in the allocator backend, not MemorySSA: the GISel
// pipeline preserves no MemorySSA to the machine function, the
// selector discards MachineMemOperand alias info into VOPs, and the
// final descriptor stream contains slot/gap/PEI accesses plus
// scheduling-determined STA positions that MemorySSA never sees.
// The proof substrate is address provenance over the VOP DAG
// (frame/global object + static offset), escape analysis, CFG
// dominance/reachability, and exact STA offsets from the first
// schedule with PAD 14 join equalisation. Every mode above unknown
// is admitted only on a complete proof (D7); anything incomplete
// downgrades to unknown, the always-correct floor.

namespace {

Prov joinProv(const Prov &A, const Prov &B) {
  if (A.Wild && B.Wild)
    return A;
  if (A.Wild) {
    Prov R = B;
    R.OffKnown = false;
    return R;
  }
  if (B.Wild) {
    Prov R = A;
    R.OffKnown = false;
    return R;
  }
  if (A.Base == Prov::Unknown && B.Base == Prov::Unknown) {
    // Same base value on both arms keeps identity (loop pointer
    // phis based on one argument are the common case).
    if (A.Id >= 0 && A.Id == B.Id && A.BasedOnArg == B.BasedOnArg) {
      Prov R = A;
      if (!A.OffKnown || !B.OffKnown || A.Off != B.Off)
        R.OffKnown = false;
      return R;
    }
    return Prov();
  }
  if (A.Base == Prov::Unknown || B.Base == Prov::Unknown)
    return Prov();
  if (A.Base != B.Base)
    return Prov();
  if (A.Base == Prov::Frame && A.FI != B.FI)
    return Prov();
  if (A.Base == Prov::Global && A.GV != B.GV)
    return Prov();
  Prov R = A;
  if (!A.OffKnown || !B.OffKnown || A.Off != B.Off)
    R.OffKnown = false;
  return R;
}

const GlobalValue *resolveGlobal(const GlobalValue *GV) {
  if (auto *GA = dyn_cast<GlobalAlias>(GV))
    if (auto *Aliasee = dyn_cast<GlobalValue>(GA->getAliasee()))
      return resolveGlobal(Aliasee);
  return GV;
}

} // namespace

Prov Allocator::provOfReg(Register R, std::set<Register> &Visited) {
  if (!Visited.insert(R).second) {
    Prov W;
    W.Wild = true;
    return W;
  }
  auto It = CrossOfReg.find(R);
  if (It != CrossOfReg.end()) {
    CrossVal &CV = Cross[It->second];
    if (CV.PhiIdx >= 0) {
      Prov Result;
      bool First = true;
      for (auto &In : Phis[CV.PhiIdx].Incoming) {
        Prov P = provOfReg(In.first, Visited);
        Result = First ? P : joinProv(Result, P);
        First = false;
      }
      return Result;
    }
    if (CV.ProducerSeg >= 0) {
      Segment &PS = Segments[CV.ProducerSeg];
      return provOfValue(PS, CV.ProducerVal, Visited);
    }
    return Prov();
  }
  // Segment-local producer search.
  for (Segment &S : Segments) {
    int Vi = valueIdx(S, R);
    if (Vi >= 0 && S.Values[Vi].Producer >= 0)
      return provOfValue(S, Vi, Visited);
  }
  return Prov();
}

Prov Allocator::provOfValue(Segment &S, int Vi,
                            std::set<Register> &Visited) {
  Value &V = S.Values[Vi];
  if (V.Producer < 0) {
    if (V.CrossIdx >= 0)
      return provOfReg(V.Rep, Visited);
    return Prov();
  }
  Node &N = S.Nodes[V.Producer];
  auto srcProv = [&](Register R) {
    int SVi = valueIdx(S, R);
    if (SVi >= 0 && S.Values[SVi].Producer >= 0)
      return provOfValue(S, SVi, Visited);
    return provOfReg(R, Visited);
  };
  auto constOf = [&](Register R, int64_t &Out) {
    int SVi = valueIdx(S, R);
    if (SVi < 0 || S.Values[SVi].Producer < 0)
      return false;
    Node &P = S.Nodes[S.Values[SVi].Producer];
    if (P.Kind == VK_LI) {
      Out = P.Imm;
      return true;
    }
    return false;
  };
  switch (N.Kind) {
  case VK_FRAMEADDR: {
    Prov P;
    P.Base = Prov::Frame;
    P.FI = N.Extra ? N.Extra->getIndex() : 0;
    P.OffKnown = true;
    P.Off = 0;
    return P;
  }
  case VK_LIADDR: {
    if (N.Extra && N.Extra->isGlobal()) {
      Prov P;
      P.Base = Prov::Global;
      P.GV = resolveGlobal(N.Extra->getGlobal());
      P.OffKnown = true;
      P.Off = 0;
      return P;
    }
    return Prov();
  }
  case VK_RIOP:
    if (N.Op() == DAGGER::ADDI48) {
      Prov P = srcProv(N.Srcs[0]);
      if (P.OffKnown)
        P.Off += N.Imm;
      return P;
    }
    return Prov();
  case VK_BINOP: {
    if (N.Op() != DAGGER::ADD48 && N.Op() != DAGGER::SUB48)
      return Prov();
    Prov A = srcProv(N.Srcs[0]);
    auto hasBase = [](const Prov &P) {
      return P.Base != Prov::Unknown || P.Id >= 0;
    };
    int64_t C;
    if (hasBase(A) && constOf(N.Srcs[1], C)) {
      if (A.OffKnown)
        A.Off += N.Op() == DAGGER::ADD48 ? C : -C;
      return A;
    }
    if (N.Op() == DAGGER::ADD48) {
      Prov B = srcProv(N.Srcs[1]);
      if (hasBase(B) && constOf(N.Srcs[0], C)) {
        if (B.OffKnown)
          B.Off += C;
        return B;
      }
      // base + index: object/identity known, offset unknown. The
      // index side must carry no base of its own.
      if (hasBase(A) && !hasBase(B)) {
        A.OffKnown = false;
        return A;
      }
      if (hasBase(B) && !hasBase(A)) {
        B.OffKnown = false;
        return B;
      }
    } else if (hasBase(A)) {
      Prov B = srcProv(N.Srcs[1]);
      if (!hasBase(B)) {
        A.OffKnown = false; // base - index
        return A;
      }
    }
    return Prov();
  }
  case VK_CAPTURE:
  case VK_CAPTURE_STACK: {
    Prov P;
    if (N.Aux & (int64_t(1) << 20)) {
      int Arg = int((N.Aux >> 24) & 0xFFFF);
      P.Id = Arg + 1;
      P.BasedOnArg = Arg;
      P.NoAlias = (N.Aux >> 40) & 1;
      P.OffKnown = true;
      P.Off = 0;
    }
    return P;
  }
  case VK_LOAD: {
    // Loaded pointer identity: same SSA value, unknown object.
    Prov P;
    P.Id = 100000 + S.SegIdx * 10000 + N.Idx;
    P.OffKnown = true;
    P.Off = 0;
    return P;
  }
  case VK_COPY:
    return srcProv(N.Srcs[0]);
  case VK_SEL:
    return joinProv(srcProv(N.Srcs[1]), srcProv(N.Srcs[2]));
  default:
    return Prov();
  }
}

bool Allocator::mayAliasProv(const Prov &A, int BytesA, const Prov &B,
                             int BytesB) {
  bool AKnown = A.Base != Prov::Unknown && !A.Wild;
  bool BKnown = B.Base != Prov::Unknown && !B.Wild;
  // Attack 3: same base value with disjoint static offsets.
  if (A.Id >= 0 && A.Id == B.Id && A.OffKnown && B.OffKnown &&
      (A.Off + BytesA <= B.Off || B.Off + BytesB <= A.Off))
    return false;
  // Attack 3: noalias (restrict) argument values do not alias
  // values not based on them (LLVM LangRef): known objects and
  // other formal arguments qualify; a loaded pointer does not,
  // since it could have been based on the argument through memory.
  auto noAliasDisjoint = [](const Prov &X, const Prov &Y, bool YKnown) {
    if (!X.NoAlias || X.BasedOnArg < 0)
      return false;
    if (YKnown)
      return true;
    return Y.BasedOnArg >= 0 && Y.BasedOnArg != X.BasedOnArg;
  };
  if (noAliasDisjoint(A, B, BKnown) || noAliasDisjoint(B, A, AKnown))
    return false;
  if (AKnown && BKnown) {
    if (A.Base != B.Base)
      return false;
    if (A.Base == Prov::Frame && A.FI != B.FI)
      return false;
    if (A.Base == Prov::Global && A.GV != B.GV)
      return false;
    if (A.OffKnown && B.OffKnown) {
      // Static-offset equal-or-disjoint reasoning (section 5.2).
      if (A.Off + BytesA <= B.Off || B.Off + BytesB <= A.Off)
        return false;
    }
    return true;
  }
  if (AKnown != BKnown) {
    const Prov &K = AKnown ? A : B;
    // An unknown pointer may name any global, and a frame object
    // only once its address has escaped this function.
    if (K.Base == Prov::Global)
      return true;
    return EscapedFrame.count(K.FI) > 0;
  }
  return true;
}

bool Allocator::accessibleProv(const Prov &P) {
  // Reachable by a call or an unknown-address store.
  if (P.Base == Prov::Frame)
    return EscapedFrame.count(P.FI) > 0;
  return true; // global or unknown
}

void Allocator::analyzeContract(
    const SmallVector<SmallVector<Action, 128>, 32> &FirstSeqs,
    const SmallVector<int, 32> &MainStarts,
    const SmallVector<int, 32> &MainEnds, bool FunctionFallback) {
  bool ContractOn = contractEnabled() && !FunctionFallback;
  // Reachability (including cycle self-reach for loop iterations).
  for (MachineBasicBlock *B : Blocks) {
    std::set<MachineBasicBlock *> Seen;
    SmallVector<MachineBasicBlock *, 16> Work;
    for (MachineBasicBlock *Succ : B->successors())
      Work.push_back(Succ);
    while (!Work.empty()) {
      MachineBasicBlock *Cur = Work.pop_back_val();
      if (!Seen.insert(Cur).second)
        continue;
      for (MachineBasicBlock *Succ : Cur->successors())
        Work.push_back(Succ);
    }
    Reach[B] = Seen;
  }
  auto inLoopBlock = [&](MachineBasicBlock *B) { return inLoop(B); };

  // Collect memory ops with provenance.
  for (Segment &S : Segments) {
    for (Node &N : S.Nodes) {
      if (N.Dropped || !N.isMem())
        continue;
      MemOp M;
      M.Seg = S.SegIdx;
      M.Node = N.Idx;
      M.Ordinal = N.DescOrdinal;
      M.IsLoad = N.Kind == VK_LOAD;
      M.Bytes = int(N.Aux & 0xFF);
      M.Volatile = N.Volatile;
      M.ScopeId = N.ScopeId;
      M.NoAliasId = N.NoAliasId;
      M.TbaaId = N.TbaaId;
      int Vi = valueIdx(S, N.Srcs[0]);
      std::set<Register> Visited;
      M.P = Vi >= 0 ? provOfValue(S, Vi, Visited) : Prov();
      if (M.P.Wild)
        M.P = Prov();
      N.MemIdx = int(MemOps.size());
      MemOps.push_back(M);
    }
  }

  // Escape analysis: a known-base value used anywhere other than as
  // a load/store address, pointer arithmetic, phi/select arm, or
  // comparison escapes its frame object.
  for (Segment &S : Segments) {
    for (int Vi = 0, E = S.Values.size(); Vi < E; ++Vi) {
      Value &V = S.Values[Vi];
      std::set<Register> Visited;
      Prov P = provOfValue(S, Vi, Visited);
      if (P.Base != Prov::Frame || P.Wild)
        continue;
      bool Escapes = V.BarrierUse;
      for (int C : V.Consumers) {
        Node &CN = S.Nodes[C];
        if (CN.Dropped)
          continue;
        if (CN.isMem() && !CN.Srcs.empty() &&
            valueIdx(S, CN.Srcs[0]) == Vi)
          continue; // address use
        if (isStreamNode(CN))
          continue; // stream base / prefetch address use
        if (CN.Kind == VK_RIOP && CN.Op() == DAGGER::ADDI48)
          continue;
        if (CN.Kind == VK_BINOP &&
            (CN.Op() == DAGGER::ADD48 || CN.Op() == DAGGER::SUB48 ||
             CN.Op() == DAGGER::SLT48 || CN.Op() == DAGGER::SLTU48))
          continue;
        if (CN.Kind == VK_COPY || CN.Kind == VK_BRCOND ||
            CN.Kind == VK_BRIND)
          continue;
        if (CN.Kind == VK_SEL && CN.Srcs.size() == 3 &&
            valueIdx(S, CN.Srcs[0]) != Vi)
          continue;
        Escapes = true;
      }
      if (Escapes)
        EscapedFrame.insert(P.FI);
    }
  }
  // Recompute provenance now that escape state is known is not
  // needed (provenance itself is escape-independent).

  // Gap regions.
  auto scanGap = [&](ArrayRef<MachineInstr *> Gap, Segment &S, int Pos) {
    if (Gap.empty())
      return;
    GapRegion G;
    G.Block = S.MBB;
    G.Seg = S.SegIdx;
    G.Pos = Pos;
    for (MachineInstr *MI : Gap) {
      unsigned Op = MI->getOpcode();
      if (Op == DAGGER::LDOP16 || Op == DAGGER::LDOPX ||
          Op == DAGGER::LOAD_SLOT || Op == DAGGER::LOAD_INCOMING)
        G.LoadCount++;
      else if (Op == DAGGER::STOP16 || Op == DAGGER::STOPX) {
        G.StoreCount++;
        G.MayStore = true; // unknown-address template store, class 0
        G.OtherMayStore = true;
      } else if (Op == DAGGER::STORE_SLOT ||
                 Op == DAGGER::STORE_OUTGOING)
        G.StoreCount++; // frame-private
      else if (Op == DAGGER::STORE_BYTES) {
        int64_t Size = MI->getOperand(2).getImm();
        int64_t Done = 0;
        while (Done < Size) {
          int64_t Remain = Size - Done;
          Done += Remain >= 8 ? 8 : Remain >= 4 ? 4 : Remain >= 2 ? 2 : 1;
          G.StoreCount++;
        }
      } else if (Op == DAGGER::VA_START) {
        G.StoreCount++;
        G.MayStore = true;
        G.VaStart = true;
      } else if (Op == DAGGER::CALL || Op == DAGGER::CALLX ||
                 Op == DAGGER::CALLR48) {
        G.UnknownCount = true;
        G.MayStore = true;
        G.Call = true;
        G.CallCount++;
        const MachineOperand *CalleeOp = nullptr;
        if (Op == DAGGER::CALLX && MI->getNumOperands() > 2)
          CalleeOp = &MI->getOperand(2);
        else if (Op == DAGGER::CALL && MI->getNumOperands() > 0)
          CalleeOp = &MI->getOperand(0);
        if (CalleeOp && CalleeOp->isGlobal())
          G.Callee = dyn_cast<Function>(CalleeOp->getGlobal());
      } else if (Op == DAGGER::PAD) {
        int Hand = int(MI->getOperand(0).getImm());
        int Count = int(MI->getOperand(1).getImm());
        if (Hand == 13)
          G.LoadCount += Count;
        else if (Hand == 14)
          G.StoreCount += Count;
      } else if (MI->mayStore()) {
        G.UnknownCount = true;
        G.MayStore = true;
        G.OtherMayStore = true;
      } else if (MI->mayLoad()) {
        G.UnknownCount = true;
      }
    }
    Gaps.push_back(G);
  };
  for (Segment &S : Segments) {
    if (S.FirstInBlock)
      scanGap(S.GapBefore, S, 0);
    scanGap(S.GapAfter, S, 1);
    if (FallbackBlocks.count(S.MBB)) {
      GapRegion G;
      G.Block = S.MBB;
      G.Seg = S.SegIdx;
      G.Pos = 0;
      G.UnknownCount = true;
      G.MayStore = true;
      G.OtherMayStore = true;
      G.Fallback = true;
      Gaps.push_back(G);
    }
  }

  // Descriptor events and counts from first schedules.
  struct Ev {
    int64_t Key = 0;
    int Mem = -1;   // MemOp index for user descriptors
    int Kind = 0;   // 0 load, 1 store (descriptor kind)
    bool User = false;
    int StaBefore = 0, SeqPos = -1;
  };
  SmallVector<SmallVector<Ev, 32>, 32> SegEvents(Segments.size());
  SmallVector<int, 32> SegStores(Segments.size(), 0);
  SmallVector<int, 32> SegLoads(Segments.size(), 0);
  for (Segment &S : Segments) {
    int Sta = 0, Lda = 0;
    const auto &Seq = FirstSeqs[S.SegIdx];
    for (int I = 0, E = Seq.size(); I < E; ++I) {
      const Action &Act = Seq[I];
      Ev Event;
      Event.Key = Act.DescKey;
      Event.StaBefore = Sta;
      Event.SeqPos = I;
      bool IsDesc = true;
      switch (Act.Ty) {
      case Action::DescAct: {
        Node &N = S.Nodes[Act.Node];
        Event.Mem = N.MemIdx;
        Event.User = true;
        Event.Kind = N.Kind == VK_STORE ? 1 : 0;
        if (Event.Mem >= 0) {
          MemOps[Event.Mem].StaOff = Sta; // relative, fixed up below
          MemOps[Event.Mem].SeqPos = I;
        }
        if (Event.Kind == 1) Sta++; else Lda++;
        break;
      }
      case Action::SlotLoadAct:
        Event.Kind = 0; Lda++;
        break;
      case Action::SlotStoreAct:
        Event.Kind = 1; Sta++;
        break;
      case Action::NodeAct: {
        Node &N = S.Nodes[Act.Node];
        if (N.Kind == VK_CAPTURE_STACK) { Event.Kind = 0; Lda++; }
        else if (N.Kind == VK_PUBLISH_STACK) { Event.Kind = 1; Sta++; }
        else if (N.Kind == VK_PREFETCH) {
          // Kind=3: consumes an LDA phase ordinal (breaks reuse
          // chaining) but allocates no result slot, so it does
          // not count toward LDA equalisation (section 7.5).
          Event.Kind = 0;
        } else IsDesc = false;
        break;
      }
      case Action::PadAct:
        if (Act.Hand == 14) { Event.Kind = 1; Sta += Act.Count; }
        else if (Act.Hand == 13) { Event.Kind = 0; Lda += Act.Count; }
        else IsDesc = false;
        break;
      default:
        IsDesc = false;
        break;
      }
      if (IsDesc && I >= MainStarts[S.SegIdx] && I < MainEnds[S.SegIdx])
        SegEvents[S.SegIdx].push_back(Event);
    }
    SegStores[S.SegIdx] = Sta;
    SegLoads[S.SegIdx] = Lda;
  }

  // STA offset assignment with PAD 14 join equalisation. Offsets are
  // (region base, value); distances are exact only within a region.
  // A call / unknown-count gap / loop header / unequalisable join
  // starts a new region. Two passes: the first decides pads, the
  // second recomputes offsets including them.
  std::map<MachineBasicBlock *, std::pair<int, int>> BlockEntry, BlockExit;
  SmallVector<std::pair<int, int>, 32> SegEntry(Segments.size(), {-1, 0});
  std::set<MachineBasicBlock *> LoopHeaders;
  for (LoopInfo &L : Loops)
    LoopHeaders.insert(L.Header);
  auto gapAfter = [&](Segment &S) -> const GapRegion * {
    for (auto &G : Gaps)
      if (G.Seg == S.SegIdx && G.Pos == 1 && !G.Fallback)
        return &G;
    return nullptr;
  };
  auto gapBefore = [&](Segment &S) -> const GapRegion * {
    for (auto &G : Gaps)
      if (G.Seg == S.SegIdx && G.Pos == 0 && !G.Fallback)
        return &G;
    return nullptr;
  };
  for (int Pass = 0; Pass < 2; ++Pass) {
    BlockEntry.clear();
    BlockExit.clear();
    int NextBase = 1;
    for (MachineBasicBlock *B : Blocks) {
      std::pair<int, int> Entry;
      if (B == &MF.front()) {
        Entry = {0, 0};
      } else if (LoopHeaders.count(B)) {
        Entry = {NextBase++, 0}; // per-iteration region
      } else {
        SmallVector<std::pair<int, int>, 4> PredExits;
        bool AllKnown = true;
        for (MachineBasicBlock *Pred : B->predecessors()) {
          auto It = BlockExit.find(Pred);
          if (It == BlockExit.end()) { AllKnown = false; break; }
          PredExits.push_back(It->second);
        }
        if (AllKnown && PredExits.size() == 1) {
          Entry = PredExits[0];
        } else if (AllKnown && !PredExits.empty() && ContractOn) {
          int Base = PredExits[0].first;
          int MaxV = PredExits[0].second;
          int MinV = PredExits[0].second;
          bool SameBase = true;
          for (auto &PE : PredExits) {
            if (PE.first != Base) SameBase = false;
            MaxV = std::max(MaxV, PE.second);
            MinV = std::min(MinV, PE.second);
          }
          for (MachineBasicBlock *Pred : B->predecessors())
            if (FallbackBlocks.count(Pred))
              SameBase = false; // fallback expansion emits no pad
          if (SameBase && MaxV - MinV <= 64) {
            // Equalise shorter predecessor paths with PAD 14 nulls.
            if (Pass == 0) {
              size_t I = 0;
              for (MachineBasicBlock *Pred : B->predecessors()) {
                int Diff = MaxV - PredExits[I++].second;
                if (Diff > 0 && Diff <= 64)
                  Segments[lastSegOf(Pred)].StaPad += Diff;
              }
            }
            Entry = {Base, MaxV};
          } else {
            Entry = {NextBase++, 0};
          }
        } else {
          Entry = {NextBase++, 0};
        }
      }
      BlockEntry[B] = Entry;
      std::pair<int, int> Cursor = Entry;
      for (Segment &S : Segments) {
        if (S.MBB != B)
          continue;
        if (S.FirstInBlock) {
          if (const GapRegion *G = gapBefore(S)) {
            if (G->UnknownCount) Cursor = {NextBase++, 0};
            else Cursor.second += G->StoreCount;
          }
        }
        SegEntry[S.SegIdx] = Cursor;
        Cursor.second += SegStores[S.SegIdx] + S.StaPad;
        if (FallbackBlocks.count(B))
          Cursor = {NextBase++, 0};
        if (const GapRegion *G = gapAfter(S)) {
          if (G->UnknownCount) Cursor = {NextBase++, 0};
          else Cursor.second += G->StoreCount;
        }
      }
      BlockExit[B] = Cursor;
    }
    if (Pass == 0 && ContractOn) {
      // Latch equalisation: per-iteration STA count invariance.
      for (LoopInfo &L : Loops) {
        if (L.Latches.size() < 2)
          continue;
        int Base = BlockEntry[L.Header].first;
        int MaxV = -1;
        bool SameBase = true;
        for (MachineBasicBlock *Latch : L.Latches) {
          auto It = BlockExit.find(Latch);
          if (It == BlockExit.end() || It->second.first != Base)
            SameBase = false;
          else
            MaxV = std::max(MaxV, It->second.second);
        }
        for (MachineBasicBlock *Latch : L.Latches)
          if (FallbackBlocks.count(Latch))
            SameBase = false;
        if (!SameBase || MaxV < 0)
          continue;
        for (MachineBasicBlock *Latch : L.Latches) {
          int Diff = MaxV - BlockExit[Latch].second;
          if (Diff > 0 && Diff <= 64)
            Segments[lastSegOf(Latch)].StaPad += Diff;
        }
      }
    }
  }
  for (MemOp &M : MemOps) {
    if (FallbackBlocks.count(Segments[M.Seg].MBB)) {
      M.StaBase = -1;
      continue;
    }
    M.StaBase = SegEntry[M.Seg].first;
    M.StaOff += SegEntry[M.Seg].second;
  }

  // Attack 3 metadata alias query: alias-scope/noalias single-scope
  // intersection and TBAA access-type subtree disjointness are
  // contractual no-alias facts; everything else falls through to
  // provenance. TBAA claim is the scalar rule only: access types in
  // different subtrees (neither ancestor of the other) do not alias;
  // omnipotent char is an ancestor of every scalar type, so char
  // accesses still may-alias everything.
  auto tbaaDisjoint = [&](int IdA, int IdB) {
    auto *Info = MF.getInfo<DAGGERMachineFunctionInfo>();
    const MDNode *TA = Info->tbaaNode(IdA);
    const MDNode *TB = Info->tbaaNode(IdB);
    if (!TA || !TB || TA->isTBAAVtableAccess() ||
        TB->isTBAAVtableAccess())
      return false;
    auto accessType = [](const MDNode *Tag) -> const MDNode * {
      if (Tag->getNumOperands() < 2)
        return nullptr;
      if (isa<MDString>(Tag->getOperand(0)))
        return Tag; // old-style type node
      return dyn_cast<MDNode>(Tag->getOperand(1));
    };
    const MDNode *AA = accessType(TA);
    const MDNode *AB = accessType(TB);
    if (!AA || !AB || AA->getNumOperands() < 2 ||
        AB->getNumOperands() < 2)
      return false;
    auto isAncestor = [](const MDNode *Ty, const MDNode *Anc) {
      for (const MDNode *Cur = Ty; Cur;) {
        if (Cur == Anc)
          return true;
        if (Cur->getNumOperands() < 2 ||
            !isa<MDString>(Cur->getOperand(0)))
          return false;
        Cur = dyn_cast<MDNode>(Cur->getOperand(1));
      }
      return false;
    };
    return !isAncestor(AA, AB) && !isAncestor(AB, AA);
  };
  std::function<bool(const MemOp &, const MemOp &)> mayAliasOps =
      [&](const MemOp &A, const MemOp &B) {
        if (A.ScopeId && A.ScopeId == B.NoAliasId)
          return false;
        if (B.ScopeId && B.ScopeId == A.NoAliasId)
          return false;
        if (tbaaDisjoint(A.TbaaId, B.TbaaId))
          return false;
        return mayAliasProv(A.P, A.Bytes, B.P, B.Bytes);
      };

  // Alias classes: may-alias connected components over known-base
  // accesses and argument-based accesses (attack 3: restrict bases
  // form their own components). Other unknown-address (escaping)
  // stores are class 0, the global chain every chained load walks
  // (dual walk k union 0). Frame-private slot stores take reserved
  // class 15 at emission.
  SmallVector<int, 32> Parent(MemOps.size());
  for (int I = 0, E = MemOps.size(); I < E; ++I) Parent[I] = I;
  std::function<int(int)> findRoot = [&](int X) {
    return Parent[X] == X ? X : Parent[X] = findRoot(Parent[X]);
  };
  if (ContractOn) {
    for (int I = 0, E = MemOps.size(); I < E; ++I) {
      if (MemOps[I].Volatile || (MemOps[I].P.Base == Prov::Unknown &&
                                 MemOps[I].P.BasedOnArg < 0))
        continue;
      for (int J = I + 1; J < E; ++J) {
        if (MemOps[J].Volatile || (MemOps[J].P.Base == Prov::Unknown &&
                                 MemOps[J].P.BasedOnArg < 0))
          continue;
        if (mayAliasOps(MemOps[I], MemOps[J])) {
          int RI = findRoot(I), RJ = findRoot(J);
          if (RI != RJ)
            Parent[RI] = RJ; // bridging access merges classes
        }
      }
    }
    std::map<int, SmallVector<int, 8>> Comps;
    for (int I = 0, E = MemOps.size(); I < E; ++I)
      if (!MemOps[I].Volatile &&
          (MemOps[I].P.Base != Prov::Unknown ||
           MemOps[I].P.BasedOnArg >= 0))
        Comps[findRoot(I)].push_back(I);
    struct CompInfo { int Root, Stores, MinOrd; };
    SmallVector<CompInfo, 16> CompList;
    for (auto &KV : Comps) {
      int Stores = 0, MinOrd = INT_MAX;
      for (int I : KV.second) {
        if (!MemOps[I].IsLoad) Stores++;
        MinOrd = std::min(MinOrd, MemOps[I].Ordinal);
      }
      if (Stores > 0)
        CompList.push_back({KV.first, Stores, MinOrd});
    }
    llvm::sort(CompList, [](const CompInfo &A, const CompInfo &B) {
      if (A.Stores != B.Stores) return A.Stores > B.Stores;
      return A.MinOrd < B.MinOrd;
    });
    std::map<int, int> CompClass;
    for (int I = 0, E = CompList.size(); I < E; ++I) {
      // User classes 1..Alias-2; Alias-1 is the frame class.
      if (I < lim().Alias - 2) {
        CompClass[CompList[I].Root] = I + 1;
        St.ClassesUsed++;
      } else {
        CompClass[CompList[I].Root] = 0; // overflow merges to 0
        St.ClassOverflow += CompList[I].Stores;
      }
    }
    for (int I = 0, E = MemOps.size(); I < E; ++I) {
      if (MemOps[I].Volatile || (MemOps[I].P.Base == Prov::Unknown &&
                                 MemOps[I].P.BasedOnArg < 0))
        MemOps[I].Class = 0;
      else
        MemOps[I].Class = CompClass[findRoot(I)];
    }
  }

  // Ordering queries.
  auto blockOf = [&](const MemOp &M) { return Segments[M.Seg].MBB; };
  std::function<bool(const MemOp &, const MemOp &)> mayPrecede =
      [&](const MemOp &S, const MemOp &L) {
        if (&S == &L)
          return inLoopBlock(blockOf(S)) &&
                 Reach[blockOf(S)].count(blockOf(S)) > 0;
        if (S.Seg == L.Seg) {
          if (S.Ordinal < L.Ordinal)
            return true;
          return inLoopBlock(blockOf(S)) &&
                 Reach[blockOf(S)].count(blockOf(S)) > 0;
        }
        if (blockOf(S) == blockOf(L)) {
          if (S.Seg < L.Seg)
            return true;
          return inLoopBlock(blockOf(S)) &&
                 Reach[blockOf(S)].count(blockOf(S)) > 0;
        }
        return Reach[blockOf(S)].count(blockOf(L)) > 0;
      };
  auto dominatesMem = [&](const MemOp &P, const MemOp &L) {
    MachineBasicBlock *PB = blockOf(P), *LB = blockOf(L);
    if (PB == LB) {
      if (P.Seg != L.Seg)
        return P.Seg < L.Seg;
      return P.Ordinal < L.Ordinal;
    }
    auto It = Dom.find(LB);
    return It != Dom.end() && It->second.count(PB) > 0;
  };
  std::function<bool(const MemOp &, const MemOp &, const MemOp &)>
      mayBetween = [&](const MemOp &S, const MemOp &P, const MemOp &L) {
        if (&S == &P)
          return false;
        if (S.Seg == P.Seg && S.Seg == L.Seg)
          return P.Ordinal < S.Ordinal && S.Ordinal < L.Ordinal;
        if (!mayPrecede(S, L))
          return false;
        if (dominatesMem(S, P) && dominatesMem(P, L))
          return false; // shadowed before the producer
        // S may execute after P (same iteration or a later one).
        if (blockOf(P) == blockOf(S)) {
          if (P.Seg < S.Seg || (P.Seg == S.Seg && P.Ordinal < S.Ordinal))
            return true;
          return inLoopBlock(blockOf(S)) &&
                 Reach[blockOf(S)].count(blockOf(S)) > 0 &&
                 mayPrecede(S, L);
        }
        return Reach[blockOf(P)].count(blockOf(S)) > 0;
      };
  auto gapMayPrecede = [&](const GapRegion &G, const MemOp &L) {
    MachineBasicBlock *LB = blockOf(L);
    if (G.Block == LB) {
      if (G.Seg < L.Seg)
        return true;
      if (G.Seg == L.Seg && G.Pos == 0)
        return true;
      return inLoopBlock(LB) && Reach[LB].count(LB) > 0;
    }
    return Reach[G.Block].count(LB) > 0;
  };
  auto gapMayBetween = [&](const GapRegion &G, const MemOp &P,
                           const MemOp &L) {
    if (!gapMayPrecede(G, L))
      return false;
    if (G.Block == blockOf(P) &&
        (G.Seg < P.Seg || (G.Seg == P.Seg && G.Pos == 0)) &&
        dominatesMem(P, L))
      return false;
    if (G.Block == blockOf(P))
      return true;
    return Reach[blockOf(P)].count(G.Block) > 0;
  };
  auto mayAliasMem = [&](const MemOp &S, const MemOp &L) {
    return mayAliasOps(S, L);
  };
  auto coversAll = [&](const MemOp &P, const MemOp &L) {
    if (P.P.Id >= 0 && P.P.Id == L.P.Id && P.P.OffKnown &&
        L.P.OffKnown && P.P.Off <= L.P.Off &&
        P.P.Off + P.Bytes >= L.P.Off + L.Bytes)
      return true; // same base value, static cover (attack 3)
    return P.P.Base != Prov::Unknown && P.P.Base == L.P.Base &&
           P.P.OffKnown && L.P.OffKnown &&
           ((P.P.Base == Prov::Frame && P.P.FI == L.P.FI) ||
            (P.P.Base == Prov::Global && P.P.GV == L.P.GV)) &&
           P.P.Off <= L.P.Off && P.P.Off + P.Bytes >= L.P.Off + L.Bytes;
  };

  // Store chain links: offset to the newest same-class store that
  // dominates this store with no same-class store possibly between.
  // No such predecessor: link 0 (truncated chain; a chained load may
  // walk through only where its proof stops by full coverage or
  // older-producer absence, checked per load below).
  if (ContractOn) {
    for (MemOp &S : MemOps) {
      if (S.IsLoad || FallbackBlocks.count(Segments[S.Seg].MBB))
        continue;
      int Best = -1, BestOff = -1;
      for (int I = 0, E = MemOps.size(); I < E; ++I) {
        MemOp &P = MemOps[I];
        if (P.IsLoad || &P == &S || P.Class != S.Class)
          continue;
        if (FallbackBlocks.count(Segments[P.Seg].MBB))
          continue;
        if (!dominatesMem(P, S))
          continue;
        if (P.StaBase < 0 || P.StaBase != S.StaBase)
          continue;
        int Dist = S.StaOff - P.StaOff;
        if (Dist < 1 || Dist > lim().LinkMax)
          continue;
        bool Between = false;
        for (MemOp &M : MemOps) {
          if (M.IsLoad || &M == &P || &M == &S || M.Class != S.Class)
            continue;
          if (mayBetween(M, P, S)) { Between = true; break; }
        }
        if (Between)
          continue;
        if (P.StaOff > BestOff) { BestOff = P.StaOff; Best = I; }
      }
      if (Best >= 0) {
        S.Link = S.StaOff - MemOps[Best].StaOff;
        S.LinkTarget = Best;
      }
    }
  }

  // Reuse+offset chaining: consecutive same-kind descriptors in one
  // segment (restart at block boundaries and at any intervening
  // same-kind descriptor, slot/capture/publish included), same base,
  // static offset difference in [-256, 255].
  for (Segment &S : Segments) {
    if (FallbackBlocks.count(S.MBB))
      continue;
    int PrevLoad = -2, PrevStore = -2; // MemOp idx, -2 = broken chain
    int ChainLen = 0;
    for (Ev &Event : SegEvents[S.SegIdx]) {
      int &Prev = Event.Kind == 0 ? PrevLoad : PrevStore;
      if (!Event.User) {
        Prev = -2;
        ChainLen = 0;
        continue;
      }
      MemOp &M = MemOps[Event.Mem];
      bool Reused = false;
      if (Prev >= 0) {
        MemOp &P = MemOps[Prev];
        if (!M.Volatile && !P.Volatile &&
            M.P.Base != Prov::Unknown && M.P.Base == P.P.Base &&
            M.P.OffKnown && P.P.OffKnown &&
            ((M.P.Base == Prov::Frame && M.P.FI == P.P.FI) ||
             (M.P.Base == Prov::Global && M.P.GV == P.P.GV))) {
          int64_t Diff = M.P.Off - P.P.Off;
          if (Diff >= -lim().OffsetMax && Diff < lim().OffsetMax) {
            M.Reuse = true;
            M.ReuseOff = int(Diff);
            M.ReusePred = Prev;
            Reused = true;
            ChainLen++;
            St.ReuseChainMax = std::max(St.ReuseChainMax, long(ChainLen));
          }
        }
      }
      if (!Reused)
        ChainLen = 0;
      Prev = Event.Mem;
    }
  }


  // Interprocedural memory-effect summaries (section 6.3 attack 4):
  // per defined function, which argument indices / globals it may
  // write, or whether it may write through an unknown pointer.
  // Declared callees use memory-effect attributes, then the C
  // library name semantics for the memory/string functions the
  // runtime provides. Anything else is an unknown write. A gap
  // clobbers a load only when its summary can reach the load's
  // object; a va_start-only gap writes frame save area only.
  struct CalleeSummary {
    bool WritesUnknown = false;
    std::set<int> WrittenArgs;
    std::set<const GlobalValue *> WrittenGlobals;
    bool noWrites() const {
      return !WritesUnknown && WrittenArgs.empty() &&
             WrittenGlobals.empty();
    }
  };
  std::map<const Function *, CalleeSummary> Summaries;
  auto irPtrProv = [](const llvm::Value *V, int &Arg,
                      const GlobalValue *&GV) -> int {
    // 0 unknown, 1 argument, 2 global, 3 alloca (frame-private)
    Arg = -1;
    GV = nullptr;
    V = V->stripPointerCasts();
    while (auto *GEP = dyn_cast<GetElementPtrInst>(V))
      V = GEP->getPointerOperand()->stripPointerCasts();
    if (auto *A = dyn_cast<Argument>(V)) {
      Arg = int(A->getArgNo());
      return 1;
    }
    if (auto *G = dyn_cast<GlobalValue>(V)) {
      GV = G;
      return 2;
    }
    if (isa<AllocaInst>(V))
      return 3;
    return 0;
  };
  std::function<CalleeSummary(const Function *)> declaredSummary =
      [&](const Function *F) {
        CalleeSummary S;
        // ABI v1: aggregate return over 16 bytes writes through a
        // hidden sret pointer (argument 0), invisible in the IR body.
        if (F->getReturnType()->isAggregateType() &&
            F->getParent()->getDataLayout().getTypeAllocSize(
                F->getReturnType()) > 16) {
          S.WrittenArgs.insert(0);
          return S;
        }
        if (F->onlyReadsMemory())
          return S;
        StringRef Name = F->getName();
        if (Name == "memcpy" || Name == "memmove" ||
            Name == "memset") {
          if (F->arg_size() >= 1 && F->getArg(0)->getType()->isPointerTy())
            S.WrittenArgs.insert(0);
          else
            S.WritesUnknown = true;
          return S;
        }
        if (Name == "memcmp" || Name == "strlen" ||
            Name == "strcmp" || Name == "strncmp")
          return S;
        S.WritesUnknown = true;
        return S;
      };
  if (ContractOn) {
    const Module *Mod = MF.getFunction().getParent();
    for (const Function &F : *Mod)
      if (!F.isDeclaration()) {
        CalleeSummary S;
        if (F.getReturnType()->isAggregateType() &&
            Mod->getDataLayout().getTypeAllocSize(F.getReturnType()) >
                16)
          S.WrittenArgs.insert(0); // hidden sret pointer
        Summaries[&F] = S;
      }
    auto addWrite = [&](CalleeSummary &S, const llvm::Value *Ptr) {
      int Arg;
      const GlobalValue *GV;
      switch (irPtrProv(Ptr, Arg, GV)) {
      case 1: S.WrittenArgs.insert(Arg); break;
      case 2: S.WrittenGlobals.insert(GV); break;
      case 3: break;
      default: S.WritesUnknown = true; break;
      }
    };
    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (const Function &F : *Mod) {
        if (F.isDeclaration())
          continue;
        CalleeSummary &S = Summaries[&F];
        auto grow = [&](const CalleeSummary &Add) {
          if (Add.WritesUnknown && !S.WritesUnknown) {
            S.WritesUnknown = true;
            Changed = true;
          }
          for (int A : Add.WrittenArgs)
            if (S.WrittenArgs.insert(A).second)
              Changed = true;
          for (auto *G : Add.WrittenGlobals)
            if (S.WrittenGlobals.insert(G).second)
              Changed = true;
        };
        for (const BasicBlock &BB : F)
          for (const Instruction &I : BB) {
            if (auto *SI = dyn_cast<StoreInst>(&I)) {
              CalleeSummary Add;
              addWrite(Add, SI->getPointerOperand());
              grow(Add);
            } else if (auto *RMW = dyn_cast<AtomicRMWInst>(&I)) {
              CalleeSummary Add;
              addWrite(Add, RMW->getPointerOperand());
              grow(Add);
            } else if (auto *CX = dyn_cast<AtomicCmpXchgInst>(&I)) {
              CalleeSummary Add;
              addWrite(Add, CX->getPointerOperand());
              grow(Add);
            } else if (auto *CB = dyn_cast<CallBase>(&I)) {
              if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
                switch (II->getIntrinsicID()) {
                case Intrinsic::memcpy:
                case Intrinsic::memmove:
                case Intrinsic::memset: {
                  CalleeSummary Add;
                  addWrite(Add, CB->getArgOperand(0));
                  grow(Add);
                  break;
                }
                case Intrinsic::lifetime_start:
                case Intrinsic::lifetime_end:
                case Intrinsic::vastart:
                case Intrinsic::vaend:
                case Intrinsic::dbg_declare:
                case Intrinsic::dbg_value:
                case Intrinsic::dbg_assign:
                case Intrinsic::assume:
                case Intrinsic::expect:
                  break; // frame-private or no write
                default:
                  if (!II->onlyReadsMemory()) {
                    CalleeSummary Add;
                    Add.WritesUnknown = true;
                    grow(Add);
                  }
                  break;
                }
                continue;
              }
              const Function *Callee = CB->getCalledFunction();
              if (!Callee) {
                CalleeSummary Add;
                Add.WritesUnknown = true;
                grow(Add);
                continue;
              }
              CalleeSummary CS = Callee->isDeclaration()
                                     ? declaredSummary(Callee)
                                     : Summaries[Callee];
              CalleeSummary Add;
              Add.WritesUnknown = CS.WritesUnknown;
              Add.WrittenGlobals = CS.WrittenGlobals;
              for (int A : CS.WrittenArgs) {
                if (A < int(CB->arg_size()))
                  addWrite(Add, CB->getArgOperand(A));
                else
                  Add.WritesUnknown = true;
              }
              grow(Add);
            }
          }
      }
    }
  }
  auto summaryOf = [&](const Function *F) {
    auto It = Summaries.find(F);
    if (It != Summaries.end())
      return It->second;
    return declaredSummary(F);
  };
  // May a written argument of this call gap be the load's global?
  // Publish provenance in the segment before the gap decides;
  // simple signatures only (no sret/byval/aggregate arguments),
  // anything unprovable answers yes.
  std::function<bool(const GapRegion &, const CalleeSummary &,
                     const MemOp &)>
      writtenArgMayBeGlobal =
          [&](const GapRegion &G, const CalleeSummary &S,
              const MemOp &L) {
            if (S.WrittenArgs.empty())
              return false;
            if (G.Pos != 1 || !G.Callee)
              return true;
            std::map<int, int> ArgSlot;
            int Slot = 0;
            for (const Argument &A : G.Callee->args()) {
              if (A.hasStructRetAttr() || A.hasByValAttr())
                return true;
              Type *T = A.getType();
              if (T->isAggregateType())
                return true;
              ArgSlot[int(A.getArgNo())] = Slot;
              Slot += T->isIntegerTy(128) ? 2 : 1;
            }
            Segment &Seg = Segments[G.Seg];
            std::map<int, Prov> PubProv;
            std::map<int, int> PubKind;
            for (Node &N : Seg.Nodes) {
              int PS = -1;
              if (N.Kind == VK_PUBLISH)
                PS = int(N.Aux & 0xFF);
              else if (N.Kind == VK_PUBLISH_STACK)
                PS = 8 + int((N.Aux & 0xFFFFF) / 8);
              if (PS < 0 || N.Srcs.empty())
                continue;
              int Vi = valueIdx(Seg, N.Srcs[0]);
              std::set<Register> Visited;
              PubProv[PS] = Vi >= 0 ? provOfValue(Seg, Vi, Visited)
                                    : Prov();
              int SrcVi = Vi;
              PubKind[PS] =
                  SrcVi >= 0 && Seg.Values[SrcVi].Producer >= 0
                      ? Seg.Nodes[Seg.Values[SrcVi].Producer].Kind
                      : -1;
            }
            for (int A : S.WrittenArgs) {
              auto AS = ArgSlot.find(A);
              if (AS == ArgSlot.end())
                return true;
              auto PP = PubProv.find(AS->second);
              if (PP == PubProv.end())
                return true; // not published here: unprovable
              const Prov &P = PP->second;
              if (P.Base == Prov::Global) {
                if (P.GV == L.P.GV)
                  return true;
                continue;
              }
              if (P.Base == Prov::Frame)
                continue;
              int K = PubKind[AS->second];
              if (K == VK_LI || K == VK_FRAMEADDR)
                continue; // constant / frame address, not the global
              return true; // unknown value could be the global's address
            }
            return false;
          };
  auto gapClobbers = [&](const GapRegion &G, const MemOp &L,
                         bool Accessible) {
    if (!G.MayStore)
      return false;
    if (G.OtherMayStore)
      return Accessible;
    if (G.CallCount == 0 && G.VaStart)
      // va_start writes the frame save area and the va_list alloca:
      // disjoint from globals and from restrict objects.
      return Accessible && L.P.Base != Prov::Global && !L.P.NoAlias;
    if (G.CallCount == 1 && !G.VaStart && G.Callee) {
      CalleeSummary S = summaryOf(G.Callee);
      if (S.noWrites())
        return false;
      if (L.P.Base == Prov::Global && !S.WritesUnknown &&
          !S.WrittenGlobals.count(L.P.GV) &&
          !writtenArgMayBeGlobal(G, S, L))
        return false;
      return Accessible;
    }
    return Accessible;
  };

  // Mode selection per load.
  if (ContractOn) {
    for (MemOp &L : MemOps) {
      if (!L.IsLoad || FallbackBlocks.count(Segments[L.Seg].MBB))
        continue;
      if (L.Volatile) {
        St.DowngradeVolatile++;
        L.Reason = 1;
        continue; // unknown floor
      }
      bool Accessible = accessibleProv(L.P);
      auto gapClobberPrecede = [&]() {
        for (auto &G : Gaps)
          if (gapClobbers(G, L, Accessible) && gapMayPrecede(G, L))
            return true;
        return false;
      };
      // Any gap store may precede: defeats chained regardless of
      // accessibility, since the class-0 frontier may point at it.
      auto gapStorePrecede = [&]() {
        for (auto &G : Gaps)
          if (G.MayStore && gapMayPrecede(G, L))
            return true;
        return false;
      };

      // Aligned producer-set proof (section 6.3 attack 2,
      // lsq-hands.md MemoryPhi alignment): the encoding names a
      // position, not an instruction, so a set of covering stores
      // proves guaranteed mode when every path's last may-alias
      // store is in the set and every member sits at the same STA
      // distance from the load (join branches), or the loop-carried
      // member sits at the per-iteration aligned distance with a
      // preheader member aligned for the first iteration. The same
      // set proves chained mode without dep alignment when every
      // member is in the load's alias class: frontier[k] then
      // snapshots a covering member and the walk stops at full
      // coverage. Misaligned sets downgrade (directed negative
      // test). Path checks are exact CFG reachability avoiding
      // candidate positions.
      struct Pos { MachineBasicBlock *B; int Seg; int Ord; };
      auto posOf = [&](const MemOp &M) {
        return Pos{blockOf(M), M.Seg, M.Ordinal};
      };
      auto posBefore = [&](const Pos &A, const Pos &B) {
        // Same-block program order (segments are ordered in block).
        return A.B == B.B &&
               (A.Seg < B.Seg || (A.Seg == B.Seg && A.Ord < B.Ord));
      };
      std::function<bool(const Pos &, const std::set<int> &)> pathAvoiding =
          [&](const Pos &From, const std::set<int> &Cands) {
            Pos LoadPos = posOf(L);
            auto candBetween = [&](MachineBasicBlock *B,
                                   const Pos *After,
                                   const Pos *Before) {
              for (int Ci : Cands) {
                Pos CP = posOf(MemOps[Ci]);
                if (CP.B != B)
                  continue;
                if (After && !posBefore(*After, CP))
                  continue;
                if (Before && !posBefore(CP, *Before))
                  continue;
                return true;
              }
              return false;
            };
            if (From.B == LoadPos.B && posBefore(From, LoadPos))
              return !candBetween(From.B, &From, &LoadPos);
            // Exit the start block past From, then BFS blocks. A
            // block containing a candidate blocks through-paths
            // (block order is linear); the load block reaches the
            // load iff no candidate precedes it there.
            if (candBetween(From.B, &From, nullptr))
              return false;
            std::set<MachineBasicBlock *> Seen;
            SmallVector<MachineBasicBlock *, 16> Work;
            for (auto *Succ : From.B->successors())
              Work.push_back(Succ);
            while (!Work.empty()) {
              MachineBasicBlock *B = Work.pop_back_val();
              if (!Seen.insert(B).second)
                continue;
              if (B == LoadPos.B) {
                if (!candBetween(B, nullptr, &LoadPos))
                  return true;
                continue;
              }
              if (candBetween(B, nullptr, nullptr))
                continue;
              for (auto *Succ : B->successors())
                Work.push_back(Succ);
            }
            return false;
          };
      auto alignedSetOk = [&](const std::set<int> &Cands) {
        // Every entry path passes a candidate, and no non-candidate
        // may-alias store or accessible gap store can be the last
        // producer on any path.
        Pos Entry{&MF.front(), -1, -1};
        if (pathAvoiding(Entry, Cands))
          return false;
        for (int I = 0, E = MemOps.size(); I < E; ++I) {
          MemOp &S = MemOps[I];
          if (S.IsLoad || Cands.count(I) || !mayAliasMem(S, L))
            continue;
          if (pathAvoiding(posOf(S), Cands))
            return false;
        }
        if (Accessible)
          for (auto &G : Gaps) {
            if (!gapClobbers(G, L, Accessible))
              continue;
            Pos GP{G.Block, G.Seg, G.Pos == 0 ? -1 : INT_MAX};
            if (pathAvoiding(GP, Cands))
              return false;
          }
        return true;
      };
      SmallVector<int, 8> CoverCands;
      for (int I = 0, E = MemOps.size(); I < E; ++I) {
        MemOp &P = MemOps[I];
        if (!P.IsLoad && !P.Volatile && coversAll(P, L) &&
            !FallbackBlocks.count(blockOf(P)))
          CoverCands.push_back(I);
      }
      // Guaranteed, join shape: same-region candidates grouped by
      // dep; a group whose members align proves the mode.
      auto tryAlignedGuaranteed = [&]() -> bool {
        std::map<int, std::set<int>> ByDep;
        for (int Ci : CoverCands) {
          MemOp &P = MemOps[Ci];
          if (P.StaBase < 0 || P.StaBase != L.StaBase)
            continue;
          int Dep = (L.StaOff - 1) - P.StaOff;
          if (Dep >= 0 && Dep <= lim().DepMax)
            ByDep[Dep].insert(Ci);
        }
        for (auto &KV : ByDep) {
          if (KV.second.size() < 2)
            continue; // single producer is the existing proof
          if (!alignedSetOk(KV.second))
            continue;
          L.Mode = 2;
          L.Dep = KV.first;
          L.Producer = *KV.second.begin();
          L.Aligned = true;
          St.AlignedGuaranteed++;
          return true;
        }
        // Guaranteed, loop-carried shape: load dominates the loop
        // store (producer is the previous iteration's instance),
        // per-iteration STA count invariant, preheader producer
        // aligned at the same dep for the first iteration.
        for (int Ci : CoverCands) {
          MemOp &P = MemOps[Ci];
          if (P.StaBase < 0 || P.StaBase != L.StaBase)
            continue;
          // Load before store on every iteration.
          bool LoadFirst = posBefore(posOf(L), posOf(P)) ||
                           (blockOf(L) != blockOf(P) &&
                            Dom[blockOf(P)].count(blockOf(L)));
          if (!LoadFirst)
            continue;
          for (LoopInfo &Loop : Loops) {
            if (!Loop.Blocks.count(blockOf(L)) ||
                !Loop.Blocks.count(blockOf(P)))
              continue;
            if (LoopDepth[blockOf(L)] != Loop.Depth ||
                LoopDepth[blockOf(P)] != Loop.Depth)
              continue;
            auto HIt = BlockEntry.find(Loop.Header);
            if (HIt == BlockEntry.end() ||
                HIt->second.first != L.StaBase)
              continue;
            int T = -1;
            bool TInv = true;
            for (MachineBasicBlock *Latch : Loop.Latches) {
              auto It = BlockExit.find(Latch);
              if (It == BlockExit.end() ||
                  It->second.first != L.StaBase)
                TInv = false;
              else if (T < 0)
                T = It->second.second;
              else if (It->second.second != T)
                TInv = false;
            }
            if (!TInv || T <= 0)
              continue;
            int Dep = T + L.StaOff - 1 - P.StaOff;
            if (Dep < 0 || Dep > lim().DepMax)
              continue;
            for (int Pi : CoverCands) {
              MemOp &P0 = MemOps[Pi];
              if (Pi == Ci || Loop.Blocks.count(blockOf(P0)))
                continue;
              if (!Dom[Loop.Header].count(blockOf(P0)))
                continue;
              // Preheader producer in the header's immediate
              // predecessor block, exit offset in its own region.
              bool ImmPred = false;
              for (auto *Pred : Loop.Header->predecessors())
                if (Pred == blockOf(P0) && !Loop.Blocks.count(Pred))
                  ImmPred = true;
              if (!ImmPred || P0.StaBase < 0)
                continue;
              auto EIt = BlockExit.find(blockOf(P0));
              if (EIt == BlockExit.end() ||
                  EIt->second.first != P0.StaBase)
                continue;
              int DepFirst =
                  (EIt->second.second - P0.StaOff - 1) + L.StaOff;
              if (DepFirst != Dep)
                continue;
              std::set<int> Cands{Ci, Pi};
              if (!alignedSetOk(Cands))
                continue;
              L.Mode = 2;
              L.Dep = Dep;
              L.Producer = Ci;
              L.Aligned = true;
              St.AlignedGuaranteed++;
              return true;
            }
          }
        }
        return false;
      };
      // Chained, aligned-set shape: dep alignment not required;
      // frontier[k] must snapshot a covering member.
      auto tryAlignedChained = [&]() -> bool {
        int K = L.Class;
        if (K <= 0 || gapStorePrecede())
          return false;
        std::set<int> Cands;
        for (int Ci : CoverCands) {
          MemOp &P = MemOps[Ci];
          if (P.Class != K)
            continue;
          if (mayPrecede(P, L) || blockOf(P) == blockOf(L))
            Cands.insert(Ci);
        }
        if (Cands.empty())
          return false;
        // No class-0 may-alias store may precede (dual-walk head
        // would be unproved), and no non-member class-k store may
        // be the frontier snapshot on any path.
        for (int I = 0, E = MemOps.size(); I < E; ++I) {
          MemOp &S = MemOps[I];
          if (S.IsLoad || Cands.count(I))
            continue;
          if (S.Class == 0 && mayPrecede(S, L) && mayAliasMem(S, L))
            return false;
          if (S.Class == K && pathAvoiding(posOf(S), Cands))
            return false;
        }
        if (!alignedSetOk(Cands))
          return false;
        L.Mode = 3;
        L.Dep = K;
        L.Walk.assign(Cands.begin(), Cands.end());
        L.Aligned = true;
        St.AlignedChained++;
        return true;
      };
      // Guaranteed: sole producer per byte, dep encodable.
      int BestProd = -1, BestDep = INT_MAX;
      bool DepOverflow = false;
      for (int I = 0, E = MemOps.size(); I < E; ++I) {
        MemOp &P = MemOps[I];
        if (P.IsLoad || P.Volatile || !mayAliasMem(P, L))
          continue;
        if (FallbackBlocks.count(Segments[P.Seg].MBB))
          continue;
        if (!dominatesMem(P, L))
          continue;
        if (P.StaBase < 0 || P.StaBase != L.StaBase)
          continue;
        int Dep = (L.StaOff - 1) - P.StaOff;
        if (Dep < 0)
          continue;
        if (Dep > lim().DepMax) { DepOverflow = true; continue; }
        bool Ok = true;
        for (MemOp &S : MemOps) {
          if (S.IsLoad || &S == &P)
            continue;
          if (mayBetween(S, P, L) && mayAliasMem(S, L)) {
            Ok = false;
            break;
          }
        }
        if (!Ok)
          continue;
        for (auto &G : Gaps)
          if (gapClobbers(G, L, Accessible) && gapMayBetween(G, P, L)) {
            Ok = false;
            break;
          }
        if (!Ok)
          continue;
        if (!coversAll(P, L)) {
          // Partial cover: uncovered bytes' producer must be memory
          // itself (producer-identity contract). For an accessible
          // object a caller store may be that producer, unprovable
          // here; only a non-escaped frame object qualifies.
          if (Accessible || L.P.Base != Prov::Frame)
            Ok = false;
          // Uncovered bytes need no older in-function producer.
          for (MemOp &S : MemOps) {
            if (S.IsLoad || &S == &P)
              continue;
            if (mayPrecede(S, L) && mayAliasMem(S, L) &&
                !mayBetween(S, P, L) && !dominatesMem(S, P)) {
              Ok = false;
              break;
            }
            if (mayPrecede(S, L) && mayAliasMem(S, L) &&
                dominatesMem(S, P)) {
              Ok = false; // older producer of uncovered bytes
              break;
            }
          }
          if (Ok && gapClobberPrecede())
            Ok = false;
        }
        if (Ok && Dep < BestDep) {
          BestDep = Dep;
          BestProd = I;
        }
      }
      if (BestProd >= 0) {
        L.Mode = 2;
        L.Dep = BestDep;
        L.Producer = BestProd;
        continue;
      }
      if (tryAlignedGuaranteed())
        continue;
      // None: no in-function store can produce the bytes.
      bool NoneOk = !gapClobberPrecede();
      if (NoneOk)
        for (MemOp &S : MemOps)
          if (!S.IsLoad && mayPrecede(S, L) && mayAliasMem(S, L)) {
            NoneOk = false;
            break;
          }
      if (NoneOk) {
        L.Mode = 0;
        L.Dep = 0;
        continue;
      }
      // Chained: dual merge-walk k union 0 must visit every possible
      // producer until static full coverage or proven exhaustion.
      int K = L.Class;
      bool ChainOk = true;
      // No gap/call/fallback unknown store may precede: its class-0
      // chain position/link is outside the analysis.
      if (gapStorePrecede())
        ChainOk = false;
      // A may-alias store in a class the walk does not visit (other
      // nonzero class, or volatile) defeats the walk.
      if (ChainOk)
        for (MemOp &S : MemOps) {
          if (S.IsLoad || !mayPrecede(S, L) || !mayAliasMem(S, L))
            continue;
          if (S.Volatile || (S.Class != K && S.Class != 0)) {
            ChainOk = false;
            break;
          }
        }
      auto headOf = [&](int Class, int &Head) {
        Head = -1;
        bool AnyPrecede = false;
        int BestOff = -1;
        for (int I = 0, E = MemOps.size(); I < E; ++I) {
          MemOp &S = MemOps[I];
          if (S.IsLoad || S.Class != Class)
            continue;
          if (FallbackBlocks.count(Segments[S.Seg].MBB))
            continue;
          if (!mayPrecede(S, L))
            continue;
          AnyPrecede = true;
          if (!dominatesMem(S, L))
            continue;
          if (S.StaBase < 0 || S.StaBase != L.StaBase)
            continue;
          bool Between = false;
          for (MemOp &M : MemOps) {
            if (M.IsLoad || &M == &S || M.Class != Class)
              continue;
            if (mayBetween(M, S, L)) { Between = true; break; }
          }
          if (Between)
            continue;
          if (S.StaOff > BestOff) { BestOff = S.StaOff; Head = I; }
        }
        // Frontier snapshot must be path-invariant: either a
        // dominating head with nothing of its class between, or no
        // store of the class may precede at all.
        return Head >= 0 || !AnyPrecede;
      };
      int HeadK = -1, Head0 = -1;
      if (ChainOk && K > 0 && !headOf(K, HeadK))
        ChainOk = false;
      if (ChainOk && !headOf(0, Head0))
        ChainOk = false;
      SmallVector<int, 8> Walk;
      if (ChainOk) {
        int Hk = HeadK, H0 = Head0;
        unsigned Covered = 0;
        unsigned Full = L.Bytes >= 8 ? 0xFFu : ((1u << L.Bytes) - 1);
        // Known-cover mask from a visited store (same base, static
        // offset); unknown-cover stores contribute nothing static.
        auto coverMask = [&](const MemOp &S) -> unsigned {
          bool SameId = S.P.Id >= 0 && S.P.Id == L.P.Id;
          if ((!SameId &&
               (S.P.Base == Prov::Unknown || S.P.Base != L.P.Base)) ||
              !S.P.OffKnown || !L.P.OffKnown)
            return 0;
          if (!SameId && S.P.Base == Prov::Frame && S.P.FI != L.P.FI)
            return 0;
          if (!SameId && S.P.Base == Prov::Global && S.P.GV != L.P.GV)
            return 0;
          unsigned Mask = 0;
          for (int B = 0; B < L.Bytes; ++B) {
            int64_t Addr = L.P.Off + B;
            if (Addr >= S.P.Off && Addr < S.P.Off + S.Bytes)
              Mask |= 1u << B;
          }
          return Mask;
        };
        int Guard = 0;
        while (Covered != Full && (Hk >= 0 || H0 >= 0) &&
               Guard++ < 4096) {
          int Pick;
          if (Hk >= 0 && H0 >= 0)
            Pick = MemOps[Hk].StaOff > MemOps[H0].StaOff ? Hk : H0;
          else
            Pick = Hk >= 0 ? Hk : H0;
          Walk.push_back(Pick);
          Covered |= coverMask(MemOps[Pick]);
          int Next = MemOps[Pick].LinkTarget;
          if (Pick == Hk) Hk = Next; else H0 = Next;
          if (Next >= 0 &&
              (MemOps[Next].StaBase != L.StaBase ||
               MemOps[Next].StaOff >= MemOps[Pick].StaOff))
            ChainOk = false;
        }
        if (ChainOk && Covered != Full && Accessible)
          // Exhaustion leaves uncovered bytes to memory; for an
          // accessible object a caller store may be their producer
          // (producer-identity contract), so chained needs static
          // full coverage there. Non-escaped frame objects may
          // exhaust: no caller store can name them.
          ChainOk = false;
        if (ChainOk && Covered != Full) {
          // Walk exhausted/truncated: every may-alias store that may
          // precede must have been visited (previous-iteration
          // instances of visited loop stores included).
          for (int I = 0, E = MemOps.size(); I < E && ChainOk; ++I) {
            MemOp &S = MemOps[I];
            if (S.IsLoad || !mayPrecede(S, L) || !mayAliasMem(S, L))
              continue;
            bool Visited = llvm::is_contained(Walk, I);
            if (Visited && inLoopBlock(blockOf(S)) &&
                Reach[blockOf(S)].count(blockOf(S)) > 0 &&
                blockOf(S) == blockOf(L))
              Visited = false; // previous iteration not walked
            if (!Visited)
              ChainOk = false;
          }
        }
      }
      if (ChainOk) {
        L.Mode = 3;
        L.Dep = K;
        L.Walk = Walk;
        continue;
      }
      if (tryAlignedChained())
        continue;
      // Unknown floor, with downgrade reason accounting.
      if (DepOverflow) {
        St.DowngradeDep++;
        L.Reason = 5;
      } else if (gapClobberPrecede()) {
        St.DowngradeCallGap++;
        L.Reason = 2;
      } else if (L.Class == 0 && L.P.Base != Prov::Unknown &&
                 St.ClassOverflow > 0) {
        St.DowngradeClass++;
        L.Reason = 6;
      } else if (K > 0 || HeadK >= 0 || Head0 >= 0) {
        St.DowngradeLink++;
        L.Reason = 4;
      } else {
        St.DowngradeNoProof++;
        L.Reason = 3;
      }
    }

    // Conditional-load LDA equalisation (branch+PAD, section 5.3):
    // a phi whose incoming value is a load result from one
    // predecessor and a non-load value from another pads the other
    // predecessor with a null load entry, so LDA/result counts stay
    // path-invariant across the join.
    for (PhiInfo &Phi : Phis) {
      bool AnyLoad = false, AnyOther = false;
      SmallVector<MachineBasicBlock *, 4> OtherPreds;
      for (auto &In : Phi.Incoming) {
        bool IsLoad = false;
        auto It = CrossOfReg.find(In.first);
        if (It != CrossOfReg.end() && Cross[It->second].ProducerSeg >= 0) {
          Segment &PS = Segments[Cross[It->second].ProducerSeg];
          int ProdNode =
              PS.Values[Cross[It->second].ProducerVal].Producer;
          IsLoad = ProdNode >= 0 && PS.Nodes[ProdNode].Kind == VK_LOAD;
        }
        if (IsLoad) AnyLoad = true;
        else { AnyOther = true; OtherPreds.push_back(In.second); }
      }
      if (AnyLoad && AnyOther)
        for (MachineBasicBlock *Pred : OtherPreds) {
          Segments[lastSegOf(Pred)].LdaPad += 1;
          St.CondLoadPads++;
        }
    }
  }

  // Contract re-walk validation: dep/link arithmetic must match STA
  // offsets exactly; any inconsistency downgrades defensively.
  for (MemOp &M : MemOps) {
    if (!M.IsLoad && M.LinkTarget >= 0) {
      MemOp &P = MemOps[M.LinkTarget];
      if (P.StaBase != M.StaBase || M.StaOff - P.StaOff != M.Link) {
        M.Link = 0;
        M.LinkTarget = -1;
        St.ContractCheckerRejected++;
      }
    }
    if (M.IsLoad && M.Mode == 2 && !M.Aligned) {
      MemOp &P = MemOps[M.Producer];
      if (P.StaBase != M.StaBase || (M.StaOff - 1) - P.StaOff != M.Dep) {
        M.Mode = 1;
        M.Dep = 0;
        M.Producer = -1;
        St.ContractCheckerRejected++;
      }
    }
    if (M.IsLoad && M.Mode == 3 && !M.Aligned) {
      for (int W : M.Walk)
        if (MemOps[W].StaBase != M.StaBase) {
          M.Mode = 1;
          M.Dep = 0;
          M.Walk.clear();
          St.ContractCheckerRejected++;
          break;
        }
    }
  }

  // Write back to nodes.
  for (MemOp &M : MemOps) {
    Node &N = Segments[M.Seg].Nodes[M.Node];
    N.Mode = M.Mode;
    N.Dep = M.Dep;
    N.StoreClass = M.Class;
    N.StoreLink = M.Link;
    N.Reuse = M.Reuse;
    N.ReuseOffset = M.ReuseOff;
    N.ReusePred = M.ReusePred >= 0 ? MemOps[M.ReusePred].Node : -1;
    N.ProducerNode =
        !M.Aligned && M.Producer >= 0 && MemOps[M.Producer].Seg == M.Seg
            ? MemOps[M.Producer].Node
            : -1;
    N.WalkNodes.clear();
    if (!M.Aligned)
      for (int W : M.Walk)
        if (MemOps[W].Seg == M.Seg)
          N.WalkNodes.push_back(MemOps[W].Node);
    N.WalkLen = int(M.Walk.size());
  }

  // Per-load contract census (section 6.3 attack 1): raw proof facts
  // per user load; cause classification lives in the census script.
  if (AllocDumpContract) {
    static const char *ModeNames[] = {"none", "unknown", "guaranteed",
                                      "chained"};
    static const char *ReasonNames[] = {"proved", "volatile", "callgap",
                                        "noproof", "link", "dep",
                                        "class"};
    for (MemOp &L : MemOps) {
      if (!L.IsLoad)
        continue;
      int AliasPrecede = 0, DomProd = 0, CrossRegionProd = 0;
      int SameRegionProd = 0, LoopCarried = 0, JoinProd = 0;
      int CoverProd = 0;
      for (MemOp &S : MemOps) {
        if (S.IsLoad || !mayPrecede(S, L) || !mayAliasMem(S, L))
          continue;
        AliasPrecede++;
        if (coversAll(S, L))
          CoverProd = 1;
        if (dominatesMem(S, L)) {
          DomProd = 1;
          if (S.StaBase >= 0 && S.StaBase == L.StaBase)
            SameRegionProd = 1;
          else
            CrossRegionProd = 1;
        } else if (inLoopBlock(blockOf(S)) &&
                   Reach[blockOf(L)].count(blockOf(S)) > 0) {
          LoopCarried = 1; // producer reaches load via a back edge
        } else {
          JoinProd = 1; // producer on some but not all paths
        }
      }
      int GapCall = 0, GapTemplate = 0, GapUnknown = 0;
      for (auto &G : Gaps) {
        if (!G.MayStore || !gapMayPrecede(G, L))
          continue;
        if (G.Call)
          GapCall = 1;
        else
          GapTemplate = 1;
        if (G.UnknownCount)
          GapUnknown = 1;
      }
      const char *Base = L.P.Base == Prov::Frame
                             ? "frame"
                             : L.P.Base == Prov::Global ? "global"
                                                        : "unknown";
      errs() << "DAGGER-CONTRACT-LOAD func=" << MF.getName()
             << " mode=" << ModeNames[L.Mode]
             << " reason=" << ReasonNames[L.Reason]
             << " volatile=" << (L.Volatile ? 1 : 0) << " base=" << Base
             << " offknown=" << (L.P.OffKnown ? 1 : 0)
             << " off=" << L.P.Off << " bytes=" << L.Bytes
             << " class=" << L.Class
             << " inloop=" << (inLoopBlock(blockOf(L)) ? 1 : 0)
             << " accessible=" << (accessibleProv(L.P) ? 1 : 0)
             << " alias_precede=" << AliasPrecede
             << " dom_prod=" << DomProd
             << " same_region_prod=" << SameRegionProd
             << " cross_region_prod=" << CrossRegionProd
             << " cover_prod=" << CoverProd
             << " loop_carried=" << LoopCarried
             << " join_prod=" << JoinProd << " gap_call=" << GapCall
             << " gap_template=" << GapTemplate
             << " gap_unknown_count=" << GapUnknown
             << " prov_id=" << L.P.Id
             << " based_on_arg=" << L.P.BasedOnArg
             << " noalias=" << (L.P.NoAlias ? 1 : 0)
             << " scope=" << L.ScopeId << " noalias_scope=" << L.NoAliasId
             << " tbaa=" << L.TbaaId << "\n";
    }
  }
}

namespace {

// Allocator intent for one emitted instruction, checked by re-walking
// the emitted sequence (design section 2.5).
struct SrcIntent {
  int Operand = -1; // MI operand index, -1 = implicit chain value
  int Value = -1;
  int Kind = 0; // 0 full, 1 short, 2 fib, 3 special, 4 remote (4d)
};
struct Intent {
  SmallVector<SrcIntent, 3> Srcs;
  int DstValue = -1; // segment value, or -(cross+2) for phi targets
  int DstWrites = 1; // hand/fiber writes of DstValue (LI chunks, frameaddr)
  int Placement = -1; // absolute fiber, -1 = fiber-less
  int DescId = -1;    // descriptor identity (node idx or ~value)
  bool DescIsLoad = false;
  int PhaseHand = 0;
  int PhaseDescId = -1;
  int CaptureSlot = -1; // mailbox slot read (checker: before publishes)
  int PublishSlot = -1; // mailbox slot written (checker: descending)
  int PadHand = -1, PadCount = 0;
  // Stage 4c contract intent for descriptor instructions.
  int DescMode = -1, DescDep = 0, DescClass = -1, DescLink = 0;
  bool DescReuse = false;
  int DescOffset = 0, DescNode = -1, DescProducer = -1;
  // Stage 4e stream intent: trigger stream id / descriptor kind,
  // config/pop region identity, LDESC template words.
  int DescStream = 0, DescKind = -1;
  int StreamRegion = -1, StreamKind = -1, StreamSlot = 0;
  SmallVector<uint64_t, 8> StreamTemplates;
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
    int Hand = -1, HandLane = 0, HandWrite = -1, WindowDesc = -1;
    int FibColour = -1; // absolute fiber
  };
  SmallVector<Loc, 32> Locs;
  int SeqPos = -1; // action index, for descriptor lead distance
  std::map<int, int> DescSeqPos; // node idx -> descriptor action index

  Emitter(Allocator &A, Segment &S)
      : A(A), S(S), St(A.St), MBB(*S.MBB), It(S.Insert) {
    for (int L = 0; L < 8; ++L)
      for (int H = 0; H < 16; ++H)
        HandCounter[L * 64 + H] = 0;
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
      L.HandLane = 0;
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
  // Delta forms stay within the cursor lane; cross-lane placement
  // needs an absolute form or SETF (returns 8 = unreachable delta).
  int deltaTo(int Abs) {
    // Experimental emission always names absolute placement, so
    // every delta-form choice below falls through to the absolute
    // form (the X encoding has no width saving to chase).
    if (lim().Exp)
      return 8;
    if (laneOfColour(Abs) != laneOfColour(Cursor))
      return 8;
    return (fiberOfColour(Abs) - fiberOfColour(Cursor) + 32) % 32;
  }
  bool sameLane(int Abs) {
    return laneOfColour(Abs) == laneOfColour(Cursor);
  }
  void noteDelta(int D) {
    if (D == 0) St.Delta0++;
    else if (D == 1) St.Delta1++;
    else St.DeltaOther++;
  }

  // Packed full source operand naming value Vi for a consumer on
  // ConsLane; records intent. ChainFib=true when the consumer
  // continues the producer fiber. Cross-lane values must sit on
  // their producer lane's hand 0 and are read remotely
  // (locality=1, distance from that lane's hand-0 counter at this
  // program point, ruling 1; reach 27, remote specials illegal).
  int64_t srcOperand(int Vi, bool ChainFib, Intent &In, int OperandIdx,
                     int ConsLane) {
    Loc &L = Locs[Vi];
    SrcIntent SI;
    SI.Operand = OperandIdx;
    SI.Value = Vi;
    if (ChainFib) {
      SI.Kind = 2;
      In.Srcs.push_back(SI);
      return srcFib();
    }
    if (L.HandWrite >= 0) {
      int Dist = HandCounter[L.HandLane * 64 + L.Hand] - L.HandWrite;
      St.MaxHandDist = std::max(St.MaxHandDist, long(Dist));
      St.MaxHand = std::max(St.MaxHand, long(L.Hand));
      if (L.HandLane != ConsLane) {
        if (!remoteReadableHand(L.Hand) || Dist < 0 ||
            Dist > reachOfHand(L.Hand))
          Failed = true;
        SI.Kind = 4;
        In.Srcs.push_back(SI);
        St.RemoteReads++;
        // Current encoding: remote read names the producer lane
        // (hand 0 implicit). Experimental: ring source names
        // lane and hand explicitly.
        return lim().Exp ? srcHandLane(L.HandLane, L.Hand, Dist)
                         : packSrc(true, L.HandLane, Dist);
      }
      if (Dist < 0 || Dist > reachOfHand(L.Hand))
        Failed = true;
      SI.Kind = 0;
      In.Srcs.push_back(SI);
      return srcHandLane(L.HandLane, L.Hand, Dist);
    }
    if (L.WindowDesc >= 0) {
      int Dist = DescCounter - L.WindowDesc;
      St.MaxWindowDist = std::max(St.MaxWindowDist, long(Dist));
      if (Dist < 0 || Dist > windowMax())
        Failed = true;
      SI.Kind = 0;
      In.Srcs.push_back(SI);
      return lim().Exp ? xSrcResult(Dist)
                       : srcHand(13 + Dist / 32, Dist % 32);
    }
    // Fiber-resident (chain tail read by phase / live-out store).
    SI.Kind = 2;
    In.Srcs.push_back(SI);
    return srcFib();
  }
  bool shortable(int Vi, int ConsLane, int &Hand, int &Dist) {
    if (lim().Exp)
      return false; // no short form in experimental emission
    Loc &L = Locs[Vi];
    if (L.HandWrite >= 0) {
      if (L.HandLane != ConsLane)
        return false; // short operand is local-only
      Dist = HandCounter[L.HandLane * 64 + L.Hand] - L.HandWrite;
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
      return daggeremit::dstFiber();
    Node &P = S.Nodes[S.Values[Vi].Producer];
    return P.ChainSucc >= 0 ? dstDual(Hand) : dstHand(Hand);
  }
  void noteDst(int Vi, bool Export, int Hand, int Writes, int Colour) {
    Loc &L = Locs[Vi];
    if (Export) {
      int Lane = S.Values[Vi].ExportLane;
      HandCounter[Lane * 64 + Hand] += Writes;
      L.Hand = Hand;
      L.HandLane = Lane;
      L.HandWrite = HandCounter[Lane * 64 + Hand];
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
    int Colour = N.Chain >= 0 ? S.Chains[N.Chain].absFiber() : Cursor;
    int DstVi = N.Dst.isValid() ? valIdx(N.Dst) : -1;
    bool Export = DstVi >= 0 && S.Values[DstVi].NeedsExport;
    int Hand = Export ? S.Values[DstVi].ExportHand : -1;
    int64_t Dst = DstVi >= 0 ? dstField(DstVi, Export, Hand) : daggeremit::dstFiber();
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
      if (lim().Exp) {
        build(DAGGER::LI64, N.DL, In).addImm(Colour).addImm(Dst).addImm(V);
        Cursor = Colour;
        St.AbsForms++;
        if (DstVi >= 0)
          noteDst(DstVi, Export, Hand, 1, Colour);
        break;
      }
      if (V >= -64 && V <= 63 && deltaTo(Colour) <= 3) {
        SrcIntent SI;
        SI.Operand = 2; SI.Kind = 3;
        In.Srcs.push_back(SI);
        noteDelta(deltaTo(Colour));
        build(DAGGER::ADDI32, N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(srcZero()).addImm(V);
      } else if (V >= -32768 && V <= 32767) {
        SrcIntent SI;
        SI.Operand = 2; SI.Kind = 3;
        In.Srcs.push_back(SI);
        build(DAGGER::ADDI48, N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(srcZero()).addImm(V);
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
          int64_t Back = Export ? srcHand(Hand, 0) : srcFib();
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
        int64_t Src = srcOperand(SrcVi, Fib, In, 2, laneOfColour(Colour));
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
        if (!BFib && shortable(BVi, laneOfColour(Colour), SH, SD))
          Use32 = true;
        else if (!AFib && commutative(N.Op()) && shortable(AVi, laneOfColour(Colour), SH, SD)) {
          Use32 = true;
          Swap = true;
        }
      }
      if (Use32) {
        int FullVi = Swap ? BVi : AVi;
        bool FullFib = Swap ? BFib : AFib;
        int64_t Full = srcOperand(FullVi, FullFib, In, 2, laneOfColour(Colour));
        SrcIntent SI;
        SI.Operand = 3; SI.Value = Swap ? AVi : BVi; SI.Kind = 1;
        In.Srcs.push_back(SI);
        noteDelta(deltaTo(Colour));
        build(Op32, N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(Full)
            .addImm((SH << 3) | SD);
      } else {
        int64_t A = srcOperand(AVi, AFib, In, 2, laneOfColour(Colour));
        int64_t B = srcOperand(BVi, BFib, In, 3, laneOfColour(Colour));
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
      bool ChainImm = !lim().Exp && ChainOp && Fib && !Export &&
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
        int64_t Src = srcOperand(SrcVi, Fib, In, 2, laneOfColour(Colour));
        noteDelta(deltaTo(Colour));
        build(ri32Of(N.Op()), N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(Src).addImm(N.Imm);
      } else {
        int64_t Src = srcOperand(SrcVi, Fib, In, 2, laneOfColour(Colour));
        build(N.Op(), N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(Src).addImm(N.Imm);
        St.AbsForms++;
      }
      Cursor = Colour;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_FP_BINOP: {
      int64_t A = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2, laneOfColour(Colour));
      int64_t B = srcOperand(valIdx(N.Srcs[1]), chainFib(N.Srcs[1]), In, 3, laneOfColour(Colour));
      build(N.Op(), N.DL, In)
          .addImm(Colour).addImm(Dst).addImm(A).addImm(B).addImm(7);
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_FP_UNOP: {
      int64_t A = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2, laneOfColour(Colour));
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
      int64_t A = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2, laneOfColour(Colour));
      int64_t B = srcOperand(valIdx(N.Srcs[1]), chainFib(N.Srcs[1]), In, 3, laneOfColour(Colour));
      int64_t C = srcOperand(valIdx(N.Srcs[2]), chainFib(N.Srcs[2]), In, 4, laneOfColour(Colour));
      if (lim().Exp) {
        build(DAGGER::FMA, N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(A).addImm(B).addImm(C);
      } else {
        // RR3 placement field is a 3-bit delta, not absolute.
        if (deltaTo(Colour) > 7)
          emitSetf(Colour);
        noteDelta(deltaTo(Colour));
        build(DAGGER::FMA, N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(A).addImm(B).addImm(C);
      }
      Cursor = Colour;
      St.AbsForms++;
      noteDst(DstVi, Export, Hand, 1, Colour);
      break;
    }
    case VK_SEL: {
      int64_t C = srcOperand(valIdx(N.Srcs[0]), chainFib(N.Srcs[0]), In, 2, laneOfColour(Colour));
      int64_t T = srcOperand(valIdx(N.Srcs[1]), chainFib(N.Srcs[1]), In, 3, laneOfColour(Colour));
      int64_t F = srcOperand(valIdx(N.Srcs[2]), chainFib(N.Srcs[2]), In, 4, laneOfColour(Colour));
      if (lim().Exp) {
        build(DAGGER::SEL3, N.DL, In)
            .addImm(Colour).addImm(Dst).addImm(C).addImm(T).addImm(F);
      } else {
        // RR3 placement field is a 3-bit delta, not absolute.
        if (deltaTo(Colour) > 7)
          emitSetf(Colour);
        noteDelta(deltaTo(Colour));
        build(DAGGER::SEL3, N.DL, In)
            .addImm(deltaTo(Colour)).addImm(Dst).addImm(C).addImm(T).addImm(F);
      }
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
      // Mailbox is lane-0 hand 0: placement lane 0, source local,
      // window, fiber (lane 0), or remote from another lane's hand 0.
      bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 &&
                 L.FibColour >= 0 && laneOfColour(L.FibColour) == 0;
      Colour = Fib ? L.FibColour : colourOf(0, fiberOfColour(Cursor));
      In.Placement = Colour;
      In.DstValue = -1;
      In.PublishSlot = Slot;
      int64_t Src = srcOperand(SrcVi, Fib, In, 2, laneOfColour(Colour));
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
      HandCounter[0]++; // mailbox write
      break;
    }
    case VK_CAPTURE_STACK: {
      In.DescId = ~DstVi;
      In.DescIsLoad = true;
      In.Placement = Cursor;
      MachineInstrBuilder MIB =
          build(DAGGER::LOAD_INCOMING2, N.DL, In);
      MIB.addFrameIndex(A.dummyFI()).addImm(N.Aux & 0xFFFFF).addImm(Cursor);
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
      int64_t Src = srcOperand(SrcVi, Fib, In, 2, laneOfColour(Colour));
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
      bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 &&
                 L.FibColour >= 0 && laneOfColour(L.FibColour) == 0;
      Colour = Fib ? L.FibColour : colourOf(0, fiberOfColour(Cursor));
      if (!Fib && laneOfColour(Cursor) != 0)
        emitSetf(Colour); // branch source context is the cursor lane
      In.Placement = -1;
      In.DstValue = -1;
      if (Fib)
        emitSetf(Colour); // BRNZ fib source reads the cursor fiber
      int64_t Src = srcOperand(SrcVi, Fib, In, 0, laneOfColour(Colour));
      build(DAGGER::BRNZ, N.DL, In).addImm(Src).addImm(branchSkipOffset());
      Intent Jmp;
      Jmp.Placement = 0;
      build(DAGGER::JMPX, N.DL, Jmp)
          .addImm(0).addImm(srcZero()).add(*N.Extra2);
      build(DAGGER::JMPX, N.DL, Jmp)
          .addImm(0).addImm(srcZero()).add(*N.Extra);
      Cursor = 0;
      break;
    }
    case VK_BRIND: {
      int SrcVi = valIdx(N.Srcs[0]);
      Loc &L = Locs[SrcVi];
      bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 &&
                 L.FibColour >= 0 && laneOfColour(L.FibColour) == 0;
      Colour = Fib ? L.FibColour : colourOf(0, fiberOfColour(Cursor));
      if (!Fib && laneOfColour(Cursor) != 0)
        emitSetf(Colour); // branch source context is the cursor lane
      In.Placement = -1;
      In.DstValue = -1;
      if (Fib)
        emitSetf(Colour);
      int64_t Src = srcOperand(SrcVi, Fib, In, 0, laneOfColour(Colour));
      build(DAGGER::JMP48, N.DL, In).addImm(Src).addImm(0);
      Cursor = 0;
      break;
    }
    case VK_STREAMCFG: {
      // Region configuration (D9): LDESC-first where a same-base
      // group exists (sparse slots for PFCONF-filled descriptors),
      // else PUSH n + PFCONF per stream; a single stream is
      // PUSH 1 + PFCONF. Placement follows each base value's lane:
      // the descriptor window is global (section 7.10), PFCONF /
      // LDESC write no hand and leave the chain value unchanged,
      // so capture ordering (ruling 89) is preserved by the
      // scheduler gate, not by lane pinning.
      StreamRegionPlan &P = A.StreamRegions[N.StreamRegion];
      auto colourFor = [&](Register R) {
        int Vi = valIdx(R);
        Loc &L = Locs[Vi];
        if (L.HandWrite < 0 && L.WindowDesc < 0 && L.FibColour >= 0)
          return L.FibColour;
        if (L.HandWrite >= 0)
          return colourOf(L.HandLane, fiberOfColour(Cursor));
        return Cursor;
      };
      auto emitPfconf = [&](StreamDescPlan &D) {
        int C = colourFor(D.BaseReg);
        Intent PI;
        PI.Placement = C;
        PI.StreamRegion = N.StreamRegion;
        PI.StreamKind = 2;
        PI.StreamSlot = D.Slot;
        int64_t Src = srcOperand(valIdx(D.BaseReg), false, PI, 2,
                                 laneOfColour(C));
        build(DAGGER::PFCONF, N.DL, PI)
            .addImm(C).addImm(D.Slot).addImm(Src).addImm(D.Form)
            .addImm(D.Stride).addImm(D.CountField).addImm(D.Intent);
        Cursor = C;
      };
      if (P.UseLdesc) {
        int C = colourFor(P.GroupBaseReg);
        Intent LI;
        LI.Placement = C;
        LI.StreamRegion = N.StreamRegion;
        LI.StreamKind = 1;
        for (int Slot = 1; Slot <= P.N; ++Slot) {
          uint64_t T = 0; // sparse slot: valid=0
          for (StreamDescPlan &D : P.Descs)
            if (D.Slot == Slot && D.ViaLdesc)
              T = (uint64_t(uint32_t(int32_t(D.BaseOff))) << 32) |
                  (uint64_t(D.CountField & 0xFFF) << 20) |
                  (uint64_t(D.Stride & 0xFFFF) << 4) |
                  (uint64_t(D.Form & 3) << 2) |
                  (uint64_t(D.Intent & 1) << 1) | 1;
          LI.StreamTemplates.push_back(T);
        }
        int64_t Src = srcOperand(valIdx(P.GroupBaseReg), false, LI,
                                 1, laneOfColour(C));
        MachineInstrBuilder MIB =
            build(DAGGER::LDESC, N.DL, LI);
        MIB.addImm(C).addImm(Src).addImm(P.N - 1);
        for (uint64_t T : LI.StreamTemplates)
          MIB.addImm(int64_t(T));
        St.Width64 += P.N; // inline template words
        Cursor = C;
        for (StreamDescPlan &D : P.Descs)
          if (!D.ViaLdesc)
            emitPfconf(D);
      } else {
        Intent PI;
        PI.Placement = -1;
        PI.StreamRegion = N.StreamRegion;
        PI.StreamKind = 0;
        build(DAGGER::PUSH16, N.DL, PI).addImm(5 + P.N);
        for (StreamDescPlan &D : P.Descs)
          emitPfconf(D);
      }
      break;
    }
    case VK_STREAMPOP: {
      StreamRegionPlan &P = A.StreamRegions[N.StreamRegion];
      Intent PI;
      PI.Placement = -1;
      PI.StreamRegion = N.StreamRegion;
      PI.StreamKind = 3;
      build(DAGGER::POP16, N.DL, PI).addImm(13 + P.N);
      break;
    }
    case VK_PREFETCH: {
      // Kind=3 one-off: descriptor (mode none, stream 0) plus its
      // address phase, atomic in the schedule. No result slot.
      int SrcVi = valIdx(N.Srcs[0]);
      Loc &L = Locs[SrcVi];
      bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 &&
                 L.FibColour >= 0;
      int C = Fib ? L.FibColour
                  : (L.HandWrite >= 0
                         ? colourOf(L.HandLane, fiberOfColour(Cursor))
                         : Cursor);
      Intent DI;
      DI.DescId = 100000 + N.Idx;
      DI.DescIsLoad = true;
      DI.DescNode = N.Idx;
      DI.DescMode = 0;
      DI.DescKind = 3;
      DI.DescStream = 0;
      build(DAGGER::LDOP16, N.DL, DI)
          .addImm(sizeCode(unsigned(N.Aux & 0xFF))).addImm(0)
          .addImm(0).addImm(3);
      Intent PI;
      PI.Placement = C;
      PI.PhaseHand = 13;
      PI.PhaseDescId = 100000 + N.Idx;
      int64_t Src = srcOperand(SrcVi, Fib, PI, 2, laneOfColour(C));
      if (deltaTo(C) <= 3) {
        noteDelta(deltaTo(C));
        build(DAGGER::ADDI32, N.DL, PI)
            .addImm(deltaTo(C)).addImm(dstHand(13)).addImm(Src)
            .addImm(0);
      } else {
        build(DAGGER::ADDI48, N.DL, PI)
            .addImm(C).addImm(dstHand(13)).addImm(Src).addImm(0);
        St.AbsForms++;
      }
      Cursor = C;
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
    In.DescNode = N.Idx;
    In.DescReuse = N.Reuse;
    In.DescOffset = N.ReuseOffset;
    DescSeqPos[N.Idx] = SeqPos;
    unsigned Bytes = unsigned(N.Aux & 0xFF);
    if (N.Kind == VK_LOAD) {
      int Kind = int((N.Aux >> 8) & 0xFF);
      In.DstValue = valIdx(N.Dst);
      In.DescMode = N.Mode;
      In.DescDep = N.Dep;
      In.DescStream = N.StreamId;
      In.DescKind = Kind;
      In.DescProducer = N.ProducerNode;
      if (N.Mode == 0) St.ModeNone++;
      else if (N.Mode == 2) St.ModeGuaranteed++;
      else if (N.Mode == 3) St.ModeChained++;
      else St.ModeUnknown++;
      if (!N.Volatile) {
        if (N.Mode == 0) St.ModeNoneNV++;
        else if (N.Mode == 2) St.ModeGuaranteedNV++;
        else if (N.Mode == 3) St.ModeChainedNV++;
        else St.ModeUnknownNV++;
      }
      if (N.Mode == 2)
        St.DepMax = std::max(St.DepMax, long(N.Dep));
      if (N.Mode == 3) {
        St.WalkMax = std::max(St.WalkMax, long(N.WalkLen));
        St.WalkSum += N.WalkLen;
      }
      if (N.Reuse)
        St.ReuseLoads++;
      if (!N.Reuse && N.Dep == 0)
        build(DAGGER::LDOP16, N.DL, In)
            .addImm(sizeCode(Bytes)).addImm(N.Mode)
            .addImm(N.StreamId).addImm(Kind);
      else
        build(DAGGER::LDOPX, N.DL, In)
            .addImm(sizeCode(Bytes)).addImm(N.Mode)
            .addImm(N.StreamId).addImm(Kind)
            .addImm(N.Dep).addImm(N.Reuse ? 1 : 0).addImm(N.ReuseOffset);
      DescCounter++;
      Loc &L = Locs[In.DstValue];
      L.WindowDesc = DescCounter;
      L.HandWrite = -1;
    } else {
      In.DescClass = N.StoreClass;
      In.DescLink = N.StoreLink;
      if (N.StoreClass == 0) St.StoreClass0++;
      else St.StoreClassN++;
      if (N.Reuse)
        St.ReuseStores++;
      if (!N.Reuse && N.StoreLink <= 2)
        build(DAGGER::STOP16, N.DL, In)
            .addImm(sizeCode(Bytes)).addImm(N.StoreLink)
            .addImm(N.StoreClass);
      else
        build(DAGGER::STOPX, N.DL, In)
            .addImm(sizeCode(Bytes)).addImm(N.StoreClass)
            .addImm(N.StoreLink).addImm(N.Reuse ? 1 : 0)
            .addImm(N.ReuseOffset);
    }
  }

  void emitPhase(Node &N, int Hand) {
    // Descriptor lead distance: actions between descriptor allocation
    // and its (first) phase, the early-allocation metric of 5.1.
    if (Hand == 13 || Hand == 14) {
      auto It = DescSeqPos.find(N.Idx);
      if (It != DescSeqPos.end()) {
        long Lead = SeqPos - It->second;
        St.DescLeadSum += Lead;
        St.DescLeadMax = std::max(St.DescLeadMax, Lead);
        St.DescLeadCount++;
      }
    }
    Register SrcReg = Hand == 15 ? N.Srcs[1] : N.Srcs[0];
    int Vi = valIdx(SrcReg);
    Loc &L = Locs[Vi];
    bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 && L.FibColour >= 0;
    // Phase placement follows the source lane (hands 13-15 global).
    int Colour = Fib ? L.FibColour
                     : (L.HandWrite >= 0
                            ? colourOf(L.HandLane, fiberOfColour(Cursor))
                            : Cursor);
    Intent In;
    In.Placement = Colour;
    In.PhaseHand = Hand;
    In.PhaseDescId = N.Idx;
    int64_t Src = srcOperand(Vi, Fib, In, 2, laneOfColour(Colour));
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
    int TargetLane = Act.RelayLane;
    bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 &&
               L.FibColour >= 0 && laneOfColour(L.FibColour) == TargetLane;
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
      int Colour = Fib ? L.FibColour
                       : colourOf(TargetLane, fiberOfColour(Cursor));
      In.Placement = Colour;
      int64_t Src = srcOperand(Vi, Fib, In, 2, TargetLane);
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
    HandCounter[TargetLane * 64 + Act.RelayHand]++;
    L.Hand = Act.RelayHand;
    L.HandLane = TargetLane;
    L.HandWrite = HandCounter[TargetLane * 64 + Act.RelayHand];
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
    int64_t Src = srcOperand(Vi, Fib, In, 2, laneOfColour(Colour));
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
    // Agreed residence is lane 0; source may be remote (hand 0 of
    // another lane), window, local hand, or lane-0 fiber.
    bool Fib = L.HandWrite < 0 && L.WindowDesc < 0 &&
               L.FibColour >= 0 && laneOfColour(L.FibColour) == 0;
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
      int Colour = Fib ? L.FibColour : colourOf(0, fiberOfColour(Cursor));
      In.Placement = Colour;
      int64_t Src = srcOperand(Vi, Fib, In, 2, 0);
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
      L.HandLane = 0;
      L.HandWrite = HandCounter[Act.Hand];
      L.WindowDesc = -1;
    }
  }

  void emitPad(Action &Act) {
    // PAD on hands 0-12 advances the cursor lane's hand; agreed
    // establishment pads are lane 0.
    if ((Act.Hand < 13 || Act.Hand > 15) && laneOfColour(Cursor) != 0)
      emitSetf(colourOf(0, fiberOfColour(Cursor)));
    Intent In;
    In.Placement = -1;
    In.PadHand = Act.Hand;
    In.PadCount = Act.Count;
    build(DAGGER::PAD, DebugLoc(), In)
        .addImm(Act.Hand) // lane 0 in both packings (establishment)
        .addImm(Act.Count);
    HandCounter[Act.Hand] += Act.Count;
    if (Act.Hand == 13)
      DescCounter += Act.Count; // null load entries occupy result slots
  }

  void emitRemat(Action &Act) {
    int Vi = Act.Value;
    Node &N = S.Nodes[Act.Node];
    Intent In;
    In.DstValue = Vi;
    int Colour = colourOf(Act.RelayLane, fiberOfColour(Cursor));
    In.Placement = Colour;
    In.DstWrites = exportWrites(N);
    int64_t Dst = dstHand(Act.RelayHand);
    if (N.Kind == VK_LI) {
      int64_t V = N.Imm;
      if (lim().Exp) {
        build(DAGGER::LI64, N.DL, In).addImm(Colour).addImm(Dst).addImm(V);
      } else if (V >= -(1LL << 25) && V < (1LL << 25)) {
        build(DAGGER::LI48, N.DL, In).addImm(Colour).addImm(Dst).addImm(V);
      } else if (V >= -(1LL << 41) && V < (1LL << 41)) {
        build(DAGGER::LI64, N.DL, In).addImm(Colour).addImm(Dst).addImm(V);
      } else {
        uint64_t U = static_cast<uint64_t>(V);
        Intent Step = In;
        Step.DstWrites = 1;
        build(DAGGER::LI48, N.DL, Step)
            .addImm(Colour).addImm(Dst)
            .addImm(static_cast<int64_t>(static_cast<int16_t>(U >> 48)));
        for (int Shift = 32; Shift >= 0; Shift -= 16) {
          Intent Sh = In;
          Sh.DstWrites = 1;
          SrcIntent SI;
          SI.Operand = 2; SI.Value = Vi; SI.Kind = 0;
          Sh.Srcs.push_back(SI);
          build(DAGGER::SLLI32, N.DL, Sh)
              .addImm(0).addImm(Dst).addImm(srcHandLane(Act.RelayLane, Act.RelayHand, 0))
              .addImm(16);
          HandCounter[Act.RelayLane * 64 + Act.RelayHand]++;
          uint64_t Chunk = (U >> Shift) & 0xFFFF;
          if (Chunk) {
            Intent Or = In;
            Or.DstWrites = 1;
            Or.Srcs.push_back(SI);
            build(DAGGER::ORI48, N.DL, Or)
                .addImm(Colour).addImm(Dst)
                .addImm(srcHandLane(Act.RelayLane, Act.RelayHand, 0))
                .addImm(static_cast<int64_t>(Chunk));
            HandCounter[Act.RelayLane * 64 + Act.RelayHand]++;
          }
        }
        HandCounter[Act.RelayLane * 64 + Act.RelayHand]++; // initial LI write
      }
    } else if (N.Kind == VK_LIADDR) {
      build(DAGGER::LI64, N.DL, In).addImm(Colour).addImm(Dst).add(*N.Extra);
    } else if (N.Kind == VK_FRAMEADDR) {
      MachineInstrBuilder MIB = build(DAGGER::ADDR_SLOT_DST, N.DL, In);
      MIB.add(*N.Extra).addImm(0).addImm(Colour).addImm(Dst);
    } else if (N.Kind == VK_RIOP) {
      // Address arithmetic: LIADDR into the target hand, then the
      // RIOP reading it back at distance 0 (two hand writes).
      int SrcVi = valIdx(N.Srcs[0]);
      Node &Base = S.Nodes[S.Values[SrcVi].Producer];
      In.DstWrites = 1; // per-step; two steps total
      if (Base.Kind == VK_LIADDR) {
        build(DAGGER::LI64, N.DL, In).addImm(Colour).addImm(Dst)
            .add(*Base.Extra);
      } else if (Base.Kind == VK_FRAMEADDR) {
        MachineInstrBuilder MIB =
            build(DAGGER::ADDR_SLOT_DST, N.DL, In);
        MIB.add(*Base.Extra).addImm(0).addImm(Colour).addImm(Dst);
      } else {
        Failed = true;
        return;
      }
      HandCounter[Act.RelayLane * 64 + Act.RelayHand]++;
      Intent Step = In;
      Step.DstWrites = 1;
      SrcIntent SI;
      SI.Operand = 2; SI.Value = Vi; SI.Kind = 0;
      Step.Srcs.push_back(SI);
      build(N.Op(), N.DL, Step)
          .addImm(Colour).addImm(Dst)
          .addImm(srcHandLane(Act.RelayLane, Act.RelayHand, 0)).addImm(N.Imm);
    } else if (N.Kind == VK_RDSPEC) {
      SrcIntent SI;
      SI.Operand = 2; SI.Kind = 3;
      In.Srcs.push_back(SI);
      build(DAGGER::ADDI48, N.DL, In)
          .addImm(Colour).addImm(Dst).addImm(N.Aux).addImm(0);
    } else {
      Failed = true;
      return;
    }
    if (lim().Exp ||
        !(N.Kind == VK_LI && (N.Imm < -(1LL << 41) ||
                              N.Imm >= (1LL << 41))))
      HandCounter[Act.RelayLane * 64 + Act.RelayHand] +=
        exportWrites(N);
    Loc &L = Locs[Vi];
    L.Hand = Act.RelayHand;
    L.HandLane = Act.RelayLane;
    L.HandWrite = HandCounter[Act.RelayLane * 64 + Act.RelayHand];
    L.WindowDesc = -1;
    Cursor = Colour;
  }

  bool emit(SmallVector<Action, 128> &Seq) {
    bool Branched = false;
    for (Action &Act : Seq) {
      SeqPos++;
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
  // Hand stacks keyed lane*64+hand (agreed entry/exit state is
  // lane 0, so its key is the hand itself).
  std::map<int, SmallVector<int, 64>> HandStack;
  SmallVector<int, 128> Window;
  int FiberVal[512]; // 8 lanes x 64 fibers (experimental maximum)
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
  bool Hand0Written = false; // lane-0 hand-0 write seen in segment
  long InvariantWrites = 0;
  auto noteHandWrite = [&](int Lane, int Hand) {
    if (Lane == 0 && (Hand == 11 || Hand == 12) && E.A.inLoop(E.S.MBB))
      InvariantWrites++;
  };
  auto checkSrc = [&](int64_t Packed, const SrcIntent &SI, int Placement) {
    if (SI.Kind == 3)
      return true;
    if (SI.Kind == 2)
      return Placement >= 0 && FiberVal[Placement] == SI.Value;
    if (lim().Exp) {
      // X source field: kind/lane/hand/dist.
      int Kind = int(Packed) & 3;
      int Lane = (int(Packed) >> 2) & 15;
      int Hand = (int(Packed) >> 6) & 63;
      int Dist = int(Packed >> 12) & 0xFF;
      if (Kind == 1) // load-result window
        return SI.Kind == 0 && Dist < int(Window.size()) &&
               Window[Window.size() - 1 - Dist] == SI.Value;
      if (Kind == 2) // special (fib names the placement fiber)
        return Dist == 2
                   ? Placement >= 0 && FiberVal[Placement] == SI.Value
                   : true;
      if (Kind == 3) // fiber register
        return FiberVal[colourOf(Lane, Dist)] == SI.Value;
      if (Hand >= 13 && Hand <= 15)
        return false; // phase hands are not ring sources
      if (SI.Kind == 4) {
        if (Placement >= 0 && Lane == laneOfColour(Placement))
          return false;
        if (!remoteReadableHand(Hand))
          return false;
      } else if (Placement >= 0 && Lane != laneOfColour(Placement)) {
        return false;
      }
      if (Dist > reachOfHand(Hand))
        return false;
      auto &Stack = HandStack[Lane * 64 + Hand];
      return Dist < int(Stack.size()) &&
             Stack[Stack.size() - 1 - Dist] == SI.Value;
    }
    int Hand, Dist;
    if (SI.Kind == 1) {
      Hand = int(Packed >> 3) & 15;
      Dist = int(Packed) & 7;
    } else {
      Hand = int(Packed >> 5) & 15;
      Dist = int(Packed) & 31;
    }
    if (SI.Kind == 4) {
      // Remote read (stage 4d): locality=1, lane in field low 3
      // bits (top bit MBZ), producer lane hand-0 window, distance
      // <= 27 (remote specials illegal), lane implemented, and
      // not the placement lane (that would be a local read).
      if (!(Packed & (1 << 9)) || (Hand & 8) || Dist > 27)
        return false;
      int Lane = Hand & 7;
      if (Lane >= int(E.A.LaneCount))
        return false;
      if (Placement >= 0 && Lane == laneOfColour(Placement))
        return false;
      auto &Stack = HandStack[Lane * 64 + 0];
      return Dist < int(Stack.size()) &&
             Stack[Stack.size() - 1 - Dist] == SI.Value;
    }
    if (Packed & (1 << 9))
      return false; // locality set but intent is not remote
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
    if (Placement < 0)
      return false;
    auto &Stack = HandStack[laneOfColour(Placement) * 64 + Hand];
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
               Op == DAGGER::LDOPX || Op == DAGGER::STOPX ||
               Op == DAGGER::PAD || Op == DAGGER::BRNZ ||
               Op == DAGGER::JMP48 || Op == DAGGER::PUSH16 ||
               Op == DAGGER::POP16) {
      Placement = -1;
    } else if (Op == DAGGER::LOAD_SLOT2 ||
               Op == DAGGER::LOAD_INCOMING2) {
      Placement = Cursor;
    } else if (Op == DAGGER::STORE_SLOT2 ||
               Op == DAGGER::STORE_OUTGOING2) {
      Placement = int(MI->getOperand(3).getImm());
    } else if (Op == DAGGER::ADDR_SLOT_DST) {
      Placement = int(MI->getOperand(2).getImm());
    } else if (!lim().Exp &&
               (Size == 2 || Size == 4 || Op == DAGGER::SEL3 ||
                Op == DAGGER::FMA)) {
      // Delta placement forms (RR3 SEL/FMA included): cursor lane,
      // fiber + delta mod 32.
      Placement = colourOf(laneOfColour(Cursor),
                           (fiberOfColour(Cursor) +
                            int(MI->getOperand(0).getImm())) &
                               31);
    } else {
      Placement = int(MI->getOperand(0).getImm()) &
                  (lim().Exp ? 0x1FF : 0xFF);
    }
    if (In.Placement >= 0 && Placement != In.Placement)
      return false;
    // Lane legality: no placement names an unimplemented lane.
    if (Placement >= 0 && laneOfColour(Placement) >= int(E.A.LaneCount))
      return false;
    // ABI boundary order: captures before publishes, publishes
    // descending (ruling 36). Generalised (2026-12-22): captures
    // precede every lane-0 hand-0 write, since exports/relays to
    // hand 0 shift pending capture slots exactly as publishes do;
    // the encoded capture source must name h0.<slot> exactly.
    if (In.CaptureSlot >= 0) {
      if (LastPublishSlot != INT_MAX || Hand0Written)
        return false;
      int64_t Packed = MI->getOperand(2).getImm();
      if (Packed != srcHand(0, In.CaptureSlot))
        return false;
    }
    if (In.PublishSlot >= 0) {
      if (In.PublishSlot >= LastPublishSlot)
        return false;
      LastPublishSlot = In.PublishSlot;
      if (Placement < 0 || laneOfColour(Placement) != 0)
        return false; // mailbox publish is lane 0
    }
    // Source operands read pre-instruction state. Branch sources are
    // operand 0 and may name the placement fiber through srcFib().
    for (SrcIntent &SI : In.Srcs) {
      int64_t Packed = SI.Operand >= 0 ? MI->getOperand(SI.Operand).getImm()
                                       : 0;
      // Fiber-less source context is the cursor lane/fiber
      // (ruling 5): branch sources read in the cursor lane.
      int SrcPlacement = Placement >= 0 ? Placement : Cursor;
      if (!checkSrc(Packed, SI, SrcPlacement))
        return false;
    }
    if (In.PublishSlot >= 0) {
      HandStack[0].push_back(-(100 + In.PublishSlot));
      Hand0Written = true;
    }
    // Contract field verification (stage 4c): encoded mode/dep/
    // class/link/reuse/offset must match allocator intent exactly.
    if (Op == DAGGER::LDOP16 || Op == DAGGER::LDOPX) {
      if (int(MI->getOperand(1).getImm()) != In.DescMode ||
          int(MI->getOperand(2).getImm()) != In.DescStream ||
          int(MI->getOperand(3).getImm()) != In.DescKind)
        return false;
      if (In.DescStream < 0 || In.DescStream > lim().Stream)
        return false;
      if (In.DescKind == 3 &&
          (In.DescMode != 0 || In.DescDep != 0 || In.DescReuse))
        return false; // kind=3: mode none, dep MBZ (section 7.5)
      if (Op == DAGGER::LDOP16) {
        if (In.DescReuse || In.DescDep != 0)
          return false;
      } else if (int(MI->getOperand(4).getImm()) != In.DescDep ||
                 int(MI->getOperand(5).getImm()) != (In.DescReuse ? 1 : 0) ||
                 int(MI->getOperand(6).getImm()) != In.DescOffset) {
        return false;
      }
      if (In.DescMode == 0 || In.DescMode == 1) {
        if (In.DescDep != 0)
          return false; // dep MBZ for none/unknown
      } else if (In.DescMode == 2) {
        if (In.DescDep < 0 || In.DescDep > lim().DepMax)
          return false;
      } else if (In.DescMode == 3) {
        if (In.DescDep < 0 || In.DescDep >= lim().Alias)
          return false; // chained dep is the alias class
      } else {
        return false;
      }
      if (In.DescReuse &&
          (In.DescOffset < -lim().OffsetMax ||
           In.DescOffset >= lim().OffsetMax))
        return false;
    }
    if (Op == DAGGER::STOP16 || Op == DAGGER::STOPX) {
      if (In.DescClass < 0 || In.DescClass >= lim().Alias ||
          In.DescLink < 0 || In.DescLink > lim().LinkMax)
        return false;
      if (Op == DAGGER::STOP16) {
        if (In.DescReuse || In.DescLink > 2 ||
            int(MI->getOperand(1).getImm()) != In.DescLink ||
            int(MI->getOperand(2).getImm()) != In.DescClass)
          return false;
      } else if (int(MI->getOperand(1).getImm()) != In.DescClass ||
                 int(MI->getOperand(2).getImm()) != In.DescLink ||
                 int(MI->getOperand(3).getImm()) != (In.DescReuse ? 1 : 0) ||
                 int(MI->getOperand(4).getImm()) != In.DescOffset) {
        return false;
      }
      if (In.DescReuse &&
          (In.DescOffset < -lim().OffsetMax ||
           In.DescOffset >= lim().OffsetMax))
        return false;
    }
    // Descriptor / phase ordinal pairing. Reuse descriptors consume
    // no address phase ordinal (section 7.5); PAD 13/14 null entries
    // consume no phase ordinal either.
    if (Op == DAGGER::LDOP16 || Op == DAGGER::LDOPX) {
      if (!In.DescReuse)
        PhaseQueue[13].push_back(In.DescId);
      if (In.DescKind != 3)
        Window.push_back(In.DstValue);
    } else if (Op == DAGGER::STOP16 || Op == DAGGER::STOPX) {
      if (!In.DescReuse)
        PhaseQueue[14].push_back(In.DescId);
      PhaseQueue[15].push_back(In.DescId);
    } else if (Op == DAGGER::LOAD_SLOT2 ||
               Op == DAGGER::LOAD_INCOMING2) {
      PhaseQueue[13].push_back(In.DescId);
      if (PhaseQueue[13].front() != In.DescId)
        return false;
      PhaseQueue[13].erase(PhaseQueue[13].begin());
      Window.push_back(In.DstValue);
      HandStack[laneOfColour(Placement) * 64 + 3].push_back(-1);
    } else if (Op == DAGGER::STORE_SLOT2 ||
               Op == DAGGER::STORE_OUTGOING2) {
      PhaseQueue[14].push_back(In.DescId);
      PhaseQueue[15].push_back(In.DescId);
      if (PhaseQueue[15].front() != In.DescId ||
          PhaseQueue[14].front() != In.DescId)
        return false;
      PhaseQueue[15].erase(PhaseQueue[15].begin());
      PhaseQueue[14].erase(PhaseQueue[14].begin());
      HandStack[laneOfColour(Placement) * 64 + 3].push_back(-1);
    } else if (In.PhaseHand != 0) {
      auto &Q = PhaseQueue[In.PhaseHand];
      if (Q.empty() || Q.front() != In.PhaseDescId)
        return false;
      Q.erase(Q.begin());
      int64_t Dst = MI->getOperand(1).getImm();
      if (lim().Exp) {
        if (xDstMode(Dst) != 3 || xDstHand(Dst) != In.PhaseHand)
          return false;
      } else if ((Dst >> 4) != 2 || (Dst & 15) != In.PhaseHand) {
        return false;
      }
    }
    // PAD: null writes advancing the hand frontier. Hand 13 mints
    // null load entries (result slots, no phase ordinal); hand 14
    // mints null store pairs (STA/STD advance, no frontier update);
    // hand 15 is illegal.
    if (Op == DAGGER::PAD) {
      int Hand = int(MI->getOperand(0).getImm()) & 63;
      int PadLane = lim().Exp ? int(MI->getOperand(0).getImm()) >> 6
                              : laneOfColour(Cursor);
      int Count = int(MI->getOperand(1).getImm());
      if (Hand != In.PadHand || Count != In.PadCount || Hand == 15 ||
          Count < 1 || Count > (lim().Exp ? 255 : 31))
        return false;
      for (int I = 0; I < Count; ++I) {
        if (Hand == 13)
          Window.push_back(-1);
        else if (Hand < 13 || Hand > 15) {
          // PAD advances the named lane's hand; establishment pads
          // are lane 0 (emitter re-bases the cursor).
          HandStack[PadLane * 64 + Hand].push_back(-1);
          noteHandWrite(PadLane, Hand);
          if (PadLane == 0 && Hand == 0)
            Hand0Written = true;
        }
      }
    }
    // Stream config field validation (stage 4e, ruling 8): PUSH /
    // POP sysop ranges, PFCONF slot/form, LDESC template count
    // and per-template validation (valid templates form 0/1,
    // sparse slots exactly valid=0 as emitted).
    if (Op == DAGGER::PUSH16 || Op == DAGGER::POP16) {
      int Sys = int(MI->getOperand(0).getImm());
      int Lo = Op == DAGGER::PUSH16 ? 6 : 14;
      if (Sys < Lo || Sys > Lo + streamCap() || In.StreamRegion < 0)
        return false;
      StreamRegionPlan &P = E.A.StreamRegions[In.StreamRegion];
      if (Sys - Lo + 1 != P.N)
        return false;
    }
    if (Op == DAGGER::PFCONF) {
      int Slot = int(MI->getOperand(1).getImm());
      int Form = int(MI->getOperand(3).getImm());
      if (Slot < 1 || Slot > streamCap() || Form < 0 || Form > 1 ||
          Slot != In.StreamSlot || In.StreamRegion < 0)
        return false;
      StreamRegionPlan &P = E.A.StreamRegions[In.StreamRegion];
      bool Found = false;
      for (StreamDescPlan &D : P.Descs)
        if (D.Slot == Slot && !D.ViaLdesc) {
          Found = Form == D.Form &&
                  MI->getOperand(4).getImm() == D.Stride &&
                  MI->getOperand(5).getImm() == D.CountField &&
                  MI->getOperand(6).getImm() == D.Intent;
        }
      if (!Found)
        return false;
    }
    if (Op == DAGGER::LDESC) {
      if (In.StreamRegion < 0)
        return false;
      StreamRegionPlan &P = E.A.StreamRegions[In.StreamRegion];
      if (int(MI->getOperand(2).getImm()) != P.N - 1 ||
          int(MI->getNumOperands()) != 3 + P.N ||
          int(In.StreamTemplates.size()) != P.N)
        return false;
      for (int I = 0; I < P.N; ++I) {
        uint64_t T = uint64_t(MI->getOperand(3 + I).getImm());
        if (T != In.StreamTemplates[I])
          return false;
        if (T & 1) {
          int Form = int((T >> 2) & 3);
          if (Form > 1)
            return false; // ruling 8 template validation
        } else if (T != 0) {
          return false; // sparse slot must be exactly valid=0
        }
      }
    }
    // Destination write.
    if (In.DstValue != -1 && Op != DAGGER::LDOP16 && Op != DAGGER::LDOPX &&
        Op != DAGGER::LOAD_SLOT2 && Op != DAGGER::LOAD_INCOMING2) {
      if (Op == DAGGER::TAP_S) {
        int Hand = int(MI->getOperand(1).getImm());
        if (Placement < 0)
          return false;
        HandStack[laneOfColour(Placement) * 64 + Hand].push_back(In.DstValue);
        noteHandWrite(laneOfColour(Placement), Hand);
        if (laneOfColour(Placement) == 0 && Hand == 0)
          Hand0Written = true;
      } else if (Size == 2 && !lim().Exp) { // CHAIN: fiber only
        if (Placement >= 0)
          FiberVal[Placement] = In.DstValue;
      } else {
        int DstOp = Op == DAGGER::ADDR_SLOT_DST ? 3 : 1;
        int64_t Dst = MI->getOperand(DstOp).getImm();
        // Normalise to (fiber?, hand or -1).
        bool Fiber;
        int Payload;
        if (lim().Exp) {
          int Mode = xDstMode(Dst);
          Fiber = Mode == 1 || Mode == 2 || Mode == 5;
          Payload = Mode == 2 || Mode == 3 ? xDstHand(Dst) : -1;
        } else {
          int Mode = int(Dst >> 4);
          Fiber = Mode == 0 || Mode == 1;
          Payload = Mode == 1 || Mode == 2 ? int(Dst & 15) : -1;
        }
        for (int W = 0; W < In.DstWrites; ++W) {
          if (Fiber && Placement >= 0)
            FiberVal[Placement] = In.DstValue;
          if (Payload >= 0) {
            int Lane = Placement >= 0 ? laneOfColour(Placement) : 0;
            HandStack[Payload < 13 || Payload > 15
                          ? Lane * 64 + Payload
                          : Payload]
                .push_back(In.DstValue);
            noteHandWrite(Lane, Payload);
            if (Lane == 0 && Payload == 0)
              Hand0Written = true;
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

// Stream checker re-walk (stage 4e): function-level verification
// over the emitted instructions and the stream plan. Window id
// validity at trigger points (slot + inner-region renumbering),
// PUSH/POP balance per region by CFG depth dataflow, granularity
// agreement across a descriptor's triggers, LDESC template
// validation against the plan (ruling 8), and config/pop segment
// identity. Any failure rejects the attempt; the driver retries
// without streams.
bool checkStreams(Allocator &A,
                  SmallVector<Emitter *, 32> &Emitters,
                  int &FailedSeg) {
  if (A.StreamRegions.empty())
    return true;
  for (int Ri = 0, E = A.StreamRegions.size(); Ri < E; ++Ri) {
    StreamRegionPlan &P = A.StreamRegions[Ri];
    // Config sequence identity in the config segment.
    Emitter *CE = Emitters[P.ConfigSeg];
    if (!CE) {
      FailedSeg = P.ConfigSeg;
      return false;
    }
    int Push = 0, Ldesc = 0, Pfconf = 0;
    for (MachineInstr *MI : CE->Emitted) {
      Intent &In = CE->Intents[MI];
      if (In.StreamRegion != Ri)
        continue;
      if (In.StreamKind == 0) Push++;
      else if (In.StreamKind == 1) Ldesc++;
      else if (In.StreamKind == 2) Pfconf++;
    }
    int WantPfconf = 0;
    for (StreamDescPlan &D : P.Descs)
      if (!D.ViaLdesc)
        WantPfconf++;
    if (Push != (P.UseLdesc ? 0 : 1) || Ldesc != (P.UseLdesc ? 1 : 0) ||
        Pfconf != WantPfconf) {
      FailedSeg = P.ConfigSeg;
      return false;
    }
    // POP identity: exactly the planned segments, once each.
    std::set<int> WantPop(P.PopSegs.begin(), P.PopSegs.end());
    std::set<int> GotPop;
    for (Emitter *Em : Emitters) {
      if (!Em)
        continue;
      for (MachineInstr *MI : Em->Emitted) {
        Intent &In = Em->Intents[MI];
        if (In.StreamRegion == Ri && In.StreamKind == 3) {
          if (!GotPop.insert(Em->S.SegIdx).second) {
            FailedSeg = Em->S.SegIdx;
            return false;
          }
        }
      }
    }
    if (GotPop != WantPop) {
      FailedSeg = P.ConfigSeg;
      return false;
    }
    // Trigger validity and granularity agreement.
    for (StreamDescPlan &D : P.Descs) {
      if (D.Slot < 1 || D.Slot > P.N || D.Form > 1) {
        FailedSeg = P.ConfigSeg;
        return false;
      }
      for (auto &T : D.Triggers) {
        Node &TN = A.Segments[T.first].Nodes[T.second];
        if (TN.StreamId < 1 || TN.StreamId > streamCap() ||
            TN.StreamRegion != Ri ||
            int(TN.Aux & 0xFF) != D.Bytes) {
          FailedSeg = T.first;
          return false;
        }
        Emitter *TE = Emitters[T.first];
        if (!TE) {
          FailedSeg = T.first;
          return false;
        }
        bool Found = false;
        for (MachineInstr *MI : TE->Emitted) {
          Intent &In = TE->Intents[MI];
          if (In.DescNode == T.second &&
              (MI->getOpcode() == DAGGER::LDOP16 ||
               MI->getOpcode() == DAGGER::LDOPX)) {
            Found = In.DescStream == TN.StreamId &&
                    In.DescKind != 3;
          }
        }
        if (!Found) {
          FailedSeg = T.first;
          return false;
        }
      }
    }
    // Balance: depth dataflow over the CFG with config +1 in the
    // preheader and POP -1 in each POP segment's block.
    std::map<MachineBasicBlock *, int> Delta;
    Delta[P.Preheader] += 1;
    for (int SegIdx : P.PopSegs)
      Delta[A.Segments[SegIdx].MBB] -= 1;
    std::map<MachineBasicBlock *, int> DepthIn;
    DepthIn[&A.MF.front()] = 0;
    bool Bad = false;
    for (int Iter = 0; Iter < 64 && !Bad; ++Iter) {
      bool Any = false;
      for (MachineBasicBlock *B : A.Blocks) {
        auto It = DepthIn.find(B);
        if (It == DepthIn.end())
          continue;
        int Out = It->second + Delta[B];
        if (Out < 0 || Out > 1)
          Bad = true;
        for (MachineBasicBlock *Succ : B->successors()) {
          auto SIt = DepthIn.find(Succ);
          if (SIt == DepthIn.end()) {
            DepthIn[Succ] = Out;
            Any = true;
          } else if (SIt->second != Out)
            Bad = true;
        }
      }
      if (!Any)
        break;
    }
    if (!Bad) {
      LoopInfo &L = A.Loops[P.LoopIdx];
      if (DepthIn[P.Preheader] != 0 || DepthIn[L.Header] != 1)
        Bad = true;
      for (MachineBasicBlock *B : L.Blocks)
        if (DepthIn[B] != 1)
          Bad = true;
      for (MachineBasicBlock *B : A.Blocks)
        for (MachineInstr &MI : *B)
          if (MI.getOpcode() == DAGGER::RET && DepthIn[B] != 0)
            Bad = true;
    }
    if (Bad) {
      FailedSeg = P.ConfigSeg;
      return false;
    }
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
    MIB.addFrameIndex(A.dummyFI()).addImm(N.Aux & 0xFFFFF);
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
    emit(MBB, It, DL, DAGGER::BRNZ, {srcWindow(), branchSkipOffset()});
    BuildMI(MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                             DAGGER::JMPX))
        .addImm(0).addImm(srcZero()).add(*N.Extra2);
    BuildMI(MBB, It, DL, MBB.getParent()->getSubtarget().getInstrInfo()->get(
                             DAGGER::JMPX))
        .addImm(0).addImm(srcZero()).add(*N.Extra);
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

// Stats is a plain struct of longs; segment schedule statistics are
// accumulated separately and merged only for the chosen schedule.
void mergeStats(Stats &Dst, const Stats &Src) {
  long *D = reinterpret_cast<long *>(&Dst);
  const long *S = reinterpret_cast<const long *>(&Src);
  for (size_t I = 0; I < sizeof(Stats) / sizeof(long); ++I)
    D[I] += S[I];
}

struct DAGGERAllocPass : public MachineFunctionPass {
  static char ID;
  DAGGERAllocPass() : MachineFunctionPass(ID) {}
  StringRef getPassName() const override { return "DAGGER allocation 4e"; }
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
  long CumulativeCheckerFailed = 0, CumulativeLaneFallback = 0;
  std::set<int> ForcedSingleSegs;
  // Stage 4e: stream-plan removal is the first fallback step;
  // edge-split blocks persist across attempts (real CFG blocks).
  bool ForcedNoStreams = false;
  long CumulativeStreamFallback = 0;
  long CumulativeStreamCheckerRejected = 0;
  long CumulativeStreamSplitEdges = 0;
  std::set<MachineBasicBlock *> StreamPopBlocks;
  std::map<MachineBasicBlock *, MachineBasicBlock *> StreamPopPred;

  for (int Attempt = 0; Attempt < 512; ++Attempt) {
    Stats AttemptSt;
    Allocator A(MF, AttemptSt);
    A.ForcedHomed = ForcedHomed;
    A.FallbackBlocks = FallbackBlocks;
    A.ForcedSingleSegs = ForcedSingleSegs;
    A.buildCFG();
    A.discoverCross();
    A.decideResidence();
    A.prepareSegments();
    if (streamsEnabled() && !ForcedNoStreams && !FunctionFallback) {
      A.StreamPopBlocks = StreamPopBlocks;
      A.StreamPopPred = StreamPopPred;
      if (!A.planStreams()) {
        // Edge-split shared exits so POP runs only on the leaving
        // edge, then restart the attempt on the split CFG.
        std::set<std::pair<MachineBasicBlock *, MachineBasicBlock *>>
            Done;
        for (auto &E : A.NeedEdgeSplits) {
          if (!Done.insert(E).second)
            continue;
          MachineBasicBlock *Pred = E.first, *Succ = E.second;
          MachineBasicBlock *New =
              MF.CreateMachineBasicBlock(Pred->getBasicBlock());
          MF.insert(std::next(MachineFunction::iterator(Pred)), New);
          New->addSuccessor(Succ);
          Pred->replaceSuccessor(Succ, New);
          for (MachineInstr &MI : *Succ)
            if (MI.getOpcode() == TargetOpcode::PHI)
              for (unsigned I = 1, N = MI.getNumOperands(); I + 1 < N;
                   I += 2)
                if (MI.getOperand(I + 1).isMBB() &&
                    MI.getOperand(I + 1).getMBB() == Pred)
                  MI.getOperand(I + 1).setMBB(New);
          for (MachineInstr &MI : *Pred)
            for (MachineOperand &MO : MI.operands())
              if (MO.isMBB() && MO.getMBB() == Succ)
                MO.setMBB(New);
          BuildMI(*New, New->end(), DebugLoc(),
                  MF.getSubtarget().getInstrInfo()->get(DAGGER::JMPX))
              .addImm(0).addImm(srcZero()).addMBB(Succ);
          StreamPopBlocks.insert(New);
          StreamPopPred[New] = Pred;
          CumulativeStreamSplitEdges++;
        }
        continue;
      }
    }

    struct Plan {
      bool Ok = false;
      SmallVector<Action, 128> Seq;
      std::map<int, int> ExitDist;
      SmallVector<int64_t, 64> DescOrder;
      int MainStart = 0, MainEnd = 0, RelayHomed = 0;
      Stats SegSt;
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
      if (AllocDumpDag) {
        errs() << "DAGGER-DAG fn=" << MF.getName() << " seg=" << S.SegIdx
               << " depth=" << A.LoopDepth[S.MBB]
               << " nodes=" << S.Nodes.size()
               << " chains=" << S.Chains.size() << "\n";
        for (Node &N : S.Nodes)
          errs() << "DAGGER-NODE seg=" << S.SegIdx << " idx=" << N.Idx
                 << " kind=" << N.Kind << " chain=" << N.Chain
                 << " level=" << N.Level << " height=" << N.Height
                 << " lat=" << latencyOf(N)
                 << " dropped=" << (N.Dropped ? 1 : 0) << "\n";
        for (int Vi = 0, E = S.Values.size(); Vi < E; ++Vi) {
          Value &V = S.Values[Vi];
          errs() << "DAGGER-VALUE seg=" << S.SegIdx << " vi=" << Vi
                 << " producer=" << V.Producer << " consumers=";
          bool First = true;
          for (int C : V.Consumers) {
            if (S.Nodes[C].Dropped)
              continue;
            errs() << (First ? "" : ",") << C;
            First = false;
          }
          errs() << " liveout=" << (V.LiveOut ? 1 : 0)
                 << " cross=" << V.CrossIdx << " remat="
                 << (V.Producer >= 0 &&
                             A.nodeRematable(S, S.Nodes[V.Producer])
                         ? 1
                         : 0)
                 << "\n";
        }
      }
      Stats SegSt;
      Scheduler Sch(A, S, SegSt);
      Plans[S.SegIdx].Ok = Sch.run();
      Plans[S.SegIdx].Seq = Sch.Seq;
      Plans[S.SegIdx].ExitDist = Sch.ExitDist;
      Plans[S.SegIdx].MainStart = Sch.MainStart;
      Plans[S.SegIdx].MainEnd = Sch.MainEnd;
      Plans[S.SegIdx].RelayHomed = Sch.RelayHomed;
      Plans[S.SegIdx].SegSt = SegSt;
      for (int I = Sch.MainStart; I < Sch.MainEnd; ++I)
        if (Sch.Seq[I].DescKey != 0)
          Plans[S.SegIdx].DescOrder.push_back(Sch.Seq[I].DescKey);
      if (!Plans[S.SegIdx].Ok && FailedSeg < 0)
        FailedSeg = S.SegIdx;
    }

    auto escalate = [&](int SegIdx) {
      // Stage 4e: stream-plan removal precedes block fallback of
      // a stream segment (config/trigger/POP balance is a
      // whole-function property), but ordinary value homing runs
      // first: a segment failure unrelated to streams must not
      // lose the plan (the loop segment of a directed single
      // stream needs one homing retry on its first attempt).
      auto isStreamSeg = [&](int Idx) {
        if (Idx < 0)
          return false;
        for (StreamRegionPlan &P : A.StreamRegions) {
          if (P.ConfigSeg == Idx ||
              llvm::is_contained(P.PopSegs, Idx))
            return true;
          for (StreamDescPlan &D : P.Descs)
            for (auto &T : D.Triggers)
              if (T.first == Idx)
                return true;
        }
        return false;
      };
      if (A.StreamsPlanned && !ForcedNoStreams && isStreamSeg(SegIdx) &&
          A.Segments[SegIdx].MultiLane == false) {
        // Config/POP segment failure drops the plan immediately;
        // trigger-segment failure first tries value homing below
        // (it is usually an ordinary allocation failure).
        bool ConfigOrPop = false;
        for (StreamRegionPlan &P : A.StreamRegions)
          if (P.ConfigSeg == SegIdx ||
              llvm::is_contained(P.PopSegs, SegIdx))
            ConfigOrPop = true;
        if (ConfigOrPop) {
          ForcedNoStreams = true;
          CumulativeStreamFallback++;
          return;
        }
      }
      // Stage 4d: a failing multi-lane segment first falls back to
      // single-lane (partition declined), before value homing.
      if (SegIdx >= 0 && A.Segments[SegIdx].MultiLane &&
          !ForcedSingleSegs.count(SegIdx)) {
        ForcedSingleSegs.insert(SegIdx);
        CumulativeLaneFallback++;
        return;
      }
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
        // Section 16 fix 3 (graceful fallback): home in stages
        // -- values produced in / exiting this segment first,
        // then the remaining touching values -- so a partial
        // allocation survives instead of homing everything and
        // then falling back the whole block.
        for (ExitTarget &T : S.ExitTargets)
          tryHome(T.Cross);
        for (Value &V : S.Values)
          if (V.Producer >= 0)
            tryHome(V.CrossIdx);
        if (!HomedAny) {
          for (int Ci : S.LiveInCV)
            tryHome(Ci);
          for (int Ci : S.LiveOutCV)
            tryHome(Ci);
          for (Value &V : S.Values)
            tryHome(V.CrossIdx);
        }
        if (HomedAny) {
          CumulativeValueFallback++;
          return;
        }
        if (!FallbackBlocks.count(S.MBB)) {
          if (A.StreamsPlanned && !ForcedNoStreams &&
              isStreamSeg(SegIdx)) {
            ForcedNoStreams = true;
            CumulativeStreamFallback++;
            return;
          }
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

    // Stage 4c: contract analysis over the first schedules, then a
    // second schedule per segment with phases placed by readiness
    // under the fixed descriptor allocation order. Segments whose
    // first schedule relay-homed a value keep that schedule (serial
    // phases) with reuse phases removed: re-relaying could insert or
    // remove a store descriptor the analysis counted.
    if (!FunctionFallback) {
      SmallVector<SmallVector<Action, 128>, 32> FirstSeqs;
      SmallVector<int, 32> MainStarts, MainEnds;
      for (Plan &Pl : Plans) {
        FirstSeqs.push_back(Pl.Seq);
        MainStarts.push_back(Pl.MainStart);
        MainEnds.push_back(Pl.MainEnd);
      }
      A.analyzeContract(FirstSeqs, MainStarts, MainEnds, FunctionFallback);
      int FailedSeg2 = -1;
      for (Segment &S : A.Segments) {
        if (FallbackBlocks.count(S.MBB))
          continue;
        Plan &Pl = Plans[S.SegIdx];
        if (Pl.RelayHomed > 0) {
          AttemptSt.PhaseRelaxSkipped++;
          SmallVector<Action, 128> Seq;
          for (Action &Act : Pl.Seq) {
            if (Act.Ty == Action::PhaseAct &&
                S.Nodes[Act.Node].Reuse &&
                Act.PhaseHand ==
                    (S.Nodes[Act.Node].Kind == VK_LOAD ? 13 : 14))
              continue; // reuse consumes no address phase
            Seq.push_back(Act);
          }
          // Equalisation pads before the branch action (or at end).
          SmallVector<Action, 128> WithPads;
          bool PadsDone = false;
          auto appendPads = [&]() {
            for (int HandCount : {14, 13}) {
              int Count = HandCount == 14 ? S.StaPad : S.LdaPad;
              while (Count > 0) {
                int Chunk = std::min(Count, 31);
                Action Pad;
                Pad.Ty = Action::PadAct;
                Pad.Hand = HandCount;
                Pad.Count = Chunk;
                WithPads.push_back(Pad);
                if (HandCount == 14) {
                  AttemptSt.StaPads++;
                  AttemptSt.StaPadAmount += Chunk;
                } else {
                  AttemptSt.LdaPads++;
                  AttemptSt.LdaPadAmount += Chunk;
                }
                Count -= Chunk;
              }
            }
            PadsDone = true;
          };
          for (Action &Act : Seq) {
            if (!PadsDone && Act.Ty == Action::NodeAct &&
                S.Nodes[Act.Node].isBranch())
              appendPads();
            WithPads.push_back(Act);
          }
          if (!PadsDone)
            appendPads();
          Pl.Seq = WithPads;
          mergeStats(AttemptSt, Pl.SegSt);
          continue;
        }
        // Refresh phi live-out entry distances from second-schedule
        // latch plans (segments are in RPO, latch before exit).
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
        // Reset scheduling state on values for the second schedule.
        for (Value &V : S.Values) {
          V.Produced = false;
          V.Readable = false;
          V.HandWriteIdx = -1;
          V.WindowDescIdx = -1;
          V.Relays = 0;
          V.Homed = false;
          V.Hand = V.ExportHand;
          V.HandLane = V.ExportLane;
        }
        Stats SegSt;
        Scheduler Sch(A, S, SegSt, /*Relaxed=*/true, &Pl.DescOrder);
        bool Ok = Sch.run();
        if (!Ok) {
          if (FailedSeg2 < 0)
            FailedSeg2 = S.SegIdx;
          continue;
        }
        Pl.Seq = Sch.Seq;
        Pl.ExitDist = Sch.ExitDist;
        mergeStats(AttemptSt, SegSt);
      }
      if (FailedSeg2 >= 0) {
        escalate(FailedSeg2);
        continue;
      }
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
        } else if (allocCorruptMode() == 4) {
          // Corrupt one remote operand's lane; the lane checker
          // must reject it (wrong hand-0 stack / placement lane).
          for (MachineInstr *MI : E->Emitted) {
            for (SrcIntent &SI : E->Intents[MI].Srcs) {
              if (SI.Kind == 4 && SI.Operand >= 0) {
                int64_t P = MI->getOperand(SI.Operand).getImm();
                MI->getOperand(SI.Operand).setImm(P ^ (1 << 5));
                Corrupted = true;
                break;
              }
            }
            if (Corrupted)
              break;
          }
        } else if (allocCorruptMode() == 5) {
          // Move one mailbox capture after a later lane-0 hand-0
          // write; the capture checker must reject the shifted
          // slot (2026-12-22 misexecution regression).
          MachineInstr *Cap = nullptr, *Wr = nullptr;
          for (MachineInstr *MI : E->Emitted) {
            if (!Cap && E->Intents[MI].CaptureSlot >= 0) {
              Cap = MI;
              continue;
            }
            if (Cap && MI->getDesc().getSize() > 2 &&
                MI->getNumOperands() > 1 &&
                MI->getOperand(1).isImm()) {
              int64_t Dst = MI->getOperand(1).getImm();
              int Mode = int(Dst >> 4), Payload = int(Dst & 15);
              int Pl = E->Intents[MI].Placement;
              if ((Mode == 1 || Mode == 2) && Payload == 0 &&
                  Pl >= 0 && (Pl >> 5) == 0) {
                Wr = MI;
                break;
              }
            }
          }
          if (Cap && Wr) {
            Cap->removeFromParent();
            Wr->getParent()->insertAfter(
                MachineBasicBlock::iterator(Wr), Cap);
            auto &Vec = E->Emitted;
            Vec.erase(llvm::find(Vec, Cap));
            Vec.insert(llvm::find(Vec, Wr) + 1, Cap);
            Corrupted = true;
          }
        } else if (allocCorruptMode() == 6) {
          // Corrupt one trigger stream field (or an LDESC
          // template form); the stream checker must reject it.
          for (MachineInstr *MI : E->Emitted) {
            unsigned Op = MI->getOpcode();
            if ((Op == DAGGER::LDOP16 || Op == DAGGER::LDOPX) &&
                MI->getOperand(2).getImm() != 0) {
              MI->getOperand(2).setImm(
                  MI->getOperand(2).getImm() % 7 + 1);
              Corrupted = true;
              break;
            }
          }
          if (!Corrupted)
            for (MachineInstr *MI : E->Emitted)
              if (MI->getOpcode() == DAGGER::LDESC &&
                  MI->getNumOperands() > 3) {
                int64_t T = MI->getOperand(3).getImm();
                MI->getOperand(3).setImm(T | (2 << 2) | 1);
                Corrupted = true;
                break;
              }
        } else if (allocCorruptMode() == 3) {
          // Corrupt one contract field: dep/class/link/reuse offset
          // on an X-form descriptor, else the mode of a 16-bit load.
          for (MachineInstr *MI : E->Emitted) {
            unsigned Op = MI->getOpcode();
            if (Op == DAGGER::LDOPX) {
              MI->getOperand(4).setImm(MI->getOperand(4).getImm() + 1);
              Corrupted = true;
              break;
            }
            if (Op == DAGGER::STOPX) {
              MI->getOperand(2).setImm(MI->getOperand(2).getImm() + 1);
              Corrupted = true;
              break;
            }
          }
          if (!Corrupted)
            for (MachineInstr *MI : E->Emitted)
              if (MI->getOpcode() == DAGGER::LDOP16) {
                MI->getOperand(1).setImm(2); // unknown -> guaranteed
                Corrupted = true;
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
    if (CheckOk && A.StreamsPlanned) {
      int StreamFailedSeg = -1;
      if (!checkStreams(A, Emitters, StreamFailedSeg)) {
        CheckOk = false;
        CheckFailedSeg = StreamFailedSeg;
        CumulativeStreamCheckerRejected++;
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
      if (A.StreamsPlanned && !ForcedNoStreams &&
          (allocCorruptMode() == 6 || CheckFailedSeg < 0 ||
           [&] {
             for (StreamRegionPlan &P : A.StreamRegions) {
               if (P.ConfigSeg == CheckFailedSeg ||
                   llvm::is_contained(P.PopSegs, CheckFailedSeg))
                 return true;
               for (StreamDescPlan &D : P.Descs)
                 for (auto &T : D.Triggers)
                   if (T.first == CheckFailedSeg)
                     return true;
             }
             return false;
           }())) {
        // Checker failure in a stream segment (or stream
        // corruption): drop streams and retry (pfsp balance is
        // whole-function).
        ForcedNoStreams = true;
        CumulativeStreamFallback++;
      } else if (allocCorruptMode() != 0 && CheckFailedSeg >= 0 &&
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
    St.LaneFallback += CumulativeLaneFallback;
    St.StreamFallback += CumulativeStreamFallback;
    St.StreamCheckerRejected += CumulativeStreamCheckerRejected;
    St.StreamSplitEdges += CumulativeStreamSplitEdges;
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
             << " boundary_other=" << St.BoundaryOther
             << " mode_none=" << St.ModeNone
             << " mode_unknown=" << St.ModeUnknown
             << " mode_guaranteed=" << St.ModeGuaranteed
             << " mode_chained=" << St.ModeChained
             << " mode_none_nv=" << St.ModeNoneNV
             << " mode_unknown_nv=" << St.ModeUnknownNV
             << " mode_guaranteed_nv=" << St.ModeGuaranteedNV
             << " mode_chained_nv=" << St.ModeChainedNV
             << " store_class0=" << St.StoreClass0
             << " store_classn=" << St.StoreClassN
             << " classes_used=" << St.ClassesUsed
             << " class_overflow=" << St.ClassOverflow
             << " reuse_loads=" << St.ReuseLoads
             << " reuse_stores=" << St.ReuseStores
             << " reuse_chain_max=" << St.ReuseChainMax
             << " dep_max=" << St.DepMax
             << " walk_max=" << St.WalkMax
             << " walk_sum=" << St.WalkSum
             << " desc_lead_sum=" << St.DescLeadSum
             << " desc_lead_max=" << St.DescLeadMax
             << " desc_lead_count=" << St.DescLeadCount
             << " sta_pads=" << St.StaPads
             << " sta_pad_amount=" << St.StaPadAmount
             << " lda_pads=" << St.LdaPads
             << " lda_pad_amount=" << St.LdaPadAmount
             << " cond_load_pads=" << St.CondLoadPads
             << " phase_relax_skipped=" << St.PhaseRelaxSkipped
             << " downgrade_noproof=" << St.DowngradeNoProof
             << " downgrade_dep=" << St.DowngradeDep
             << " downgrade_callgap=" << St.DowngradeCallGap
             << " downgrade_link=" << St.DowngradeLink
             << " downgrade_volatile=" << St.DowngradeVolatile
             << " downgrade_class=" << St.DowngradeClass
             << " aligned_guaranteed=" << St.AlignedGuaranteed
             << " aligned_chained=" << St.AlignedChained
             << " segments_multi=" << St.SegmentsMulti
             << " segments_declined=" << St.SegmentsDeclined
             << " decline_noofflane=" << St.DeclineNoOfflane
             << " decline_infeasible=" << St.DeclineInfeasible
             << " decline_makespan=" << St.DeclineMakespan
             << " decline_imbalance=" << St.DeclineImbalance
             << " decline_relay=" << St.DeclineRelay
             << " pred_fork=" << St.PredFork
             << " pred_import=" << St.PredImport
             << " pred_fork_act=" << St.PredForkAct
             << " pred_import_act=" << St.PredImportAct
             << " agreed_remote=" << St.AgreedRemote
             << " agreed_nonremote=" << St.AgreedNonRemote
             << " lane_fallback=" << St.LaneFallback
             << " remote_reads=" << St.RemoteReads
             << " imports=" << St.Imports
             << " fork_exports=" << St.ForkExports
             << " hand0_exports=" << St.Hand0Exports
             << " cut_milli=" << St.CutMilli
             << " imbalance_centi=" << St.ImbalanceCenti
             << " lane_load0_centi=" << St.LaneLoad0Centi
             << " lane_load1_centi=" << St.LaneLoad1Centi
             << " lane_load_other_centi=" << St.LaneLoadOtherCenti
             << " lanes_used_max=" << St.LanesUsedMax
             << " lane_activity=" << St.LaneActivity
             << " stream_candidates=" << St.StreamCandidates
             << " stream_regions=" << St.StreamRegions
             << " streams=" << St.Streams
             << " stream_triggers=" << St.StreamTriggers
             << " stream_ldesc=" << St.StreamLdesc
             << " stream_pfconf=" << St.StreamPfconf
             << " stream_push=" << St.StreamPush
             << " stream_pop=" << St.StreamPop
             << " stream_sparse=" << St.StreamSparse
             << " stream_kind3=" << St.StreamKind3
             << " stream_config_bytes=" << St.StreamConfigBytes
             << " stream_config_insns=" << St.StreamConfigInsns
             << " stream_split_edges=" << St.StreamSplitEdges
             << " stream_fallback=" << St.StreamFallback
             << " stream_checker_rejected="
             << St.StreamCheckerRejected
             << " stream_loops=" << St.StreamLoops
             << " stream_decline_volatile="
             << St.StreamDeclineVolatile
             << " stream_decline_frame=" << St.StreamDeclineFrame
             << " stream_decline_unknown_trip="
             << St.StreamDeclineUnknownTrip
             << " stream_decline_short_trip="
             << St.StreamDeclineShortTrip
             << " stream_decline_footprint="
             << St.StreamDeclineFootprint
             << " stream_decline_nonaffine="
             << St.StreamDeclineNonaffine
             << " stream_decline_shape=" << St.StreamDeclineShape
             << " stream_decline_window=" << St.StreamDeclineWindow
             << " stream_decline_base=" << St.StreamDeclineBase
             << " stream_decline_stride=" << St.StreamDeclineStride
             << " stream_decline_store_only="
             << St.StreamDeclineStoreOnly
             << "\n";
    }
    break;
  }

  return true;
}

} // namespace

FunctionPass *llvm::createDAGGERAllocPass() {
  return new DAGGERAllocPass();
}
